// Persistent D3D12 compute backend.
//
// The goal of this file is not a full graph executor yet, but a solid runtime
// spine: one device, one queue, one command allocator/list, one fence, one root
// signature, one compute PSO and reusable upload/default/readback buffers. The
// matmul entry point exercises the whole path and is used by the CLI benchmark
// and doctor commands.
#include "cls/gpu.hpp"
#include "cls/log.hpp"
#include "cls/runtime.hpp"
#include "cls/util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32) && defined(CLS_HAS_D3D12)

#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <windows.h>
#include <wrl/client.h>

using Microsoft::WRL::ComPtr;

namespace cls {
namespace {

constexpr const char* kShaderSource = R"hlsl(
RWStructuredBuffer<float> output : register(u0);
StructuredBuffer<float> lhs : register(t0);
StructuredBuffer<float> rhs : register(t1);

cbuffer Dimensions : register(b0)
{
    uint rows;
    uint cols;
    uint inner;
};

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= cols || id.y >= rows)
    {
        return;
    }
    float sum = 0.0f;
    for (uint i = 0; i < inner; ++i)
    {
        sum += lhs[id.y * inner + i] * rhs[id.x * inner + i];
    }
    output[id.y * cols + id.x] = sum;
}
)hlsl";

void set_error_message(std::string& error, const char* context, HRESULT hr) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "0x%08lx", static_cast<unsigned long>(hr));
    error = std::string(context) + " failed (HRESULT " + buffer + ")";
}

bool check(HRESULT hr, const char* context, std::string& error) {
    if (SUCCEEDED(hr)) return true;
    set_error_message(error, context, hr);
    return false;
}

struct Buffer {
    ComPtr<ID3D12Resource> resource;
    std::uint64_t capacity = 0;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
};

} // namespace

struct GpuBackend::Impl {
    ComPtr<IDXGIFactory4> factory;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> command_list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12RootSignature> root_signature;
    ComPtr<ID3D12PipelineState> pipeline;

    Buffer upload_a;
    Buffer upload_b;
    Buffer device_a;
    Buffer device_b;
    Buffer device_c;
    Buffer readback;

    struct Resident {
        Buffer buffer;
        int rows = 0;
        int cols = 0;
    };
    std::unordered_map<std::uint64_t, Resident> resident;
    std::uint64_t next_handle = 1;

    HANDLE fence_event = nullptr;
    std::uint64_t fence_value = 0;
    std::string adapter;
    bool ready = false;

    ~Impl() {
        if (fence_event) {
            CloseHandle(fence_event);
            fence_event = nullptr;
        }
    }

    bool create_buffer(Buffer& buffer, std::uint64_t bytes, D3D12_HEAP_TYPE heap,
                       D3D12_RESOURCE_STATES initial_state,
                       D3D12_RESOURCE_FLAGS flags, std::string& error) {
        if (bytes == 0) bytes = 4;
        if (buffer.resource && buffer.capacity >= bytes) return true;
        buffer.resource.Reset();

        D3D12_HEAP_PROPERTIES properties{};
        properties.Type = heap;
        properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        properties.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        properties.CreationNodeMask = 1;
        properties.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC description{};
        description.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        description.Alignment = 0;
        description.Width = bytes;
        description.Height = 1;
        description.DepthOrArraySize = 1;
        description.MipLevels = 1;
        description.Format = DXGI_FORMAT_UNKNOWN;
        description.SampleDesc.Count = 1;
        description.SampleDesc.Quality = 0;
        description.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        description.Flags = flags;

        HRESULT hr = device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &description,
                                                     initial_state, nullptr,
                                                     IID_PPV_ARGS(&buffer.resource));
        if (!check(hr, "CreateCommittedResource", error)) return false;
        buffer.capacity = bytes;
        buffer.state = initial_state;
        return true;
    }

    void transition(const D3D12_RESOURCE_BARRIER& barrier) {
        command_list->ResourceBarrier(1, &barrier);
    }

    void transition(Buffer& buffer, D3D12_RESOURCE_STATES after) {
        if (!buffer.resource || buffer.state == after) return;
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.Transition.pResource = buffer.resource.Get();
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = buffer.state;
        barrier.Transition.StateAfter = after;
        transition(barrier);
        buffer.state = after;
    }

    bool wait_idle(std::string& error) {
        if (fence_value == 0) return true;
        const HRESULT hr = fence->SetEventOnCompletion(fence_value, fence_event);
        if (!check(hr, "SetEventOnCompletion", error)) return false;
        WaitForSingleObject(fence_event, INFINITE);
        return true;
    }

    bool submit(std::string& error) {
        const HRESULT close = command_list->Close();
        if (!check(close, "Close", error)) return false;
        ID3D12CommandList* lists[] = {command_list.Get()};
        queue->ExecuteCommandLists(1, lists);
        ++fence_value;
        const HRESULT signal = queue->Signal(fence.Get(), fence_value);
        if (!check(signal, "Signal", error)) return false;
        return wait_idle(error);
    }

    bool initialize(std::string& error) {
        if (ready) return true;

        HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
        if (!check(hr, "CreateDXGIFactory1", error)) return false;

        ComPtr<IDXGIAdapter1> selected;
        ComPtr<ID3D12Device> selected_device;
        SIZE_T selected_memory = 0;
        for (UINT index = 0;; ++index) {
            ComPtr<IDXGIAdapter1> candidate;
            if (factory->EnumAdapters1(index, &candidate) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 description{};
            if (FAILED(candidate->GetDesc1(&description))) continue;
            if (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            ComPtr<ID3D12Device> candidate_device;
            if (SUCCEEDED(D3D12CreateDevice(candidate.Get(), D3D_FEATURE_LEVEL_11_0,
                                            IID_PPV_ARGS(&candidate_device))) &&
                (!selected || description.DedicatedVideoMemory > selected_memory)) {
                selected = candidate;
                selected_device = std::move(candidate_device);
                selected_memory = description.DedicatedVideoMemory;
                const std::wstring wide(description.Description);
                adapter.assign(wide.begin(), wide.end());
            }
        }
        if (!selected_device) {
            error = "no D3D12-capable hardware adapter was found";
            return false;
        }
        device = std::move(selected_device);

        D3D12_COMMAND_QUEUE_DESC queue_description{};
        queue_description.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        queue_description.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        queue_description.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
        if (!check(device->CreateCommandQueue(&queue_description, IID_PPV_ARGS(&queue)),
                   "CreateCommandQueue", error)) return false;

        if (!check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                                  IID_PPV_ARGS(&allocator)),
                   "CreateCommandAllocator", error)) return false;
        if (!check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.Get(),
                                             nullptr, IID_PPV_ARGS(&command_list)),
                   "CreateCommandList", error)) return false;
        if (!check(command_list->Close(), "Close(initial)", error)) return false;

        if (!check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)),
                   "CreateFence", error)) return false;
        fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!fence_event) {
            error = "CreateEvent failed";
            return false;
        }

        D3D12_ROOT_PARAMETER parameters[4]{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameters[0].Constants.ShaderRegister = 0;
        parameters[0].Constants.RegisterSpace = 0;
        parameters[0].Constants.Num32BitValues = 3;
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameters[1].Descriptor.ShaderRegister = 0;
        parameters[1].Descriptor.RegisterSpace = 0;
        parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameters[2].Descriptor.ShaderRegister = 1;
        parameters[2].Descriptor.RegisterSpace = 0;
        parameters[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        parameters[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        parameters[3].Descriptor.ShaderRegister = 0;
        parameters[3].Descriptor.RegisterSpace = 0;
        parameters[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC signature_description{};
        signature_description.NumParameters = 4;
        signature_description.pParameters = parameters;
        signature_description.NumStaticSamplers = 0;
        signature_description.pStaticSamplers = nullptr;
        signature_description.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

        ComPtr<ID3DBlob> signature;
        ComPtr<ID3DBlob> signature_error;
        hr = D3D12SerializeRootSignature(&signature_description, D3D_ROOT_SIGNATURE_VERSION_1,
                                         &signature, &signature_error);
        if (FAILED(hr)) {
            set_error_message(error, "D3D12SerializeRootSignature", hr);
            if (signature_error) {
                error += ": ";
                error += static_cast<const char*>(signature_error->GetBufferPointer());
            }
            return false;
        }
        if (!check(device->CreateRootSignature(0, signature->GetBufferPointer(),
                                               signature->GetBufferSize(),
                                               IID_PPV_ARGS(&root_signature)),
                   "CreateRootSignature", error)) return false;

        ComPtr<ID3DBlob> shader;
        ComPtr<ID3DBlob> shader_error;
        hr = D3DCompile(kShaderSource, std::strlen(kShaderSource), "cls_matmul.hlsl", nullptr,
                        nullptr, "main", "cs_5_0", 0, 0, &shader, &shader_error);
        if (FAILED(hr)) {
            set_error_message(error, "D3DCompile", hr);
            if (shader_error) {
                error += ": ";
                error += static_cast<const char*>(shader_error->GetBufferPointer());
            }
            return false;
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_description{};
        pipeline_description.pRootSignature = root_signature.Get();
        pipeline_description.CS.pShaderBytecode = shader->GetBufferPointer();
        pipeline_description.CS.BytecodeLength = shader->GetBufferSize();
        if (!check(device->CreateComputePipelineState(&pipeline_description, IID_PPV_ARGS(&pipeline)),
                   "CreateComputePipelineState", error)) return false;

        ready = true;
        log_info("GPU:D3D12", "device={} feature=cs_5_0 queue=compute", adapter);
        return true;
    }

    bool matmul(const float* a, const float* b, float* c, int m, int n, int k, std::string& error) {
        if (!ready) {
            error = "GPU backend is not initialized";
            return false;
        }
        if (m <= 0 || n <= 0 || k <= 0) {
            error = "matmul dimensions must be positive";
            return false;
        }
        if (!wait_idle(error)) return false;

        const std::uint64_t a_bytes = static_cast<std::uint64_t>(m) * k * sizeof(float);
        const std::uint64_t b_bytes = static_cast<std::uint64_t>(n) * k * sizeof(float);
        const std::uint64_t c_bytes = static_cast<std::uint64_t>(m) * n * sizeof(float);

        if (!create_buffer(upload_a, a_bytes, D3D12_HEAP_TYPE_UPLOAD,
                           D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
            return false;
        if (!create_buffer(upload_b, b_bytes, D3D12_HEAP_TYPE_UPLOAD,
                           D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
            return false;
        if (!create_buffer(device_a, a_bytes, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE, error))
            return false;
        if (!create_buffer(device_b, b_bytes, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE, error))
            return false;
        if (!create_buffer(device_c, c_bytes, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           error))
            return false;
        if (!create_buffer(readback, c_bytes, D3D12_HEAP_TYPE_READBACK,
                           D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, error))
            return false;

        log_debug("GPU:D3D12", "matmul m={} n={} k={} resident={} upload={} readback={}", m, n, k,
                  format_bytes(device_a.capacity + device_b.capacity + device_c.capacity),
                  format_bytes(upload_a.capacity + upload_b.capacity),
                  format_bytes(readback.capacity));

        void* mapped = nullptr;
        if (!check(upload_a.resource->Map(0, nullptr, &mapped), "Map(upload_a)", error)) return false;
        std::memcpy(mapped, a, static_cast<std::size_t>(a_bytes));
        upload_a.resource->Unmap(0, nullptr);
        if (!check(upload_b.resource->Map(0, nullptr, &mapped), "Map(upload_b)", error)) return false;
        std::memcpy(mapped, b, static_cast<std::size_t>(b_bytes));
        upload_b.resource->Unmap(0, nullptr);

        if (!check(allocator->Reset(), "Allocator::Reset", error)) return false;
        if (!check(command_list->Reset(allocator.Get(), pipeline.Get()), "CommandList::Reset", error))
            return false;

        transition(device_a, D3D12_RESOURCE_STATE_COPY_DEST);
        transition(device_b, D3D12_RESOURCE_STATE_COPY_DEST);
        command_list->CopyBufferRegion(device_a.resource.Get(), 0, upload_a.resource.Get(), 0, a_bytes);
        command_list->CopyBufferRegion(device_b.resource.Get(), 0, upload_b.resource.Get(), 0, b_bytes);
        transition(device_a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(device_b, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(device_c, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        command_list->SetComputeRootSignature(root_signature.Get());
        command_list->SetPipelineState(pipeline.Get());
        const std::uint32_t dimensions[3] = {static_cast<std::uint32_t>(m),
                                             static_cast<std::uint32_t>(n),
                                             static_cast<std::uint32_t>(k)};
        command_list->SetComputeRoot32BitConstants(0, 3, dimensions, 0);
        command_list->SetComputeRootShaderResourceView(1, device_a.resource->GetGPUVirtualAddress());
        command_list->SetComputeRootShaderResourceView(2, device_b.resource->GetGPUVirtualAddress());
        command_list->SetComputeRootUnorderedAccessView(3, device_c.resource->GetGPUVirtualAddress());
        command_list->Dispatch((static_cast<UINT>(n) + 15) / 16, (static_cast<UINT>(m) + 15) / 16, 1);

        transition(device_c, D3D12_RESOURCE_STATE_COPY_SOURCE);
        command_list->CopyBufferRegion(readback.resource.Get(), 0, device_c.resource.Get(), 0, c_bytes);

        if (!submit(error)) return false;

        if (!check(readback.resource->Map(0, nullptr, &mapped), "Map(readback)", error)) return false;
        std::memcpy(c, mapped, static_cast<std::size_t>(c_bytes));
        readback.resource->Unmap(0, nullptr);
        return true;
    }

    bool upload_matrix(const float* data, int rows, int cols, std::uint64_t& handle,
                       std::string& error) {
        if (!ready) {
            error = "GPU backend is not initialized";
            return false;
        }
        if (rows <= 0 || cols <= 0) {
            error = "matrix dimensions must be positive";
            return false;
        }
        if (!wait_idle(error)) return false;
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(cols) * sizeof(float);

        Resident entry;
        entry.rows = rows;
        entry.cols = cols;
        if (!create_buffer(entry.buffer, bytes, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE, error))
            return false;
        if (!create_buffer(upload_b, bytes, D3D12_HEAP_TYPE_UPLOAD,
                           D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
            return false;

        void* mapped = nullptr;
        if (!check(upload_b.resource->Map(0, nullptr, &mapped), "Map(upload_b)", error)) return false;
        std::memcpy(mapped, data, static_cast<std::size_t>(bytes));
        upload_b.resource->Unmap(0, nullptr);

        if (!check(allocator->Reset(), "Allocator::Reset", error)) return false;
        if (!check(command_list->Reset(allocator.Get(), pipeline.Get()), "CommandList::Reset", error))
            return false;
        transition(entry.buffer, D3D12_RESOURCE_STATE_COPY_DEST);
        command_list->CopyBufferRegion(entry.buffer.resource.Get(), 0, upload_b.resource.Get(), 0, bytes);
        transition(entry.buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (!submit(error)) return false;

        handle = next_handle++;
        resident.emplace(handle, std::move(entry));
        return true;
    }

    bool matmul_resident(std::uint64_t handle, const float* a, float* c, int m, int n, int k,
                         std::string& error) {
        if (!ready) {
            error = "GPU backend is not initialized";
            return false;
        }
        const auto it = resident.find(handle);
        if (it == resident.end()) {
            error = "unknown resident matrix handle";
            return false;
        }
        if (m <= 0 || n <= 0 || k <= 0) {
            error = "matmul dimensions must be positive";
            return false;
        }
        if (it->second.rows != n || it->second.cols != k) {
            error = "resident matrix does not match the requested shape";
            return false;
        }
        if (!wait_idle(error)) return false;

        const std::uint64_t a_bytes = static_cast<std::uint64_t>(m) * k * sizeof(float);
        const std::uint64_t c_bytes = static_cast<std::uint64_t>(m) * n * sizeof(float);
        if (!create_buffer(upload_a, a_bytes, D3D12_HEAP_TYPE_UPLOAD,
                           D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
            return false;
        if (!create_buffer(device_a, a_bytes, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE, error))
            return false;
        if (!create_buffer(device_c, c_bytes, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           error))
            return false;
        if (!create_buffer(readback, c_bytes, D3D12_HEAP_TYPE_READBACK,
                           D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, error))
            return false;

        void* mapped = nullptr;
        if (!check(upload_a.resource->Map(0, nullptr, &mapped), "Map(upload_a)", error)) return false;
        std::memcpy(mapped, a, static_cast<std::size_t>(a_bytes));
        upload_a.resource->Unmap(0, nullptr);

        if (!check(allocator->Reset(), "Allocator::Reset", error)) return false;
        if (!check(command_list->Reset(allocator.Get(), pipeline.Get()), "CommandList::Reset", error))
            return false;

        transition(device_a, D3D12_RESOURCE_STATE_COPY_DEST);
        command_list->CopyBufferRegion(device_a.resource.Get(), 0, upload_a.resource.Get(), 0, a_bytes);
        transition(device_a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(device_c, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        command_list->SetComputeRootSignature(root_signature.Get());
        command_list->SetPipelineState(pipeline.Get());
        const std::uint32_t dimensions[3] = {static_cast<std::uint32_t>(m),
                                             static_cast<std::uint32_t>(n),
                                             static_cast<std::uint32_t>(k)};
        command_list->SetComputeRoot32BitConstants(0, 3, dimensions, 0);
        command_list->SetComputeRootShaderResourceView(1, device_a.resource->GetGPUVirtualAddress());
        command_list->SetComputeRootShaderResourceView(2,
                                                       it->second.buffer.resource->GetGPUVirtualAddress());
        command_list->SetComputeRootUnorderedAccessView(3, device_c.resource->GetGPUVirtualAddress());
        command_list->Dispatch((static_cast<UINT>(n) + 15) / 16, (static_cast<UINT>(m) + 15) / 16, 1);

        transition(device_c, D3D12_RESOURCE_STATE_COPY_SOURCE);
        command_list->CopyBufferRegion(readback.resource.Get(), 0, device_c.resource.Get(), 0, c_bytes);
        if (!submit(error)) return false;

        if (!check(readback.resource->Map(0, nullptr, &mapped), "Map(readback)", error)) return false;
        std::memcpy(c, mapped, static_cast<std::size_t>(c_bytes));
        readback.resource->Unmap(0, nullptr);
        return true;
    }

    void release_matrix(std::uint64_t handle) {
        std::string ignored;
        wait_idle(ignored);
        resident.erase(handle);
    }

    void release_matrices() {
        std::string ignored;
        wait_idle(ignored);
        resident.clear();
    }
};

GpuBackend::GpuBackend() : impl_(std::make_unique<Impl>()) {}
GpuBackend::~GpuBackend() = default;

bool GpuBackend::initialize(std::string& error) { return impl_->initialize(error); }
bool GpuBackend::initialized() const { return impl_->ready; }
const std::string& GpuBackend::adapter_name() const { return impl_->adapter; }
std::string GpuBackend::backend_name() const { return "d3d12"; }

bool GpuBackend::matmul(const float* a, const float* b, float* c, int m, int n, int k,
                        std::string& error) {
    return impl_->matmul(a, b, c, m, n, k, error);
}

bool GpuBackend::upload_matrix(const float* data, int rows, int cols, std::uint64_t& handle,
                               std::string& error) {
    return impl_->upload_matrix(data, rows, cols, handle, error);
}

bool GpuBackend::matmul_resident(std::uint64_t handle, const float* a, float* c, int m, int n,
                                 int k, std::string& error) {
    return impl_->matmul_resident(handle, a, c, m, n, k, error);
}

void GpuBackend::release_matrix(std::uint64_t handle) { impl_->release_matrix(handle); }

void GpuBackend::release_matrices() { impl_->release_matrices(); }

bool GpuBackend::self_test(std::string& error) {
    if (!initialize(error)) return false;
    constexpr int m = 32;
    constexpr int n = 48;
    constexpr int k = 40;
    std::vector<float> a(static_cast<std::size_t>(m) * k);
    std::vector<float> b(static_cast<std::size_t>(n) * k);
    std::vector<float> gpu(static_cast<std::size_t>(m) * n);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>((i % 17) - 8) * 0.125f;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>((i % 13) - 6) * 0.25f;
    if (!matmul(a.data(), b.data(), gpu.data(), m, n, k, error)) return false;
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float expected = 0.0f;
            for (int i = 0; i < k; ++i) {
                expected += a[static_cast<std::size_t>(row) * k + i] *
                            b[static_cast<std::size_t>(col) * k + i];
            }
            if (std::abs(expected - gpu[static_cast<std::size_t>(row) * n + col]) > 1e-3f) {
                error = "GPU matmul self-test mismatch at (" + std::to_string(row) + ", " +
                        std::to_string(col) + ")";
                return false;
            }
        }
    }
    return true;
}

GpuInfo probe_gpu() {
    GpuInfo info;
    info.backend = "d3d12";
    try {
        ComPtr<IDXGIFactory4> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return info;
        for (UINT index = 0;; ++index) {
            ComPtr<IDXGIAdapter1> adapter;
            if (factory->EnumAdapters1(index, &adapter) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 description{};
            if (FAILED(adapter->GetDesc1(&description))) continue;
            if (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            ComPtr<ID3D12Device> device;
            if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                         IID_PPV_ARGS(&device)))) continue;
            const std::wstring wide(description.Description);
            info.name.assign(wide.begin(), wide.end());
            info.vram_bytes = description.DedicatedVideoMemory;
            info.vendor_id = static_cast<int>(description.VendorId);
            info.available = true;
            return info;
        }
    } catch (...) {
        info.available = false;
    }
    return info;
}

} // namespace cls

#else

namespace cls {

struct GpuBackend::Impl {};

GpuBackend::GpuBackend() : impl_(std::make_unique<Impl>()) {}
GpuBackend::~GpuBackend() = default;
bool GpuBackend::initialize(std::string& error) {
    error = "this build has no D3D12 backend";
    return false;
}
bool GpuBackend::initialized() const { return false; }
const std::string& GpuBackend::adapter_name() const {
    static const std::string empty;
    return empty;
}
std::string GpuBackend::backend_name() const { return "none"; }
bool GpuBackend::matmul(const float*, const float*, float*, int, int, int, std::string& error) {
    error = "this build has no D3D12 backend";
    return false;
}
bool GpuBackend::upload_matrix(const float*, int, int, std::uint64_t&, std::string& error) {
    error = "this build has no D3D12 backend";
    return false;
}
bool GpuBackend::matmul_resident(std::uint64_t, const float*, float*, int, int, int,
                                 std::string& error) {
    error = "this build has no D3D12 backend";
    return false;
}
void GpuBackend::release_matrix(std::uint64_t) {}
void GpuBackend::release_matrices() {}
bool GpuBackend::self_test(std::string& error) {
    error = "this build has no D3D12 backend";
    return false;
}

GpuInfo probe_gpu() {
    GpuInfo info;
    info.backend = "none";
    return info;
}

} // namespace cls

#endif
