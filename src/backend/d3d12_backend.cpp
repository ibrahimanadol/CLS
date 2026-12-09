#include "cls/d3d12_backend.hpp"

#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace cls {
namespace {
using Microsoft::WRL::ComPtr;
void set_error(std::string* out, const std::string& value) { if (out) *out = value; }
std::string hr_text(const char* operation, HRESULT hr) {
    return std::string(operation) + " başarısız (HRESULT=" + std::to_string(static_cast<unsigned long>(hr)) + ").";
}
std::string to_utf8(const wchar_t* input) {
    if (!input || !*input) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, input, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string result(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, input, -1, result.data(), n, nullptr, nullptr);
    result.resize(static_cast<size_t>(n - 1));
    return result;
}

struct Context {
    ComPtr<IDXGIAdapter3> adapter;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline;
    UINT descriptor_size = 0;
    std::wstring name;
    bool initialized = false;
    std::string init_error;

    bool init() {
        if (initialized) return true;
        initialized = true;
        ComPtr<IDXGIFactory4> factory;
        HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
        if (FAILED(hr)) { init_error = hr_text("CreateDXGIFactory1", hr); return false; }
        for (UINT i = 0;; ++i) {
            ComPtr<IDXGIAdapter1> candidate;
            if (factory->EnumAdapters1(i, &candidate) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(candidate->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
            ComPtr<ID3D12Device> test_device;
            if (SUCCEEDED(D3D12CreateDevice(candidate.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&test_device)))) {
                hr = candidate.As(&adapter);
                if (FAILED(hr)) continue;
                device = std::move(test_device);
                name = desc.Description;
                break;
            }
        }
        if (!device) { init_error = "D3D12 uyumlu donanım adaptörü bulunamadı."; return false; }
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        hr = device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue));
        if (FAILED(hr)) { init_error = hr_text("CreateCommandQueue", hr); return false; }

        static constexpr char shader[] =
            "StructuredBuffer<uint> inputData : register(t0);\n"
            "RWStructuredBuffer<uint> outputData : register(u0);\n"
            "cbuffer Params : register(b0) { uint elementCount; };\n"
            "[numthreads(256,1,1)] void main(uint3 id : SV_DispatchThreadID) {\n"
            " if (id.x < elementCount) { uint a=outputData[id.x]; uint b=inputData[elementCount+id.x];"
            " uint s=a+b; outputData[id.x]=(s<a)?0xffffffff:s; } }\n";
        ComPtr<ID3DBlob> bytecode, diagnostics;
        hr = D3DCompile(shader, sizeof(shader) - 1, "cls_merge", nullptr, nullptr, "main", "cs_5_0",
                        D3DCOMPILE_ENABLE_STRICTNESS, 0, &bytecode, &diagnostics);
        if (FAILED(hr)) {
            init_error = diagnostics ? std::string(static_cast<const char*>(diagnostics->GetBufferPointer()), diagnostics->GetBufferSize()) : hr_text("D3DCompile", hr);
            return false;
        }
        D3D12_DESCRIPTOR_RANGE ranges[2]{};
        ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; ranges[0].NumDescriptors = 1; ranges[0].BaseShaderRegister = 0;
        ranges[0].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; ranges[1].NumDescriptors = 1; ranges[1].BaseShaderRegister = 0;
        ranges[1].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
        D3D12_ROOT_PARAMETER params[3]{};
        for (UINT i = 0; i < 2; ++i) {
            params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[i].DescriptorTable.NumDescriptorRanges = 1;
            params[i].DescriptorTable.pDescriptorRanges = &ranges[i];
            params[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[2].Constants.ShaderRegister = 0; params[2].Constants.Num32BitValues = 1;
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC root_desc{};
        root_desc.NumParameters = 3; root_desc.pParameters = params;
        root_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComPtr<ID3DBlob> serialized, root_errors;
        hr = D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &serialized, &root_errors);
        if (FAILED(hr)) { init_error = hr_text("D3D12SerializeRootSignature", hr); return false; }
        hr = device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(), IID_PPV_ARGS(&root));
        if (FAILED(hr)) { init_error = hr_text("CreateRootSignature", hr); return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = root.Get();
        pso.CS = { bytecode->GetBufferPointer(), bytecode->GetBufferSize() };
        hr = device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&pipeline));
        if (FAILED(hr)) { init_error = hr_text("CreateComputePipelineState", hr); return false; }
        descriptor_size = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        return true;
    }

    void memory_info(D3D12DeviceInfo* info) {
        info->available = true;
        info->adapter = to_utf8(name.c_str());
        ComPtr<IDXGIAdapter3> adapter3;
        if (SUCCEEDED(adapter.As(&adapter3))) {
            DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
            if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory))) {
                info->local_budget = memory.Budget;
                info->local_usage = memory.CurrentUsage;
                info->available_bytes = memory.Budget > memory.CurrentUsage ? memory.Budget - memory.CurrentUsage : 0;
            }
        }
    }
};

Context& context() { static Context value; return value; }
std::mutex& mutex() { static std::mutex value; return value; }

} // namespace

bool d3d12_get_device_info(D3D12DeviceInfo* info, std::string* error) {
    if (!info) { set_error(error, "D3D12 device info hedefi boş."); return false; }
    std::lock_guard<std::mutex> lock(mutex());
    Context& ctx = context();
    if (!ctx.init()) { set_error(error, ctx.init_error); return false; }
    ctx.memory_info(info);
    return true;
}

bool d3d12_merge_u32(std::uint32_t* destination, const std::uint32_t* source,
                     std::size_t count, std::string* error) {
    if ((!destination || !source) && count) { set_error(error, "D3D12 merge buffer işaretçisi null."); return false; }
    if (count == 0) return true;
    if (count > std::numeric_limits<UINT>::max() / 2 || count > std::numeric_limits<UINT64>::max() / (sizeof(std::uint32_t) * 2)) {
        set_error(error, "D3D12 merge boyutu desteklenmiyor."); return false;
    }
    std::lock_guard<std::mutex> lock(mutex());
    Context& ctx = context();
    if (!ctx.init()) { set_error(error, ctx.init_error); return false; }
    D3D12DeviceInfo memory{}; ctx.memory_info(&memory);
    const UINT64 bytes = static_cast<UINT64>(count) * sizeof(std::uint32_t);
    if (memory.available_bytes && bytes * 4 > memory.available_bytes) { set_error(error, "D3D12 VRAM bütçesi geçiliyor; CPU kullanın."); return false; }

    auto buffer_desc = [](UINT64 size, D3D12_RESOURCE_FLAGS flags) {
        D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = size; d.Height = 1;
        d.DepthOrArraySize = 1; d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; d.Flags = flags; return d;
    };
    auto heap_props = [](D3D12_HEAP_TYPE type) {
        D3D12_HEAP_PROPERTIES p{}; p.Type = type; p.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        p.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN; p.CreationNodeMask = 1; p.VisibleNodeMask = 1; return p;
    };
    const UINT64 input_bytes = bytes * 2;
    ComPtr<ID3D12Resource> upload, output, readback;
    const auto upload_heap = heap_props(D3D12_HEAP_TYPE_UPLOAD);
    const auto default_heap = heap_props(D3D12_HEAP_TYPE_DEFAULT);
    const auto readback_heap = heap_props(D3D12_HEAP_TYPE_READBACK);
    const auto input_desc = buffer_desc(input_bytes, D3D12_RESOURCE_FLAG_NONE);
    const auto output_desc = buffer_desc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    const auto readback_desc = buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE);
    HRESULT hr = ctx.device->CreateCommittedResource(&upload_heap, D3D12_HEAP_FLAG_NONE,
        &input_desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload));
    if (FAILED(hr)) { set_error(error, hr_text("Create upload buffer", hr)); return false; }
    hr = ctx.device->CreateCommittedResource(&default_heap, D3D12_HEAP_FLAG_NONE,
        &output_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&output));
    if (FAILED(hr)) { set_error(error, hr_text("Create GPU buffer", hr)); return false; }
    hr = ctx.device->CreateCommittedResource(&readback_heap, D3D12_HEAP_FLAG_NONE,
        &readback_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback));
    if (FAILED(hr)) { set_error(error, hr_text("Create readback buffer", hr)); return false; }
    void* mapped = nullptr; D3D12_RANGE no_read{0, 0};
    hr = upload->Map(0, &no_read, &mapped);
    if (FAILED(hr)) { set_error(error, hr_text("Map upload buffer", hr)); return false; }
    std::memcpy(mapped, destination, static_cast<size_t>(bytes));
    std::memcpy(static_cast<std::byte*>(mapped) + bytes, source, static_cast<size_t>(bytes));
    D3D12_RANGE written{0, static_cast<SIZE_T>(input_bytes)}; upload->Unmap(0, &written);

    D3D12_DESCRIPTOR_HEAP_DESC heap_desc{}; heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heap_desc.NumDescriptors = 2; heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    hr = ctx.device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap));
    if (FAILED(hr)) { set_error(error, hr_text("Create descriptor heap", hr)); return false; }
    auto cpu = heap->GetCPUDescriptorHandleForHeapStart();
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{}; srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; srv.Buffer.NumElements = static_cast<UINT>(count * 2); srv.Buffer.StructureByteStride = sizeof(std::uint32_t);
    ctx.device->CreateShaderResourceView(upload.Get(), &srv, cpu);
    auto uav_handle = cpu; uav_handle.ptr += ctx.descriptor_size;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{}; uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav.Buffer.NumElements = static_cast<UINT>(count); uav.Buffer.StructureByteStride = sizeof(std::uint32_t);
    ctx.device->CreateUnorderedAccessView(output.Get(), nullptr, &uav, uav_handle);

    ComPtr<ID3D12CommandAllocator> allocator; ComPtr<ID3D12GraphicsCommandList> list;
    hr = ctx.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocator));
    if (FAILED(hr)) { set_error(error, hr_text("Create command allocator", hr)); return false; }
    hr = ctx.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.Get(), ctx.pipeline.Get(), IID_PPV_ARGS(&list));
    if (FAILED(hr)) { set_error(error, hr_text("Create command list", hr)); return false; }
    list->CopyBufferRegion(output.Get(), 0, upload.Get(), 0, bytes);
    D3D12_RESOURCE_BARRIER barrier{}; barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = output.Get(); barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST; barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    list->ResourceBarrier(1, &barrier);
    list->SetPipelineState(ctx.pipeline.Get()); list->SetComputeRootSignature(ctx.root.Get());
    ID3D12DescriptorHeap* heaps[] = { heap.Get() }; list->SetDescriptorHeaps(1, heaps);
    auto gpu = heap->GetGPUDescriptorHandleForHeapStart(); list->SetComputeRootDescriptorTable(0, gpu);
    gpu.ptr += ctx.descriptor_size; list->SetComputeRootDescriptorTable(1, gpu);
    list->SetComputeRoot32BitConstant(2, static_cast<UINT>(count), 0);
    list->Dispatch(static_cast<UINT>((count + 255) / 256), 1, 1);
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS; barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    list->ResourceBarrier(1, &barrier); list->CopyBufferRegion(readback.Get(), 0, output.Get(), 0, bytes);
    hr = list->Close();
    if (FAILED(hr)) { set_error(error, hr_text("Close command list", hr)); return false; }
    ID3D12CommandList* lists[] = { list.Get() }; ctx.queue->ExecuteCommandLists(1, lists);
    ComPtr<ID3D12Fence> fence; hr = ctx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    if (FAILED(hr)) { set_error(error, hr_text("Create fence", hr)); return false; }
    hr = ctx.queue->Signal(fence.Get(), 1);
    if (FAILED(hr)) { set_error(error, hr_text("Signal fence", hr)); return false; }
    HANDLE event_handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event_handle) { set_error(error, "D3D12 fence event oluşturulamadı."); return false; }
    hr = fence->SetEventOnCompletion(1, event_handle);
    if (FAILED(hr)) { CloseHandle(event_handle); set_error(error, hr_text("SetEventOnCompletion", hr)); return false; }
    WaitForSingleObject(event_handle, INFINITE); CloseHandle(event_handle);
    D3D12_RANGE read_range{0, static_cast<SIZE_T>(bytes)}; mapped = nullptr;
    hr = readback->Map(0, &read_range, &mapped);
    if (FAILED(hr)) { set_error(error, hr_text("Map readback buffer", hr)); return false; }
    std::memcpy(destination, mapped, static_cast<size_t>(bytes));
    D3D12_RANGE no_write{0, 0}; readback->Unmap(0, &no_write);
    return true;
}

} // namespace cls
