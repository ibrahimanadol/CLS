# CLS — Continual Learning System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Language: C/C++](https://img.shields.io/badge/Language-C%2FC%2B%2B-blue.svg)]()
[![Model format: .cls](https://img.shields.io/badge/Model%20format-.cls-informational.svg)]()

**CLS (Continual Learning System)**, metin tabanlı yapay zeka modellerinde bilgiyi tek bir büyük modeli her seferinde baştan eğitmek yerine, **bağımsız uzmanlık blokları** olarak saklamayı ve güncellemeyi hedefleyen deneysel bir **C/C++ AI motoru** projesidir.

> **Durum (güncel):** `train`, byte-bigram tablosuna ek olarak UTF-8 codepoint tabanlı küçük bir Elman RNN'i (embedding, tanh recurrent state, softmax ve backpropagation) eğitir. `run` bu RNN ağırlıklarını kullanır; `chat` eğitimdeki `User:` / `Assistant:` örneklerinden yanıt seçer ve temel aritmetiği hesaplar. `update` aynı hash'li payload'ları tekrar kullanır; `diff` blokları karşılaştırır. İsteğe bağlı AVX2/AVX-512 kernel'leri ve Windows D3D12 compute merge yolu vardır. Bu küçük RNN bir Transformer veya genel amaçlı büyük dil modeli değildir; serbest üretimin kalitesi TrainingSet boyutuyla sınırlıdır.

## Platform durumu

- Windows: bu çalışma ortamında derleme, test ve D3D12 GPU yolu doğrulanabilir.
- Linux/macOS: POSIX salt-okunur `mmap` ve taşınabilir C++ CPU yolu kaynakta bulunur; Linux/macOS derlemesi bu oturumda doğrulanmadı.
- WebAssembly: Emscripten dosya sistemi için sahipli salt-okunur buffer yolu ve bellek büyümesi ayarı vardır; Emscripten SDK bulunmadığı için derlenip test edilmedi.
- AVX2/AVX-512 yalnız x86 hedeflere ayrı derlenir ve çalışma anında CPU/OS özellikleri kontrol edilir.

## Temel hedefler

- **C/C++ tabanlı motor:** Inference/eğitim/tensör işlerinin yerel C/C++ ile yapılması; çalışma zamanında PyTorch/TensorFlow bağımlılığı olmaması.
- **Her CPU’da çalışma (zorunlu):** Taşınabilir CPU baseline her x64 CPU’da çalışır.
- **Her uyumlu GPU’da çalışma (opsiyonel, Windows öncelik):** Direct3D 12 compute destekli GPU’larda hızlandırma; destek yoksa/yetersizse otomatik CPU fallback. (Belirli hız garantisi yoktur.)
- **En az RAM:** `model.cls` tamamen RAM’e yüklenmez; yalnız aktif bloklar read-only `mmap` ile erişilir. Fiziksel sayfalama OS kontrolündedir.
- **Düşük SSD yazma:** Inference sırasında CLS model dosyasına yazmaz. Update yeni bir atomik konteyner yazar ve değişmeyen payload'ları yeniden kullanır; dosyanın tamamı geçici hedefe yazılır.
- **Tek model dosyası:** Çekirdek + indeks + uzmanlık blokları `model.cls` içinde.
- **Bağımsız uzmanlık blokları:** `All/<Kategori>` bazlı ayrı ağırlık blokları; değişmeyen kategori payload'ları güncellemede yeniden kullanılır.
- **Runtime donanım seçimi:** CPU özellikleri çalışma anında algılanır; AVX2/AVX-512 yalnız destek + ayrı derlenmiş kernel varsa seçilir.

## Mevcut uygulama (MVP)

- `cls scan --dataset <path>`: `TrainingSet/Core` ve `TrainingSet/All` altındaki `.txt` dosyalarını deterministik tarar.
- `cls build --dataset <path> --output <model.cls>`: taranan veriden `CLS2` konteyneri üretir (manifest + core + kategori blokları). (Ham veri konteyneri.)
- `cls train --dataset <path> --output <model.cls>`: kategori başına byte-bigram (`Weights/<kategori>`) ve boşluk koruyan UTF-8 kelime-token Elman RNN (`Neural/<kategori>`) eğitir. Eski codepoint `RNN1` blokları da okunur.
- Varsayılan model adı `n0lanv3`, varsayılan çıktı `n0lanv3.cls`; RNN eğitimini `--hidden`, `--vocab`, `--epochs` ile ayarlayabilirsin.
- Tekrarlanabilir eğitim ayarları [n0lanv3.train.toml](n0lanv3.train.toml) dosyasındadır. `cls train --config n0lanv3.train.toml` yükler; CLI seçenekleri config değerlerini geçersiz kılar.
- `cls update --model <existing.cls> --dataset <path> [--output <new.cls>]`: yeni adayı eğitir, hash'i aynı blokların payload'larını taban modelden alır ve checksum doğrulamalı dosyayı atomik değiştirir. Tek dosya atomik olarak yeniden yazılır; bu, SSD'ye yalnız değişen byte'ların yazılacağı garantisi değildir.
- `cls inspect --model <model.cls>`: header/blok tablosu/checksum doğrular ve listeler (read-only).
- `cls diff --model <old.cls> --against <new.cls>`: blokları hash ile `SAME`, `CHANGED`, `ADDED`, `REMOVED` olarak karşılaştırır.
- `cls run --model <model.cls> --prompt <text> [--max-bytes N] [--backend auto|cpu|gpu]`: UTF-8 token'larını üretilirken ekrana akıtır; `--temperature`, `--top-k` ve `--think` seçenekleri vardır. RNN inference şu an CPU'dadır ve küçük veriyle üretilen metin tutarsız olabilir.
- `cls chat --model <model.cls> --prompt <text> [--think]`: eğitimdeki en benzer konuşma çiftinden yanıt seçer; `+ - * /` ve parantezli temel matematik ifadelerini hesaplar. `--think`, hesaplama adımlarını veya yanıt eşleştirme açıklamasını gösterir; bilinç/LLM akıl yürütmesi değildir.
- `cls reason --premise "All cats are mammals; Felix is a cat" --query "Is Felix a mammal?" [--think]`: konuşma örneklerinden bağımsız, desteklenen kategorik öncüllerden çıkarım yapar; öncüller desteklemiyorsa sonuç uydurmaz.
- `cls service --message "[service] translate-to-en: Günaydın"`: `[service]` mesaj protokolüyle çevrimdışı Türkçe/İngilizce ifade sözlüğünü çağırır. Bu küçük sözlük servisidir, genel amaçlı makine çevirisi değildir.
- `libcls.h`: C ABI ile uygulamalar shared `libcls.so`/`libcls.dll` üzerinden config ile eğitim, oturum açma ve UTF-8 token callback akışı kullanabilir. Emscripten statik SDK çıktısı üretir.
- `cls bench --model <model.cls> --backend auto|cpu|gpu`: 5 ısınma ve 40 inference örneğinde ortalama/p95 gecikme, UTF-8 byte/s ve process peak working set ölçer; ayrıca eşit boyutlu Core/uzman merge işini CPU SIMD ve Windows D3D12 üzerinde kıyaslar. RNN inference CPU-only'dir.

### Modüler dizin yapısı

```text
CLS/
├─ CMakeLists.txt
├─ README.md
├─ include/cls/
│  ├─ backend.hpp      # CPU özellik algılama / backend seçimi
│  ├─ format.hpp       # CLS2 header/block/footer + hash
│  ├─ mmap.hpp         # read-only mmap arayüzü
│  ├─ model.hpp        # model build/train/inspect API
│  ├─ ngram.hpp        # model training, router, bigram/RNN inference API
│  ├─ native_rnn.hpp   # UTF-8 Elman RNN train/inference API
│  ├─ chat.hpp         # örnek tabanlı sohbet + temel matematik
│  ├─ tokenizer.hpp    # UTF-8 codepoint encoder/decoder
│  ├─ d3d12_backend.hpp # D3D12 compute + local memory budget
│  └─ scanner.hpp      # TrainingSet tarayıcı API
├─ src/
│  ├─ backend/         # backend.cpp + (opsiyonel) kernels_avx2/avx512.cpp
│  ├─ cli/             # main.cpp (CLI)
│  ├─ core/            # model.cpp, ngram.cpp, scanner.cpp
│  └─ io/              # mmap.cpp
├─ tests/
│  └─ test_main.cpp
└─ TrainingSet/        # (kullanıcı verisi; depoda zorunlu değil)
   ├─ Core/
   └─ All/
```

> Not: Kaynak ağacı hâlâ `core/` altında toplanmış durumda; ileride `src/engine/` eklenebilir.

## TrainingSet formatı

```text
TrainingSet/
├─ Core/                      # Zorunlu: ortak çekirdek veriler
│  ├─ dil_bilgisi/ornek.txt
│  └─ ...
└─ All/                       # Zorunlu: kategori bazlı uzmanlık verileri
   ├─ Python/                 # Uzmanlık bloğu
   │  └─ *.txt
   └─ Cpp_Sistem/
      └─ *.txt
```

Kurallar:
- Yalnız `Core` ve `All` kökleri işlenir.
- Yalnız `.txt` dosyaları (ilk sürüm).
- Özyinelemeli tarama, deterministik sıralama (`kategori + relative_path`).
- UTF-8 baytları korunur (tokenizer/öğrenme sonraki aşama).

## Model dosyası (CLS2) — MVP

`model.cls` şu bölümleri içerir:

- **Header:** magic `CLS2`, sürüm, dosya boyutu, blok tablosu konumu.
- **Block table:** her blok için `id`, `kind` (Core/Expert/Metadata), `dtype`, `offset`, `size`, `content_hash`, `name`.
- **Payload:** blok verileri (64B hizalama ile).
- **Footer:** bütün dosya checksum (FNV-1a tabanlı, MVP).

Bu format taşınabilirlik için sabit boyutlu struct’lar kullanır; ileride sürümleme ile genişletilecektir.

## Bellek/SSD politikası (hedef + mevcut)

- **Inference/read yolu:** dosya yalnız `GENERIC_READ + FILE_SHARE_READ` / `PAGE_READONLY` / `FILE_MAP_READ` ile açılır (Windows). CLS model dosyasına yazmaz.
- **RAM:** yalnız ihtiyaç duyulan bloklar map’lenir/okunur; tam dosya yükleme yok.
- **Güncelleme (plan):** geçici dosya -> doğrulama/checksum -> atomik replace; başarısızlıkta eski model kalır.
- **Not:** OS swap/pagefile davranışı CLS dışındadır; “CLS modele yazmaz” ile “OS hiç disk yazmaz” aynı şey değildir.

## CPU/GPU performans stratejisi (plan)

- **CPU:** baseline C++20 + thread pool + cache blocking + buffer reuse. AVX2/AVX-512 ayrı derlenen kernel’ler; runtime dispatch.
- **GPU (Windows):** D3D12 compute + HLSL, buffer/fence/barrier yönetimi, VRAM bütçesi/LRU.
- **Dispatcher:** `T_gpu = upload + launch + compute + sync` maliyetine göre CPU/GPU seçimi; küçük iş CPU’da kalır.
- **Düşük RAM:** FP16/Q8/Q4 depolama (plan), arena/workspace reuse, küçük sabit durum (state), aktif expert LRU.

Bu maddeler hedef/plan içerir; ölçüm yoksa hız iddiası yoktur.

## Derleme

### Windows (önerilen: MSVC)

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

### Windows (MSYS2/MinGW g++ ile)

```powershell
cmake -S . -B build-mingw -G "MinGW Makefiles"
cmake --build build-mingw -j
ctest --test-dir build-mingw --output-on-failure
```

İsteğe bağlı (ileride kernel eklendiğinde):

```powershell
cmake -S . -B build-avx2 -G "MinGW Makefiles" -DCLS_ENABLE_AVX2=ON
```

## Hızlı başlangıç (MVP)

```powershell
# 1) Örnek dataset tara
.\build-ninja\cls.exe scan --dataset .\TrainingSet

# 2) n0lanv3'ü tekrarlanabilir eğitim profiliyle eğit
.\build-ninja\cls.exe train --config .\n0lanv3.train.toml

# 3) Modeli doğrula/incele (read-only)
.\build-ninja\cls.exe inspect --model .\n0lanv3.cls

# 4) Metin üret (salt okunur)
.\build-ninja\cls.exe run --model .\n0lanv3.cls --prompt "Python" --max-bytes 200

# 5) Backend seçimi / bench
.\build-ninja\cls.exe bench --model .\n0lanv3.cls --backend auto
.\build-ninja\cls.exe run --model .\n0lanv3.cls --prompt "8+8" --backend cpu
.\build-ninja\cls.exe service --message "[service] translate-to-en: Günaydın"
```

## Yol haritası

- [x] Modüler CMake + CLI iskeleti
- [x] `TrainingSet` deterministik tarayıcı (`Core` + `All`, `.txt`)
- [x] Read-only mmap (Windows/POSIX arayüzü)
- [x] CLS2 temel konteyner (header/block table/footer/checksum) + inspect
- [x] CPU backend algılama ve güvenli fallback
- [x] Byte-bigram MVP: `train` (istatistik öğrenimi) + `run` (salt-okunur metin üretimi) + router (blok seçimi)
- [x] Atomik `update` (hash'i aynı blok payload'larını taban modelden yeniden kullanır)
- [x] Transformer bağımsız CLS Native Elman RNN eğitimi/inference (küçük prototip)
- [ ] Büyük ölçekli eğitim, konuşma kalitesi ve Transformer mimarisi
- [x] UTF-8 codepoint tokenizer/encoder (öğrenilmiş subword tokenizer değil)
- [x] Basit uzman router/core fusion (legacy bigram path) ve blok hash diff
- [x] AVX2/AVX-512 saturating merge kernel'leri (runtime-gated, isteğe bağlı build)
- [x] Windows D3D12 compute merge + VRAM bütçe kontrolü (LRU cache yok)
- [x] Basit CPU/GPU maliyet tahmini (sabit başlangıç maliyetleri; donanıma göre kalibrasyon yok)
- [x] CPU benchmark (working set, latency, generated byte/s)
- [x] Core/uzman merge için ölçümlü CPU/GPU benchmark karşılaştırması
- [ ] Benchmark'tan otomatik CPU/GPU maliyet kalibrasyonu ve RNN GPU inference

## Lisans

Bu proje MIT Lisansı kapsamındadır. Ayrıntılar için [`LICENSE`](LICENSE) dosyasına bakın.
