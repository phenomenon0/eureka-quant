# Eureka Quant (`eureka-quant`)

**Unified Quantization Codecs, Formal Lean 4.37.1 Proofs & Hardware-Co-Designed Research Lab.**

`eureka-quant` consolidates the `.eukc v1` universal quantization cartridge format, C11 encoders/packers/oracles, multi-backend GPU kernels (CUDA, Metal 4.1, Vulkan SPIR-V, WebGPU WGSL), and standalone Lean 4.37.1 machine-checked proofs developed across `eureka-engine` (`0e8dd8d8`) and `effortless-eureka` (`e81ab6a7`).

---

## Why `eureka-quant` Exists

Most quantization repositories optimize either **offline calibration quality** (slow scalar/LUT decode) or **one GPU vendor's GEMV kernel** (fragile layouts, silent overflow, no container-level quality guard). `eureka-quant` treats quantization as a **single co-designed stack**:

1. **Zero-copy `.eukc v1` cartridge container (`include/euq_cartridge.h`)**: 4096 B fixed little-endian header, 256 B split-plane tensor TOC entries, 16 KiB `mmap` page-aligned arena, 256 B GPU plane alignment, Castagnoli CRC32C payload integrity, and baked-in Verdict Gates v2 quality telemetry that refuses degraded packs at `euq_open()` time.
2. **Hardware-co-designed multi-domain codecs**:
   - **LLM** (`euq_llm.{h,c}`): Block-FWHT-64/128 Hadamard rotation, 0-LDS register-PRMT non-linear codebooks (`LM4`, `NF4`, `FP4-E2M1`, `E3M0`, `LM3`, `DUAL25`), 128 B warp-swizzled `H4`, and `EUQ-LoopMix` depth/sensitivity-aware mixed precision (`QUALITY` / `BALANCED` / `TURBO` + Apple Silicon `M3U-PEAK`).
   - **Creative DiT / Video / Audio** (`euq_dit.{h,c}`): `EUQ-SVD4` (SmoothQuant + rank-16/32 FP16 outlier branch + FWHT-64 + `16×128` XOR-swizzled `m16n8k64.s4`), `EUQ-StepMix` (base 4-bit + nested `+2 bpw` zero-extra-scale refinement plane `q6 = 4*q4 + (u2 - 2)`), and `EUQ-VAE3D` (temporal-flicker-free 3D Video VAE + strict FP32 48 kHz audio vocoder).
   - **Multimodal / Vision / Perception** (`euq_mm.{h,c}`): `EUQ-MM4` / `EUQ-MM8` Outlier-Channel-Split (top `1.2%` 16-aligned FP16 hot side-lane + FWHT-64 quantized bulk) + automatic Cross-Modal Attention-Bridge Preservation (`mm.*`, `multi_modal_projector`, SAM 3 Presence/Mask heads, detector/depth heads).
3. **Machine-checked Lean 4.37.1 proof core (`lean/`)**: Zero Mathlib, zero `sorry`, zero custom axioms, zero `ofReduceBool` — formally certifying Hadamard orthogonality/involution across all subgroup widths (`8..128`), bit-exact codecs (`E2M1`, `UE4M3`, `DP4A`, `K8V4`, borrow-free `SWAR`, `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q8_SPLIT`/`IQ*`), `EuqBlockQ8_1` 48 B layout, `EUQ-MM4` outlier bijection, `16×128` XOR swizzle, `StepMix` bounds, and `.eukc v1` non-overlapping arena partitioning.

---

## Format Family Summary

| Domain | Format(s) | Effective bpw | Core Technique | Primary Target(s) |
|---|---|---:|---|---|
| **Container** | `.eukc v1` (`0x434B5545`) | — | 4096 B hdr, 256 B TOC, 16 KiB `mmap`, CRC32C, Verdict Gates v2 | CPU / CUDA / Metal / Vulkan / WebGPU |
| **LLM (4-bit)** | `EUQ-H4` (`H4_SWIZZLE`), `EUQ-LM4` / `NF4` / `E2M1` / `E3M0` (`NF4_PRMT`) | `4.125–4.25` | FWHT-64/128 + 128 B warp swizzle / 0-LDS PRMT / FP16 SGMM (`kEuqLm4H`) | CUDA SM75–120a, Metal 3/4.1, Vulkan, WebGPU |
| **LLM (sub-4b)** | `EUQ-Q3H` (`LM3`), `EUQ-Q25H` (`DUAL25`) | `3.25` / `2.75` | 3-plane split (`q2`/`scales`/`q1|qm`), 1-instr PRMT | CUDA SM86–120a (bandwidth-bound MoE) |
| **LLM (Mixed)** | `EUQ-LoopMix` (`QUALITY`/`BALANCED`/`TURBO`/`M3U-PEAK`) | `3.3–4.25` | Visit-weighted & boundary-protected per-layer precision allocation | Inkling-2-Mini (48 visits), Qwen4-35B-A3B |
| **LLM (8-bit / FP4)** | `Q8_SPLIT` (101/108), `NVFP4` (`E2M1+UE4M3`), `Q6_K_BP3` | `8.5` / `4.5` / `6.56` | Split-plane 16 B `uint4` loads; Blackwell `OMMA.SF` / `tcgen05` | B200, H100, SM120a, RTX 3090, M3 Ultra |
| **KV Cache** | `K8V4` (`Q8_0` K + `NVFP4-G16` V) | `6.5` avg (`416 B/head`) | Hadamard-rotated K/V, asymmetric `272 B / 144 B` 16 B-aligned stride | CUDA, Vulkan, Metal 4.1 |
| **DiT / Video / Audio** | `EUQ-SVD4`, `EUQ-StepMix`, `EUQ-VAE3D`, `W4A8`, `Q8_G64` | `4.3–6.3` | SmoothQuant + rank-16/32 SVD + FWHT-64 + nested `+2 bpw` register residual | CUDA `m16n8k64.s4`, Metal 4.1 MPP |
| **Multimodal / Vision** | `EUQ-MM4`, `EUQ-MM8` | `4.3–8.3` | Top-`1.2%` FP16 outlier side-lane + FWHT-64 bulk + bridge preservation | Vision encoders (`mmproj`, SAM 3, YOLO, Depth) |
| **GGUF Serving** | `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_S` | `2.56–8.5` | Formally certified layouts + borrow-free `SWAR` sign negation (`QuantBit.lean`) | All 10 curated backends in `effortless-eureka` |

---

## Verified Headline Speeds (Receipts in [`docs/BENCHMARK_LEDGER.md`](docs/BENCHMARK_LEDGER.md))

| Hardware | Workload / Format | Measured Result | Baseline Comparison | Quality / Parity |
|---|---|---:|---:|---|
| **RTX 3090 (SM86)** | Inkling-2-Mini real weights — `EUQ-LoopMix BALANCED` + DSpark Tree-5 | **`187.90 tok/s`** (`149.91` B=1) | `1.89×` vs `SQ-20` B=1 (`99.42`), `12.49` vs `18.02 GiB` | `top1=90.62%`, `KL=0.215`, `cos=0.9676`, `20.02 dB` SQNR |
| **RTX 3090 (SM86)** | Inkling-2-Mini real weights — `EUQ-LoopMix TURBO` + DSpark Tree-5 | **`195.34 tok/s`** (peak `224.70`) | `1.96×` vs `SQ-20` B=1, `10.86` vs `18.02 GiB` | `top1=87.50%`, `KL=0.302`, `cos=0.9457`, `18.76 dB` SQNR |
| **Apple M3 Ultra (Metal 4.1)** | Inkling-2-Mini 48-visit cold-DRAM — `v5 M3U-PEAK` (All-4b MTL4 + SGMM) | **`75.46` / `84.17 tok/s`** B=1 (wall/GPU); **`88.7` / `90.5 tok/s`** proj. Tree-5 (`α=2.54`) | **`3.3×`** vs Upstream `SQ-20` (`27.03 tok/s`), DSpark `1.43 ms` wall / `1.13 ms` GPU | `1675/1675 PASS`, `0` NaNs, MTL4 vs MTL3 bit-exact (`diff=0`) |
| **Apple M3 Ultra (Metal 4.1)** | `Q8_SPLIT` (16 B `uint4` loads) / Metal 4.1 MPP DiT GEMM | **`715–751 GB/s`** (`89–94%` of 800 GB/s); **`17.4 TFLOP/s`** FP16→FP32 (`19.0` BF16 / `16.6 TOPS` INT8) | `1.51×`–`1.71×` paired AB/BA vs baseline | `err <= 6.1e-5` (`Q8_SPLIT`), `0.0` (MPP FP64 probe) |
| **NVIDIA B200 (SM100)** | `Q8_SPLIT` M=1 (`4096×4096`) / `NVFP4` M=1 | **`1452.42 GB/s`** (`12.29 us`) / **`460.96 GB/s`** (`20.54 us`) | `0` memcheck errors, 192 MiB L2 flush | `err = 4.77e-7` (`Q8_SPLIT`), `8.39e-5` (`NVFP4`) |
| **NVIDIA H100 (SM90a)** | `Q8_SPLIT` M=1 / Hopper `WGMMA` (`2048³`) | **`1236.65 GB/s`** (`14.43 us`) / **`102.18 TFLOP/s`** | `0` memcheck errors, 192 MiB L2 flush | `err = 4.77e-7` (`Q8_SPLIT`), `0.0` (`WGMMA`) |
| **RTX PRO 6000 (SM120a)** | `Q8_SPLIT` M=1 / Blackwell `OMMA.SF` | **`671.15 GB/s`** (`26.59 us`) / **`55.23 TFLOP/s`** | Native SM120a `OMMA.SF` verified in SASS | `err = 4.77e-7` (`Q8_SPLIT`), `0.0` (`OMMA.SF`) |

---

## Quickstart

All builds target scratch directories outside the source tree (`OUT=/tmp/eureka-quant-build`):

```bash
# 1. Build & run strict C11 unit tests + CLI (GCC -Wall -Wextra -Werror)
make OUT=/tmp/eureka-quant-build test-gcc

# 2. Build & run Clang ASan + UBSan (-fno-sanitize-recover=all -Werror)
make OUT=/tmp/eureka-quant-build test-asan

# 3. Inspect EUQ-LoopMix mixed-precision layer plans
/tmp/eureka-quant-build/gcc/bin/euq-cli plan inkling --tier balanced --json
/tmp/eureka-quant-build/gcc/bin/euq-cli plan qwen4 --tier balanced --json

# 4. Independently verify the Lean 4.37.1 formal proof core (0 Mathlib, 0 sorry, 0 custom axioms)
make OUT=/tmp/eureka-quant-build test-lean

# 5. (macOS) Compile Metal quantization shaders (-Wall -Wextra -Werror)
make OUT=/tmp/eureka-quant-build test-metal
```

---

## Repository Map & Documentation

- [`include/`](include/) & [`src/`](src/): Zero-dependency C11 `.eukc v1` container, `EUQ-LLM`, `EUQ-DiT`/`StepMix`/`VAE3D`, `EUQ-MM4`/`MM8`, `euq-cli`, and `euq-inkling-repack`.
- [`kernels/`](kernels/): Hand-tuned hardware kernels for CUDA (`kernels/cuda/`), Apple Metal 3/4.1 (`kernels/metal/`), Vulkan SPIR-V (`kernels/vulkan/`), and WebGPU WGSL (`kernels/webgpu/`).
- [`lean/`](lean/): Standalone Lean 4.37.1 proof library (`EurekaQuant.{Hadamard,QuantBit,EuqCartridge,Audit}`).
- [`tests/`](tests/): C11 / CUDA correctness & tamper tests (`test_euq_llm.c`, `euq_dit_test.c`, `euq_mm_test.c`, CUDA micro-benchmarks).
- [`docs/FORMAT_CATALOG.md`](docs/FORMAT_CATALOG.md): Complete byte-level specification of every container, codec, codebook, split-plane layout, and Lean theorem mapping.
- [`docs/BENCHMARK_LEDGER.md`](docs/BENCHMARK_LEDGER.md): Verbatim silicon receipts across RTX 3090, Apple M3 Ultra, H100, B200, and RTX PRO 6000 plus honest SOTA gap analysis.
- [`docs/ROADMAP_AND_IDEAS.md`](docs/ROADMAP_AND_IDEAS.md): Active research roadmap (`EUQ-iMix` `imatrix`-weighted FWHT, hardware-adaptive knapsack planner, register-resident `EUQ-E8` lattice, `EUQ-KV` + Minsky CoW, Blackwell `tcgen05` & Apple M4/M5 MPP).
