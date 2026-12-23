# Eureka Quant (`eureka-quant`)

**Unified Quantization Codecs (`EUQ v2`), Standalone Lean `v4.37.1` Formal Proofs & Hardware-Co-Designed Multi-Backend Kernels.**

`eureka-quant` provides a zero-dependency C11 quantization library (`libeuq_imix`), `.eukc v1` zero-copy cartridge container, multi-backend GPU kernels (CUDA, Apple Metal 3/4.1, Vulkan SPIR-V, WebGPU WGSL), HuggingFace exporter (`tools/euq_convert.py`), and `81/81` machine-checked Lean `v4.37.1` proofs (`0` Mathlib, `0` sorry, `0` custom axioms).

---

## Three Public Formats, Two Shipping Tiers

Instead of a sprawling format matrix, `eureka-quant` centers on **three public formats** packaged into **two shipping tiers** (`EUQ-12G`, `M3U-PEAK`, `BALANCED`, `TURBO`, and `QUALITY` are hardware planner presets that mix these three formats rather than separate codecs):

| Public Format | Internal Codec ID | Quant bpw | Size vs NVFP4 | Primary Role |
|---|---|---:|---:|---|
| **`EUQ-NVFP4+`** | `euq_nvfp4_plus` | `4.50` | `1.00x` | **Tier 1 (Blackwell):** Drop-in OCP `FP4 E2M1` + `g=16` `UE4M3FN` (`W4A16` & true `W4A4`) with `iMix` channel scaling, Block-FWHT-16, exact 16-tick scale search, and weighted Hadamard CD |
| **`EUQ-4`** | `euq_imix_lm4` (0-calib: `euq_lm4`) | `4.25` | **`-5.6%`** (`-12%` vs `Q4_K_M`) | **Tier 1 (All GPUs):** Daily driver across CUDA SM75–120a, Apple Metal 3/4.1, Vulkan, and WebGPU; Block-FWHT-64 + 16-level Lloyd-Max + `iMix` CD in `.eukc v1` |
| **`EUQ-3`** | `euq_imix_q3h` | `3.25` | **`-27.8%`** | **Tier 2 (VRAM-Tight CUDA MoE):** 3-plane 8-level Lloyd-Max for sparse MoE experts on CUDA (`prmt.b32`); Apple Metal stays all-4-bit `EUQ-4` (`M3U-PEAK`) to avoid AGX sub-4b ALU drag |

- **Tier 1 — Best Pound-for-Pound (`--tier p4p`):** `EUQ-NVFP4+` (`4.50 bpw`) for Blackwell `OMMA.SF`/`tcgen05` (`W4A16` and `W4A4`), or `EUQ-4` (`4.25 bpw`) for higher bandwidth and lower memory across all GPUs.
- **Tier 2 — 12 GB Card Tier (`--tier 12gb` / `EUQ-12G`):** Keeps `100%` of attention and dense layers in `EUQ-4` (`4.25 bpw`) while quantizing MoE experts to `EUQ-3` (`3.25 bpw`), fitting 26B–55B MoE flagships into `10.6–10.9 GiB` on a 12 GB GPU.

*(Specialized creative/multimodal `.eukc v1` codecs — `EUQ-SVD4`, `EUQ-StepMix`, `EUQ-VAE3D`, `EUQ-MM4`/`MM8`, `K8V4`, and `Q8_SPLIT` — are documented in [`docs/FORMAT_CATALOG.md`](docs/FORMAT_CATALOG.md).)*

---

## Flagship Multi-Model Results (Raw BF16 & Native `.eukc v1`)

Full receipts, methodology, `220`-generation prose coherence audit, and honest caveats live in [`docs/MULTI_MODEL_BF16_BENCHMARK.md`](docs/MULTI_MODEL_BF16_BENCHMARK.md) and [`docs/PROSE_EVAL_RECEIPTS.md`](docs/PROSE_EVAL_RECEIPTS.md).

### 1. Flagship Models: `Gemma-4-26B-A4B-it` & `Inkling-2-Mini`

| Flagship Model | Tier / Method | Quant bpw | Size (GiB) | Fidelity vs Reference | Speed / Audit |
|---|---|---:|---:|---|---|
| **`Gemma-4-26B-A4B-it`** (`48.07 GiB` BF16, `97.0%` LM, `44.6x` outliers) | `NVFP4-4/6` (Published) | `4.50` | `15.29` VLM (`14.22` text) | KL `0.04785`, p99 `0.900`, Top-1 `93.75%`, `21.22 dB` | `5/5` coherent, `0` loops |
| **`Gemma-4-26B-A4B-it`** | **`EUQ-NVFP4+` (Tier 1)** | `4.50` | `15.29` VLM (`14.22` text) | **KL `0.03167` (`-34%`), p99 `0.353` (`-61%`), Top-1 `97.50%`, `22.97 dB`** | `5/5` coherent, `0` loops |
| **`Gemma-4-26B-A4B-it`** | **`EUQ-4` (Tier 1)** | `4.25` | `14.58` VLM (`13.51` text) | **KL `0.03071` (`-36%`, best), Top-1 `95.62%`, `22.86 dB`** | `5/5` coherent, `0` loops |
| **`Gemma-4-26B-A4B-it`** | **`EUQ-12G` (Tier 2 — 12 GB)** | `3.32` | **`11.92` VLM (`10.85` text)** | **KL `0.05169` (`2.0x` < `EUQ-3`), Top-1 `95.62%` (beats `15.29 GiB` `4/6`!)** | `5/5` coherent, `0` loops |
| **`Inkling-2-Mini`** (~55B Looped MoE, `18.02 GiB` `SQ-20` ref) | **`EUQ-iMix-BALANCED` (Tier 1)** | `3.94` | `12.48` (`.eukc v1`) | 64-pos KL `0.25622` (`-4.3%` vs uncalib), Top-1 `89.06%` | RTX 3090 `144.2` B=1 / `154.2` Tree-5 tok/s, `5/5` tasks |
| **`Inkling-2-Mini`** | **`EUQ-iMix-TURBO` (Tier 2 — 12 GB)** | `3.41` | **`10.86`** (`.eukc v1`) | **KL `0.34686` (`-18.7%`), Top-1 `87.50%` (`+7.81 pp`, beats `12.61 GiB` `QUALITY`!)** | **RTX 3090 `156.7` B=1 (`1.62x`) / `180.8` Tree-5 tok/s**, `5/5` tasks |
| **`Inkling-2-Mini`** (Apple M3 Ultra Metal 4.1) | **`M3U-PEAK` (All-4b `EUQ-4`)** | `4.25` | All-4b MTL4 + SGMM | `1675/1675 PASS`, MTL4 vs MTL3 bit-exact (`diff=0`) | **`75.46` / `84.17 tok/s`** B=1 (wall/GPU); **`88.7` / `90.5`** proj. Tree-5 (`3.3x` vs `SQ-20`) |

### 2. Dense, Sparse-MoE & Hybrid Validation (`W4A16` & True `W4A4`)

| Model (Real Outliers) | Regime | `BF16` PPL | `NVFP4-RTN` (`4.50`) | `NVFP4-4/6` (`4.50`) | **`EUQ-NVFP4+` (`4.50`)** | **`EUQ-4` (`4.25`)** | `EUQ-3` (`3.25`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Mistral-7B-Instruct-v0.3`** (`115.8x`) | W4A16 | `7.5772` | `8.0001` (`+0.423`) | `7.9621` (`+0.385`) | **`7.6727`** (`+0.096`, `4.03x` less) | **`7.6555`** (`+0.078`, **`4.92x` less**) | `8.0253` (`+0.448`) |
| **`Mistral-7B-Instruct-v0.3`** (`115.8x`) | **W4A4** | `7.5772` | `8.1405` (`+0.563`) | `8.0834` (`+0.506`) | **`7.7597`** (`+0.183`, beats W4A16 `4/6`!) | — | — |
| **`OLMoE-1B-7B`** (`20.8x`, 64-exp MoE) | W4A16 | `9.9465` | `10.4381` (`+0.492`) | `10.3304` (`+0.384`) | **`10.1934`** (`+0.247`) | **`10.1974`** (`+0.251`, best KL `0.011`) | `11.2482` (`+1.302`) |
| **`OLMoE-1B-7B`** (`20.8x`, 64-exp MoE) | **W4A4** | `9.9465` | `10.8081` (`+0.862`) | `10.6436` (`+0.697`) | **`10.4424`** (`+0.496`, `-42%` KL) | — | — |
| **`Qwen3.5-4B`** (`53.5x`, Hybrid DeltaNet) | W4A16 | `11.9308` | `12.6342` (`+0.703`) | `12.2187` (`+0.288`) | **`12.2163`** (`+0.286`, `-29%` KL) | `12.2530` (`+0.322`, `-16%` KL) | `13.9110` (`+1.980`) |
| **`Qwen3.5-4B`** (`53.5x`, Hybrid DeltaNet) | **W4A4** | `11.9308` | `13.2094` (`+1.279`) | `12.7028` (`+0.772`) | **`12.5843`** (`+0.654`, beats W4A16 RTN!) | — | — |

On `Mistral-7B` Prompt 4 multi-step arithmetic (`160 -> 60 -> 100 -> 144 -> 36`), all three uncalibrated 4-bit baselines (`NVFP4-RTN`, `NVFP4-4/6`, and 0-calib `EUQ-LM4`) fail arithmetic, while `EUQ-NVFP4+`, `EUQ-4`, and 3.25-bit `EUQ-3` all compute every step accurately. All `170/170` prose generations across all four instruct models pass coherence with `0` `U+FFFD` and `0` repetition loops.

---

## How It's Built & Runtime Compatibility

| Runtime | Bucket 1 — Zero-PR Drop-In (Works Today) | Bucket 2 — Plugin / Upstream PR Roadmap |
|---|---|---|
| **`eureka-engine`** | **Native `.eukc v1` zero-copy `mmap` today** (`EUQ-4`, `EUQ-3`, `EUQ-12G`, `M3U-PEAK`, `LoopMix`) across CUDA SM75–120a, Apple Metal 3/4.1, Vulkan SPIR-V, and WebGPU WGSL. | Wire Blackwell `SM100` `tcgen05` / `SM120a` `OMMA.SF` online `Block-FWHT-16` epilogue for full `EUQ-NVFP4+` `W4A4`. |
| **`vLLM` / `SGLang` / `TensorRT-LLM`** | **`tools/euq_convert.py --tier p4p --format nvfp4-plus --rotation none`** exports standard `compressed-tensors` `nvfp4-pack-quantized` safetensors (`weight_packed`, `weight_scale`, `weight_global_scale=1/gs`) with exact 16-tick scale search + auto Model Card. | Fuse ~30-line online `Block-FWHT-16` + diagonal scaling inside `scaled_fp4_quant` for full `--rotation hadamard16` `EUQ-NVFP4+`, or ship a custom PyTorch op plugin for `EUQ-4`/`EUQ-3`. |
| **`llama.cpp`** | SmoothQuant pre-folded `BF16` safetensors feed directly into existing `imatrix` GGUF conversion today. | Add native `GGML_TYPE_EUQ4` block type for `EUQ-4` split planes and FWHT-64 activation rotation. |

---

## Quickstart & 1-Command Conversion

All builds target scratch directories outside the source tree (`OUT=/tmp/eureka-quant-build`):

```bash
# 1. Build compiled C11 libeuq_imix shared library + run GCC -Werror & Clang ASan/UBSan suites
make OUT=/tmp/eureka-quant-build lib-imix test-gcc test-asan

# 2. Independently verify the standalone Lean v4.37.1 proof core (81/81 theorems, 0 Mathlib, 0 sorry)
make OUT=/tmp/eureka-quant-build test-lean

# 3. (macOS) Compile Metal 3.2 / 4.1 quantization shaders (-Wall -Wextra -Werror)
make OUT=/tmp/eureka-quant-build test-metal

# 4. Convert any HF raw-BF16 model into Tier 1 (vLLM/SGLang/TRT-LLM drop-in NVFP4) or Tier 2 (12 GB .eukc)
python3 tools/euq_convert.py --model google/gemma-4-26B-A4B-it \
  --out /tmp/euq-export/gemma4-26b-euq-nvfp4 --tier p4p --format nvfp4-plus --rotation none \
  --calib-file /path/to/wikitext2_train.txt --lib /tmp/eureka-quant-build/libeuq_imix.so --verify

python3 tools/euq_convert.py --model google/gemma-4-26B-A4B-it \
  --out /tmp/euq-export/gemma4-26b-euq-12gb --tier 12gb \
  --calib-file /path/to/wikitext2_train.txt --lib /tmp/eureka-quant-build/libeuq_imix.so --verify

# 5. Inspect hardware-adaptive EUQ-LoopMix plans
/tmp/eureka-quant-build/gcc/bin/euq-cli plan inkling --tier balanced --json
/tmp/eureka-quant-build/gcc/bin/euq-cli plan qwen4 --tier balanced --json
```

For 1-click conversion on Google Colab (A100/H100), open [`notebooks/euq_convert_colab.ipynb`](notebooks/euq_convert_colab.ipynb).

---

## Repository Map & Documentation

- [`include/`](include/) & [`src/`](src/): Zero-dependency C11 `.eukc v1` container, `EUQ-iMix` / `EUQ-NVFP4+` (`euq_imix.{h,c}`), hardware planner & knapsack (`euq_planner.{h,c}`), `EUQ-LLM`/`DiT`/`MM`, `euq-cli`, and `euq-inkling-repack`.
- [`tools/`](tools/) & [`notebooks/`](notebooks/): `tools/euq_convert.py` (1-command HF exporter), `tools/bench_bf16_models.py` (reproducible raw-BF16 benchmark harness), and `notebooks/euq_convert_colab.ipynb`.
- [`kernels/`](kernels/): Hand-tuned hardware kernels for CUDA (`kernels/cuda/`), Apple Metal 3/4.1 (`kernels/metal/`), Vulkan SPIR-V (`kernels/vulkan/`), and WebGPU WGSL (`kernels/webgpu/`).
- [`lean/`](lean/): Standalone Lean `v4.37.1` proof library (`EurekaQuant.{Hadamard,QuantBit,EuqCartridge,Audit}` — `81/81` public theorems audited at compile time).
- [`tests/`](tests/): C11 / CUDA correctness, sanitizer, and tamper suites (`test_euq_llm.c`, `test_euq_imix.c`, `euq_dit_test.c`, `euq_mm_test.c`).
- [`docs/MULTI_MODEL_BF16_BENCHMARK.md`](docs/MULTI_MODEL_BF16_BENCHMARK.md): Full 5-model raw-BF16 & native `.eukc` benchmark report (`W4A16`, true `W4A4`, `EUQ-12G`, verbatim math rescue).
- [`docs/PROSE_EVAL_RECEIPTS.md`](docs/PROSE_EVAL_RECEIPTS.md): Verbatim 5-prompt `Inkling-2-Mini` prose & DSpark Tree-5 receipts across all 6 tiers (including `EUQ-iMix-TURBO` 12 GB Tier).
- [`docs/EUQ_V2_IMIX_RESULTS.md`](docs/EUQ_V2_IMIX_RESULTS.md): Algorithmic derivation, synthetic A1–A4 outlier regimes, real-weight matrix benchmarks, and convex-hull knapsack allocator receipts.
- [`docs/FORMAT_CATALOG.md`](docs/FORMAT_CATALOG.md): Byte-level `.eukc v1` container, codec, codebook, and 81-theorem Lean specification.
- [`docs/BENCHMARK_LEDGER.md`](docs/BENCHMARK_LEDGER.md): Verbatim silicon receipts across RTX 3090, Apple M3 Ultra, B200, H100, and RTX PRO 6000.
- [`docs/ANNOUNCEMENT_DRAFT.md`](docs/ANNOUNCEMENT_DRAFT.md): Internal release blog & social thread draft (draft-only).
- [`docs/ROADMAP_AND_IDEAS.md`](docs/ROADMAP_AND_IDEAS.md): Active research roadmap and runtime plugin tracks.
