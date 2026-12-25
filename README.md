# Eureka Quant (`eureka-quant`)

**Research-Preview Quantization Library (`EUQ v2.1`), Live `vLLM` NVFP4 Exporter & Standalone Lean `v4.37.1` Formal Invariants.**

`eureka-quant` provides a zero-dependency C11 quantization library (`libeuq_imix`), `.eukc v1` split-plane container, multi-backend GPU kernels (CUDA, Apple Metal 3/4.1, Vulkan SPIR-V, WebGPU WGSL), a fail-closed HuggingFace exporter (`tools/euq_convert.py`), and `81` machine-checked algebraic, bit-packing, and layout theorems in standalone Lean `v4.37.1` (`0` Mathlib, `0` sorry, `0` custom axioms).

---

## Formats & Deployment Profiles

`eureka-quant` centers on **three core quantization codecs** plus a **zero-rotation stock `vLLM` NVFP4 profile** (`EUQ-12G`, `M3U-PEAK`, `BALANCED`, `TURBO`, and `QUALITY` are hardware planner presets mixing these codecs):

| Format / Profile | `euq_convert.py` Flag | Payload bpw | Total-Model Size Note | Serving Status |
|---|---|---:|---|---|
| **`EUQ-NVFP4-Stock`** | `--tier p4p --format nvfp4-stock` | `4.50` | Same wire size as stock `NVFP4` (`5.09` total bpw on `Gemma-4-26B` incl. BF16 exempt params) | **Live-verified on `OlmoeForCausalLM` (W4A16 Marlin FP4 MoE) in unmodified `vLLM 0.15.0`** (`compressed-tensors 0.13.0`, `0` schema/fusion warnings); `--w4a4` schema validated for unrotated stock export |
| **`EUQ-NVFP4+`** | `--tier p4p --format nvfp4-plus --rotation hadamard16` | `4.50` | Same `4.50` weight payload + per-layer scale metadata | Research export (`W4A16` & causal-static `W4A4` numerical simulation; `--w4a4` export disabled for rotated `hadamard16` until transformed activation calibration is wired; native Blackwell throughput unmeasured) |
| **`EUQ-4`** | `--tier p4p --format eukc-lm4` | `4.25` | `-5.6%` payload bits vs `NVFP4` (`14.58` vs `15.29 GiB` VLM on `Gemma-4-26B`) | Native `.eukc v1` in dedicated `Inkling-2-Mini` engine (`eureka-engine`); experimental archive (`exempt_bf16.safetensors` + `tensor_map`) for generic HF models |
| **`EUQ-3`** / **`EUQ-12G`** | `--tier 12gb --format eukc-12gb` | `3.25` / `3.32` | `-27.8%` payload vs `NVFP4`; `EUQ-12G` (`EUQ-4` attn + `EUQ-3` MoE) saves a matched `3.37 GiB` on `Gemma-4-26B` (`10.85 GiB` est. text / `11.92 GiB` VLM) | CUDA MoE tier (`Inkling-2-Mini` native `.eukc`; generic HF `.eukc` is an archive). Apple Metal planner (`M3U-PEAK`) keeps all-4-bit `EUQ-4` |

*(Specialized creative/multimodal `.eukc v1` codecs — `EUQ-SVD4`, `EUQ-StepMix`, `EUQ-VAE3D`, `EUQ-MM4`/`MM8`, `K8V4`, and `Q8_SPLIT` — are specified in [`docs/FORMAT_CATALOG.md`](docs/FORMAT_CATALOG.md).)*

---

## Verified Post-Audit Receipts (EUQ v2.1)

Full tables, methodology, historical Gemma startup self-tests (`126/126` E4M3FN midpoint parity, `137–145 dB` C11-vs-MPS dynamic-oracle `W4A4` parity), committed regression suite (`tests/test_euq_python_audit.py`: `132–135 dB` CPU parity, causal future-token invariance, `0/816` padded `48x17` H16 diffs, and real serialized HF `OlmoeForCausalLM` round-trip with `0/131,072` stock NVFP4 diffs and `<= 1e-3` rotated H16 tolerance), and limitations live in [`docs/MULTI_MODEL_BF16_BENCHMARK.md`](docs/MULTI_MODEL_BF16_BENCHMARK.md) and [`docs/PROSE_EVAL_RECEIPTS.md`](docs/PROSE_EVAL_RECEIPTS.md).

### 1. Flagship `google/gemma-4-26B-A4B-it` (`48.07 GiB` VLM / `47.00 GiB` Text Raw `BF16`, Apple M3 Ultra)

Disjoint `train.txt` calibration (`32,768` tok), common held-out `validation.txt` global energy-ratio `valSQNR` + unweighted `uSQNR` (`16,384` tok), full `291,270`-token framed WikiText-2 test, `2,044`-position WikiText-2 KL, `160`-position prose KL, and `512`-token greedy prose (`6/6` subprocess-executed Python `merge_intervals` tests + strict `108 loaves` math):

| Method | Payload bpw | Total / Text GiB | Common `valSQNR` (dB) | Common `uSQNR` (dB) | WT2 `2,044`-pos KL (`Top-1`) | Entropy `H` (`BF16 = 0.815`) | Prose `160`-pos KL (`Top-1`) | Surf / Task / EOS |
|---|---:|---:|---:|---:|---|---:|---|---|
| `NVFP4-RTN` | `4.50` | `15.29` / `14.22` | `20.586` | `20.463` | `0.19209` (`85.86%`) | `0.929` | `0.04203` (`94.38%`) | `5/5` / `5/5` / `4/5` |
| `NVFP4-4/6` (`256`-bound) | `4.50` | `15.29` / `14.22` | `21.054` | `21.220` | `0.18795` (`86.45%`) | `0.915` | `0.03507` (`95.62%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-NVFP4-Stock` (Drop-In)** | `4.50` | `15.29` / `14.22` | **`24.294`** (`+3.24`) | **`21.478`** | **`0.09025`** (`-52%`, `90.46%`) | `0.860` | **`0.01646`** (`-53%`, `97.50%`) | **`5/5` / `5/5` / `5/5`** |
| **`EUQ-NVFP4+` (FWHT-16)** | `4.50` | `15.29` / `14.22` | **`25.278`** (`+4.22`) | `20.885` | **`0.08871`** (`-53%`, `91.14%`) | `0.852` | `0.02313` (`96.88%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-4` (`euq_imix_lm4`)** | `4.25` | `14.58` / `13.51` | **`25.165`** (`+4.11`) | `20.357` | **`0.08338`** (`-56%`, `91.78%`) | **`0.813`** | `0.03035` (`95.62%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-12G` (`euq_12g_mix`)** | `3.32` | `11.92` / `10.85` | `20.805` | `14.549` | **`0.18375`** (`86.84%`) | `0.882` | `0.05256` (`95.62%`) | **`5/5` / `5/5` / `5/5`** |

### 2. Live Unmodified `vLLM 0.15.0` Proof (`allenai/OLMoE-1B-7B`, RTX 3090 Marlin FP4 MoE)

- **Export & Disk `--verify`:** `3,136/3,136` matrices + `83` exempt keys PASS (`max_abs_err = 1.00e-7`), `1,040/1,040` QKV and MoE `gate_proj`/`up_proj` fusion groups `0` mismatches, `15` folded RMSNorms (`--w4a4` also schema-validated with `3,136` calibrated `input_global_scale` tensors).
- **Live `vLLM 0.15.0` Serving:** `0` schema errors, `0` fused-scale warnings, **`3.90 GiB`** vs `12.89 GiB` `BF16` (`3.31x` smaller), **`44.09 s`** vs `190.22 s` load, **`1,076.16 tok/s`** vs `435.86 tok/s` batched generation (`2.47x`), and **`16,352`-token live WikiText-2 PPL `10.7122` vs `10.3696` (`91.21%` exact Top-1)**.

### 3. Native `.eukc v1` Flagship `Inkling-2-Mini` (~55B Looped MoE, RTX 3090 Real Weights)

All `6` cartridges pass `5/5` surface coherence, `5/5` EOS, and `5/5` task checks (incl. `6/6` executed Python unit tests on prompt 5 & strict `108 loaves`) on **both** `plain_b1` and `dspark_tree5` (`ctx=4096`, `max_tokens=512`, balanced 5-prompt `160`-pos KL):
- **`EUQ-iMix-BALANCED` (`12.48 GiB`, `13.46 / 13.85 GiB` exclusive PID VRAM):** `171.1` plain / `190.9` Tree-5 tok/s, `160`-pos KL `0.03064` (best overall), `94.38%` Top-1.
- **`EUQ-iMix-TURBO` (`10.86 GiB`, `H4`/`LM4`/`Q3H`/`Q25H`):** **`181.9 tok/s` plain (`1.68x` vs `SQ-20` `108.2`) / `212.8 tok/s` Tree-5 (`1.69x` vs `126.2`)**, `160`-pos KL `0.04587` (`-6.4%` vs uncalibrated `TURBO`, `p99` `-23.7%`, `95.62%` Top-1). Exclusive PID VRAM is `11.84 GiB` plain (`< 12.0 GiB` @ `ctx=4096`; `11.78 GiB` @ `ctx=2048`) and `12.22 GiB` with `+DSpark` (`> 12.0 GiB`; `12.13 GiB` @ `ctx=2048`).
- **Live End-to-End Desktop Serving (`eureka-engine` + Bend App 112-Case 0-OOM Corpus, RTX 3090):** `Inkling-2-Mini-EUQ-iMix-{TURBO,BALANCED}.eukc` verified live at up to **`296.4 tok/s`** (`115–296.4 tok/s` across prompts with exact `1,580`-token needle recall and `0` OOM, alongside `Inkling-2-Mini-SQ-10.strata` at `214.5 tok/s`).
- *(Separate Apple M3 Ultra Metal 4.1 **synthetic cold-DRAM** micro-suite receipts live in [`docs/BENCHMARK_LEDGER.md`](docs/BENCHMARK_LEDGER.md): `75.46` wall / `84.17` GPU tok/s B=1 for `M3U-PEAK` and `715–751 GB/s` `Q8_SPLIT`; real-weight M3 Ultra inference remains queued.)*

---

## Runtime Compatibility Matrix

| Runtime | Bucket 1 — Verified Today (Zero Upstream PR) | Bucket 2 — Plugin / Upstream Roadmap |
|---|---|---|
| **`vLLM 0.15.0`** | **Live-verified on `OlmoeForCausalLM` W4A16 Marlin FP4 MoE** (`tools/euq_convert.py --tier p4p --format nvfp4-stock --verify`, `compressed-tensors 0.13.0`, `0` schema/fusion warnings; `--w4a4` schema validated for unrotated stock export). | Fuse input-side `Block-FWHT-16` into `scaled_fp4_quant` for Blackwell `EUQ-NVFP4+` `W4A4`, or custom PyTorch op plugin for `EUQ-4`/`EUQ-3`. |
| **`SGLang` / `TensorRT-LLM`** | Schema-aligned `compressed-tensors` `nvfp4-pack-quantized` output (not yet live-load verified in this repo). | Collect live `SGLang` / `TRT-LLM` load + logprob receipts. |
| **`eureka-engine`** | **Real-weight native `.eukc v1` on CUDA** for dedicated `Inkling-2-Mini` (`EUQ-4`, `EUQ-3`, `H4`, `Q25H`); Metal 4.1 verified via synthetic cold-DRAM suite; Vulkan/WebGPU kernels ship in `kernels/`. | Add generic HF `.eukc` loaders consuming `model.eukc` + `exempt_bf16.safetensors` + `tensor_map`, plus real-weight Metal/Vulkan/WebGPU serving receipts. |
| **`llama.cpp`** | Not yet integrated (exporter emits `nvfp4-stock`, `nvfp4-plus`, `eukc-lm4`, `eukc-12gb`). | Add `GGML_TYPE_EUQ4` block type or dedicated pre-folded safetensors export. |

---

## Quickstart & 1-Command Conversion

All builds target scratch directories outside the source tree (`OUT=/tmp/eureka-quant-build`):

```bash
# 1. Build compiled C11 libeuq_imix shared library + GCC -Werror & Clang ASan/UBSan (62/62)
make OUT=/tmp/eureka-quant-build lib-imix test-gcc test-asan

# 1b. (CUDA) Build native `.eukc v1` CUDA runtime C-ABI library (`libeuq_cuda_rt.so`)
make OUT=/tmp/eureka-quant-build lib-cuda-rt

# 2. Verify standalone Lean v4.37.1 proofs (81 algebraic/bit-packing/layout theorems, 0 Mathlib)
make OUT=/tmp/eureka-quant-build test-lean

# 3. (macOS) Compile Metal 3.2 / 4.1 quantization shaders (-Wall -Wextra -Werror)
make OUT=/tmp/eureka-quant-build test-metal

# 4. Export vLLM-ready EUQ-NVFP4-Stock checkpoint with O(1)-RAM fail-closed disk --verify
python3 tools/euq_convert.py --model allenai/OLMoE-1B-7B-0924 \
  --out /tmp/euq-export/olmoe-euq-nvfp4-stock --tier p4p --format nvfp4-stock \
  --calib-file /path/to/wikitext2_train.txt --lib /tmp/eureka-quant-build/libeuq_imix.so --verify

# 5. Export experimental EUQ-12G archive (.eukc + exempt_bf16.safetensors + tensor_map)
python3 tools/euq_convert.py --model google/gemma-4-26B-A4B-it \
  --out /tmp/euq-export/gemma4-26b-euq-12gb --tier 12gb --format eukc-12gb \
  --calib-file /path/to/wikitext2_train.txt --lib /tmp/eureka-quant-build/libeuq_imix.so --verify
```

For cloud conversion with tested dependency ranges and GPU/host-RAM preflight, open [`notebooks/euq_convert_colab.ipynb`](notebooks/euq_convert_colab.ipynb).

---

## Repository Map & Documentation

- [`include/`](include/) & [`src/`](src/): Zero-dependency C11 `.eukc v1` container, `EUQ-iMix` / `EUQ-NVFP4` (`euq_imix.{h,c}`), hardware planner & knapsack (`euq_planner.{h,c}`), `EUQ-LLM`/`DiT`/`MM`, `euq-cli`, and `euq-inkling-repack`.
- [`tools/`](tools/) & [`notebooks/`](notebooks/): `tools/euq_graph.py` (shared RMSNorm folding & fusion-group planner), `tools/euq_convert.py` (HF exporter with O(1)-RAM disk `--verify`), `tools/euq_runtime.py` (native CUDA `.eukc v1` ctypes runtime & HF loader), `tools/bench_bf16_models.py`, and `notebooks/euq_convert_colab.ipynb`.
- [`kernels/`](kernels/): Hand-tuned hardware kernels for CUDA (`kernels/cuda/`, incl. `euq_cuda_rt.cu` C-ABI `.eukc v1` runtime), Apple Metal 3/4.1 (`kernels/metal/`), Vulkan SPIR-V (`kernels/vulkan/`), and WebGPU WGSL (`kernels/webgpu/`).
- [`lean/`](lean/): Standalone Lean `v4.37.1` proof library (`EurekaQuant.{Hadamard,QuantBit,EuqCartridge,Audit}` — `81` machine-checked algebraic, bit-packing, and layout theorems).
- [`tests/`](tests/): C11 / CUDA unit, sanitizer, parity, and tamper suites (`test_euq_llm.c`, `test_euq_imix.c`, `euq_dit_test.c`, `euq_mm_test.c`) plus standalone Python HF round-trip & audit regression suite (`test_euq_python_audit.py`).
- [`docs/MULTI_MODEL_BF16_BENCHMARK.md`](docs/MULTI_MODEL_BF16_BENCHMARK.md): Post-audit v2.1 benchmark report (`Gemma-4-26B-A4B-it`, live `vLLM 0.15.0` `OLMoE-1B-7B`, native `Inkling-2-Mini`, and explicit missing-baseline caveats).
- [`docs/PROSE_EVAL_RECEIPTS.md`](docs/PROSE_EVAL_RECEIPTS.md): Verbatim v2.1 `Inkling-2-Mini` `512`-token prose, executed Python tests, balanced `160`-pos KL, and exclusive PID VRAM receipts.
- [`docs/EUQ_V2_IMIX_RESULTS.md`](docs/EUQ_V2_IMIX_RESULTS.md): Algorithmic derivation, synthetic A1–A4 outlier regimes, real-weight matrix benchmarks, and convex-hull knapsack allocator receipts.
- [`docs/FORMAT_CATALOG.md`](docs/FORMAT_CATALOG.md): Byte-level `.eukc v1` container, codec, codebook, and 81-theorem Lean specification.
- [`docs/BENCHMARK_LEDGER.md`](docs/BENCHMARK_LEDGER.md): Verbatim silicon receipts across RTX 3090, Apple M3 Ultra, B200, H100, and RTX PRO 6000.
- [`docs/ANNOUNCEMENT_DRAFT.md`](docs/ANNOUNCEMENT_DRAFT.md): Internal research-preview release draft (draft-only).
- [`docs/ROADMAP_AND_IDEAS.md`](docs/ROADMAP_AND_IDEAS.md): Active research roadmap, P1 external baselines, and runtime plugin tracks.

---

## Related OmenWorks Ecosystem

- **[Eureka Engine](https://github.com/phenomenon0/eureka-engine)** ([omenworks.dev/eureka-engine](https://omenworks.dev/eureka-engine/)) — Public native C11/CUDA/Metal/Vulkan/HIP serving engine executing native `.eukc v1` cartridges (incl. live `Inkling-2-Mini` up to `296.4 tok/s`).
- **[Effortless Eureka](https://github.com/phenomenon0/effortless-eureka)** *(private)* — Proof-carrying multi-backend compiler (`247` Lean `v4.37.1` theorems across 10 hardware backends, incl. `.eukc v1` container invariants).
- **[OmenWorks](https://omenworks.dev/)** — Project portal, benchmarks, and downloads.
