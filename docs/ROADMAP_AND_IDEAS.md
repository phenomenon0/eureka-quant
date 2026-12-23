# Eureka Quant — Research Roadmap & Engineering Ideas

This roadmap is grounded directly in our real-silicon receipts (5-model raw-BF16 head-to-head benchmarks on RTX 3090 and Apple M3 Ultra, native `.eukc v1` `Inkling-2-Mini` runs, and NVIDIA H100/B200/SM120a micro-kernels) and an honest comparison against external SOTA (`NVFP4 4/6`, `llama.cpp imatrix`, `QTIP`, `QuIP#`, and `MLX`).

---

## Honest Gap Analysis (Where We Win vs. Where We Have Headroom)

| Axis | Current `eureka-quant` Status | Remaining Gap vs. SOTA | Track Addressing It |
|---|---|---|---|
| **LLM 4-bit Decode & Multi-Model Fidelity** | **Implemented & 5-Model Verified:** `EUQ-NVFP4+` (`4.50`) and `EUQ-4` (`4.25`) beat `NVFP4-RTN` & `NVFP4-4/6` across all 5 tested architectures (`-24%` to `-38%` KL W4A16, `-22%` to `-45%` KL W4A4; `4.03x–4.92x` less ΔPPL on `Mistral-7B` + verbatim math rescue); `156.7–180.8 tok/s` RTX 3090 & `75.5–84.2` B=1 (`88.7–90.5` proj. Tree-5) M3 Ultra | Production Blackwell `W4A4` serving needs online `Block-FWHT-16` fused into `vLLM`/`SGLang`/`TRT-LLM` `scaled_fp4_quant` (Bucket 2) | **Track Q5** |
| **12 GB Consumer GPU Flagship MoEs (`EUQ-12G`)** | **Implemented & Verified:** `EUQ-12G` (`EUQ-4` attn/dense + `EUQ-3` MoE) shrinks `Gemma-4-26B-A4B-it` (`48.07 GiB` -> `10.85 GiB` text / `11.92 GiB` VLM, `95.62%` Top-1 beating `15.29 GiB` `NVFP4-4/6`) and `Inkling-2-Mini` `EUQ-iMix-TURBO` (`10.86 GiB`, `-18.7%` KL, `87.50%` Top-1, `156.7`/`180.8 tok/s`), exported via `tools/euq_convert.py --tier 12gb` | Compact dense models `<7B` (`Qwen3.5-4B`) degrade at uniform `3.25 bpw` (`+1.98` PPL); keep `EUQ-4` on small dense models | **Track Q3** |
| **Hardware-Adaptive Planner & Ecosystem Export** | **Implemented & Verified:** `euq_planner.{h,c}` (`M3U-PEAK` Metal, `LoopMix` Ampere/Hopper, `EUQ-NVFP4+`/`EUQ-4` Blackwell) + Convex-Hull Knapsack + 1-command `tools/euq_convert.py` (`compressed-tensors` NVFP4 drop-in + `.eukc v1`) + `notebooks/euq_convert_colab.ipynb` | Add upstream `GGML_TYPE_EUQ4` (`llama.cpp`) and Marlin-style `EUQ-4`/`EUQ-3` custom op plugin (`vLLM`/`SGLang`) | **Track Q5** |
| **Sub-3-bpw Perplexity / KL** | Scalar `Q25H` (`2.75 bpw`) decodes fast on CUDA (`1-instr prmt.b32`) but trails multi-coordinate lattices at `<3 bpw` | `QTIP` (trellis) & `QuIP#` (`E8P` lattice) pack 2–8 correlated coordinates jointly for `+1.5–2.5 dB` SQNR at `2–3 bpw` | **Track Q3 (`EUQ-E8`)** |
| **Long-Context KV + Speculative Rollback** | `K8V4` (`416 B/head`, `-59.4%` vs F16) and Minsky Paged-SWA-CoW (`98.44%` CoW savings) exist in separate lanes | Not yet fused into a single unified `.eukc`/KV codec with sub-4-bit `K4V4` rotated KV pages | **Track Q4 (`EUQ-KV`)** |

---

## Track Q1 (Completed & 5-Model Verified): `EUQ-iMix`, `EUQ-NVFP4+`, `EUQ-4` & `EUQ-12G`

**Status:** Shipped in `include/euq_imix.h`, `src/euq_imix.c` (28-core POSIX `pthread` + 3D MoE batch API + FFI `.eukc v1` writer), `src/euq_inkling_repack.c`, `tools/bench_bf16_models.py`, `tools/euq_convert.py`, and `notebooks/euq_convert_colab.ipynb`. Verified `56/56 PASS` across Linux GCC `-Werror`, Clang-21 ASan+UBSan, `valgrind` (`0` errors), `cppcheck` (`0` warnings), macOS arm64 + Metal 4.1, and live 5-model raw-BF16/native benchmarks (`docs/MULTI_MODEL_BF16_BENCHMARK.md`, `docs/PROSE_EVAL_RECEIPTS.md`, `docs/EUQ_V2_IMIX_RESULTS.md`).

- **Verified Multi-Model Highlights:**
  - **`Gemma-4-26B-A4B-it` (`48.07 GiB` -> `10.85–15.29 GiB`):** `EUQ-NVFP4+` (`-33.8%` KL, `-60.8%` p99 KL, `97.50%` Top-1), `EUQ-4` (`-35.8%` KL best overall at `-5.6%` bits), and `EUQ-12G` (`10.85 GiB` text-only, `95.62%` Top-1 beating `15.29 GiB` `NVFP4-RTN` & `4/6`).
  - **`Inkling-2-Mini` (RTX 3090 native `.eukc v1`):** `EUQ-iMix-BALANCED` (`12.48 GiB`, `KL 0.25622`, `89.06%` Top-1) and `EUQ-iMix-TURBO` 12 GB Tier (`10.86 GiB`, `-18.7%` KL, `+7.81 pp` Top-1 -> `87.50%`, `156.7` B=1 / `180.8` Tree-5 tok/s, `5/5` tasks).
  - **`Mistral-7B-Instruct-v0.3` (`115.8x` outliers):** `4.03x` (`EUQ-NVFP4+`) and `4.92x` (`EUQ-4`) less ΔPPL vs `NVFP4-4/6`; true `W4A4` `EUQ-NVFP4+` (`+0.1825`) beats `W4A16` `4/6` (`+0.3849`); rescues Prompt 4 multi-step math where all three uncalibrated 4-bit baselines fail.
  - **`OLMoE-1B-7B` & `Qwen3.5-4B`:** Consistent `-22%` to `-42%` KL reductions across both `W4A16` and true `W4A4`.

---

## Track Q2 (Completed & Verified): Hardware-Adaptive Planner & Convex-Hull Knapsack (`EUQ-Dynamic`)

**Status:** Shipped in `include/euq_planner.h` and `src/euq_planner.c`, verified in `tests/test_euq_imix.c`.

- `euq_hw_codec_prior()` + `euq_planner_build_{inkling,qwen4}()` automatically select `M3U-PEAK` (all-4-bit `EUQ-4`/`H4`, `sub4_layers=0`) on `EUQ_HW_APPLE_METAL`, `LoopMix` / `EUQ-12G` on `EUQ_HW_CUDA_AMPERE_HOPPER`, and `EUQ-NVFP4+` (`4.50 bpw`, prefill/batch) / `EUQ-4` (`4.25 bpw`, B=1 decode) on `EUQ_HW_CUDA_BLACKWELL`.
- `euq_knapsack_allocate()` solves the exact lower convex-hull multiple-choice knapsack with residual refinement and `visits_per_tok` weighting.

---

## Track Q3: Register-Resident Sub-3-bpw Lattice / Vector Quantization (`EUQ-E8` / `EUQ-Trellis2D`)

**Goal:** Close the `2–3 bpw` quality gap to `QTIP` / `QuIP#` (`+1.5–2.5 dB` SQNR over scalar `Q25H`) while preserving **zero shared-memory LUT pressure** and high GPU decode bandwidth.

- **Key Constraint:** Full `256`-entry `E8P` lookup tables spill into shared memory / L1 cache on high-occupancy decode warps, causing bank conflicts on AGX and register pressure on SM86.
- **Co-Designed Solution:**
  1. **2D / 4D Sign-Symmetry Structured Codebooks (`EUQ-D4` / `EUQ-2D-Lattice`)**: 2D Voronoi rings (`5 bits / 2 weights = 2.5 bpw`, `32` points = `8` base radii × `4` quadrant sign flips) or `D4` checkerboard lattice (`8 bits / 4 weights = 2.0 bpw` + sign/norm bits = `2.5–3.0 bpw`), decodable purely via **in-register arithmetic / `prmt.b32` / AGX bit-extract** with zero LDS/threadgroup LUT.
  2. **2-Step Bit-Shift Trellis (`QTIP`-lite)**: 8-bit shift-register state decoded by a 4-instruction ALU hash (`x ^= x >> 3; x *= C`) with zero table reads on both CUDA and Metal 4.1.
  3. **Formal Lean `v4.37.1` Certification**: extend `EurekaQuant.QuantBit` with bijective lattice pack/unpack and sign-symmetry proofs before landing any kernel.

---

## Track Q4: Unified `EUQ-KV` Hadamard-Rotated `K8V4` / `K4V4` + Minsky Paged-SWA-CoW

**Goal:** Unify long-context KV compression (`K8V4`: `416 B/head`, `-59.4%` vs F16) with Minsky Register Runtime's 64-slot Paged-SWA-CoW rollback (`98.44%` memory savings, `0.17 us` rollback).

- Extend `QuantBit.lean`'s `k8v4_asymmetric_stride` theorem to **`K4V4`** (`144 B` K + `144 B` V = `288 B/head`, `-71.9%` vs F16) with per-page Hadamard-256 rotation and sink-token FP16 protection (`first 4 tokens` + `recent SWA tail` unquantized).
- Zero-copy page descriptors compatible with `.eukc v1` `16 KiB` pages so speculative tree branches (DSpark Tree-5/Tree-8) and multi-agent Minsky frames share immutable rotated KV pages with `O(1)` copy-on-write forks.

---

## Track Q5: Runtime Ecosystem Plugins & Next-Generation Matrix Engines (Bucket 2)

**Goal:** Pair our Bucket 1 zero-PR drop-in exporter (`tools/euq_convert.py --rotation none`) with small, high-leverage runtime plugins for full Hadamard `W4A4` and `EUQ-4`/`EUQ-3` acceleration across external serving stacks.

- **NVIDIA Blackwell (`SM100` B200 / `SM120a` RTX PRO 6000) & `vLLM` / `SGLang` / `TensorRT-LLM`:**
  - Fuse a ~30-line online `Block-FWHT-16` + diagonal `chan_scale` epilogue into `scaled_fp4_quant` to enable full `--rotation hadamard16` `EUQ-NVFP4+` `W4A4` on native `OMMA.SF` and `tcgen05` `128×64×32` TMEM MMA.
  - Ship a standalone Marlin-style custom PyTorch op plugin for `EUQ-4` (`4.25 bpw`) and `EUQ-3` (`3.25 bpw`) / `EUQ-12G`.
- **`llama.cpp` (`GGML_TYPE_EUQ4`):**
  - Add a native `GGML_TYPE_EUQ4` block type carrying `EUQ-4` split planes and FWHT-64 activation rotation alongside our existing SmoothQuant pre-folded safetensors path.
- **Apple M3 Ultra / M4 / M5 (Metal 4.1 `mpp::tensor_ops::matmul2d`):**
  - Extend our verified `17.4–19.0 TFLOP/s` Metal 4.1 MPP cooperative tensor path to fuse on-the-fly `kEuqLm4H` / `W4A8` dequant directly inside `MTL4ComputeCommandEncoder` pipelines for `M >= 8` verify, DiT video generation, and Vision `EUQ-MM4` bulk GEMM.
