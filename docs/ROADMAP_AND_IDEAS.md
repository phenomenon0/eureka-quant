# Eureka Quant — Research Roadmap & Engineering Ideas

This roadmap is grounded directly in our real-silicon receipts (RTX 3090 real Inkling-2-Mini weights, Apple M3 Ultra Metal 4.1, and NVIDIA H100/B200/SM120a) and an honest comparison against external SOTA (`llama.cpp imatrix IQ4_XS`, `QTIP`, `QuIP#`, `NVFP4`, and `MLX`).

---

## Honest Gap Analysis (Where We Win vs. Where We Have Headroom)

| Axis | Current `eureka-quant` Status | Gap vs. SOTA | Track Addressing It |
|---|---|---|---|
| **LLM 4-bit Decode Speed & Memory** | Strong: `187.9 tok/s` Tree-5 on RTX 3090 (`1.89×` vs `SQ-20`), `751 GB/s` `Q8_SPLIT` & `75.5`/`84.2` B=1 (`88.7`/`90.5` proj. Tree-5) on M3 Ultra (`3.3×` vs `SQ-20`) | Sub-4b (`Q3H`/`Q25H`) is ALU-bound on Apple AGX (`39–59 GB/s` raw vs `109+ GB/s` 4-bit) — already mitigated by all-4b `M3U-PEAK`, needs register-native lattice for `<3 bpw` | **Track Q2**, **Track Q3** |
| **LLM Calibration Quality (`KL` / `top1`)** | **Track Q1 implemented (`feat/euq-v2-imatrix`):** `EUQ-iMix` (`+18 dB` on real `BF16/MX8` outlier matrices, `EUQ-iMix-BALANCED` cuts end-to-end 64-pos KL `0.2676 -> 0.2562`, `89.06%` Top-1, `5/5` coherent prose) & `EUQ-NVFP4+` (`+18.5 dB` W4A16 / `+12.6 dB` W4A4 vs `NVFP4 4/6`) | Further KL cuts on already-FWHT+`SF4` MoE checkpoints require full-precision `BF16` source experts + router-exempt norm folding | **Track Q1 (`EUQ-iMix` — Implemented)** |
| **Hardware-Adaptive Bit Allocation** | **Track Q2 implemented (`feat/euq-v2-imatrix`):** `euq_planner.{h,c}` auto-selects `M3U-PEAK` (Apple Metal), `LoopMix` (CUDA Ampere/Hopper), `EUQ-NVFP4+` / `EUQ-iMix-LM4` (Blackwell) + Convex-Hull Multiple-Choice Knapsack (`3.79 bpw` -> `35.69 dB`, beats `NVFP4 4/6` `4.50 bpw` `21.27 dB`) | Wire live per-layer delta-KL profiler into `euq-cli` & `euq_inkling_repack` | **Track Q2 (`EUQ-Dynamic` — Implemented)** |
| **Sub-3-bpw Perplexity / KL** | `TURBO` (`10.86 GiB`, `Q3H`+`Q25H`) degrades to `KL = 0.302` (`cos = 0.946`) due to scalar per-coordinate quantization | `QTIP` (trellis) & `QuIP#` (`E8P` lattice) pack 2–8 correlated coordinates jointly for `+1.5–2.5 dB` SQNR at `2–3 bpw` | **Track Q3 (`EUQ-E8`)** |
| **Long-Context KV + Speculative Rollback** | `K8V4` (`416 B/head`, `-59.4%` vs F16) and Minsky Paged-SWA-CoW (`98.44%` CoW savings) exist in separate lanes | Not yet fused into a single unified `.eukc`/KV codec with sub-4-bit `K4V4` rotated KV pages | **Track Q4 (`EUQ-KV`)** |
| **Next-Gen Tensor Hardware** | Blackwell `SM100`/`SM120a` `NVFP4`/`OMMA.SF`/`tcgen05` and Apple Metal 4.1 MPP verified at micro-kernel level | End-to-end `.eukc v1` GEMM/verify paths on Blackwell `tcgen05` + Apple M4/M5 MPP `W4A8`/`BF16` not yet auto-selected by planner | **Track Q5** |

---

## Track Q1 (`feat/euq-v2-imatrix` — Implemented & Verified): `EUQ-iMix` & `EUQ-NVFP4+`

**Status:** Implemented in `include/euq_imix.h`, `src/euq_imix.c`, `src/euq_inkling_repack.c` (`--imatrix`, `--imix-cd`, `--imix-alpha`), and verified in `tests/test_euq_imix.c` (`55/55 PASS` across GCC `-Werror`, Clang-21 ASan+UBSan, macOS arm64 + Metal 4.1) and on real 24-layer `Inkling-2-Mini` RTX 3090 prose/KL runs. Full receipts in [`docs/EUQ_V2_IMIX_RESULTS.md`](EUQ_V2_IMIX_RESULTS.md) and [`docs/PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md).

- **Verified Gains:**
  - **Synthetic & Real `BF16/MX8` Matrices:** `EUQ-NVFP4+` (`4.50 bpw`) beats Stock RTN `NVFP4` and Published `NVFP4 4/6` across all regimes (`39.75 dB` vs `21.27 dB` W4A16; `32.96 dB` vs `20.36 dB` W4A4 on real `Inkling-2-Mini` outlier matrices; `21.81` vs `21.27 dB` W4A16 / `18.87` vs `18.27 dB` W4A4 on pure Gaussian). `EUQ-iMix-LM4` (`4.25 bpw`, drop-in `.eukc v1`) hits `39.35 dB` on outliers and `21.62 dB` on pure Gaussian with zero runtime overhead.
  - **Real 24-Layer `Inkling-2-Mini` End-to-End (RTX 3090):** `EUQ-iMix-BALANCED` (`12.48 GiB`, `3.94 bpw`, 0 kernel changes) reduces 64-pos mean KL to `0.25622` (`-4.3%` vs uncalibrated `BALANCED` `0.26762`, `-23.1%` vs larger `QUALITY` `0.33317`), matches best Top-1 (`89.06%`), and passes `5/5` prose coherence & task checks (`144.2 tok/s` B=1, `154.2 tok/s` Tree-5).
  - **Open Follow-Up (v2.1):** Applying SmoothQuant norm absorption on checkpoints whose MoE experts are full-precision `BF16` (rather than pre-quantized `SF4`) and keeping router weights in `F32` instead of narrowing to `FP16`.

---

## Track Q2 (`feat/euq-v2-imatrix` — Implemented & Verified): Hardware-Adaptive Tier Planner & Knapsack Allocator (`EUQ-Dynamic`)

**Status:** Implemented in `include/euq_planner.h` and `src/euq_planner.c`, verified in `tests/test_euq_imix.c` Suite 3 & Suite 4/5. Full receipts in [`docs/EUQ_V2_IMIX_RESULTS.md`](EUQ_V2_IMIX_RESULTS.md).

- **Hardware-Adaptive Format Selection:**
  - `euq_hw_codec_prior()` + `euq_planner_build_inkling()` / `euq_planner_build_qwen4()` automatically select `M3U-PEAK` (all-4-bit `LM4`/`H4`, `sub4_layers=0`, `4.25 bpw`) on `EUQ_HW_APPLE_METAL`, `LoopMix` (`sub4_layers=20`, `3.94 bpw`) on `EUQ_HW_CUDA_AMPERE_HOPPER`, and `EUQ-NVFP4+` (`4.50 bpw`, prefill/batch) / `EUQ-iMix-LM4` (`4.25 bpw`, B=1 decode) on `EUQ_HW_CUDA_BLACKWELL`.
- **Budget-Constrained Knapsack Sensitivity (`euq_knapsack_allocate`):**
  - Exact lower convex-hull marginal-gain-per-byte multiple-choice knapsack plus residual refinement, visit-weighted for looped-core models (`visits_per_tok`), strictly monotone across budgets (`3.25 -> 3.80 -> 4.00 -> 4.25 bpw`), fail-closed on infeasible budgets. On real `Inkling-2-Mini` `BF16/MX8` outlier matrices, `3.79 bpw` achieves `35.69 dB` (`+14.42 dB` over uniform `NVFP4 4/6` at `4.50 bpw`).

---

## Track Q3: Register-Resident Sub-3-bpw Lattice / Vector Quantization (`EUQ-E8` / `EUQ-Trellis2D`)

**Goal:** Close the `2–3 bpw` quality gap to `QTIP` / `QuIP#` (`+1.5–2.5 dB` SQNR over scalar `Q25H`) while preserving **zero shared-memory LUT pressure** and high GPU decode bandwidth.

- **Key Constraint:** Full `256`-entry `E8P` lookup tables spill into shared memory / L1 cache on high-occupancy decode warps, causing bank conflicts on AGX and register pressure on SM86.
- **Co-Designed Solution:**
  1. **2D / 4D Sign-Symmetry Structured Codebooks (`EUQ-D4` / `EUQ-2D-Lattice`)**: 2D Voronoi rings (`5 bits / 2 weights = 2.5 bpw`, `32` points = `8` base radii × `4` quadrant sign flips) or `D4` checkerboard lattice (`8 bits / 4 weights = 2.0 bpw` + sign/norm bits = `2.5–3.0 bpw`), decodable purely via **in-register arithmetic / `prmt.b32` / AGX bit-extract** with zero LDS/threadgroup LUT!
  2. **2-Step Bit-Shift Trellis (`QTIP`-lite)**: 8-bit shift-register state decoded by a 4-instruction ALU hash (`x ^= x >> 3; x *= C`) -> zero table reads on both CUDA and Metal 4.1!
  3. **Formal Lean 4.37.1 Certification**: extend `EurekaQuant.QuantBit` with bijective lattice pack/unpack and sign-symmetry proofs before landing any kernel.

---

## Track Q4: Unified `EUQ-KV` Hadamard-Rotated `K8V4` / `K4V4` + Minsky Paged-SWA-CoW

**Goal:** Unify long-context KV compression (`K8V4`: `416 B/head`, `-59.4%` vs F16) with Minsky Register Runtime's 64-slot Paged-SWA-CoW rollback (`98.44%` memory savings, `0.17 us` rollback).

- Extend `QuantBit.lean`'s `k8v4_asymmetric_stride` theorem to **`K4V4`** (`144 B` K + `144 B` V = `288 B/head`, `-71.9%` vs F16) with per-page Hadamard-256 rotation and sink-token FP16 protection (`first 4 tokens` + `recent SWA tail` unquantized).
- Zero-copy page descriptors compatible with `.eukc v1` `16 KiB` pages so speculative tree branches (DSpark Tree-5/Tree-8) and multi-agent Minsky frames share immutable rotated KV pages with `O(1)` copy-on-write forks.

---

## Track Q5: Next-Generation Matrix Engines (Blackwell `SM100`/`SM120a` + Apple M4/M5 Metal 4.1 MPP)

**Goal:** Bridge single-token bandwidth decode and multi-token verification (`M=5, 8, 16`) / DiT prefill on 2026+ hardware matrix units.

- **NVIDIA Blackwell (`SM100` B200 / `SM120a` RTX PRO 6000):**
  - Bind `.eukc v1` `EUQ_CB_FP4_E2M1` + `UE4M3FN` group-16 planes directly to native `OMMA.SF` (SM120a) and `tcgen05` `128×64×32` TMEM MMA (SM100) for `M >= 4` speculative verification and DiT `EUQ-SVD4` without runtime format conversion.
- **Apple M3 Ultra / M4 / M5 (Metal 4.1 `mpp::tensor_ops::matmul2d`):**
  - Extend our verified `17.4–19.0 TFLOP/s` Metal 4.1 MPP cooperative tensor path to fuse on-the-fly `kEuqLm4H` / `W4A8` dequant directly inside `MTL4ComputeCommandEncoder` pipelines for `M >= 8` verify, DiT video generation, and Vision `EUQ-MM4` bulk GEMM.
  - Pair with `effortless-eureka`'s `speculative_breakeven_ok()` planner gate (`alpha * t_decode > t_draft + t_verify`) to dynamically switch between `M=1`, `Tree-5`, and `Tree-8` per prompt regime.
