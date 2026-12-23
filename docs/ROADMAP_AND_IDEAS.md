# Eureka Quant — Research Roadmap & Engineering Ideas

This roadmap is grounded directly in our real-silicon receipts (RTX 3090 real Inkling-2-Mini weights, Apple M3 Ultra Metal 4.1, and NVIDIA H100/B200/SM120a) and an honest comparison against external SOTA (`llama.cpp imatrix IQ4_XS`, `QTIP`, `QuIP#`, `NVFP4`, and `MLX`).

---

## Honest Gap Analysis (Where We Win vs. Where We Have Headroom)

| Axis | Current `eureka-quant` Status | Gap vs. SOTA | Track Addressing It |
|---|---|---|---|
| **LLM 4-bit Decode Speed & Memory** | Strong: `187.9 tok/s` Tree-5 on RTX 3090 (`1.89×` vs `SQ-20`), `751 GB/s` `Q8_SPLIT` & `75.5`/`84.2` B=1 (`88.7`/`90.5` proj. Tree-5) on M3 Ultra (`3.3×` vs `SQ-20`) | Sub-4b (`Q3H`/`Q25H`) is ALU-bound on Apple AGX (`39–59 GB/s` raw vs `109+ GB/s` 4-bit) — already mitigated by all-4b `M3U-PEAK`, needs register-native lattice for `<3 bpw` | **Track Q2**, **Track Q3** |
| **LLM Calibration Quality (`KL` / `top1`)** | Weight-only FWHT + Lloyd-Max hits `90.62%` top-1 / `KL = 0.215` nats (`BALANCED`, `20.02 dB` SQNR) with zero calibration data | `llama.cpp imatrix` (`IQ4_XS` / `IQ3_M`) & `AWQ`/`GPTQ` exploit activation covariance `diag(H)` to reach `KL < 0.08–0.10` at the same bpw | **Track Q1 (`EUQ-iMix`)** |
| **Sub-3-bpw Perplexity / KL** | `TURBO` (`10.86 GiB`, `Q3H`+`Q25H`) degrades to `KL = 0.302` (`cos = 0.946`) due to scalar per-coordinate quantization | `QTIP` (trellis) & `QuIP#` (`E8P` lattice) pack 2–8 correlated coordinates jointly for `+1.5–2.5 dB` SQNR at `2–3 bpw` | **Track Q3 (`EUQ-E8`)** |
| **Long-Context KV + Speculative Rollback** | `K8V4` (`416 B/head`, `-59.4%` vs F16) and Minsky Paged-SWA-CoW (`98.44%` CoW savings) exist in separate lanes | Not yet fused into a single unified `.eukc`/KV codec with sub-4-bit `K4V4` rotated KV pages | **Track Q4 (`EUQ-KV`)** |
| **Next-Gen Tensor Hardware** | Blackwell `SM100`/`SM120a` `NVFP4`/`OMMA.SF`/`tcgen05` and Apple Metal 4.1 MPP verified at micro-kernel level | End-to-end `.eukc v1` GEMM/verify paths on Blackwell `tcgen05` + Apple M4/M5 MPP `W4A8`/`BF16` not yet auto-selected by planner | **Track Q5** |

---

## Track Q1 (`feat/euq-v2-imatrix` — Next Up): `EUQ-iMix` Activation-Weighted FWHT

**Goal:** Cut end-to-end logit KL divergence by **2×–3×** (target: Inkling-2-Mini `BALANCED` `KL: 0.215 -> <0.09` nats, `top1: 90.6% -> >95%`) with **ZERO `.eukc v1` format change and ZERO GPU decode kernel slowdown**.

- **Core Mathematical Idea:**
  1. Collect lightweight per-input-channel activation RMS `a_j = sqrt(E[x_j^2])` (standard `imatrix` diagonal Hessian proxy, `~128` calibration sequences, `< 2 min` on 1 GPU).
  2. Fold a bounded SmoothQuant-style diagonal scaling `D = diag(s_j)` (`s_j = clip(a_j^alpha, s_min, s_max)`) into the preceding LayerNorm/RMSNorm weight (exact algebraic absorption — zero extra runtime op!) and scale weight columns `W' = W * D^{-1}` **before** Block-FWHT-64/128.
  3. After rotation `W_rot = W' * H_B^T`, run **importance-weighted 1D Lloyd-Max scale search** (using rotated diagonal Hessian `h_rot = (1/B) * H_B * diag(a^2) * H_B^T` — note that FWHT equalizes diagonal variance across each block `B`, turning per-channel importance into exact per-block importance!).
  4. Optional **Block-Coordinate Quantization Residual Feedback** (lightweight 1-pass GPTQ/Cholesky-free block update within each `G=64` group) before packing into the exact same `EUQ_FMT_NF4_PRMT` (`LM4`) / `EUQ_FMT_Q3H` (`LM3`) / `EUQ_FMT_Q25H` planes.
- **Why Zero Runtime Cost:**
  - `D` absorbs into the upstream `RMSNorm` vector `w_norm <- w_norm * s` (already read once per layer); for MoE down-projections, `D` absorbs into the `SiTU`/`SwiGLU` up-projection scale or fused activation epilogue.
  - Existing CUDA `prmt.b32`, Metal 4.1 SGMM `kEuqLm4H`, Vulkan, and WebGPU kernels execute **unchanged at identical tok/s**!
- **Acceptance Gate (Verdict Gates v2):**
  - Paired on real Inkling-2-Mini weights (`SQ-20` baseline) and Qwen4-35B-A3B: `KL` reduced by `>= 2.0×`, `top1` strictly higher, `0` tok/s regression (`<= 1%` noise band), Lean `EuqCartridge` ABI untouched.

---

## Track Q2: Hardware-Adaptive Tier Planner & Knapsack Sensitivity Allocator (`EUQ-Dynamic`)

**Goal:** Replace static hand-authored `QUALITY`/`BALANCED`/`TURBO` rules with a hardware-aware, budget-constrained optimizer.

- **Hardware-Adaptive Format Selection:**
  - Our M3 Ultra v5 receipts proved a sharp architectural split: on **CUDA SM86+**, `Q3H` (`3.25 bpw`) and `Q25H` (`2.75 bpw`) win via 1-instruction `prmt.b32` + `dp4a`; on **Apple AGX (M3 Ultra)**, non-power-of-2 bit-unpack is ALU-bound (`39–59 GB/s`) while 4-bit `LM4`/`H4` + FP16 SGMM (`M3U-PEAK`) is **faster AND higher quality** (`75.46` vs `67.82 tok/s` B=1, `27.22` vs `30.54 ms` M=5 verify)!
  - Planner ingests per-backend empirical bandwidth/ALU cost curves from `effortless-eureka`'s `hardware_priors.py` (`SUBMISSION_OVERHEAD_US` + achieved `GB/s` per `euq_fmt_t`) so CUDA selects `LoopMix` (`LM4`+`Q3H`+`Q25H`), Apple Silicon selects `M3U-PEAK` (all-4b `LM4`/`H4` + SGMM), and Blackwell selects `NVFP4`/`OMMA.SF`.
- **Budget-Constrained Knapsack Sensitivity (`EUQ-Dynamic`):**
  - For each `(layer, role ∈ {qkv, o_proj, moe_gu, moe_dn, unembed})`, measure delta-KL `ΔKL(t, fmt)` and byte cost `ΔB(t, fmt)` (weighted by `visits_per_tok` for looped-core models!).
  - Solve the exact discrete multiple-choice knapsack problem minimizing `∑ ΔKL` subject to `∑ bytes <= B_target` (or `∑ time_us(backend) <= T_target`), automatically protecting high-leverage layers (`L0`, looped core attention/GU, final `L20..23`, cross-modal bridges) without manual tuning.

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
