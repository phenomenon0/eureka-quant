# EUQ v2: `EUQ-iMix`, `EUQ-NVFP4+`, and Hardware-Adaptive Planning

Technical design, head-to-head synthetic & real-weight benchmarks, and end-to-end 24-layer
`Inkling-2-Mini` prose/logit receipts for branch `feat/euq-v2-imatrix`.

---

## 1. Algorithmic Overview

`EUQ v2` introduces three composable components in pure C11 (`include/euq_imix.h`, `src/euq_imix.c`,
`include/euq_planner.h`, `src/euq_planner.c`) with **zero `.eukc v1` wire-format changes** — offline
repacking preserves the existing `.eukc v1` decode format with no additional online transform
(Blackwell online `FWHT` `W4A4` serving latency remains unmeasured — see Section 5):

1. **`EUQ-NVFP4+` (`4.50 bpw`, Blackwell `OMMA.SF` / `FP4 E2M1 + UE4M3FN` wire-compatible):**
   - Computes per-input-channel activation RMS $d_j = \sqrt{\mathbb{E}[x_j^2]}$ from calibration
     activations (`euq_imix_compute_act_rms` or compact `EIMX v1` file).
   - Searches SmoothQuant diagonal scaling
     $s_j = \mathrm{clip}((d_j / \mathrm{median}(d))^\alpha, s_{\min}, s_{\max})$ in
     `euq_imix_channel_scales()` (and $d_j / \mathrm{rms}(d)$ in `euq_inkling_repack`'s opt-in
     `--imix-alpha` norm absorption) across $\alpha \in \{0.00, 0.15, 0.30, 0.50, 0.65, 0.80, 1.00\}$
     (gated by statistical anisotropy $\mathrm{CV}(d_j^2) \ge 0.35$ to suppress diagonal scaling on
     low-anisotropy layers), using either exact output MSE (`W4A16`) or deterministic
     quantized activation probes (`W4A4`).
   - Applies Block-FWHT-64 with Rademacher signs ($\sigma_j \in \{\pm 1\}$) to disperse residual
     outliers before `FP4 E2M1` quantization.
   - Replaces stock RTN (`s = amax / 6`) and exact published `NVFP4 4/6` (`A / 1536`, 2-candidate `{4, 6}`)
     with a **heuristic deduplicated `UE4M3FN` tick search** around preserved `amax/6` and `amax/4`
     anchors across neighboring representable `FP8 E4M3FN` scale ticks for each 16-element micro-block.
   - Refines rotated codes via **Weighted Hadamard Coordinate Descent (`iMix-CD`)**: inside each
     $B$-element FWHT block, Rademacher signs satisfy $\sigma_j^2 = 1$, so they cancel identically in
     the weighted output objective
     $$\mathcal{L}(q) = \sum_{j=0}^{B-1} u_j \left(W_B (w_{\text{rot}} - q)\right)_j^2, \qquad u_j = d_j^2 / s_j^2.$$
     Because $W_B$ is orthonormal with $|W_{k,j}| = 1/\sqrt{B}$, the diagonal curvature
     $c_k = \frac{1}{B}\sum_j u_j = \bar{u}$ is constant across all $k$, giving an exact closed-form
     coordinate update $q_k^\star = \mathrm{quant}\!\left(q_k + \frac{1}{\bar{u}} \langle u \odot e_s, W_B[k]\rangle\right)$
     with monotone descent acceptance in 2–3 sweeps.

2. **`EUQ-iMix` Drop-In `.eukc v1` Packers (`LM4 4.25 bpw`, `H4 4.25 bpw`, `Q3H 3.25 bpw`, `Q25H 2.75 bpw`):**
   - Applies the same `iMix` channel scaling + Block-FWHT-{64,128} + `iMix-CD` (including pair-zone
     joint `INNER`/`OUTER` coordinate descent for `Q25H`), then emits bit-exact `.eukc v1` split planes.
   - Unchanged `euq_llm_gemv_q8`, CUDA `sm_86` `prmt.b32`/`IMMA`, and Metal 4.1 `SGMM` kernels execute
     the same `.eukc v1` byte layout without an extra online transform (single-run Inkling v2.1 plain
     throughput `171.1` vs `172.9 tok/s`, `-1.06%`, within single-run variance; paired timing
     equivalence unmeasured).
   - Integrated directly into `euq_inkling_repack` via `--imatrix <file.eimx> [--imix-cd N] [--imix-alpha F]`
     (with optional exact algebraic SmoothQuant absorption into `F32` RMSNorm weights + verbatim small
     projections, and ridge-regularized $u_{\text{reg}} = \min(u_{\text{eff}}, 16\bar{u}) + 0.25\bar{u}$
     for out-of-distribution generalization).

3. **Hardware-Adaptive Planner & Convex-Hull Knapsack Allocator (`include/euq_planner.h`):**
   - Encodes real-silicon codec priors across targets:
     - `EUQ_HW_APPLE_METAL` (`M3U-PEAK`): avoids sub-4-bit AGX ALU cliff (`Q3H`/`Q25H` flagged
       `recommended=0`), selects all-4-bit `LM4`/`H4` (`4.25 bpw`, `sub4_layers=0`).
     - `EUQ_HW_CUDA_AMPERE_HOPPER` (`LoopMix`): uses CUDA shifts/masks/`prmt.b32` + `dp4a` for
       mixed `LM4`/`H4`/`Q3H`/`Q25H` (`3.94 bpw`, `sub4_layers=20`).
     - `EUQ_HW_CUDA_BLACKWELL`: selects `EUQ-NVFP4+` (`4.50 bpw`) for `M >= 4` prefill/batch
       `OMMA.SF` / `tcgen05` and `EUQ-iMix-LM4` (`4.25 bpw`) for `B=1` bandwidth-bound decode.
   - `euq_knapsack_allocate`: convex-hull greedy marginal-gain-per-byte heuristic plus
     residual-budget refinement (not a globally optimal discrete IP solver), weighting looped-core
     layers by `visits_per_tok` and failing closed on infeasible budgets or non-finite inputs.

---

## 2. Benchmark A — Head-to-Head Synthetic LLM Regimes (Held-Out `X_eval`)

All matrices are $N=256, K=512$, calibrated on $M_{\text{cal}}=64$ samples and evaluated on a
**strictly disjoint** held-out $M_{\text{eval}}=64$ batch (`tests/test_euq_imix.c`, GCC `-O2 -Werror`
& Clang-21 ASan+UBSan, `62/62 PASS`, post-P0.5 exact `256`-bound `NVFP4 4/6` & post-P0.6 anchor-preserved `EUQ-NVFP4+`).

### A1: Heavy-Tailed LLM Outliers (`2%` channels at `65x–150x` + Student-t)

| Method | bpw | W4A16 SQNR | W4A16 Cos | W4A16 RelErr | W4A4 SQNR | W4A4 Cos | $\alpha$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock RTN `NVFP4` | 4.50 | 20.42 dB | 0.99546 | 0.0952 | 19.57 dB | 0.99450 | 0.00 |
| Published `NVFP4 4/6` (256-bound) | 4.50 | 21.25 dB | 0.99627 | 0.0866 | 20.40 dB | 0.99547 | 0.00 |
| **`EUQ-NVFP4+`** | **4.50** | **40.20 dB** | **0.99995** | **0.0098** | **33.33 dB** | **0.99978** | 0.50 |
| Plain `EUQ-LM4` | 4.25 | 21.44 dB | 0.99641 | 0.0847 | n/a (A16) | n/a | 0.00 |
| **`EUQ-iMix-LM4`** | **4.25** | **39.90 dB** | **0.99995** | **0.0101** | n/a (A16) | n/a | 0.30 |
| **`EUQ-iMix-Q3H`** | **3.25** | **33.80 dB** | **0.99979** | **0.0204** | n/a (A16) | n/a | 0.30 |

### A2: Extreme Outliers (`1%` channels at `200x` spikes)

| Method | bpw | W4A16 SQNR | W4A16 Cos | W4A16 RelErr | W4A4 SQNR | W4A4 Cos | $\alpha$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock RTN `NVFP4` | 4.50 | 20.59 dB | 0.99564 | 0.0934 | 19.84 dB | 0.99484 | 0.00 |
| Published `NVFP4 4/6` (256-bound) | 4.50 | 21.15 dB | 0.99616 | 0.0876 | 20.57 dB | 0.99562 | 0.00 |
| **`EUQ-NVFP4+`** | **4.50** | **42.61 dB** | **0.99997** | **0.0074** | **34.81 dB** | **0.99986** | 0.50 |
| Plain `EUQ-LM4` | 4.25 | 21.64 dB | 0.99657 | 0.0828 | n/a (A16) | n/a | 0.00 |
| **`EUQ-iMix-LM4`** | **4.25** | **41.94 dB** | **0.99997** | **0.0080** | n/a (A16) | n/a | 0.30 |
| **`EUQ-iMix-Q3H`** | **3.25** | **35.67 dB** | **0.99986** | **0.0165** | n/a (A16) | n/a | 0.30 |

### A3: Moderate Correlated LLM (`5%` channels at `6x–15x` + rank-8 factor correlation)

| Method | bpw | W4A16 SQNR | W4A16 Cos | W4A16 RelErr | W4A4 SQNR | W4A4 Cos | $\alpha$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock RTN `NVFP4` | 4.50 | 20.53 dB | 0.99556 | 0.0941 | 17.74 dB | 0.99158 | 0.00 |
| Published `NVFP4 4/6` (256-bound) | 4.50 | 21.29 dB | 0.99628 | 0.0862 | 18.11 dB | 0.99228 | 0.00 |
| **`EUQ-NVFP4+`** | **4.50** | **28.18 dB** | **0.99924** | **0.0390** | **23.92 dB** | **0.99798** | 0.50 |
| Plain `EUQ-LM4` | 4.25 | 21.35 dB | 0.99633 | 0.0856 | n/a (A16) | n/a | 0.00 |
| **`EUQ-iMix-LM4`** | **4.25** | **27.90 dB** | **0.99919** | **0.0403** | n/a (A16) | n/a | 0.30 |
| **`EUQ-iMix-Q3H`** | **3.25** | **21.60 dB** | **0.99653** | **0.0832** | n/a (A16) | n/a | 0.30 |

### A4: Pure i.i.d. Gaussian Baseline (`0` outliers) & Multi-Layer Knapsack (`3.80 bpw` budget)

| Method | bpw | W4A16 SQNR | W4A16 Cos | W4A16 RelErr | W4A4 SQNR | W4A4 Cos | $\alpha$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock RTN `NVFP4` | 4.50 | 20.48 dB | 0.99552 | 0.0946 | 17.46 dB | 0.99103 | 0.00 |
| Published `NVFP4 4/6` (256-bound) | 4.50 | 21.23 dB | 0.99623 | 0.0868 | 18.19 dB | 0.99243 | 0.00 |
| **`EUQ-NVFP4+`** | **4.50** | **21.83 dB** | **0.99672** | **0.0810** | **18.80 dB** | **0.99338** | 0.00 |
| Plain `EUQ-LM4` | 4.25 | 21.59 dB | 0.99653 | 0.0832 | n/a (A16) | n/a | 0.00 |
| **`EUQ-iMix-LM4`** | **4.25** | **21.70 dB** | **0.99662** | **0.0822** | n/a (A16) | n/a | 0.00 |
| `EUQ-iMix-Q3H` | 3.25 | 15.32 dB | 0.98522 | 0.1713 | n/a (A16) | n/a | 0.00 |

- **Multi-Layer Heterogeneous Knapsack (`3.80 bpw` budget -> `3.79 bpw` achieved):**
  `35.74 dB` aggregate W4A16 SQNR vs Stock RTN `NVFP4 (4.50)` `20.33 dB` (`+15.41 dB` at `-15.8%`
  fewer bits), `NVFP4 4/6 (4.50)` `21.15 dB`, Uniform `iMix-Q3H (3.25)` `33.01 dB`, and Uniform `iMix-LM4 (4.25)` `39.36 dB`.

---

## 3. Benchmark B — Real `Inkling-2-Mini` Weight Matrices (Prelude / 3× Core / Coda)

Evaluated on real weight slices extracted directly from `Inkling-2-Mini-SQ-20.strata`
(`EUQ_REAL_STRATA_PATH=<path> test_euq_imix`). Because `Inkling-2-Mini-SQ-20.strata` stores
Attention projections in `BF16` and Coda MoE `L20..L23` in `MX8` (FP8), whereas Core MoE
`L0..L19` experts are **already pre-quantized in `SF4` (`NVFP4`)**, we report the 9 true
high-precision `BF16/MX8` matrices separately from pre-quantized `SF4` (`L6 Core MoE gu`) for full
scientific honesty.

### Visit-Weighted Aggregate (9 Real `BF16` Attn + `MX8` Coda MoE Matrices)

| Activation Regime | Metric | Stock RTN `NVFP4` (4.50) | `NVFP4 4/6` (4.50) | **`EUQ-NVFP4+` (4.50)** | Plain `LM4` (4.25) | **`EUQ-iMix-LM4` (4.25)** | `iMix-Q3H` (3.25) | Knapsack `3.79 / 3.99 bpw` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Heavy-Tailed (`65x–150x`)** | W4A16 SQNR | 20.62 dB | 21.27 dB | **39.75 dB** | 21.65 dB | **39.35 dB** | 33.08 dB | 35.69 / 36.94 dB |
| **Heavy-Tailed (`65x–150x`)** | W4A4 SQNR | 19.68 dB | 20.36 dB | **32.96 dB** | n/a | n/a | n/a | n/a |
| **Pure Gaussian (`0` outliers)** | W4A16 SQNR | 20.48 dB | 21.27 dB | **21.81 dB** | 21.58 dB | **21.62 dB** | 15.35 dB | 17.94 / 19.17 dB |
| **Pure Gaussian (`0` outliers)** | W4A4 SQNR | 17.49 dB | 18.27 dB | **18.87 dB** | n/a | n/a | n/a | n/a |

- **Honest Note on Pre-Quantized `SF4` (`NVFP4`) Source Weights (`L6 Core MoE gu`):**
  On Gaussian activations, re-quantizing already-`SF4` weights with unrotated `RTN NVFP4` hits
  `31.12 dB` (a near-identity format tautology, whereas FWHT rotates off the original grid to
  `21.83 dB`). Under heavy-tailed outlier activations, `EUQ-NVFP4+` (`39.41 dB` W4A16 / `32.67 dB`
  W4A4) and `EUQ-iMix-LM4` (`38.81 dB`) still beat `RTN` (`30.97 / 25.05 dB`) and `4/6`
  (`29.85 / 25.17 dB`) by `+8 dB`.

---

## 4. Real 24-Layer End-to-End `Inkling-2-Mini` Prose & KL Receipts (RTX 3090)

We collected a real 788-token activation `imatrix` (`EIMX v1`) across 8 calibration passages
**strictly disjoint** from the 5 prose prompts and 64-position KL probe (`rt.exact_mode = 1` on
`Inkling-2-Mini-SQ-20.strata`). Measured real `Inkling-2-Mini` activation anisotropy:
- Attention inputs (`L0..L23`): $\mathrm{CV}(d^2) = 2.90\text{–}6.66$, $\max/\text{rms} = 10.1\times\text{–}15.2\times$.
- MoE Gate+Up inputs: $\mathrm{CV}(d^2) = 0.39\text{–}1.40$, $\max/\text{rms} = 2.8\times\text{–}6.1\times$.
- Unembed input: $\mathrm{CV}(d^2) = 2.15$, $\max/\text{rms} = 8.9\times$.
- MoE Down inputs (post-SiTU): $\mathrm{CV}(d^2) = 0.20\text{–}0.47$, $\max/\text{rms} = 1.8\times\text{–}3.4\times$.

### Historical v2.0 Ablation (`192`-tok, 2-Prompt Concatenated `64`-pos Probe, Identical `12.48 GiB` / `3.94 bpw`)

*Superseded by the post-audit v2.1 balanced 5-prompt `160`-position KL + `512`-token subprocess-executed `6/6` Python test + exclusive PID VRAM receipts in [`docs/PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md); retained below strictly as the historical ablation that selected `--imix-alpha 0.0 --imix-cd 2` over raw unregularized CD and `--imix-alpha 0.50`.*

| Model (Historical v2.0 Ablation) | Size (GiB) | Coherent | Tasks | Plain B=1 (tok/s) | Tree-5 (tok/s) | 64-pos Mean KL | 64-pos Top-1 | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `SQ-20` (Baseline) | 18.02 | 5/5 | 5/5 | 96.8 | 113.2 | 0.00000 | 100.00% (64/64) | Reference |
| `EUQ-LoopMix-QUALITY` | 12.61 | 5/5 | 5/5 | 146.0 | 154.6 | 0.33317 | 82.81% (53/64) | Uncalibrated (`3.96 bpw`) |
| `EUQ-LoopMix-BALANCED` | 12.48 | 5/5 | 5/5 | 147.5 | 163.7 | 0.26762 | 89.06% (57/64) | Uncalibrated (`3.94 bpw`) |
| `EUQ-LoopMix-TURBO` | 10.86 | 5/5 | 5/5 | 153.7 | 166.0 | 0.42684 | 79.69% (51/64) | Uncalibrated (`3.41 bpw`) |
| **`EUQ-iMix-BALANCED` (default, ridge CD)** | **12.48** | **5/5** | **5/5** | **144.2** | **154.2** | **0.25622** | **89.06% (57/64)** | `--imix-alpha 0.0 --imix-cd 2` (`-4.3%` KL vs `BALANCED`, `-23.1%` vs `QUALITY`) |
| *Ablation: raw unregularized CD* | 12.48 | 5/5 | 5/5 | 144.0 | 155.4 | 0.26288 | 85.94% (55/64) | Raw $u=d^2$ (`225:1` spikes hurt Top-1) |
| *Ablation: SmoothQuant `--imix-alpha 0.50`* | 12.48 | 5/5 | 5/5 | 144.7 | 157.8 | 0.29488 | 85.94% (55/64) | Higher cos (`0.9896`), but `FP16` router copy `rw_f16` perturbed `p99_KL` |

Current v2.1 verbatim 5-prompt `512`-token prose outputs, subprocess-executed `6/6` Python tests + strict `108 loaves` math checks on both `plain_b1` and `dspark_tree5`, balanced 5-prompt `160`-position KL/Top-1, and exclusive per-PID VRAM receipts live in [`docs/PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md).

---

## 5. Honest Trade-Offs & Limitations

1. **Why end-to-end `Inkling-2-Mini` KL gains are modest (`~2%–10%`) vs. `+18 dB` on raw `BF16` outlier matrices:**
   - First, `Inkling-2-Mini` already applies RHT + Block-FWHT-64/128 on every quantized matrix,
     which disperses $10\times\text{–}15\times$ real activation spikes before scalar quantization
     (unlike stock `NVFP4`, which lacks Hadamard rotation and suffers a `-18 dB` cliff).
   - Second, `Inkling-2-Mini-SQ-20.strata` stores its 2,560 MoE experts in `L0..L19` (`20 × 128`,
     out of `3,072` across all `24` layers) already pre-quantized in `SF4` (`NVFP4`), and its runtime narrows verbatim `F32` routers
     (`mlp.gate.weight`) and small attention projections (`ws`, `kd_proj`, `vd_proj`) to `FP16`
     fast copies (`L->rw_f16`). Absorbing aggressive SmoothQuant scales ($\alpha = 0.50$) into
     `mlp_norm` expands `FP16` router dynamic range by up to $4\times$, perturbing occasional
     top-8 MoE routing boundaries (`p99_KL` rose `2.32 -> 3.33` even while logit cosine improved
     `0.9874 -> 0.9896`). Accordingly, `euq_inkling_repack` defaults to `--imix-alpha 0.0`
     (ridge-regularized `iMix-CD` only, preserving bit-exact router/DSpark inputs) and exposes
     `--imix-alpha <F>` as an opt-in lever for full-precision `BF16`/`FP16` checkpoints.
2. **Blackwell `W4A4` Runtime Requirement:**
   - `EUQ-NVFP4+` emits exact `FP4 E2M1 + UE4M3FN` micro-blocks compatible with Blackwell
     `OMMA.SF` / `tcgen05`, but matching the `32.96–34.81 dB` `W4A4` SQNR in production requires an
     input-side online `Block-FWHT-16/64` + SmoothQuant activation transform prior to `OMMA.SF`
     (native Blackwell serving throughput unmeasured — Track Q5).
3. **Calibration Distribution Shift & Offline Pack Cost:**
   - Over-aggressive unregularized $u_j = d_j^2$ on small calibration sets can over-allocate
     resolution to BOS/sink spike channels (`L0..L5` unweighted SQNR dropped `-2.8 dB` without ridge
     regularization). Ridge damping ($u_{\text{reg}} = \min(u, 16\bar{u}) + 0.25\bar{u}$) + the
     $\mathrm{CV}(u) \ge 0.35$ gate eliminates Gaussian regression and caps worst-case unweighted
     drift.
   - Offline CPU packing with `--imix-cd 2` takes `~2.1–3.0 min` across all 24 layers × 128 experts
     on 16 CPU threads (`~1.5×` slower than uncalibrated repack) while keeping the identical `.eukc v1`
     decode format (no additional online transform).
