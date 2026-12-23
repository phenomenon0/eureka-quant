# Draft Announcement: Eureka Quant (`EUQ v2`) — Beating NVFP4 & Fitting 26B–55B MoEs on a 12 GB GPU

> **Status:** Internal draft only — do not publish externally until reviewed and approved. Every number below traces directly to verified receipts in [`docs/MULTI_MODEL_BF16_BENCHMARK.md`](MULTI_MODEL_BF16_BENCHMARK.md), [`docs/PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md), [`docs/BENCHMARK_LEDGER.md`](BENCHMARK_LEDGER.md), and our Lean `v4.37.1` proof suite in [`lean/`](../lean/).

---

## Part 1: Release Blog / GitHub Announcement Draft

### Smaller Weights, Faster Tokens, Less Drift

When you run an LLM for a single user, your GPU does almost no math relative to the data it moves. Generating one token requires streaming the active weights from memory into registers once per layer. A `48 GiB` `BF16` model read over an `800 GB/s` memory bus takes at least `60 ms` per token (`~16 tok/s`) before a single attention dot product executes. Shrink the active weights by `3.3x–4.0x` and the hardware floor drops to `15–18 ms` — provided the quantizer does not break the model's reasoning along the way.

Standard `4`-bit quantizers (`NVFP4` RTN and published `NVFP4 4/6`) fail on one concrete mechanism: real transformer layers contain outlier channels `20x–116x` taller than the rest of the vector (`44.6x` in `Gemma-4-26B-A4B-it`, `53.5x` in `Qwen3.5-4B`, `115.8x` in `Mistral-7B-Instruct-v0.3`). When one outlier stretches a 16-weight block's scale factor, the other 15 normal weights collapse onto the same coarse quantization bin.

**`eureka-quant` (`EUQ v2`)** is a zero-dependency C11 quantization library, multi-backend GPU kernel suite (CUDA, Apple Metal 4.1, Vulkan, WebGPU), and standalone **Lean `v4.37.1` formally verified proof core (`81/81` machine-checked theorems, `0` Mathlib, `0` sorry, `0` custom axioms)** built to close that gap.

### Three Formats, Two Shipping Tiers

Rather than shipping a confusing zoo of bit-widths, `eureka-quant` centers on **three public formats** packaged into **two shipping tiers** (`EUQ-12G`, `M3U-PEAK`, `BALANCED`, `TURBO`, and `QUALITY` are hardware planner presets that mix these three formats):

- **`EUQ-NVFP4+`** (`euq_nvfp4_plus`, `4.50 bpw`) — **Blackwell drop-in.** Wire-compatible with OCP `FP4 E2M1` + `g=16` `FP8 UE4M3FN` (`OMMA.SF` / `tcgen05`) for both `W4A16` decode and true `W4A4` prefill/batching.
- **`EUQ-4`** (`euq_imix_lm4` / 0-calib `euq_lm4`, `4.25 bpw`) — **Daily driver across all GPUs.** `5.6%` smaller than `NVFP4` and `~12%` smaller than `Q4_K_M`, delivering higher decode bandwidth on CUDA, Apple Metal, Vulkan, and WebGPU.
- **`EUQ-3`** (`euq_imix_q3h`, `3.25 bpw`) — **VRAM-tight CUDA MoE tier.** `27.8%` smaller than `NVFP4` using 1-instruction `prmt.b32` decode on CUDA. (On Apple Silicon, our planner automatically keeps all-4-bit `EUQ-4` via `M3U-PEAK` because Apple AGX lacks CUDA's `prmt.b32` + `dp4a` for sub-4-bit bit-unpack.)

These combine into **Two Shipping Tiers**:
1. **Tier 1 — Best Pound-for-Pound (`--tier p4p`):** `EUQ-NVFP4+` (`4.50 bpw`) on Blackwell or `EUQ-4` (`4.25 bpw`) everywhere else.
2. **Tier 2 — 12 GB Card Tier (`--tier 12gb` / `EUQ-12G`):** Keeps `100%` of attention and dense layers in `EUQ-4` (`4.25 bpw`) and compresses sparse MoE experts to `EUQ-3` (`3.25 bpw`), shrinking `48.07 GiB` `Gemma-4-26B-A4B-it` to **`10.85 GiB`** text-only (`11.92 GiB` full VLM) and `18.02 GiB` `Inkling-2-Mini` to **`10.86 GiB`**.

---

### How It Works: Blender, Smart Ticks, and VIP Spotlight

Three lightweight steps run offline during quantization (`< 2 min` for 26B parameters on 28 CPU cores) with zero extra bytes in the `.eukc v1` payload:

1. **The Blender (`Block-FWHT-16/64` Hadamard rotation):** Before quantizing, we multiply each 16- or 64-weight block by a fast orthogonal Walsh-Hadamard transform with deterministic `±1` signs. Just as a blender turns one sharp ice cube into a smooth mixture, FWHT spreads a `116x` outlier spike evenly across the block so every 4-bit bin does useful work. Because `H^2 = B * I` (proved in `EurekaQuant.Hadamard`), rotating both weights and activations preserves every dot product identically. *Where the analogy ends:* unlike a physical blender, FWHT is strictly invertible; in `W4A4` mode the GPU must apply the same 16-wide FWHT to activations on the fly before the tensor-core multiply.
2. **Smart Ticks (Exact `UE4M3FN` micro-scale search):** Stock `NVFP4` fixes each 16-weight block scale to `absmax / 6`, and published `NVFP4 4/6` checks only two candidates (`4` and `6`). `EUQ-NVFP4+` searches the exact neighboring hardware-representable `FP8 UE4M3FN` scale ticks for every block and picks the tick with lowest weighted output error — identical `4.50 bpw` wire layout, zero extra metadata.
3. **The VIP Spotlight (`EUQ-iMix` diagonal scaling + weighted Hadamard CD):** A `32,768`-token calibration pass records per-channel activation energy `E[x_j^2]`. SmoothQuant scaling folds high-energy channels cleanly before rotation (gated by `CV(d^2) >= 0.35` so Gaussian layers never overfit), and 2–3 sweeps of closed-form ridge-regularized weighted Hadamard coordinate descent (`iMix-CD`) spend quantization precision where activation energy actually lives. *Where the analogy ends:* small calibration sets can over-weight BOS/sink channels if unregularized, which is why `EUQ-iMix` applies explicit ridge damping.

---

### Headline Results: Flagship Models First

We tested `EUQ v2` head-to-head against raw `BF16`, Stock `NVFP4-RTN`, and Published `NVFP4-4/6` on **five model families** across disjoint WikiText-2 train/test splits (`285k–325k` test tokens), `160`-position logit KL/Top-1 probes, and **`220` verbatim greedy prose generations** (`100%` `170/170` coherent with `0` garbage characters and `0` repetition loops across all four instruct models).

#### 1. Flagship `google/gemma-4-26B-A4B-it` (`48.07 GiB` Raw BF16 -> `10.85–15.29 GiB`)

| Method (Tier) | Quant bpw | Text-Only / VLM GiB | Mean KL vs BF16 | p99 KL | Top-1 (160) | wSQNR (dB) | Coherent |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NVFP4-RTN` (Baseline) | `4.50` | `14.22` / `15.29` | `0.04167` | `0.47865` | `94.38%` | `20.46` | `5/5` |
| `NVFP4-4/6` (Published) | `4.50` | `14.22` / `15.29` | `0.04785` | `0.90040` | `93.75%` | `21.22` | `5/5` |
| **`EUQ-NVFP4+` (Tier 1)** | `4.50` | `14.22` / `15.29` | **`0.03167`** (`-34%`) | **`0.35339`** (`-61%`) | **`97.50%`** | **`22.97`** | **`5/5`** |
| **`EUQ-4` (Tier 1, `-5.6%` bits)** | `4.25` | `13.51` / `14.58` | **`0.03071`** (`-36%`) | `0.58823` | `95.62%` | **`22.86`** | **`5/5`** |
| **`EUQ-12G` (Tier 2 — 12 GB Card)** | `3.32` | **`10.85`** / **`11.92`** | `0.05169` (`2.0x` < `EUQ-3`) | `0.72766` | **`95.62%`** | `17.02` | **`5/5`** |

At **`10.85 GiB` text-only** (`11.92 GiB` full VLM), `EUQ-12G` beats `15.29 GiB` `NVFP4-RTN` (`94.38%`) and `NVFP4-4/6` (`93.75%`) on Top-1 agreement (`95.62%`) while freeing `3.37–4.44 GiB` of VRAM.

#### 2. Flagship `Inkling-2-Mini` (~55B Looped MoE, Real-Silicon Native `.eukc v1`)

- **RTX 3090 (real weights, 5/5 coherent & 5/5 task checks across all 6 tiers):**
  - **Tier 1 (`EUQ-iMix-BALANCED`, `12.48 GiB`, `3.94 bpw`):** `144.2 tok/s` B=1 / `154.2 tok/s` Tree-5 (`1.49x` vs `SQ-20` `96.8 tok/s`), `64`-pos KL `0.25622`, Top-1 `89.06%`.
  - **Tier 2 — 12 GB Card (`EUQ-iMix-TURBO`, `10.86 GiB`, `3.41 bpw`):** **`156.7 tok/s` B=1 (`1.62x` vs `SQ-20`) / `180.8 tok/s` Tree-5** (up to `245.2 tok/s` math), cutting KL by `18.7%` vs uncalibrated `TURBO` (`0.42684 -> 0.34686`) and lifting Top-1 by `+7.81 pp` (`79.69% -> 87.50%` — beating the `1.75 GiB`-larger uncalibrated `QUALITY` tier at `82.81%`).
- **Apple M3 Ultra Metal 4.1 (`M3U-PEAK` all-4-bit `EUQ-4` preset):** `75.46` wall / `84.17` GPU tok/s B=1 and `27.22 ms` M=5 verify (`88.7` wall / `90.5` GPU projected Tree-5 tok/s at `alpha = 2.54` — `3.3x` faster than upstream `SQ-20` `27.03 tok/s`), alongside `715–751 GB/s` `Q8_SPLIT` micro-kernel bandwidth (`89–94%` of M3 Ultra's `800 GB/s` peak).

#### 3. Raw-BF16 Dense, MoE & Hybrid Validation (`W4A16` + True `W4A4`)

| Model (Outliers) | Regime | `BF16` PPL | `NVFP4-RTN` (`4.50`) | `NVFP4-4/6` (`4.50`) | **`EUQ-NVFP4+` (`4.50`)** | **`EUQ-4` (`4.25`)** | `EUQ-3` (`3.25`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Mistral-7B-v0.3`** (`115.8x`) | W4A16 | `7.5772` | `8.0001` (`+0.423`) | `7.9621` (`+0.385`) | **`7.6727`** (`+0.096`, `4.0x` less) | **`7.6555`** (`+0.078`, **`4.9x` less**) | `8.0253` (`+0.448`) |
| **`Mistral-7B-v0.3`** (`115.8x`) | **W4A4** | `7.5772` | `8.1405` (`+0.563`) | `8.0834` (`+0.506`) | **`7.7597`** (`+0.183`, beats W4A16 `4/6`!) | — | — |
| **`OLMoE-1B-7B`** (`20.8x`) | W4A16 | `9.9465` | `10.4381` (`+0.492`) | `10.3304` (`+0.384`) | **`10.1934`** (`+0.247`, `-36%`) | **`10.1974`** (`+0.251`, best KL `0.011`) | `11.2482` (`+1.302`) |
| **`OLMoE-1B-7B`** (`20.8x`) | **W4A4** | `9.9465` | `10.8081` (`+0.862`) | `10.6436` (`+0.697`) | **`10.4424`** (`+0.496`, `-42%` KL) | — | — |
| **`Qwen3.5-4B`** (`53.5x`) | W4A16 | `11.9308` | `12.6342` (`+0.703`) | `12.2187` (`+0.288`) | **`12.2163`** (`+0.286`, `-29%` KL) | `12.2530` (`+0.322`, `-16%` KL) | `13.9110` (`+1.980`) |
| **`Qwen3.5-4B`** (`53.5x`) | **W4A4** | `11.9308` | `13.2094` (`+1.279`) | `12.7028` (`+0.772`) | **`12.5843`** (`+0.654`, beats W4A16 RTN!) | — | — |

**Not Just Perplexity — A Real Arithmetic Rescue:** On `Mistral-7B` Prompt 4 (multi-step bakery word problem: `160` loaves, sell `3/8`, bake `44`, sell `25%`), raw `BF16` computes `60 -> 100 -> 144 -> 36` cleanly. **All three uncalibrated 4-bit baselines fail:** `NVFP4-RTN` computes `160 * 3/8 = 50` and `160 + 44 = 204`; `NVFP4-4/6` drops the morning subtraction (`160 + 44 = 204`); uncalibrated `EUQ-LM4` computes `160 * 3/8 = 45`. **`EUQ-NVFP4+`, `EUQ-4`, and even 3.25-bit `EUQ-3` all compute `60 -> 100 -> 144 -> 36` cleanly.**

---

### How It's Built & Runtime Compatibility

We split ecosystem integration cleanly into what works **today with zero upstream PRs (Bucket 1)** and what enables the remaining Hadamard/`EUQ-4`/`EUQ-3` gains via small runtime plugins **(Bucket 2)**:

| Runtime | Bucket 1 — Zero-PR Drop-In (Works Today) | Bucket 2 — Plugin / Upstream PR Roadmap |
|---|---|---|
| **`eureka-engine`** | **Native `.eukc v1` zero-copy `mmap` today** for `EUQ-4`, `EUQ-3`, `EUQ-12G`, `M3U-PEAK`, `EUQ-LoopMix` across CUDA SM75–120a, Apple Metal 3/4.1, Vulkan SPIR-V, and WebGPU WGSL. | Wire Blackwell `SM100` `tcgen05` / `SM120a` `OMMA.SF` online `Block-FWHT-16` epilogue for full `EUQ-NVFP4+` `W4A4`. |
| **`vLLM` / `SGLang` / `TensorRT-LLM`** | **`tools/euq_convert.py --tier p4p --format nvfp4-plus --rotation none`** writes standard `compressed-tensors` `nvfp4-pack-quantized` safetensors (`weight_packed` E2M1, `weight_scale` UE4M3FN, `weight_global_scale = 1/gs`) with our exact 16-tick scale search + auto Model Card. | Add a ~30-line online `Block-FWHT-16` + diagonal scaling epilogue inside `scaled_fp4_quant` for full `--rotation hadamard16` `EUQ-NVFP4+`, or a Marlin-style custom PyTorch op for `EUQ-4`/`EUQ-3`. |
| **`llama.cpp`** | SmoothQuant pre-folded `BF16` safetensors feed directly into existing `imatrix` GGUF conversion today. | Add native `GGML_TYPE_EUQ4` block type carrying `EUQ-4` split planes and FWHT-64 activation rotation. |

To convert any HuggingFace raw-BF16 model locally or on Google Colab (A100/H100), run `tools/euq_convert.py` or open [`notebooks/euq_convert_colab.ipynb`](../notebooks/euq_convert_colab.ipynb).

---

### Machine-Checked Formal Proofs (`Lean v4.37.1`)

Quantization bugs frequently hide in bit-packing boundaries, signed shifts, and misaligned memory planes. `eureka-quant` ships a standalone **`lean/`** proof library (`0` Mathlib dependencies, cold-builds in `~6.5–7.3 s` on both x86_64 and Apple Silicon) whose compile-time `Audit` module inspects all **`81/81` public theorems** via `Lean.collectAxioms` (`0` `sorry`, `0` custom axioms, `0` `ofReduceBool`):
| Lean Module | Public Theorems | Certified Invariants |
|---|---:|---|
| `EurekaQuant.Hadamard` | `23` | `H_k` symmetry, `H_k^2 = 2^k I`, dot-product invariance, radix-2 butterfly commutativity, and subgroup factoring across widths `8..128` |
| `EurekaQuant.QuantBit` | `48` | `E2M1` / `UE4M3FN` monotonicity & bounds, `DP4A`, `K8V4` asymmetric KV stride, borrow-free `SWAR` sign negation, and bit-exact GGML `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q8_SPLIT`/`IQ*` planes |
| `EurekaQuant.EuqCartridge` | `10` | `48 B` `EuqBlockQ8_1` `3 x uint4` layout, `EUQ-MM4` outlier bijection, `16x128` XOR swizzle, `EUQ-StepMix` 4x error collapse, `.eukc v1` `16 KiB` arena non-overlap, and 5-format LLM split-plane bit-width conservation |

---

### Honest Caveats

1. **Full `EUQ-NVFP4+` `W4A4` needs online FWHT-16 on Blackwell:** Our drop-in `--rotation none` export runs unmodified on `vLLM`/`SGLang`/`TRT-LLM` today via Smart Ticks alone; capturing the full Blender (`--rotation hadamard16`) `W4A4` gains in production serving requires fusing the 16-wide FWHT epilogue into `scaled_fp4_quant`.
2. **Gemma-4-26B `W4A4` and turn framing:** On `Gemma-4-26B-A4B-it`, raw Wikipedia perplexity requires Gemma-4's unscored 18-token turn header and exhibits OOD logit smoothing, so KL, Top-1, wSQNR, and verbatim prose carry the real signal. MPS `W4A4` was stopped at `107 tok/s` (~45 min/method); true `W4A4` is fully verified across `Mistral-7B`, `OLMoE-1B-7B`, and `Qwen3.5-4B` on CUDA.
3. **Where 3.25-bit `EUQ-3` bends:** `EUQ-3` excels on MoE experts inside `EUQ-12G` (`Gemma-4-26B`, `Inkling-2-Mini`) and 7B dense `Mistral-7B`, but loses noticeable quality on compact 4B `Qwen3.5-4B` (`+1.98` PPL) and base `OLMoE-1B-7B` (which loops `4/5` times under greedy prompting even in raw `BF16`, with `EUQ-3` and `EUQ-NVFP4+ W4A4` also looping on its code prompt).

---

## Part 2: Concise Social / X Thread Draft (7 Posts, Draft Only)

**1/7**
We built `eureka-quant` (EUQ v2): a zero-dependency C11 quantization engine + GPU kernels (CUDA, Metal 4.1, Vulkan, WebGPU) + 81 machine-checked Lean 4.37.1 proofs.
Head-to-head across 5 raw-BF16/native model families, it beats Stock NVFP4 and published NVFP4 4/6 in both W4A16 and true W4A4 — and fits 26B–55B MoEs onto a 12 GB GPU.

**2/7**
Why 4-bit quants break: real transformer layers carry activation spikes 20x–116x above RMS (`115.8x` on Mistral-7B, `44.6x` on Gemma-4-26B). One spike stretches the block scale and crushes the other 15 weights.
EUQ v2 fixes this with 3 zero-overhead steps:
1) Block-FWHT rotation ("the blender")
2) Exact 16-tick FP8 UE4M3FN scale search ("smart ticks")
3) Ridge-regularized `imatrix` Hadamard coordinate descent ("VIP spotlight")

**3/7**
Three simple formats, two shipping tiers:
- Tier 1 (Pound-for-Pound): `EUQ-NVFP4+` (`4.50 bpw`, Blackwell `OMMA.SF`/`tcgen05` wire-compatible) & `EUQ-4` (`4.25 bpw`, 5.6% smaller than NVFP4 / 12% smaller than Q4_K_M across all GPUs)
- Tier 2 (12 GB Card — `EUQ-12G`): `EUQ-4` on 100% of attention/dense layers + `EUQ-3` (`3.25 bpw`) on MoE experts.

**4/7**
Flagship MoE receipts:
- `Gemma-4-26B-A4B-it` (`48.07 GiB` BF16):
  - `EUQ-NVFP4+` (`15.29 GiB`): `-34%` KL vs NVFP4 4/6, `97.50%` Top-1 (`+3.75 pp`)
  - `EUQ-4` (`14.58 GiB`): `-36%` KL (best overall) at `-5.6%` bits
  - `EUQ-12G` (`10.85 GiB` text-only): `95.62%` Top-1 — beats `15.29 GiB` NVFP4-RTN (`94.38%`) and `4/6` (`93.75%`)!
- `Inkling-2-Mini` (~55B Looped MoE, RTX 3090 `.eukc`):
  - `EUQ-iMix-TURBO` (`10.86 GiB`): `156.7 tok/s` B=1 / `180.8 tok/s` Tree-5, `-18.7%` KL, `87.50%` Top-1, 5/5 coherent.

**5/7**
On `Mistral-7B-Instruct-v0.3` (`115.8x` real outliers, full 325k-tok WikiText-2):
- `NVFP4-RTN`: `+0.423` PPL | `NVFP4-4/6`: `+0.385`
- `EUQ-NVFP4+` (`4.50`): `+0.096` (`4.03x` less loss!)
- `EUQ-4` (`4.25`): `+0.078` (`4.92x` less loss at `-5.6%` bits!)
- True `W4A4` `EUQ-NVFP4+`: `+0.183` — beats `W4A16` `NVFP4-4/6`!
And on verbatim multi-step math (`160 -> 60 -> 100 -> 144 -> 36`), RTN, 4/6, and 0-calib LM4 all hallucinate (`50`, `204`, `45`), while `EUQ-NVFP4+`, `EUQ-4`, and 3.25-bit `EUQ-3` nail every step.

**6/7**
Real silicon + ecosystem reality (no hand-waving):
- Live speeds: RTX 3090 `144–195 tok/s`; Apple M3 Ultra Metal 4.1 `75.5–84.2` B=1 (`88.7–90.5` proj. Tree-5) via all-4b `M3U-PEAK` (`715–751 GB/s` `Q8_SPLIT`).
- Today (Bucket 1, zero PR): native `.eukc v1` in `eureka-engine`, plus `tools/euq_convert.py --rotation none` emitting standard `compressed-tensors` NVFP4 for `vLLM`/`SGLang`/`TRT-LLM`.
- Next (Bucket 2): tiny online FWHT-16 fusion in `scaled_fp4_quant` for full Blackwell `W4A4` + `GGML_TYPE_EUQ4`.

**7/7**
Every bit-packing layout, Hadamard involution, XOR swizzle, and `.eukc` arena partition is machine-checked in standalone Lean 4.37.1 (`81/81` theorems, `0` Mathlib, `0` sorry, `0` custom axioms; cold builds in `~6.5s`).
We also publish every caveat upfront (Gemma-4 turn framing, OLMoE base-model greedy loops, 3.25-bit small-dense limits) alongside 1-command local & Colab conversion (`tools/euq_convert.py`, `notebooks/euq_convert_colab.ipynb`).
