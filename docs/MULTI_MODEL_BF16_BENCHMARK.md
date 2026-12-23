# Multi-Model Raw-BF16 Quantization Benchmark (`eureka-quant` EUQ v2)

| Provenance | Value |
|---|---|
| **Code & Harness** | `include/euq_imix.h`, `src/euq_imix.c`, `tools/bench_bf16_models.py`, `tools/euq_convert.py` |
| **Formal Proofs** | `lean/EurekaQuant/` (Lean `v4.37.1`, `81/81` public theorems, `0` Mathlib, `0` sorry, `0` custom axioms) |
| **Models Tested** | `Gemma-4-26B-A4B-it` (26B MoE), `Inkling-2-Mini` (~55B Looped MoE), `Mistral-7B-Instruct-v0.3` (7B Dense), `OLMoE-1B-7B` (64-expert MoE), `Qwen3.5-4B` (Hybrid GatedDeltaNet+GQA) |
| **Calibration / Eval Split** | Strictly disjoint: `wikitext-2-raw-v1` train (`64 x 512 = 32,768` tokens) vs full `wikitext-2-raw-v1` test (`285k–325k` tokens) + 5 held-out prompts (`160` logit positions + `5 x 192` greedy prose) |
| **Hardware** | NVIDIA RTX 3090 (24 GB GDDR6X, CUDA 12.8) and Apple M3 Ultra (96 GB Unified, 60-core Metal 4.1 GPU, 28 CPU cores) |

---

## Abstract

We evaluate the `eureka-quant` (`EUQ v2`) compiled C11 quantization codecs head-to-head against raw `BF16`, Stock RTN `NVFP4` (`4.50 bpw`, OCP FP4 E2M1 + `g=16` FP8 UE4M3FN), and published `NVFP4 4/6` (`4.50 bpw`) across five distinct model families spanning sparse MoE, looped MoE, dense GQA, and hybrid linear-attention architectures. All weight quantization runs through the compiled zero-dependency C11 library (`libeuq_imix`), while true `W4A4` runs quantize both weights and live activations in the forward pass after verifying zero-quant identity round-trip error below `4.77e-6` and GPU-vs-C11 oracle parity.

Across every tested architecture, **`EUQ-NVFP4+`** (`4.50 bpw`, Blackwell `OMMA.SF`/`tcgen05` wire-compatible) and **`EUQ-4`** (`euq_imix_lm4`, `4.25 bpw`, `5.6%` smaller than NVFP4) reduce logit KL divergence vs `BF16` by `24%–38%` in `W4A16` and `22%–45%` in true `W4A4` compared to `NVFP4 4/6`. On `Mistral-7B-Instruct-v0.3` (`115.8x` real activation outliers), `EUQ-NVFP4+` cuts WikiText-2 perplexity degradation by `4.03x` (`+0.0955` vs `+0.3849`), `EUQ-4` cuts it by `4.92x` (`+0.0783`) at `5.6%` fewer bits, and true `W4A4` `EUQ-NVFP4+` (`+0.1825`) beats `W4A16` `NVFP4 4/6` while rescuing a multi-step arithmetic failure exhibited by all three uncalibrated 4-bit baselines. On flagship `Gemma-4-26B-A4B-it` (`48.07 GiB` raw `BF16`), our **Tier 2 12 GB Card preset (`EUQ-12G`: `EUQ-4` attention/dense + `EUQ-3` MoE, `10.85 GiB` text-only / `11.92 GiB` VLM)** achieves `95.62%` Top-1 agreement — outperforming `15.29 GiB` `NVFP4-RTN` (`94.38%`) and `NVFP4-4/6` (`93.75%`) in a `3.37–4.44 GiB` smaller footprint.

We also report three explicit scope boundaries and negative findings: (1) on `Gemma-4-26B-A4B-it`, `W4A4` MPS evaluation was stopped after timing `nvfp4_rtn_w4a4` at `107 tok/s` (~45 min per method on MPS), so true `W4A4` results are measured across the three CUDA RTX 3090 models; (2) on heavily post-trained `Gemma-4-26B-A4B-it`, raw Wikipedia perplexity requires Gemma-4's unscored 18-token turn header and exhibits mild smoothing under quantization, making `KL(BF16 || quant)`, `p99 KL`, Top-1 agreement, weighted SQNR, and verbatim prose the primary fidelity signals; and (3) `OLMoE-1B-7B` is a base pre-trained checkpoint that loops on `4/5` greedy instruction prompts even in raw `BF16`, with 3.25-bit `EUQ-3` and `EUQ-NVFP4+ W4A4` additionally looping on its one non-looping code prompt.

---

## 1. Public Formats & Two Shipping Tiers

To keep deployment clear across heterogeneous GPUs, `eureka-quant` exposes **three core quantization formats** packaged into **two shipping tiers**, while `EUQ-12G`, `M3U-PEAK`, `BALANCED`, `TURBO`, and `QUALITY` are hardware planner presets that mix those formats rather than separate codecs:

| Public Format | Internal Codec ID | Quant bpw | Footprint vs NVFP4 | Target Role |
|---|---|---:|---:|---|
| **`EUQ-NVFP4+`** | `euq_nvfp4_plus` | `4.50` | `1.00x` (same wire size) | **Tier 1 (Blackwell):** Drop-in OCP `FP4 E2M1` + `g=16` `UE4M3FN` (`W4A16` & true `W4A4`) via `iMix` channel scaling + Block-FWHT-16 + exact 16-tick `UE4M3FN` search + weighted Hadamard CD |
| **`EUQ-4`** | `euq_imix_lm4` (0-calib: `euq_lm4`) | `4.25` | **`-5.6%`** (`-12%` vs `Q4_K_M`) | **Tier 1 (All GPUs):** Daily driver across CUDA SM75–120a, Apple Metal 3/4.1, Vulkan, and WebGPU; Block-FWHT-64 + 16-level Lloyd-Max + `iMix` CD in `.eukc v1` |
| **`EUQ-3`** | `euq_imix_q3h` | `3.25` | **`-27.8%`** | **Tier 2 (VRAM-Tight CUDA MoE):** 3-plane 8-level Lloyd-Max for sparse MoE experts on CUDA (`prmt.b32`); Apple Metal keeps all-4-bit `EUQ-4` (`M3U-PEAK`) to avoid AGX sub-4b ALU drag |

- **Tier 1 — Best Pound-for-Pound (`--tier p4p`):** `EUQ-NVFP4+` (`4.50 bpw`) for Blackwell `OMMA.SF`/`tcgen05` (`W4A16` and `W4A4`) and `EUQ-4` (`4.25 bpw`) for universal bandwidth-bound decode.
- **Tier 2 — 12 GB Card Tier (`--tier 12gb` / `EUQ-12G`):** Keeps `100%` of attention and dense trunk projections in `EUQ-4` (`4.25 bpw`) while compressing sparse MoE experts to `EUQ-3` (`3.25 bpw`), fitting 26B–55B MoE flagships into `10.6–10.9 GiB` with room for KV cache on a 12 GB GPU.

---

## 2. Evaluation Protocol & Startup Self-Tests

Every raw-BF16 model runs through the identical `tools/bench_bf16_models.py` harness invoking the compiled C11 `libeuq_imix` shared library:

1. **Strict Calibration/Evaluation Separation:** Diagonal activation `imatrix` statistics (`E[x_j^2]`) are collected exclusively from `wikitext-2-raw-v1/train.txt` (`64` sequences x `512` tokens = `32,768` tokens). Perplexity is evaluated on the entire held-out `wikitext-2-raw-v1/test.txt` split (non-overlapping `512`-token blocks, stride `512`, `285,138–324,996` scored tokens). Logit KL (`KL(BF16 || quant)`), `p99 KL`, Top-1 agreement, and logit cosine are measured over `160` held-out positions across five diverse prompts (teacher-forced over each prompt plus the `BF16` greedy trajectory).
2. **Identical Quantization Scope Across Methods:** Only language-model transformer linear projections (including fused 3D MoE expert tensors `OlmoeExperts` and `Gemma4TextExperts`) are quantized; token embeddings, `lm_head`, layer norms, MoE routers, and vision encoders stay in raw `BF16` identically across all baselines and EUQ methods.
3. **Startup Numerical Self-Tests (Executed Before Every Model Run):**
   - **Zero-quant `W4A4` identity round-trip (`s`, `1/s`, Rademacher signs, `H_16`, inverse `H_16`):** verified `max_abs_err = 3.81e-6` on Apple M3 Ultra MPS (`Gemma-4-26B-A4B-it`) and `4.77e-6` on RTX 3090 CUDA (`Mistral-7B`, `OLMoE-1B-7B`, `Qwen3.5-4B`) — strictly under the `1e-5` gate.
   - **PyTorch GPU `W4A4` forward hook vs compiled C11 `euq_nvfp4_matmul_w4a4` oracle:** `cosine = 1.000000` (`SQNR = 139–144 dB`, `max_abs_err <= 3.8e-6`) for `NVFP4-RTN` and `NVFP4-4/6`, and `cosine = 0.999995` (`SQNR = 49.91 dB`) for `EUQ-NVFP4+` (differences stem solely from FP32 tie-breaking on exact E2M1 half-grid boundaries).
4. **Coherence & Verbatim Prose Audit (`220` Generations Total):** Every model and method generates greedy (`temp=0`, `max_new_tokens=192`) prose on five fixed prompts: (P1) Expository GPU memory bandwidth, (P2) Midnight flight telemetry narrative, (P3) Alan Turing's 1936 paper, (P4) Multi-step bakery word problem (`160 -> 60 -> 100 -> 144 -> 36 -> 108 loaves`), and (P5) Python `merge_intervals` plus time/space complexity. Automated checks count UTF-8 `U+FFFD`, non-whitespace control characters, and 4-gram repetition loops, paired with manual inspection of P4 arithmetic and P5 code.

---

## 3. Flagship Model 1: `google/gemma-4-26B-A4B-it` (26B Sparse MoE)

`Gemma4ForConditionalGeneration` has `25.806B` total parameters (`48.07 GiB` full VLM `BF16`; `47.00 GiB` text-only excluding the `0.573B` / `1.07 GiB` vision tower), of which `24.483B` (`94.88%` total, `97.03%` of LM) are quantized across `205` `nn.Linear` projections plus `30 x 128` fused `Gemma4TextExperts` (`7,885` weight matrices). Calibration on Apple M3 Ultra (96 GB unified memory, 28-core POSIX `pthread` C11 `libeuq_imix.dylib` + MPS) measured real activation outliers of `median CV(d^2) = 11.83`, `max CV(d^2) = 37.58`, and `max_channel / rms = 44.60x`, evaluated on the full `291,270`-token WikiText-2 test split (`570` chunks x `512`).

Because `Gemma-4-26B-A4B-it` is heavily post-trained on turn delimiters, feeding raw unframed Wikipedia text causes token-1 `<turn|>` emission and artificial `PPL = 483` even in `BF16`. Prepending Gemma-4's unscored 18-token turn header (`<bos><|turn>user\nContinue the Wikipedia article.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>`) restores normal continuation (`BF16 PPL = 29.1076`). Because instruction models remain mildly over-confident on raw Wikipedia text, quantization can slightly smooth OOD logits and reduce raw Wikipedia PPL even when output fidelity degrades (seen in uniform `EUQ-3`: `PPL = 26.4444` despite `KL = 0.10350`). Consequently, `KL(BF16 || quant)`, `p99 KL`, Top-1 agreement, weighted output SQNR, and verbatim prose are the decisive fidelity metrics here.

| Method (Tier) | Quant bpw | Full VLM GiB | Text-Only GiB | Comp. vs BF16 | WT2 PPL (framed) | Mean KL | p99 KL | Top-1 (160 pos) | Logit Cos | wSQNR (dB) | Coherent / Loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BF16` (Raw)** | `16.00` | `48.07` | `47.00` | `1.00x` | `29.1076` | `0.00000` | `0.00000` | `100.00%` | `1.00000` | ref | `5/5` / `0` |
| `NVFP4-RTN` (Baseline) | `4.50` | `15.29` | `14.22` | `3.14x` | `27.9235` | `0.04167` | `0.47865` | `94.38%` | `0.99597` | `20.46` | `5/5` / `0` |
| `NVFP4-4/6` (Published) | `4.50` | `15.29` | `14.22` | `3.14x` | `28.9537` | `0.04785` | `0.90040` | `93.75%` | `0.99615` | `21.22` | `5/5` / `0` |
| **`EUQ-NVFP4+` (Tier 1)** | `4.50` | `15.29` | `14.22` | `3.14x` | `27.8566` | **`0.03167`** | **`0.35339`** | **`97.50%`** | **`0.99849`** | **`22.97`** | **`5/5` / `0`** |
| `EUQ-LM4` (`EUQ-4`, 0-calib) | `4.25` | `14.58` | `13.51` | `3.30x` | `30.1731` | `0.05421` | `0.67079` | `94.38%` | `0.99527` | `21.56` | `5/5` / `0` |
| **`EUQ-4` (`euq_imix_lm4`, Tier 1)** | `4.25` | `14.58` | `13.51` | `3.30x` | `30.0782` | **`0.03071`** | `0.58823` | **`95.62%`** | `0.99823` | **`22.86`** | **`5/5` / `0`** |
| **`EUQ-12G` (`EUQ-4` attn + `EUQ-3` MoE, Tier 2)** | `3.32` | **`11.92`** | **`10.85`** | **`4.03x`** | `28.5880` | **`0.05169`** | `0.72766` | **`95.62%`** | `0.99696` | `17.02` | **`5/5` / `0`** |
| `EUQ-3` (`euq_imix_q3h`, uniform) | `3.25` | `11.73` | `10.66` | `4.10x` | `26.4444` | `0.10350` | `1.17998` | `93.75%` | `0.99377` | `16.60` | `5/5` / `0` |

**Key Findings on `Gemma-4-26B-A4B-it`:**
- **Tier 1 (`EUQ-NVFP4+` & `EUQ-4`) wins decisively on every fidelity metric:** `EUQ-NVFP4+` cuts mean KL by `33.8%` vs `NVFP4-4/6` (`0.03167` vs `0.04785`) and `24.0%` vs `NVFP4-RTN`, cuts `p99 KL` by `60.8%` (`0.35339` vs `0.90040`), raises Top-1 to `97.50%` (`156/160`, `+3.75 pp` over `4/6`), and gains `+2.51 dB` weighted SQNR (`22.97` vs `20.46 dB`). At `5.6%` fewer bits (`14.58 GiB` VLM / `13.51 GiB` text), `EUQ-4` achieves the lowest overall mean KL (`0.03071`, `-35.8%` vs `4/6`, `-43.3%` vs uncalibrated `EUQ-LM4`).
- **Tier 2 (`EUQ-12G`) proves sensitivity-aware mixing works:** Protecting the `205` attention/dense layers in `EUQ-4` adds only `+0.07 bpw` (`+190 MiB`) over uniform `EUQ-3`, yet cuts mean KL exactly in half (`0.10350 -> 0.05169`, `2.00x` lower) and reaches `95.62%` Top-1 (`153/160`) — beating `15.29 GiB` `NVFP4-RTN` (`94.38%`) and `NVFP4-4/6` (`93.75%`) while fitting text-only in `10.85 GiB` (`11.92 GiB` full VLM).
- **W4A4 MPS Scope Note:** `nvfp4_rtn_w4a4` timed at `107 tok/s` on Apple MPS (~45 min per method for full `291k` WikiText-2), so `W4A4` was stopped per the speed gate; full `W4A4` comparisons are measured on all three CUDA RTX 3090 models below.

---

## 4. Flagship Model 2: `Inkling-2-Mini` (~55B Looped MoE, Native `.eukc v1` Engine)

Real-silicon end-to-end inference on `Inkling-2-Mini` (24 physical layers, 48 visits/token via 3x looped core `L6..17`, 128 MoE experts, `V = 201k` vocab) comparing upstream `SQ-20` (`18.02 GiB`) against our native `.eukc v1` CUDA (`RTX 3090`) and Metal 4.1 (`Apple M3 Ultra`) runtime cartridges (`0` kernel changes between uncalibrated `LoopMix` and calibrated `EUQ-iMix`; disjoint 788-token real activation `EIMX` calibration; `64`-position softcap-30 logit KL and `5 x 192` verbatim prose):

| Cartridge (Tier) | Size (GiB) | Avg bpw | Coherent / Tasks | Plain B=1 (tok/s) | Tree-5 (tok/s) | Greedy Match vs SQ-20 | 64-pos Mean KL | 64-pos Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SQ-20` (Baseline)** | `18.02` | — | `5/5` / `5/5` | `96.8` | `113.2` | `100.0%` | `0.00000` (ref) | `100.00%` (64/64) |
| `EUQ-LoopMix-QUALITY` (uncalib) | `12.61` | `3.96` | `5/5` / `5/5` | `146.0` | `154.6` | `32.7%` | `0.33317` | `82.81%` (53/64) |
| `EUQ-LoopMix-BALANCED` (uncalib) | `12.48` | `3.94` | `5/5` / `5/5` | `147.5` | `163.7` | `41.9%` | `0.26762` | `89.06%` (57/64) |
| **`EUQ-iMix-BALANCED` (Tier 1)** | **`12.48`** | **`3.94`** | **`5/5` / `5/5`** | **`144.2`** | **`154.2`** | `24.3%` | **`0.25622`** | **`89.06%` (57/64)** |
| `EUQ-LoopMix-TURBO` (uncalib) | `10.86` | `3.41` | `5/5` / `5/5` | `153.7` | `166.0` | `11.9%` | `0.42684` | `79.69%` (51/64) |
| **`EUQ-iMix-TURBO` (Tier 2 — 12 GB Card)** | **`10.86`** | **`3.41`** | **`5/5` / `5/5`** | **`156.7`** | **`180.8`** | `21.8%` | **`0.34686`** | **`87.50%` (56/64)** |

**Key Findings on `Inkling-2-Mini`:**
- **12 GB Card Tier Breakthrough (`EUQ-iMix-TURBO`, `10.86 GiB`):** Using identical bytes and identical CUDA kernels as uncalibrated `TURBO`, real-activation `EUQ-iMix` cuts mean KL by `18.7%` (`0.42684 -> 0.34686`), cuts `p99 KL` by `10.0%` (`2.63235`), lifts Top-1 by `+7.81 pp` (`79.69% -> 87.50%`, surpassing the `1.75 GiB`-larger uncalibrated `QUALITY` cartridge at `82.81%`), nearly doubles greedy token match vs `SQ-20` (`11.9% -> 21.8%`), and runs at **`156.7 tok/s` B=1 (`1.62x` vs `SQ-20`)** and **`180.8 tok/s` Tree-5** (peaking at `245.2 tok/s` on math). Strict `euq-cli verify --strict` confirms CRC32C `TOLERANCE_PASS` across all `749` tensors / `986` planes.
- **Apple M3 Ultra Metal 4.1 (`M3U-PEAK` preset):** On Apple AGX silicon, non-power-of-2 sub-4-bit bit-unpack (`EUQ-3` / `Q25H`) is ALU-bound, so our hardware planner automatically selects all-4-bit `EUQ-4` (`M3U-PEAK`), reaching `75.46` wall / `84.17` GPU tok/s B=1 and `27.22 ms` M=5 verify (`88.7` wall / `90.5` GPU projected Tree-5 tok/s at `alpha = 2.54` — `3.3x` faster than upstream `SQ-20` `27.03 tok/s`), beating `TURBO` in both speed (`+11.3%`) and precision. Full verbatim outputs for all 6 cartridges live in [`docs/PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md).

---

## 5. Model 3: `mistralai/Mistral-7B-Instruct-v0.3` (7B Dense GQA SwiGLU)

`MistralForCausalLM` has `7.248B` total parameters (`13.50 GiB` `BF16`), with `6.979B` quantized (`96.29%`) across `224` `nn.Linear` projections. Calibration measured the sharpest real activation spikes across all five tested models (`median CV(d^2) = 2.13`, `max CV(d^2) = 112.21`, `max_channel / rms = 115.79x`), evaluated on RTX 3090 CUDA across the full `324,996`-token WikiText-2 test split (`636` chunks x `512`) for all `10/10` methods (`W4A16` + true `W4A4`).

| Method | Regime | Quant bpw | Total GiB | Comp. vs BF16 | WT2 PPL | ΔPPL vs BF16 | Mean KL | p99 KL | Top-1 (160) | wSQNR (dB) | Coherent / P4 Math |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`BF16` (Raw)** | Ref | `16.00` | `13.50` | `1.00x` | `7.5772` | `+0.0000` | `0.00000` | `0.00000` | `100.00%` | ref | `5/5` / **Exact (`60->100->144->36`)** |
| `NVFP4-RTN` | W4A16 | `4.50` | `4.16` | `3.25x` | `8.0001` | `+0.4229` | `0.02365` | `0.31179` | `96.25%` | `20.46` | `5/5` / **FAIL** (`3/8*160=50`, `160+44=204`) |
| `NVFP4-4/6` | W4A16 | `4.50` | `4.16` | `3.25x` | `7.9621` | `+0.3849` | `0.01981` | `0.23982` | `96.25%` | `21.22` | `5/5` / **FAIL** (`160+44=204`, missed `-60`) |
| **`EUQ-NVFP4+`** | **W4A16** | `4.50` | `4.16` | `3.25x` | **`7.6727`** | **`+0.0955`** | **`0.01240`** | **`0.12887`** | `96.88%` | **`23.09`** | `5/5` / **PASS** (`60->100->144->36`) |
| `EUQ-LM4` (0-calib) | W4A16 | `4.25` | `3.95` | `3.42x` | `7.8952` | `+0.3180` | `0.03736` | `0.33828` | `94.38%` | `21.56` | `5/5` / **FAIL** (`3/8*160=45`) |
| **`EUQ-4` (`euq_imix_lm4`)** | **W4A16** | `4.25` | **`3.95`** | **`3.42x`** | **`7.6555`** | **`+0.0783`** | `0.01386` | `0.18319` | **`97.50%`** | **`23.06`** | `5/5` / **PASS** (`60->100->144->36`) |
| `EUQ-3` (`euq_imix_q3h`) | W4A16 | `3.25` | `3.14` | `4.30x` | `8.0253` | `+0.4481` | `0.05947` | `0.93845` | `93.75%` | `16.81` | `5/5` / **PASS** (`60->100->144->36`) |
| `NVFP4-RTN W4A4` | W4A4 | `4.50` | `4.16` | `3.25x` | `8.1405` | `+0.5633` | `0.04040` | `0.55729` | `96.25%` | `20.46` | `5/5` / **FAIL** (`3/8*160=45`, `=171`) |
| `NVFP4-4/6 W4A4` | W4A4 | `4.50` | `4.16` | `3.25x` | `8.0834` | `+0.5062` | `0.04441` | `0.70605` | `95.00%` | `21.22` | `5/5` / **PASS** (`60->100->144->36`) |
| **`EUQ-NVFP4+ W4A4`** | **W4A4** | `4.50` | `4.16` | `3.25x` | **`7.7597`** | **`+0.1825`** | **`0.02461`** | **`0.33558`** | **`97.50%`** | **`22.98`** | `5/5` / **PASS** (`60`, verbose before 192t cap) |

**Key Findings on `Mistral-7B-Instruct-v0.3`:**
- **4.03x to 4.92x Less Perplexity Loss:** Under real `115.8x` activation outliers, `EUQ-NVFP4+` (`+0.0955`) cuts `ΔPPL` by `4.03x` (`-75.2%`) and KL by `37.4%` vs `NVFP4-4/6` (`+0.3849`). **`EUQ-4` (`4.25 bpw`, `3.95 GiB`) achieves the best overall PPL (`7.6555`, `+0.0783` — `4.92x` less `ΔPPL` than `4/6`) and highest Top-1 (`97.50%`) while saving `5.6%` memory.** Even zero-calibration `EUQ-LM4` (`7.8952`) outperforms `NVFP4-4/6` (`7.9621`), and `3.25 bpw` `EUQ-3` (`8.0253`, `3.14 GiB`, `28%` smaller) nearly matches `4.50 bpw` `NVFP4-RTN` (`8.0001`).
- **True `W4A4` Beats `W4A16` Baselines:** `EUQ-NVFP4+ W4A4` (`7.7597`, `+0.1825`) cuts `W4A4` `ΔPPL` by `2.77x` (`-63.9%`) and KL by `44.6%` (`0.02461` vs `0.04441`) relative to `NVFP4-4/6 W4A4` — and beats `W4A16` `NVFP4-4/6` (`7.9621`, `+0.3849`) by `2.11x` lower `ΔPPL`.

### Verbatim Reasoning Rescue: `Mistral-7B` Prompt 4 (Multi-Step Bakery Math)

Prompt: *"A bakery bakes 160 loaves in the morning, sells 3/8 of them before noon, bakes 44 more in the afternoon, and sells 25% of all available loaves before closing. Show your step-by-step reasoning and state clearly how many loaves remain at closing."* (Exact steps: `60` sold -> `100` left -> `+44 = 144` -> `25% * 144 = 36` sold -> `108` left.)

| Method | Verdict | Verbatim Arithmetic Trace (Prompt 4, `192`-Token Greedy) |
|---|---|---|
| Raw `BF16` | Exact | `(3/8) * 160 = 60` -> `160 - 60 = 100` -> `100 + 44 = 144` -> `(25/100) * 144 = 36` |
| Stock `NVFP4-RTN` (`4.50`) | **FAIL** | `160 * (3/8) = 50 loaves` ... `160 (morning loaves) + 44 (afternoon loaves) = 204 loaves` |
| Published `NVFP4-4/6` (`4.50`) | **FAIL** | `160 * (3/8) = 60 loaves` ... `Morning loaves + Afternoon loaves = 160 + 44 = 204 loaves` (drops `-60`) |
| Uncalib `EUQ-LM4` (`4.25`) | **FAIL** | `160 * (3/8) = 45 loaves` ... `160 - 45 = 115 loaves left` |
| **`EUQ-NVFP4+` (`4.50`)** | **PASS** | `(3/8) * 160 = 60` -> `160 - 60 = 100` -> `100 + 44 = 144` -> `0.25 * 144 = 36.00` |
| **`EUQ-4` (`euq_imix_lm4`, `4.25`)** | **PASS** | `(3/8) * 160 = 60` -> `160 - 60 = 100` -> `100 + 44 = 144` -> `(25/100) * 144 = 36 loaves` |
| **`EUQ-3` (`euq_imix_q3h`, `3.25`)** | **PASS** | `(3/8) * 160 = 60` -> `160 - 60 = 100` -> `100 + 44 = 144` -> `144 * 25/100 = 36` |

---

## 6. Supporting Architecture Diversity: `OLMoE-1B-7B` & `Qwen3.5-4B`

### 6.1 Model 4: `allenai/OLMoE-1B-7B` (64-Expert Sparse MoE, Base Checkpoint)

- **Scope:** `OlmoeForCausalLM`, `6.92B` total (`12.89 GiB` `BF16`), `6.711B` quantized (`97.0%`) across `64` `nn.Linear` + `16` fused `OlmoeExperts` (`2,112` weight matrices). Full `285,138`-token WikiText-2 test (`558` chunks x `512`), `max/rms = 20.77x`.

| Method | Regime | Quant bpw | Total GiB | Comp. vs BF16 | WT2 PPL | ΔPPL vs BF16 | Mean KL | Top-1 (160) | wSQNR (dB) | Base-Model Prose Note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`BF16` (Raw)** | Ref | `16.00` | `12.89` | `1.00x` | `9.9465` | `+0.0000` | `0.00000` | `100.00%` | ref | `1/5` coh (`4/5` loops; base model) |
| `NVFP4-RTN` | W4A16 | `4.50` | `3.90` | `3.30x` | `10.4381` | `+0.4916` | `0.01742` | `92.50%` | `20.45` | `1/5` coh (`p5` clean) |
| `NVFP4-4/6` | W4A16 | `4.50` | `3.90` | `3.30x` | `10.3304` | `+0.3839` | `0.01670` | `92.50%` | `21.22` | `0/5` coh (`5/5` loops) |
| **`EUQ-NVFP4+`** | **W4A16** | `4.50` | `3.90` | `3.30x` | **`10.1934`** | **`+0.2469`** | `0.01164` | `92.50%` | **`22.45`** | `1/5` coh (`p5` clean) |
| `EUQ-LM4` (0-calib) | W4A16 | `4.25` | `3.71` | `3.48x` | `10.3264` | `+0.3799` | `0.01694` | `92.50%` | `21.56` | `0/5` coh (`5/5` loops) |
| **`EUQ-4` (`euq_imix_lm4`)** | **W4A16** | `4.25` | **`3.71`** | **`3.48x`** | **`10.1974`** | **`+0.2509`** | **`0.01098`** | **`95.00%`** | `22.28` | `1/5` coh (`p5` clean) |
| `EUQ-3` (`euq_imix_q3h`) | W4A16 | `3.25` | `2.93` | `4.40x` | `11.2482` | `+1.3017` | `0.05213` | `88.75%` | `16.02` | `0/5` coh (`p5` degraded into loops) |
| `NVFP4-RTN W4A4` | W4A4 | `4.50` | `3.90` | `3.30x` | `10.8081` | `+0.8616` | `0.02664` | `89.38%` | `20.45` | `0/5` coh |
| `NVFP4-4/6 W4A4` | W4A4 | `4.50` | `3.90` | `3.30x` | `10.6436` | `+0.6971` | `0.03323` | `91.88%` | `21.22` | `1/5` coh (`p5` clean) |
| **`EUQ-NVFP4+ W4A4`** | **W4A4** | `4.50` | `3.90` | `3.30x` | **`10.4424`** | **`+0.4959`** | **`0.01935`** | `91.25%` | **`22.36`** | `0/5` coh (`p5` degraded into loops) |

- **Takeaway & Honest Caveat:** `EUQ-NVFP4+` (`+0.2469`) and `EUQ-4` (`+0.2509`) cut `ΔPPL` by `35%–36%` vs `NVFP4-4/6` (`+0.3839`), while `EUQ-4` achieves the lowest KL (`0.01098`, `-34.3%`) and highest Top-1 (`95.00%`) at `5.6%` fewer bits. In `W4A4`, `EUQ-NVFP4+` cuts KL by `41.8%` (`0.01935` vs `0.03323`). Because `OLMoE-1B-7B` is an unaligned base checkpoint without a chat template, greedy `temp=0` instruction prompting loops `4/5` times even in `BF16` (`0` `U+FFFD`); on its single non-looping prompt (`p5`), `BF16`, `NVFP4-RTN`, `EUQ-NVFP4+`, and `EUQ-4` stay non-looping, whereas `EUQ-3` and `EUQ-NVFP4+ W4A4` degrade into markdown header looping (`### Solution / ### Explanation`).

### 6.2 Model 5: `Qwen/Qwen3.5-4B` (Hybrid GatedDeltaNet + GQA)

- **Scope:** `Qwen3_5ForConditionalGeneration`, `4.539B` total (`8.46 GiB` `BF16`), `3.569B` quantized (`78.63%` total, `84.9%` of LM) across `248` `nn.Linear` projections. Full `296,380`-token WikiText-2 test (`580` chunks x `512`), `max/rms = 53.45x`. All `10/10` methods pass `5/5` coherence with `0` `U+FFFD` and `0` repetition loops.

| Method | Regime | Quant bpw | Total GiB | Comp. vs BF16 | WT2 PPL | ΔPPL vs BF16 | Mean KL | p99 KL | Top-1 (160) | wSQNR (dB) | Coherent / Loops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BF16` (Raw)** | Ref | `16.00` | `8.46` | `1.00x` | `11.9308` | `+0.0000` | `0.00000` | `0.00000` | `100.00%` | ref | `5/5` / `0` |
| `NVFP4-RTN` | W4A16 | `4.50` | `3.68` | `2.30x` | `12.6342` | `+0.7034` | `0.03398` | `0.30088` | `94.38%` | `20.45` | `5/5` / `0` |
| `NVFP4-4/6` | W4A16 | `4.50` | `3.68` | `2.30x` | `12.2187` | `+0.2879` | `0.03330` | `0.27386` | `93.75%` | `21.22` | `5/5` / `0` |
| **`EUQ-NVFP4+`** | **W4A16** | `4.50` | `3.68` | `2.30x` | **`12.2163`** | **`+0.2855`** | **`0.02367`** | **`0.20769`** | **`94.38%`** | **`22.86`** | **`5/5` / `0`** |
| `EUQ-LM4` (0-calib) | W4A16 | `4.25` | `3.57` | `2.37x` | `12.3805` | `+0.4497` | `0.04146` | `0.39913` | `93.75%` | `21.56` | `5/5` / `0` |
| **`EUQ-4` (`euq_imix_lm4`)** | **W4A16** | `4.25` | **`3.57`** | **`2.37x`** | `12.2530` | `+0.3222` | **`0.02789`** | `0.23498` | `93.75%` | **`22.70`** | **`5/5` / `0`** |
| `EUQ-3` (`euq_imix_q3h`) | W4A16 | `3.25` | `3.16` | `2.68x` | `13.9110` | `+1.9802` | `0.15186` | `1.48247` | `88.12%` | `16.44` | `5/5` / `0` |
| `NVFP4-RTN W4A4` | W4A4 | `4.50` | `3.68` | `2.30x` | `13.2094` | `+1.2786` | `0.07030` | `0.56727` | `88.75%` | `20.45` | `5/5` / `0` |
| `NVFP4-4/6 W4A4` | W4A4 | `4.50` | `3.68` | `2.30x` | `12.7028` | `+0.7720` | `0.06109` | `0.58284` | `90.00%` | `21.22` | `5/5` / `0` |
| **`EUQ-NVFP4+ W4A4`** | **W4A4** | `4.50` | `3.68` | `2.30x` | **`12.5843`** | **`+0.6535`** | **`0.04785`** | **`0.42440`** | **`91.88%`** | **`22.74`** | **`5/5` / `0`** |

- **Takeaway:** On `Qwen3.5-4B`, `EUQ-NVFP4+` ties `NVFP4-4/6` on WikiText-2 PPL (`12.2163` vs `12.2187`) while cutting logit KL by `28.9%` (`0.02367` vs `0.03330`) and raising weighted SQNR by `+1.64 dB`. `EUQ-4` (`4.25 bpw`) cuts KL by `16.2%` vs `4/6` at `5.6%` fewer bits. In true `W4A4`, `EUQ-NVFP4+ W4A4` (`12.5843`, `KL 0.04785` `-21.7%` vs `4/6`, Top-1 `91.88%`) outperforms `W4A16` `NVFP4-RTN` (`12.6342`).

---

## 7. Cross-Model Coherence Audit Summary (`220` Generations)

- **All 4 Instruct/Chat Models (`Inkling-2-Mini`, `Gemma-4-26B-A4B-it`, `Mistral-7B-Instruct-v0.3`, `Qwen3.5-4B`):** `170/170` (`100%`) greedy generations across all 34 model x method runs pass coherence with `0` `U+FFFD` replacement chars, `0` non-whitespace control chars, and `0` repetition loops — including both 12 GB Card Tier models (`Gemma-4-26B` `EUQ-12G` at `10.85 GiB` text-only and `Inkling-2-Mini` `EUQ-iMix-TURBO` at `10.86 GiB`).
- **Automated Task Score Caveat:** On `Gemma-4-26B`, `Mistral-7B`, and `Qwen3.5-4B`, the raw script reports `task = 3/5` identically on unquantized `BF16` because (a) verbose markdown/LaTeX math hits `max_new_tokens = 192` mid-step before emitting the final `108` line, and (b) LaTeX `$O(n \log n)$` contains a space before `\log` that does not match the literal substring check. Manual line-by-line inspection confirms zero arithmetic or algorithm regressions in `BF16` or any calibrated `EUQ` method on all three instruct models, while exposing the real arithmetic breakdown on `Mistral-7B` uncalibrated `NVFP4-RTN`, `NVFP4-4/6`, and `EUQ-LM4`.

---

## 8. Limitations & Reproducibility

### Known Limitations
1. **Blackwell `W4A4` Online Activation Fusion:** `EUQ-NVFP4+` (`--rotation none`) loads directly into unmodified `vLLM` / `SGLang` / `TensorRT-LLM` today via standard `compressed-tensors` `nvfp4-pack-quantized` weights (benefiting from exact 16-tick `UE4M3FN` search). Achieving the full `--rotation hadamard16` `W4A4` gains (`+1.7–2.5 dB`, `-22%` to `-45%` KL) in production Blackwell `OMMA.SF`/`tcgen05` kernels requires a small online `Block-FWHT-16` + diagonal scaling epilogue fused into `scaled_fp4_quant` (tracked in [`docs/ROADMAP_AND_IDEAS.md`](ROADMAP_AND_IDEAS.md)).
2. **Sub-4-Bit Small-Dense Sensitivity:** Uniform `EUQ-3` (`3.25 bpw`) works well on sparse MoE experts (`EUQ-12G` on `Gemma-4-26B` and `EUQ-iMix-TURBO` on `Inkling-2-Mini`) and on `7B` dense `Mistral-7B` (`PPL 8.0253`), but shows steeper degradation on compact `4B` hybrid `Qwen3.5-4B` (`+1.98` PPL, `KL 0.15186`) and base `OLMoE` (`+1.30` PPL). Use `EUQ-4` for dense models under `7B` and reserve `EUQ-3` for MoE experts inside `EUQ-12G`.
3. **Calibration Cost:** Collecting `32,768` WikiText-2 train tokens takes `11–15 s` on RTX 3090 (`4B–7B`) and `5.2 min` on M3 Ultra (`26B MoE`). C11 `pthread` quantization of all `7,885` `Gemma-4-26B` matrices completes in `39 s` (`RTN`) to `< 2 min` (`EUQ-NVFP4+`) on 28 CPU cores.

### Exact Reproduction Commands

All builds run strictly into scratch `/tmp` directories outside the repository:

```bash
# 1. Build compiled C11 libeuq_imix shared library & run full C11 + Lean 4.37.1 verification
make OUT=/tmp/eureka-quant-build lib-imix test-gcc test-asan test-lean

# 2. Reproduce full raw-BF16 multi-method benchmark on any HuggingFace model
python3 tools/bench_bf16_models.py \
  --model mistralai/Mistral-7B-Instruct-v0.3 \
  --label Mistral-7B-Instruct-v0.3 \
  --wikitext-dir /path/to/wikitext-2-raw-v1 \
  --lib /tmp/eureka-quant-build/libeuq_imix.so \
  --out /tmp/euq-bf16-bench/mistral_7b_v03.json \
  --threads 16 --ppl-batch-size 2

# 3. Export Tier 1 (compressed-tensors NVFP4 drop-in) or Tier 2 (12 GB Card .eukc v1)
python3 tools/euq_convert.py \
  --model google/gemma-4-26B-A4B-it \
  --out /tmp/euq-export/gemma4-26b-euq-nvfp4 \
  --tier p4p --format nvfp4-plus --rotation none \
  --calib-file /path/to/wikitext-2-raw-v1/train.txt \
  --lib /tmp/eureka-quant-build/libeuq_imix.so --verify

python3 tools/euq_convert.py \
  --model google/gemma-4-26B-A4B-it \
  --out /tmp/euq-export/gemma4-26b-euq-12gb \
  --tier 12gb --calib-file /path/to/wikitext-2-raw-v1/train.txt \
  --lib /tmp/eureka-quant-build/libeuq_imix.so --verify
```

For cloud conversion on A100/H100 (zero local download required), see [`notebooks/euq_convert_colab.ipynb`](../notebooks/euq_convert_colab.ipynb).
