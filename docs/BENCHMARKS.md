# Eureka Quant — Benchmarks & Verified Receipts (`EUQ v2.1`)

| Provenance | Value |
|---|---|
| **Scope** | Research-preview quantization & exporter benchmark (post-audit v2.1 receipts only; zero pre-audit rows retained) |
| **Core Library & Tools** | `include/euq_{cartridge,llm,imix}.h`, `src/euq_{llm,imix,cli}.c`, `tools/euq_{common,graph,convert}.py`, `tools/bench_bf16_models.py`, `notebooks/euq_convert_colab.ipynb` |
| **Formal Proofs** | `lean/EurekaQuant/` (Lean `v4.37.1`, `26` machine-checked core algebraic, bit-codec, and layout theorems; `0` Mathlib, `0` sorry, `0` custom axioms) |
| **Evaluated Systems** | (1) `google/gemma-4-26B-A4B-it` (raw `BF16` 26B MoE, Apple M3 Ultra 96 GB), (2) `allenai/OLMoE-1B-7B` live unmodified `vLLM 0.15.0` Marlin FP4 MoE (RTX 3090), (3) `Inkling-2-Mini` (~55B Looped MoE native `.eukc v1` in `eureka-engine`, RTX 3090) |
| **Calibration / Eval Split** | Strictly disjoint: `wikitext-2-raw-v1/train.txt` (`32,768` corpus tokens, fit) vs `validation.txt` (`16,384` corpus tokens, common SQNR) vs full `test.txt` (`291,270` scored tokens) + `5` held-out prompts (`512`-token greedy) |

---

## Abstract

We evaluate the `eureka-quant` (`EUQ v2.1`) zero-dependency C11 quantization library, graph-aware HuggingFace exporter, and `.eukc v1` container formats against raw `BF16`, Stock RTN `NVFP4` (`4.50 bpw`, OCP `FP4 E2M1` + `g=16` `FP8 UE4M3FN`), and the exact published Four Over Six (`arXiv:2512.02010` §3.1, `A / (6 * 256) = A / 1536`) `NVFP4-4/6` baseline. Historical startup self-tests run before the recorded `Gemma-4-26B-A4B-it` sweep (`ea648f3`) verify `126/126` IEEE round-to-nearest-even `FP8 E4M3FN` midpoint parity, `3.81e-6` zero-quant identity error, `137.28–144.61 dB` (`<= 5.7e-6`) C11-vs-MPS dynamic-oracle `W4A4` parity, and `0` C-interface batch-vs-scalar diffs (`48x128`). The committed regression suite (`tests/test_euq_python_audit.py`, `tests/test_euq_imix.c`, `tests/test_euq_llm.c`) additionally verifies `132.23–134.77 dB` CPU `W4A4` parity, causal static-scale future-token invariance, `0/816` padded `48x17` H16 diffs, real serialized HF `OlmoeForCausalLM` round-trip parity (`0/131,072` stock NVFP4 diffs with exact folded RMSNorms; `<= 1e-3` rotated H16 tolerance), bit-exact OpenMP (`n_threads=1 vs 4`) parity, hardware-vs-software CRC32C parity, and 128-case `.eukc` fuzz hardening.

On flagship `google/gemma-4-26B-A4B-it` (`48.07 GiB` VLM / `47.00 GiB` text raw `BF16`, `97.03%` of LM quantized across `7,885` matrices), our zero-rotation stock export **`EUQ-NVFP4-Stock`** (`--format nvfp4-stock`, `4.50 bpw`, `59` graph-folded RMSNorms, `60` shared fusion-group global scales) cuts `2,044`-position WikiText-2 KL by `52.0%` (`0.09025` vs `0.18795`) and `160`-position prose KL by `53.1%` (`0.01646` vs `0.03507`) relative to exact `256`-bound `NVFP4-4/6`, while improving common held-out `validation.txt` global energy-ratio SQNR by `+3.24 dB` (`24.294` vs `21.054 dB`) and unweighted SQNR by `+0.26 dB` (`21.478` vs `21.220 dB`). Adding `Block-FWHT-16` (`EUQ-NVFP4+`) lifts held-out `valSQNR` to `25.278 dB`, `4.25 bpw` **`EUQ-4`** (`euq_imix_lm4`, `14.58 GiB` VLM) achieves the lowest WikiText-2 KL (`0.08338`, `-55.6%` vs `4/6`), and `3.32 bpw` **`EUQ-12G`** (`10.85 GiB` est. text / `11.92 GiB` VLM, `3.37 GiB` smaller than `NVFP4`) achieves `0.18375` WikiText-2 KL.

To confirm unmodified third-party serving directly, we exported `allenai/OLMoE-1B-7B` (`3,136/3,136` disk-reloaded matrices `max_abs_err = 1.00e-7`, `1,040/1,040` fusion groups matched) and loaded it into unmodified **`vLLM 0.15.0`** (Marlin FP4 MoE on RTX 3090): `0` schema/fusion warnings, `3.90` vs `12.89 GiB` (`3.31x` smaller), `1,076.16` vs `435.86 tok/s` single batched `llm.generate()` (`2.47x`), and `16,352`-token live WikiText-2 PPL `10.7122` vs `10.3696` (`91.21%` Top-1). In `eureka-engine` on RTX 3090 real weights (`Inkling-2-Mini`), `EUQ-iMix-TURBO` (`10.86 GiB`) runs at `181.9 tok/s` plain (`1.68x` vs `SQ-20`) and `212.8 tok/s` Tree-5 (`1.69x`), using `11.84 GiB` exclusive per-PID VRAM plain at `ctx=4096` (`12.22 GiB` with `+DSpark`). External competitive PTQ baselines (`ModelOpt`, `MR-GPTQ`, `AWQ`, `GPTQ`, `AutoRound`, `QuaRot`/`SpinQuant`, matched-size `GGUF`, `QAD`), native Blackwell `W4A4` throughput, and physical 12 GB card boot runs remain unmeasured and are detailed in Section 6.

---

## 1. Measurement Methodology & Verification Controls

Every raw-`BF16` benchmark run in `tools/bench_bf16_models.py` enforces six controls:

1. **Three-Way Disjoint Splits:** Fitting uses `wikitext-2-raw-v1/train.txt` (`64 x 512 = 32,768` corpus tokens, SHA-256 `fc1dd287...`). Common held-out weighted SQNR uses `wikitext-2-raw-v1/validation.txt` (`32 x 512 = 16,384` corpus tokens, SHA-256 `8ef74978...`), applied identically to every baseline and EUQ method via a global signal-to-error energy ratio `10 * log10(sum ||W diag(rms_val)||^2 / sum ||(W - Wq) diag(rms_val)||^2)` alongside global unweighted SQNR. Perplexity uses `wikitext-2-raw-v1/test.txt` (SHA-256 `bbf94c53...`).
2. **Exact Four Over Six Baseline (`arXiv:2512.02010` §3.1):** `nvfp4_46` uses the exact published global scale `A / (6 * 256) = A / 1536` across both C11 and Python, with aligned zero-underflow handling between `nvfp4_rtn` and `nvfp4_46`.
3. **Historical Startup Self-Tests (`ea648f3`) & Committed Regression Suite (`tests/test_euq_python_audit.py`):**
   - Historical Gemma startup run (`ea648f3`): `126/126` IEEE round-to-nearest-even `FP8 E4M3FN` midpoint parity, `3.81e-6` zero-quant `W4A4` identity round-trip, dynamic-oracle `W4A4` MPS forward hook vs C11 `euq_nvfp4_matmul_w4a4` (seed `20261222`: `nvfp4_rtn_w4a4` `144.36 dB` [`3.8e-6`], `nvfp4_46_w4a4` `144.61 dB` [`1.9e-6`], `euq_nvfp4_plus_w4a4` `137.28 dB` [`5.7e-6`]), and `0` C-interface batch-vs-scalar diffs on the `48x128` self-test.
   - Committed regression suite (`tests/test_euq_python_audit.py`, `tests/test_euq_imix.c`, `tests/test_euq_llm.c`): CPU dynamic-oracle `W4A4` parity (`132.23–134.77 dB`), fail-closed static `W4A4` future-token invariance (`allow_dynamic_fallback=False`, `0` change to row 0 when one row of `1e6` values is appended), `0/816` padded `48x17` H16 parity, real serialized HF `OlmoeForCausalLM` round-trip with independent calibration (`0/131,072` stock NVFP4 diffs with exact folded RMSNorms; `<= 1e-3` rotated H16 tolerance), `n_threads=1 vs 4` bit-exact OpenMP parity (`58/58` `test_euq_imix`), SSE4.2/ARMv8 vs SW CRC32C parity + 20 tamper attacks + 128-case `.eukc` fuzz suite (`65/65` `test_euq_llm`), and live C11/ctypes struct ABI checks (`8/8` structs).
4. **Causal Static-Scale `W4A4` Simulation:** Static `W4A4` evaluation uses fixed per-layer `input_global_scale` calibrated solely on `train.txt` (`allow_dynamic_fallback=False` rejects missing/non-positive linear scales rather than falling back to batch-wide `x_amax`; fused MoE experts without direct per-expert hits may use a train-derived layer/median fallback, preserving strict causality). It remains a quantized-dequantized FP32/BF16 numerical simulation, not native Blackwell tensor-core execution.
5. **Same-Position WikiText-2 KL & Entropy Probe:** Alongside full test perplexity and `160`-position prose KL (`32` positions x `5` prompts starting from the first generated token), the harness records mean output entropy `H` over all scored test tokens and exact `KL(BF16 || quant)`, `p99 KL`, and Top-1 agreement over `4` test chunks (`2,044` identical WikiText-2 positions).
6. **Separated Surface Integrity, EOS Completion, Strict Math & Opt-In Executed Python Tests (`max_new_tokens = 512`):** All prompts run greedy (`temp=0`) up to `512` new tokens. Surface coherence (`0` `U+FFFD`, `0` non-whitespace control chars, `0` 4-gram loops, word floor), `eos` completion vs truncation, and strict final `108 loaves` math grading run by default. Executing generated Python (`merge_intervals` `6` unit tests on prompt 5) ran automatically in the historical v2.1 Gemma/Inkling runs and is opt-in via `--exec-generated-python` on current `HEAD` (disabled by default for untrusted checkpoints; when enabled inside an isolated container/VM, runs under `python3 -I` with scrubbed env, disposable tempdir, CPU/memory/fsize `RLIMIT`s, and a per-run nonce JSON proof verifying all `6/6` cases). Verbatim prompts:

```text
p1_expository_bandwidth:      Write a clear, well-structured paragraph explaining why memory bandwidth rather than floating-point compute limits single-user autoregressive LLM decoding on modern GPUs.
p2_narrative_midnight_flight: Write a short, vivid scene about an engineer debugging a faint telemetry signal on a rainy midnight flight.
p3_historical_turing_1936:    Write a brief essay explaining why Alan Turing's 1936 paper 'On Computable Numbers' mattered for the birth of modern computing.
p4_math_bakery_word_problem:  A bakery bakes 160 loaves of bread in the morning. It sells 3/8 of them before noon, then bakes 44 more loaves in the afternoon, and sells 25% of all available loaves before closing. How many loaves are left at the end of the day? Show your steps clearly and state the final answer.
p5_code_merge_intervals:      Write a short, clean Python function merge_intervals(intervals) that merges overlapping [start, end] intervals, followed by a brief prose explanation of its time and space complexity.
```

---

## 2. Flagship Model 1: `google/gemma-4-26B-A4B-it` (Raw `BF16`, Apple M3 Ultra)

`Gemma4ForConditionalGeneration` has `25.806B` total parameters (`48.07 GiB` full VLM `BF16`; `47.00 GiB` text-only excluding the `0.573B` / `1.07 GiB` vision tower), with `24.483B` parameters (`94.88%` total, `97.03%` of LM) quantized across `205` `nn.Linear` projections and `30 x 128` fused `Gemma4TextExperts` (`7,885` weight matrices). On Apple M3 Ultra (96 GB unified memory, 28-core POSIX `pthread` `libeuq_imix.dylib` + MPS, receipt `v21_gemma4_26b_a4b_it.json`), calibration on `train.txt` (`32,768` corpus tokens; `33,920` forward positions including the 18-token turn header) took `329.66 s` (`median CV(d^2) = 11.83`, `max CV(d^2) = 37.58`, `max_channel / rms = 44.60x`) and `validation.txt` (`16,384` corpus tokens; `16,960` forward positions) took `149.89 s` (`max / rms = 45.41x`). All `9` `W4A16` methods ran as benchmark simulations over all `570` non-overlapping chunks (`291,270` scored tokens of `292,281`, prepending Gemma-4's unscored 18-token turn header).

| Method | Payload bpw | Total / Text GiB | Quant Time (s) | Common `valSQNR` (dB) | Common `uSQNR` (dB) | Framed WT2 PPL | Mean Entropy `H` | WT2 `2,044`-pos KL (Top-1) | Prose `160`-pos KL (`p99`, Top-1) | Surf / Task / EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **`BF16` (Raw)** | `16.00` | `48.07` / `47.00` | `16.8` | ref | ref | `29.1076` | `0.8153` | `0.00000` (`100.00%`) | `0.00000` (`0.000`, `100.00%`) | `5/5` / `5/5` / `4/5` |
| `NVFP4-RTN` | `4.50` | `15.29` / `14.22` | `104.0` | `20.586` | `20.463` | `27.9235` | `0.9290` | `0.19209` (`85.86%`) | `0.04203` (`0.479`, `94.38%`) | `5/5` / `5/5` / `4/5` |
| `NVFP4-4/6` (`256`-bound) | `4.50` | `15.29` / `14.22` | `119.0` | `21.054` | `21.220` | `27.8993` | `0.9153` | `0.18795` (`86.45%`) | `0.03507` (`0.550`, `95.62%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-NVFP4-Stock` (Drop-In)** | `4.50` | `15.29` / `14.22` | `199.9` | **`24.294`** | **`21.478`** | `28.3034` | `0.8602` | **`0.09025` (`90.46%`)** | **`0.01646` (`0.208`, `97.50%`)** | **`5/5` / `5/5` / `5/5`** |
| **`EUQ-NVFP4+` (FWHT-16)** | `4.50` | `15.29` / `14.22` | `255.3` | **`25.278`** | `20.885` | `27.8596` | `0.8521` | **`0.08871` (`91.14%`)** | `0.02313` (`0.297`, `96.88%`) | `5/5` / `5/5` / `4/5` |
| `EUQ-LM4` (0-calib) | `4.25` | `14.58` / `13.51` | `128.6` | `20.751` | **`21.560`** | `30.1731` | `0.8520` | `0.22342` (`85.57%`) | `0.05626` (`0.671`, `94.38%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-4` (`euq_imix_lm4`)** | `4.25` | `14.58` / `13.51` | `244.3` | **`25.165`** | `20.357` | `30.0782` | **`0.8127`** | **`0.08338` (`91.78%`)** | `0.03035` (`0.588`, `95.62%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-12G` (`euq_12g_mix`)** | `3.32` | `11.92` / `10.85` | `209.5` | `20.805` | `14.549` | `28.5880` | `0.8817` | **`0.18375` (`86.84%`)** | `0.05256` (`0.728`, `95.62%`) | **`5/5` / `5/5` / `5/5`** |
| `EUQ-3` (`euq_imix_q3h`) | `3.25` | `11.73` / `10.66` | `203.0` | `18.907` | `14.323` | `26.4444` | `1.0001` | `0.28183` (`83.07%`) | `0.10326` (`1.180`, `93.75%`) | `5/5` / `5/5` / `5/5` |

### Key Findings on `Gemma-4-26B-A4B-it`

1. **Zero-Rotation `EUQ-NVFP4-Stock` vs Exact `256`-Bound `NVFP4-4/6`:** Using `59` graph-folded RMSNorm groups, `60` shared fusion-group global scales, and zero online rotation, `EUQ-NVFP4-Stock` cuts `2,044`-position WikiText-2 KL by `52.0%` (`0.09025` vs `0.18795`), cuts `160`-position prose KL by `53.1%` (`0.01646` vs `0.03507`, `p99` `-62.1%`), improves common held-out `valSQNR` by `+3.24 dB` (`24.294` vs `21.054 dB`), and beats `4/6` on common unweighted `uSQNR` (`21.478` vs `21.220 dB`).
2. **WikiText-2 Perplexity Inversion & Output Entropy Diagnostics:** On post-trained `Gemma-4-26B-A4B-it`, higher distortion coincides with higher output entropy across the NVFP4 and `EUQ-3` rows (`EUQ-NVFP4-Stock`: `wt2KL = 0.09025, H = 0.8602`; `NVFP4-4/6`: `0.18795, H = 0.9153`; `NVFP4-RTN`: `0.19209, H = 0.9290`; `EUQ-3`: `0.28183, H = 1.0001` vs `BF16` `H = 0.8153`), flattening sharp probability peaks and lowering OOD Wikipedia NLL (`EUQ-3` hits `PPL = 26.4444` despite having the worst `wt2KL = 0.28183` and worst `valSQNR = 18.907 dB`). Entropy is not universally monotonic in KL across all codecs — uncalibrated `EUQ-LM4` is an explicit counterexample (`wt2KL = 0.22342`, `H = 0.8520`, `PPL = 30.1731` vs `NVFP4-RTN` `wt2KL = 0.19209`, `H = 0.9290`, `PPL = 27.9235`) — so `wt2KL`, `valSQNR`, prose KL, and `5/5` task checks (incl. `6/6` executed Python tests on prompt 5) remain the primary fidelity signals rather than raw Wikipedia PPL alone.
3. **`EUQ-4` and `EUQ-12G` Trade-Offs:** At `4.25 bpw` (`14.58 GiB` VLM / `13.51 GiB` text), `EUQ-4` achieves the lowest `2,044`-position WikiText-2 KL (`0.08338`, `-55.6%` vs `4/6`, `91.78%` Top-1) and closest entropy to `BF16` (`0.8127` vs `0.8153`), while `EUQ-NVFP4-Stock` holds lower `160`-position prose KL (`0.01646` vs `0.03035`, `156/160` vs `153/160` Top-1 — note `160` positions across `5` prompts carry modest statistical power). At `3.32 bpw`, `EUQ-12G` reduces estimated weight storage by a matched `3.37 GiB` vs `NVFP4` (`11.92` vs `15.29 GiB` VLM; `10.85` vs `14.22 GiB` text-only) and achieves `0.18375` WikiText-2 KL vs `4/6`'s `0.18795` (`86.84%` vs `86.45%` Top-1), cutting WikiText-2 KL by `34.8%` vs uniform `EUQ-3` (`0.28183`) for `+0.07 bpw`.
4. **Full `512`-Token Prose & Scope Notes:** Every one of the `9` methods passes `5/5` surface integrity, `5/5` task grading (`final_108=True steps=True` on prompt 4 and `6/6` subprocess-executed `merge_intervals` unit tests on prompt 5), with `eos = 5/5` on `EUQ-NVFP4-Stock`, `EUQ-12G`, and `EUQ-3` and `eos = 4/5` (creative narrative `p2` reaching `512` tokens) on `BF16` and the other five methods. `W4A4` evaluation on Apple MPS was omitted after timing `nvfp4_rtn_w4a4` at `107 tok/s` (~45 min/method), and `EUQ-12G`'s `10.85 GiB` text / `11.92 GiB` VLM numbers are estimated weight storage (not live 12 GB GPU inference).

---

## 3. Live Unmodified `vLLM 0.15.0` Serving Proof (`allenai/OLMoE-1B-7B`)

We exported real `allenai/OLMoE-1B-7B` (`6.92B` total, `64`-expert sparse MoE, `12.89 GiB` raw `BF16`) via `tools/euq_convert.py --tier p4p --format nvfp4-stock --verify` and loaded the serialized checkpoint directly into unmodified **`vLLM 0.15.0`** (`compressed-tensors 0.13.0`, `torch 2.9.1+cu128`, Marlin FP4 MoE backend on RTX 3090 `sm_86`, receipt `vllm_live_load_receipt.json`).

| Check / Metric | `BF16` Baseline (`vLLM 0.15.0`) | **`EUQ-NVFP4-Stock` (`vLLM 0.15.0`, Marlin FP4 MoE)** | Delta / Verification |
|---|---:|---:|---|
| O(1)-RAM Disk-Reload `--verify` | — | `3,136/3,136` matrices + `83` exempt keys PASS | `max_abs_err = 1.00e-7`, `0` missing keys |
| Fusion-Group Shared Global Scales | — | `16/16` QKV + `1,024/1,024` MoE `gate_proj`/`up_proj` | **`0` mismatches**, `15` folded RMSNorms |
| `vLLM` Schema & Fusion Warnings | `0` | **`0`** (`0` `w1/w3` mismatch warnings, `0` `euq_metadata` in `config.json`) | Exact `CompressedTensorsConfig` pass |
| Live `vLLM` Model Memory (`gpu_model_runner`) | `12.89 GiB` | **`3.90 GiB`** | **`3.31x` smaller** |
| Live `vLLM` Model Weight Load Time | `190.22 s` (`207.37 s` init) | **`44.09 s`** (`73.67 s` init) | **`4.31x` faster load** |
| Single Batched `llm.generate()` (`5 x 512 = 2,560` tok, incl. prompt) | `435.86 tok/s` (`5.87 s`) | **`1,076.16 tok/s`** (`2.38 s`) | **`2.47x` batched serving throughput** |
| Live `vLLM` WikiText-2 Test PPL (`32` chunks, `16,352` tok) | `10.3696` | **`10.7122`** (`ΔPPL = +0.3426`, `+3.30%`) | **`91.21%` exact Top-1 (`14,914/16,352`; `1,438` diffs)** |
| `--w4a4` Export Schema & Disk Audit | — | `3,136/3,136` + `3,136` calibrated `input_global_scale` PASS | Validated by `compressed-tensors 0.13.0` + `vLLM 0.15.0` |

**Scope Notes:** `vLLM 0.15.0` does not yet register `Gemma4ForConditionalGeneration` or `Qwen3_5ForConditionalGeneration` (`OlmoeForCausalLM` is the supported modern MoE architecture in `vLLM 0.15.0`). On RTX 3090 (`sm_86`), `vLLM` dispatches `NVFP4` via its weight-only Marlin FP4 MoE kernel; native Blackwell `sm_100`/`sm_120` `W4A4` serving remains unmeasured. Because `OLMoE-1B-7B` is a pre-trained base checkpoint without chat tuning, greedy `temp=0` instruction prompts loop `5/5` times in both `BF16` and `EUQ-NVFP4-Stock` (`0` `U+FFFD` in both). Live `vLLM` WikiText-2 `prompt_logprobs` comparison against `BF16` (`16,352` tokens, `91.21%` Top-1, `1,438` diffs, `+3.30%` PPL) confirms live compatibility and expected quantization-level fidelity alongside `max_abs_err = 1.00e-7` disk-reload `--verify` (while comparison against `BF16` alone does not replace a matched quantized reference).

---

## 4. Native `.eukc v1` in `eureka-engine`: `Inkling-2-Mini` (RTX 3090 Real Weights)

Real-weight execution in `eureka-engine` on RTX 3090 (`ctx = 4096`, `max_tokens = 512`, receipt `prose_results_v21.json`) using balanced 5-prompt `160`-position fresh-context KL/Top-1, `5/5` task checks (incl. isolated `python3 -I` execution of `6/6` `merge_intervals` unit tests on prompt 5 & strict `108 loaves`) on both `plain_b1` and `dspark_tree5`, and exclusive per-PID `nvidia-smi` VRAM measurement. Full verbatim outputs live in [`PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md).

| Cartridge (Reference: `SQ-20` `18.02 GiB`) | File (GiB) | Exclusive PID VRAM (Load / +DSpark) | Plain Coh / Task / EOS | Tree-5 Coh / Task / EOS | Plain B=1 (tok/s) | Tree-5 (tok/s) | Tree-5 Exact | `160`-pos KL (`p99`) | `160`-pos Top-1 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| **`SQ-20` (Baseline)** | `18.02` | `19.35 / 19.59 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `108.2` | `126.2` | `1/5` | `0.00000` (ref) | `100.00%` |
| `EUQ-LoopMix-QUALITY` | `12.61` | `13.58 / 13.97 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `171.5` | `183.6` | `0/5` | `0.03740` (`0.324`) | `92.50%` (`148/160`) |
| `EUQ-LoopMix-BALANCED` | `12.48` | `13.46 / 13.85 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `172.9` | `190.5` | `1/5` | `0.03150` (`0.212`) | `96.25%` (`154/160`) |
| **`EUQ-iMix-BALANCED`** | `12.48` | `13.46 / 13.85 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `171.1` | `190.9` | `1/5` | **`0.03064`** (`0.220`) | `94.38%` (`151/160`) |
| `EUQ-LoopMix-TURBO` | `10.86` | `11.83 / 12.22 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `182.0` | `199.0` | `1/5` | `0.04900` (`0.487`) | `94.38%` (`151/160`) |
| **`EUQ-iMix-TURBO`** | `10.86` | **`11.83 / 12.22 GiB`** | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | **`181.9`** (`1.68x`) | **`212.8`** (`1.69x`) | `0/5` | **`0.04587`** (`0.371`) | `95.62%` (`153/160`) |

- **12 GB Process VRAM Boundary & Runtime Notes:** `EUQ-iMix-TURBO` (`10.86 GiB`) uses `11.83 GiB` load / `11.84 GiB` plain B=1 (`dev post-load 12.08 GiB`) and `12.22 GiB` `+DSpark` at `ctx=4096` (`11.77 / 11.78 / 12.13 GiB`, `dev post-load 12.02 GiB`, `181.5 / 212.3 tok/s` at `ctx=2048`). Physical 12 GB card boot testing remains queued. Offline `iMix` repacking preserves the `.eukc v1` byte layout with no extra online transform (`171.1` vs `172.9 tok/s`, `-1.06%` in single-run plain decode; paired repeated timing unmeasured). Note `SQ-20` itself is already a quantized reference cartridge (`2,560` MoE experts in `L0..L19` pre-quantized in `SF4` out of `3,072` across `24` layers), and `dspark_tree5` batched FP16/FMA reduction order alters greedy trajectories relative to `plain_b1` on `4/5`–`5/5` prompts while all `30/30` Tree-5 generations pass `5/5` surface integrity, `5/5` EOS, and `5/5` task checks (incl. `6/6` executed Python tests on prompt 5 & strict `108 loaves`).
- **Live Bend App / `eureka-engine` 112-Case E2E Corpus (RTX 3090, `0` OOM):** `Inkling-2-Mini-EUQ-iMix-{TURBO,BALANCED}.eukc` verified end-to-end through the native desktop server in `eureka-engine` at **`115–296.4 tok/s`** with exact `1,580`-token needle recall (`Inkling-2-Mini-SQ-10.strata` baseline `214.5 tok/s`).

---

## 5. Synthetic Matrix & Historical Silicon Reference Receipts

All measurements below are **strictly separated** from real-weight inference runs in Sections 2–4:

- **Synthetic Held-Out Matrix Regimes (`tests/test_euq_imix.c`, `N=256, K=512`, disjoint `M_cal=64` / `M_eval=64`, post-P0.5 `256`-bound `4/6`):** Under heavy-tailed LLM outliers (`2%` channels at `65x–150x`), `EUQ-NVFP4+` reaches `40.20 dB` W4A16 (`33.33 dB` W4A4) and `EUQ-4` reaches `39.90 dB` vs `20.42 dB` Stock RTN `NVFP4` and `21.25 dB` `NVFP4-4/6`. Under pure i.i.d. Gaussian activations (`0` outliers), the `CV(d^2) >= 0.35` gate disables scaling (`alpha = 0.00`), yielding `21.83 dB` (`EUQ-NVFP4+`) and `21.70 dB` (`EUQ-4`) vs `21.23 dB` `NVFP4-4/6` (zero Gaussian regression).
- **Apple M3 Ultra Metal 4.1 Cold-DRAM Synthetic 48-Visit Suite (`eureka-engine` `0e8dd8d8`, `m3u_peak_v5_m41_receipt.json`, `1675/1675 PASS`, `0` NaNs — NOT real-weight inference):** All-4-bit `v5 M3U-PEAK` (`LM4`/`H4`) achieves `75.46` wall / `84.17` GPU tok/s B=1 (`13.25 / 11.88 ms`) and `27.22 ms` M=5 verify, beating sub-4-bit `v5 TURBO` (`67.82` wall / `74.94` GPU tok/s, `30.54 ms` M=5) by `+11.3%` in M=1 decode and `+12.2%` in M=5 verify because Apple AGX lacks CUDA's sub-4-bit `prmt.b32` + `dp4a` unpack path. Real-weight M3 Ultra inference remains queued.
- **Standalone Micro-Kernel Bandwidth (`effortless-eureka` telemetry, 192 MiB L2 flush, 51-rep median, `0` memcheck errors):** `Q8_SPLIT` M=1 achieves `1,452.42 GB/s` on NVIDIA B200 (`SM100`), `1,236.65 GB/s` on H100 (`SM90a`), `715.42 GB/s` (`89.4%` of `800 GB/s` theoretical peak; `751 GB/s` peak observed, `93.9%`) on Apple M3 Ultra, `671.15 GB/s` on RTX PRO 6000 (`SM120a`), and `651.48 GB/s` on RTX 3090 (`SM86`).

---

## 6. Explicit Limitations & Exact Reproduction Commands

1. **Unbenchmarked External Baselines (P1 Priority):** This research preview compares `EUQ v2.1` against raw `BF16`, Stock `NVFP4-RTN`, and exact `256`-bound `NVFP4-4/6`. Head-to-head matched-size benchmarks against **NVIDIA ModelOpt NVFP4**, **MR-GPTQ** (`arXiv:2509.23202`), **AWQ**, **GPTQ**, **AutoRound**, **QuaRot / SpinQuant + NVFP4**, **matched-size `llama.cpp` GGUF (`Q4_K_M`, `IQ4_XS`, `IQ4_NL`, `UD-Q4_K_XL`, `IQ3_M`)**, and training-assisted **NVIDIA QAD** are not yet collected.
2. **Native Blackwell `W4A4` Throughput Unmeasured:** Online `Block-FWHT-16` plus activation scale search is an input-side transform (`64` adds/subs per 16-wide block plus candidate evaluation). Native Blackwell `OMMA.SF` / `tcgen05` throughput for `EUQ-NVFP4+` `W4A4` is unmeasured; only zero-rotation `EUQ-NVFP4-Stock` W4A16 has been live-served (via `vLLM 0.15.0` Marlin FP4 MoE on RTX 3090).
3. **Generic `.eukc` Archive vs Dedicated Native Runtimes:** `tools/euq_convert.py --tier 12gb --format eukc-12gb` writes an experimental self-contained archive (`model.eukc` stamped `EUQ_VERDICT_UNVERIFIED` + `exempt_bf16.safetensors` + conditional `euq_chan_scales.safetensors` when nonzero `alpha` channel scaling is active + `euq_manifest.json` containing reversible `tensor_map`, `codec_histogram`, and `max_abs_err: null` on archive and any skipped-verify path), structurally validated by `euq-cli verify` and companion safetensors SHA-256/shape/dtype checks (`euq-cli verify --strict` refuses `UNVERIFIED` packs by design). Native `.eukc v1` inference currently ships in `eureka-engine` for `Inkling-2-Mini`; generic Gemma/OLMoE `.eukc` loaders are not part of this repository.
4. **SGLang & TensorRT-LLM Live Load Unverified:** `EUQ-NVFP4-Stock` passes `compressed-tensors 0.13.0` schema validation and live `vLLM 0.15.0` loading on `OlmoeForCausalLM`, but direct live-load receipts on `SGLang` and `TensorRT-LLM` remain to be collected.
5. **Lean Proof Scope:** Our `26` Lean `v4.37.1` theorems certify exact algebraic, bit-codec, and layout invariants (`0` Mathlib, `0` sorry, `0` custom axioms). They do **not** verify C/CUDA implementation equivalence, floating-point rounding error, coordinate-descent convergence, or end-to-end KL/PPL bounds.

### Exact Reproduction Commands

All builds write strictly to scratch directories outside the repository (`OUT=/tmp/eureka-quant-build`):

```bash
# 1. Build euq-cli + libeuq_imix & run GCC/Clang OpenMP+CRC32C, Python audit, and Lean 4.37.1 (26 core theorems)
make OUT=/tmp/eureka-quant-build build lib-imix test-gcc test-asan test-python test-lean

# 2. Reproduce Gemma-4-26B-A4B-it v2.1 benchmark on Apple Silicon MPS (exact recorded framing)
#    (Add --exec-generated-python only inside an isolated container/VM to execute prompt 5 code.)
python3 tools/bench_bf16_models.py \
  --model google/gemma-4-26B-A4B-it \
  --label Gemma-4-26B-A4B-it \
  --wikitext-dir /path/to/wikitext-2-raw-v1 \
  --lib /tmp/eureka-quant-build/libeuq_imix.dylib \
  --device mps \
  --ppl-prefix $'<bos><|turn>user\nContinue the Wikipedia article.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>' \
  --out /tmp/euq-v21/v21_gemma4_26b_a4b_it.json \
  --methods bf16,nvfp4_rtn,nvfp4_46,euq_nvfp4_stock,euq_nvfp4_plus,euq_lm4,euq_imix_lm4,euq_12g_mix,euq_imix_q3h \
  --max-new-tokens 512

# 3. Export vLLM-ready EUQ-NVFP4-Stock checkpoint with O(1)-RAM fail-closed disk --verify
python3 tools/euq_convert.py \
  --model allenai/OLMoE-1B-7B-0924 \
  --out /tmp/euq-export/olmoe-euq-nvfp4-stock \
  --tier p4p --format nvfp4-stock \
  --calib-file /path/to/wikitext-2-raw-v1/train.txt \
  --lib /tmp/eureka-quant-build/libeuq_imix.so --verify

# 4. Export experimental EUQ-12G archive (.eukc + exempt_bf16.safetensors + euq_manifest.json)
#    (Pass --calib-prefix matching step 2 or --load-imatrix to share calibration exactly.)
python3 tools/euq_convert.py \
  --model google/gemma-4-26B-A4B-it \
  --out /tmp/euq-export/gemma4-26b-euq-12gb \
  --tier 12gb --format eukc-12gb \
  --calib-file /path/to/wikitext-2-raw-v1/train.txt \
  --lib /tmp/eureka-quant-build/libeuq_imix.so --verify
```

For cloud export with tested dependency ranges and GPU/host-RAM preflight, see [`notebooks/euq_convert_colab.ipynb`](../notebooks/euq_convert_colab.ipynb).
