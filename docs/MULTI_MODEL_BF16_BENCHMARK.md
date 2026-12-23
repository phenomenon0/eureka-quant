# Multi-Model Quantization & Live Serving Benchmark (`eureka-quant` EUQ v2.1)

| Provenance | Value |
|---|---|
| **Scope** | Research-preview codec & exporter benchmark (post-audit v2.1 receipts only; zero pre-audit rows retained) |
| **Code & Tools** | `include/euq_imix.h`, `src/euq_imix.c`, `tools/euq_graph.py`, `tools/bench_bf16_models.py`, `tools/euq_convert.py`, `notebooks/euq_convert_colab.ipynb` |
| **Formal Proofs** | `lean/EurekaQuant/` (Lean `v4.37.1`, `81` machine-checked algebraic, bit-packing, and layout theorems; `0` Mathlib, `0` sorry, `0` custom axioms) |
| **Evaluated Systems** | (1) `google/gemma-4-26B-A4B-it` (raw `BF16` 26B MoE, Apple M3 Ultra 96 GB), (2) `Inkling-2-Mini` (~55B Looped MoE native `.eukc v1`, RTX 3090), (3) `allenai/OLMoE-1B-7B` live unmodified `vLLM 0.15.0` Marlin FP4 MoE (RTX 3090) |
| **Calibration / Eval Split** | Strictly disjoint: `wikitext-2-raw-v1/train.txt` (`32,768` tokens, fit) vs `validation.txt` (`16,384` tokens, common SQNR) vs full `test.txt` (`291,270` scored tokens) + `5` held-out prompts (`512`-token greedy, executed unit tests) |

---

## Abstract

We evaluate the `eureka-quant` (`EUQ v2.1`) zero-dependency C11 quantization codecs, graph-aware exporter, and native `.eukc v1` runtime against raw `BF16`, Stock RTN `NVFP4` (`4.50 bpw`, OCP `FP4 E2M1` + `g=16` `FP8 UE4M3FN`), and the exact published Four Over Six (`arXiv:2512.02010` §3.1, `A / (6 * 256) = A / 1536`) `NVFP4-4/6` baseline. Startup self-tests executed before the recorded `Gemma-4-26B-A4B-it` run (`ea648f3`) verify `126/126` IEEE round-to-nearest-even `FP8 E4M3FN` midpoint parity between C11 and Python, `3.81e-6` zero-quant identity round-trip error, `137.28–144.61 dB` (`<= 5.7e-6`) C11-vs-MPS dynamic-oracle `W4A4` parity, and `0` C-interface batch-vs-scalar diffs on the `48x128` self-test. The committed regression suite (`tests/test_euq_python_audit.py`, `tests/test_euq_imix.c`) additionally verifies `132.23–134.77 dB` CPU `W4A4` parity, causal static-scale future-token invariance, `0/816` padded `48x17` H16 weight diffs, and a real serialized HF `OlmoeForCausalLM` round-trip with independent calibration (`0/131,072` stock NVFP4 diffs with exact folded RMSNorms; `<= 1e-3` rotated H16 tolerance).

On flagship `google/gemma-4-26B-A4B-it` (`48.07 GiB` full VLM / `47.00 GiB` text-only raw `BF16`, `24.48B` = `97.03%` of LM quantized across `7,885` matrices), our zero-rotation stock export **`EUQ-NVFP4-Stock`** (`--format nvfp4-stock`, `4.50 bpw`, `59` graph-folded RMSNorms, `60` shared fusion-group global scales, no Hadamard rotation) cuts `2,044`-position WikiText-2 KL by `52.0%` (`0.09025` vs `0.18795`) and `160`-position prose KL by `53.1%` (`0.01646` vs `0.03507`) relative to exact `256`-bound `NVFP4-4/6`, while improving common held-out `validation.txt` global energy-ratio SQNR by `+3.24 dB` (`24.294` vs `21.054 dB`) and unweighted SQNR by `+0.26 dB` (`21.478` vs `21.220 dB`). Adding `Block-FWHT-16` (`EUQ-NVFP4+`) lifts held-out `valSQNR` to `25.278 dB` (`+4.22 dB`), and `4.25 bpw` **`EUQ-4`** (`euq_imix_lm4`, `14.58 GiB` VLM / `13.51 GiB` text) achieves the lowest WikiText-2 KL (`0.08338`, `-55.6%` vs `4/6`) at `5.6%` fewer weight bits. Our mixed **`EUQ-12G`** recipe (`EUQ-4` attention/dense + `EUQ-3` MoE, `3.32 bpw`, `10.85 GiB` estimated text-only weight storage / `11.92 GiB` full VLM — `3.37 GiB` smaller than `NVFP4`) achieves `0.18375` WikiText-2 KL (edging out `4.50 bpw` `4/6` at `0.18795`).

To verify unmodified third-party serving end-to-end, we exported `allenai/OLMoE-1B-7B` via `tools/euq_convert.py --format nvfp4-stock --verify` (`3,136/3,136` disk-reloaded matrices `max_abs_err = 1.00e-7`, `1,040/1,040` QKV and MoE `gate_proj`/`up_proj` fusion groups matched) and loaded it directly in unmodified **`vLLM 0.15.0`** (`compressed-tensors 0.13.0`, Marlin FP4 MoE backend on RTX 3090): `0` schema errors, `0` fused-scale warnings, `3.90 GiB` vs `12.89 GiB` `BF16` (`3.31x` smaller), `1,076.16` vs `435.86 tok/s` batched generation (`2.47x`), and `16,352`-token live WikiText-2 PPL `10.7122` vs `10.3696` (`91.21%` exact Top-1). On native `.eukc v1` `Inkling-2-Mini` (RTX 3090, balanced 5-prompt `160`-pos KL, `5/5` task checks incl. `6/6` executed Python tests on prompt 5 & strict `108 loaves` on both plain and Tree-5), `EUQ-iMix-TURBO` (`10.86 GiB`) runs at `181.9 tok/s` plain (`1.68x` vs `SQ-20` `108.2`) and `212.8 tok/s` Tree-5 (`1.69x` vs `126.2`) using `11.84 GiB` exclusive per-PID VRAM for plain decode at `ctx=4096` (`11.78 GiB` at `ctx=2048`), while `+DSpark Tree-5` uses `12.22 GiB` (`12.13 GiB` at `ctx=2048`).

We treat this release strictly as a verified research preview and codec suite, not a claim of universal superiority: competitive PTQ baselines (`NVIDIA ModelOpt`, `MR-GPTQ`, `AWQ`, `GPTQ`, `AutoRound`, `QuaRot`/`SpinQuant`, matched-size `GGUF`, and training-assisted `QAD`), native Blackwell `W4A4` serving throughput, and physical 12 GB card boot runs remain unmeasured and are enumerated in Section 6.

---

## 1. Public Formats & Preset Definitions

`eureka-quant` exposes three core quantization formats plus a zero-rotation stock NVFP4 export profile (`EUQ-NVFP4-Stock`). Hardware presets (`EUQ-12G`, `M3U-PEAK`, `BALANCED`, `TURBO`, `QUALITY`) mix these codecs per layer rather than defining separate binary formats:

| Format / Profile | Internal ID (`euq_convert.py` / Bench) | Payload bpw | Key Mechanism | Verified Serving Status Today |
|---|---|---:|---|---|
| **`EUQ-NVFP4-Stock`** | `nvfp4-stock` / `euq_nvfp4_stock` | `4.50` | Graph-safe RMSNorm folding (`euq_graph.py`) + shared QKV & MoE Gate/Up global scales + heuristic `UE4M3FN` tick search (`--rotation none`, zero FWHT) | **Live-verified on `OlmoeForCausalLM` (W4A16 Marlin FP4 MoE) in unmodified `vLLM 0.15.0`** (`compressed-tensors 0.13.0`, `0` schema/fusion warnings); `--w4a4` schema validated |
| **`EUQ-NVFP4+`** | `nvfp4-plus --rotation hadamard16` / `euq_nvfp4_plus` | `4.50` | `iMix` diagonal scaling + `Block-FWHT-16` + `UE4M3FN` tick search + ridge-regularized weighted Hadamard CD | Research export (`--w4a4` disabled for rotated `hadamard16` until transformed activation calibration is wired) + `W4A16` & causal-static `W4A4` numerical simulation (Blackwell throughput unmeasured) |
| **`EUQ-4`** | `eukc-lm4` / `euq_imix_lm4` (0-calib: `euq_lm4`) | `4.25` | `Block-FWHT-64` + 16-level Lloyd-Max + `iMix` CD (`-5.6%` payload bits vs `NVFP4`) | Native `.eukc v1` in dedicated `Inkling-2-Mini` engine (`eureka-engine`); experimental archive (`exempt_bf16.safetensors` + `tensor_map`) for generic HF models |
| **`EUQ-3`** | `eukc-12gb` MoE experts / `euq_imix_q3h` | `3.25` | 3-plane 8-level Lloyd-Max (`q2`/`scales`/`q1`, CUDA shifts/masks/`prmt.b32`/dot; `-27.8%` payload bits vs `NVFP4`) | Native `.eukc v1` on CUDA in `Inkling-2-Mini`; Apple Silicon planner (`M3U-PEAK`) keeps all-4-bit `EUQ-4` to avoid AGX ALU drag |

Note the exact policy distinction between our two low-VRAM MoE presets: **`EUQ-12G`** (`euq_12g_mix`, benchmarked on `Gemma-4-26B-A4B-it`) assigns `EUQ-4` (`4.25 bpw`) to 100% of attention/dense linear layers and `EUQ-3` (`3.25 bpw`) to all MoE experts; **`Inkling-2-Mini` `EUQ-iMix-TURBO`** (`src/euq_llm.c`) mixes `H4`, `LM4`, `Q3H`, and `Q25H` specifically for Inkling's 48-visit looped core.

---

## 2. Measurement Methodology & Startup Verification

Every raw-`BF16` benchmark run in `tools/bench_bf16_models.py` enforces six controls added after our external audit:

1. **Three-Way Disjoint Splits:** Fitting uses `wikitext-2-raw-v1/train.txt` (`64 x 512 = 32,768` tokens, SHA-256 `fc1dd287...`). Common held-out weighted SQNR uses `wikitext-2-raw-v1/validation.txt` (`32 x 512 = 16,384` tokens, SHA-256 `8ef74978...`), applied **identically** to every baseline and EUQ method via a global signal-to-error energy ratio `10 * log10(sum ||W diag(rms_val)||^2 / sum ||(W - Wq) diag(rms_val)||^2)` alongside global unweighted SQNR. Perplexity uses `wikitext-2-raw-v1/test.txt` (SHA-256 `bbf94c53...`).
2. **Exact Four Over Six Baseline (`arXiv:2512.02010` §3.1):** `nvfp4_46` uses the exact published global scale `A / (6 * 256) = A / 1536` across both C11 and Python, with aligned zero-underflow handling between `nvfp4_rtn` and `nvfp4_46`.
3. **Historical Startup Self-Tests (`ea648f3`, Executed Live Before `Gemma-4-26B-A4B-it`) & Committed Regression Suite (`tests/test_euq_python_audit.py`):**
   - Historical Gemma startup run (`ea648f3`): exhaustive `FP8 E4M3FN` midpoint round-to-nearest-even parity (`126/126` exact), zero-quant `W4A4` identity round-trip (`max_abs_err = 3.81e-6`), dynamic-oracle `W4A4` MPS forward hook vs C11 `euq_nvfp4_matmul_w4a4` (seed `20261222`: `nvfp4_rtn_w4a4` `144.36 dB` [`3.8e-6`], `nvfp4_46_w4a4` `144.61 dB` [`1.9e-6`], `euq_nvfp4_plus_w4a4` `137.28 dB` [`5.7e-6`], fixing the pre-audit `0.205` / `49.91 dB` anchor bug), and `0` C-interface batch-vs-scalar diffs on the `48x128` self-test.
   - Committed regression suite (`tests/test_euq_python_audit.py` & `tests/test_euq_imix.c`, added on subsequent audit commits): CPU dynamic-oracle `W4A4` parity (`132.23–134.77 dB`), fail-closed static `W4A4` future-token invariance (`allow_dynamic_fallback=False`, `0` change to row 0 when one appended row of `1e6` values is added), `0/816` padded `48x17` H16 parity, and real serialized HF `OlmoeForCausalLM` round-trip with independent calibration (`0/131,072` stock NVFP4 diffs with exact folded RMSNorms; `<= 1e-3` rotated H16 tolerance).
4. **Causal Static-Scale `W4A4` Simulation:** In `bench_bf16_models.py`, static `W4A4` evaluation uses fixed per-layer `input_global_scale` calibrated solely on `train.txt` (`allow_dynamic_fallback=False` rejects missing/non-positive linear scales rather than falling back to batch-wide `x_amax`; fused MoE experts without direct per-expert hits may use a train-derived layer/median fallback, preserving strict causality). It remains a numerical simulation via quantized-dequantized FP32/BF16 matmul, not native Blackwell tensor-core execution.
5. **Same-Position WikiText-2 KL & Entropy Probe:** In addition to full test perplexity and `160`-position prose KL (`32` positions x `5` prompts starting from the first generated token), the harness records mean output entropy `H` over all scored test tokens and exact `KL(BF16 || quant)`, `p99 KL`, and Top-1 agreement over `4` test chunks (`2,044` identical WikiText-2 positions).
6. **Separated Surface Integrity, EOS Completion, Strict Math & Opt-In Executed Python Tests (`max_new_tokens = 512`):** All prompts run greedy (`temp=0`) up to `512` new tokens. Surface coherence (`0` `U+FFFD`, `0` non-whitespace control chars, `0` 4-gram loops, word floor), `eos` completion vs truncation, and strict final `108 loaves` math grading run by default; executing generated Python (`merge_intervals` `6` unit tests) is **opt-in** via `--exec-generated-python` (disabled by default for untrusted checkpoints; when enabled inside an isolated environment, runs under `python3 -I` with scrubbed env, disposable tempdir, CPU/memory/fsize `RLIMIT`s, and a per-run nonce JSON proof verifying all `6/6` cases). Verbatim prompts from `tools/bench_bf16_models.py`:

```text
p1_expository_bandwidth:     Write a clear, well-structured paragraph explaining why memory bandwidth rather than floating-point compute limits single-user autoregressive LLM decoding on modern GPUs.
p2_narrative_midnight_flight: Write a short, vivid scene about an engineer debugging a faint telemetry signal on a rainy midnight flight.
p3_historical_turing_1936:   Write a brief essay explaining why Alan Turing's 1936 paper 'On Computable Numbers' mattered for the birth of modern computing.
p4_math_bakery_word_problem: A bakery bakes 160 loaves of bread in the morning. It sells 3/8 of them before noon, then bakes 44 more loaves in the afternoon, and sells 25% of all available loaves before closing. How many loaves are left at the end of the day? Show your steps clearly and state the final answer.
p5_code_merge_intervals:     Write a short, clean Python function merge_intervals(intervals) that merges overlapping [start, end] intervals, followed by a brief prose explanation of its time and space complexity.
```

---

## 3. Flagship Model 1: `google/gemma-4-26B-A4B-it` (Raw `BF16`, 26B Sparse MoE)

`Gemma4ForConditionalGeneration` has `25.806B` total parameters (`48.07 GiB` full VLM `BF16`; `47.00 GiB` text-only excluding the `0.573B` / `1.07 GiB` vision tower), with `24.483B` parameters (`94.88%` total, `97.03%` of LM) quantized across `205` `nn.Linear` projections and `30 x 128` fused `Gemma4TextExperts` (`7,885` weight matrices). On Apple M3 Ultra (96 GB unified memory, 28-core POSIX `pthread` C11 `libeuq_imix.dylib` + MPS), calibration on `train.txt` (`32,768` corpus tokens; `33,920` forward positions including the 18-token turn header) took `329.66 s` (`median CV(d^2) = 11.83`, `max CV(d^2) = 37.58`, `max_channel / rms = 44.60x`) and `validation.txt` (`16,384` corpus tokens; `16,960` forward positions) took `149.89 s` (`max / rms = 45.41x`). All `9` `W4A16` methods ran as benchmark simulations over all `570` non-overlapping chunks (`291,270` scored tokens of `292,281`, prepending Gemma-4's unscored 18-token turn header).

| Method | Payload bpw | Total / Text GiB | Quant Time (s) | Common `valSQNR` (dB) | Common `uSQNR` (dB) | Framed WT2 PPL | Mean Entropy `H` | WT2 `2,044`-pos KL (Top-1) | Prose `160`-pos KL (`p99`, Top-1) | Surf / Task / EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **`BF16` (Raw)** | `16.00` | `48.07` / `47.00` | `16.8` | ref | ref | `29.1076` | `0.8153` | `0.00000` (`100.00%`) | `0.00000` (`0.000`, `100.00%`) | `5/5` / `5/5` / `4/5` |
| `NVFP4-RTN` | `4.50` | `15.29` / `14.22` | `104.0` | `20.586` | `20.463` | `27.9235` | `0.9290` | `0.19209` (`85.86%`) | `0.04203` (`0.479`, `94.38%`) | `5/5` / `5/5` / `4/5` |
| `NVFP4-4/6` (256-bound) | `4.50` | `15.29` / `14.22` | `119.0` | `21.054` | `21.220` | `27.8993` | `0.9153` | `0.18795` (`86.45%`) | `0.03507` (`0.550`, `95.62%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-NVFP4-Stock` (Drop-In)** | `4.50` | `15.29` / `14.22` | `199.9` | **`24.294`** | **`21.478`** | `28.3034` | `0.8602` | **`0.09025` (`90.46%`)** | **`0.01646` (`0.208`, `97.50%`)** | **`5/5` / `5/5` / `5/5`** |
| **`EUQ-NVFP4+` (FWHT-16)** | `4.50` | `15.29` / `14.22` | `255.3` | **`25.278`** | `20.885` | `27.8596` | `0.8521` | **`0.08871` (`91.14%`)** | `0.02313` (`0.297`, `96.88%`) | `5/5` / `5/5` / `4/5` |
| `EUQ-LM4` (0-calib) | `4.25` | `14.58` / `13.51` | `128.6` | `20.751` | **`21.560`** | `30.1731` | `0.8520` | `0.22342` (`85.57%`) | `0.05626` (`0.671`, `94.38%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-4` (`euq_imix_lm4`)** | `4.25` | `14.58` / `13.51` | `244.3` | **`25.165`** | `20.357` | `30.0782` | **`0.8127`** | **`0.08338` (`91.78%`)** | `0.03035` (`0.588`, `95.62%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-12G` (`euq_12g_mix`)** | `3.32` | `11.92` / `10.85` | `209.5` | `20.805` | `14.549` | `28.5880` | `0.8817` | **`0.18375` (`86.84%`)** | `0.05256` (`0.728`, `95.62%`) | **`5/5` / `5/5` / `5/5`** |
| `EUQ-3` (`euq_imix_q3h`) | `3.25` | `11.73` / `10.66` | `203.0` | `18.907` | `14.323` | `26.4444` | `1.0001` | `0.28183` (`83.07%`) | `0.10326` (`1.180`, `93.75%`) | `5/5` / `5/5` / `5/5` |

### Key Findings on `Gemma-4-26B-A4B-it`

1. **Zero-Rotation `EUQ-NVFP4-Stock` Outperforms Exact `256`-Bound `NVFP4-4/6` Across Every Distributional and SQNR Metric:** Using `59` graph-folded RMSNorm groups, `60` shared fusion-group global scales, and zero online rotation, `EUQ-NVFP4-Stock` cuts `2,044`-position WikiText-2 KL by `52.0%` (`0.09025` vs `0.18795`), cuts `160`-position prose KL by `53.1%` (`0.01646` vs `0.03507`, `p99` `-62.1%`), improves common held-out `valSQNR` by `+3.24 dB` (`24.294` vs `21.054 dB`), and beats `4/6` even on common unweighted `uSQNR` (`21.478` vs `21.220 dB`).
2. **WikiText-2 Perplexity Inversion & Output Entropy Diagnostics:** Measuring mean next-token entropy `H` and exact `2,044`-position WikiText-2 KL clarifies why raw Wikipedia PPL disagrees with distributional fidelity on post-trained `Gemma-4-26B-A4B-it`. For the NVFP4 and `EUQ-3` methods, higher distortion coincides with higher output entropy (`EUQ-NVFP4-Stock`: `wt2KL = 0.09025, H = 0.8602`; `NVFP4-4/6`: `0.18795, H = 0.9153`; `NVFP4-RTN`: `0.19209, H = 0.9290`; `EUQ-3`: `0.28183, H = 1.0001` vs `BF16` `H = 0.8153`), consistent with entropy softening flattening sharp probability peaks and lowering OOD Wikipedia NLL (making `EUQ-3` appear at `PPL = 26.4444` despite having the worst `wt2KL = 0.28183` and worst `valSQNR = 18.907 dB`). Entropy is not a universal monotonic function of KL across all codecs — uncalibrated `EUQ-LM4` is an explicit counterexample (`wt2KL = 0.22342`, `H = 0.8520`, `PPL = 30.1731` vs `NVFP4-RTN` `wt2KL = 0.19209`, `H = 0.9290`, `PPL = 27.9235`) — so `wt2KL`, `valSQNR`, prose KL, and `5/5` task checks (incl. `6/6` executed Python tests on prompt 5) remain the primary fidelity signals rather than raw Wikipedia PPL alone.
3. **`EUQ-4` and `EUQ-12G` Trade-Offs:** At `4.25 bpw` (`14.58 GiB` VLM / `13.51 GiB` text, `0.71 GiB` smaller than `NVFP4`), `EUQ-4` (`euq_imix_lm4`) achieves the best `2,044`-position WikiText-2 KL (`0.08338`, `-55.6%` vs `4/6`, `91.78%` Top-1) and closest entropy to `BF16` (`0.8127` vs `0.8153`), while `EUQ-NVFP4-Stock` holds lower `160`-position prose KL (`0.01646` vs `0.03035`, `156/160` vs `153/160` Top-1 — note `160` positions across `5` prompts carry modest statistical power). At `3.32 bpw`, `EUQ-12G` reduces estimated weight storage by a matched `3.37 GiB` vs `NVFP4` (`11.92` vs `15.29 GiB` VLM; `10.85` vs `14.22 GiB` text-only) and achieves `0.18375` WikiText-2 KL vs `4/6`'s `0.18795` (`86.84%` vs `86.45%` Top-1), while cutting WikiText-2 KL by `34.8%` vs uniform `EUQ-3` (`0.28183`) for `+0.07 bpw`.
4. **Full `512`-Token Executed Prose & Task Verification:** Every one of the `9` methods passes `5/5` surface integrity (`0` `U+FFFD`, `0` ctrl, `0` loops), `5/5` task grading (including strict `final_108=True steps=True` on Prompt 4 and **`6/6` subprocess-executed `merge_intervals` unit tests** on Prompt 5), with `eos = 5/5` on `EUQ-NVFP4-Stock`, `EUQ-12G`, and `EUQ-3` and `eos = 4/5` (creative narrative `p2` reaching `512` tokens) on `BF16` and the other five methods.
5. **Scope Notes:** `W4A4` evaluation on Apple MPS was omitted after timing `nvfp4_rtn_w4a4` at `107 tok/s` (~45 min/method), and `EUQ-12G`'s `10.85 GiB` text-only / `11.92 GiB` VLM figures are estimated weight storage (not live 12 GB GPU inference).

---

## 4. Live Unmodified `vLLM 0.15.0` Serving Proof (`allenai/OLMoE-1B-7B`)

To verify Bucket 1 third-party compatibility directly (rather than relying on offline packing tests), we exported real `allenai/OLMoE-1B-7B` (`6.92B` total, `64`-expert sparse MoE, `12.89 GiB` raw `BF16`) using `tools/euq_convert.py --tier p4p --format nvfp4-stock --verify` and loaded the serialized checkpoint directly into unmodified **`vLLM 0.15.0`** (`compressed-tensors 0.13.0`, `torch 2.9.1+cu128`) on RTX 3090 (`sm_86`, Marlin FP4 MoE backend).

| Check / Metric | `BF16` Baseline (`vLLM 0.15.0`) | **`EUQ-NVFP4-Stock` (`vLLM 0.15.0`, Marlin FP4 MoE)** | Delta / Verification |
|---|---:|---:|---|
| O(1)-RAM Disk-Reload `--verify` | — | `3,136/3,136` matrices + `83` exempt keys PASS | `max_abs_err = 1.00e-7`, `0` missing keys |
| Fusion-Group Shared Global Scales | — | `16/16` QKV + `1,024/1,024` MoE `gate_proj`/`up_proj` | **`0` mismatches**, `15` folded RMSNorms |
| `vLLM` Schema & Fusion Warnings | `0` | **`0`** (`0` `w1/w3` mismatch warnings, `0` `euq_metadata` in `config.json`) | Exact `CompressedTensorsConfig` pass |
| Live `vLLM` Model Memory (`gpu_model_runner`) | `12.89 GiB` | **`3.90 GiB`** | **`3.31x` smaller** |
| Live `vLLM` Model Weight Load Time | `190.22 s` (`207.37 s` init) | **`44.09 s`** (`73.67 s` init) | **`4.31x` faster load** |
| Live `vLLM` Single Batched `llm.generate()` (`5 x 512 = 2,560` tok, incl. prompt) | `435.86 tok/s` (`5.87 s`) | **`1,076.16 tok/s`** (`2.38 s`) | **`2.47x` batched serving throughput** |
| Live `vLLM` WikiText-2 Test PPL (`32` chunks, `16,352` tok) | `10.3696` | **`10.7122`** (`ΔPPL = +0.3426`, `+3.30%`) | **`91.21%` exact Top-1 (`14,914/16,352`)** |
| `--w4a4` Export Schema & Disk Audit | — | `3,136/3,136` + `3,136` calibrated `input_global_scale` PASS | Validated by `compressed-tensors 0.13.0` + `vLLM 0.15.0` |

**Honest Notes on the `vLLM` Proof:**
- `vLLM 0.15.0` does not yet register `Gemma4ForConditionalGeneration` or `Qwen3_5ForConditionalGeneration` (`OlmoeForCausalLM` is the supported modern MoE architecture in `vLLM 0.15.0`). On RTX 3090 (`sm_86`, no native FP4 tensor cores), `vLLM` dispatches `NVFP4` weights through its weight-only `MARLIN` FP4 MoE kernel; native Blackwell `sm_100`/`sm_120` `W4A4` serving remains unmeasured.
- Because `OLMoE-1B-7B` is a pre-trained base checkpoint without chat fine-tuning, greedy `temp=0` instruction prompting loops `5/5` times in both `BF16` (`0/5` surface coherent, `5/5` truncated at `512` tokens) and `EUQ-NVFP4-Stock` (`0/5` surface coherent, `5/5` truncated, `0` `U+FFFD` in both). Live `vLLM` WikiText-2 `prompt_logprobs` comparison against `BF16` (`16,352` scored tokens, `91.21%` Top-1, `1,438` differing positions, `+3.30%` PPL) confirms live compatibility and expected quantization-level fidelity alongside our `max_abs_err = 1.00e-7` disk-reload `--verify` (while comparison against `BF16` alone does not replace a matched quantized reference for isolating sub-threshold runtime differences).

---

## 5. Flagship Model 2: `Inkling-2-Mini` (~55B Looped MoE, Native `.eukc v1`)

Real-weight end-to-end execution on NVIDIA RTX 3090 (`ctx = 4096`, `max_tokens = 512`) using our balanced 5-prompt non-concatenated `160`-position KL/Top-1 probe (`32` next-token positions per prompt in fresh contexts), isolated `python3 -I` execution of `6/6` `merge_intervals` unit tests + strict `108 loaves` grading on **both** `plain_b1` and `dspark_tree5`, and exclusive per-PID `nvidia-smi` VRAM measurement. Full per-prompt tables and verbatim outputs live in [`docs/PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md).

| Cartridge (Reference: `SQ-20` `18.02 GiB`) | File (GiB) | Exclusive PID VRAM (Load / +DSpark) | Plain Coh / Task / EOS | Tree-5 Coh / Task / EOS | Plain B=1 (tok/s) | Tree-5 (tok/s) | Tree-5 Exact | `160`-pos KL (`p99`) | `160`-pos Top-1 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| **`SQ-20` (Baseline)** | `18.02` | `19.35 / 19.59 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `108.2` | `126.2` | `1/5` | `0.00000` (ref) | `100.00%` |
| `EUQ-LoopMix-QUALITY` | `12.61` | `13.58 / 13.97 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `171.5` | `183.6` | `0/5` | `0.03740` (`0.324`) | `92.50%` (`148/160`) |
| `EUQ-LoopMix-BALANCED` | `12.48` | `13.46 / 13.85 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `172.9` | `190.5` | `1/5` | `0.03150` (`0.212`) | `96.25%` (`154/160`) |
| **`EUQ-iMix-BALANCED`** | `12.48` | `13.46 / 13.85 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `171.1` | `190.9` | `1/5` | **`0.03064`** (`0.220`) | `94.38%` (`151/160`) |
| `EUQ-LoopMix-TURBO` | `10.86` | `11.83 / 12.22 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `182.0` | `199.0` | `1/5` | `0.04900` (`0.487`) | `94.38%` (`151/160`) |
| **`EUQ-iMix-TURBO`** | `10.86` | **`11.83 / 12.22 GiB`** | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | **`181.9`** (`1.68x`) | **`212.8`** (`1.69x`) | `0/5` | **`0.04587`** (`0.371`) | `95.62%` (`153/160`) |

### Key Findings & Honest Boundaries on `Inkling-2-Mini`

`EUQ-iMix-TURBO` (`10.86 GiB` file) occupies `11.83 GiB` after load and `11.84 GiB` exclusive per-PID VRAM during plain B=1 decode at `ctx=4096` (`11.77 GiB` load / `11.78 GiB` plain at `ctx=2048`, running at `181.5 / 212.3 tok/s`), fitting under `12.0 GiB` with a tight headless margin, whereas enabling `+DSpark Tree-5` pushes exclusive VRAM to `12.22 GiB` (`12.13 GiB` at `ctx=2048`, exceeding `12.0 GiB`). Actual boot testing on a physical 12 GB card remains queued.

Across all `5` prompts (`32` fresh-context positions each), `EUQ-iMix-BALANCED` achieves the lowest mean KL (`0.03064`), and `EUQ-iMix-TURBO` cuts mean KL by `6.4%` (`0.04587` vs `0.04900`) and `p99 KL` by `23.7%` (`0.37114` vs `0.48667`) vs uncalibrated `LoopMix-TURBO` at identical bytes. Note that `SQ-20` itself is already a quantized reference cartridge, and `dspark_tree5` batched FP16/FMA reduction order alters trajectories relative to `plain_b1` on `4/5`–`5/5` prompts (including `4/5` on `SQ-20`), though all `30/30` Tree-5 generations pass `5/5` surface integrity, `5/5` EOS, and `5/5` task checks (incl. `6/6` executed Python tests on prompt 5 & strict `108 loaves`).

Separate Apple M3 Ultra Metal 4.1 cold-DRAM synthetic-tensor benchmarks (`m3u_peak_v5_m41_receipt.json`, documented in [`docs/BENCHMARK_LEDGER.md`](BENCHMARK_LEDGER.md)) measure `75.46` wall / `84.17` GPU tok/s B=1 for all-4-bit `M3U-PEAK` (`EUQ-4`); real-weight native `Inkling-2-Mini` execution on M3 Ultra remains queued and is kept strictly separate from RTX 3090 real-weight measurements.

---

## 6. Explicit Limitations & Missing External Baselines

1. **Unbenchmarked External Baselines (P1 Priority):** This research preview compares `EUQ v2.1` against raw `BF16`, Stock `NVFP4-RTN`, and exact `256`-bound `NVFP4-4/6`. It does **not** yet benchmark against **NVIDIA ModelOpt NVFP4**, **MR-GPTQ** (`arXiv:2509.23202`), **AWQ**, **GPTQ**, **AutoRound**, **QuaRot / SpinQuant + NVFP4**, **matched-size `llama.cpp` GGUF (`Q4_K_M`, `IQ4_XS`, `IQ4_NL`, `UD-Q4_K_XL`, `IQ3_M`)**, or training-assisted **NVIDIA QAD**.
2. **Native Blackwell `W4A4` Throughput Unmeasured:** Online `Block-FWHT-16` plus candidate activation search is an **input-side transform** with real arithmetic cost (`64` adds/subs per 16-wide block plus candidate evaluation). Native Blackwell `OMMA.SF` / `tcgen05` serving throughput for `EUQ-NVFP4+` `W4A4` has not been measured; only zero-rotation `EUQ-NVFP4-Stock` W4A16 has been live-served (via `vLLM 0.15.0` Marlin FP4 MoE on RTX 3090).
3. **Generic `.eukc` Archive vs Dedicated Native Runtimes:** `tools/euq_convert.py --tier 12gb --format eukc-12gb` writes an experimental self-contained archive (`model.eukc` stamped `EUQ_VERDICT_UNVERIFIED` + `exempt_bf16.safetensors` + conditional `euq_chan_scales.safetensors` when nonzero `alpha` channel scaling is active + reversible `tensor_map` + `codec_histogram` + `max_abs_err: null` on both archive and any skipped-verify path), validated structurally by `euq-cli verify` and companion safetensors SHA-256/shape/dtype checks (`euq-cli verify --strict` refuses `UNVERIFIED` packs by design). Today, native `.eukc v1` inference execution exists only for dedicated `Inkling-2-Mini` (`eureka-engine`); generic Gemma/OLMoE `.eukc` language-model loaders are not yet shipped.
4. **SGLang & TensorRT-LLM Live Load Unverified:** While `EUQ-NVFP4-Stock` passes `compressed-tensors 0.13.0` schema validation and live `vLLM 0.15.0` loading, direct live-load receipts on `SGLang` and `TensorRT-LLM` remain to be collected.
5. **Lean Proof Scope:** Our `81/81` Lean `v4.37.1` theorems certify algebraic, bit-packing, alignment, swizzle, and container-partition invariants (`0` Mathlib, `0` sorry, `0` custom axioms). They do **not** verify C/CUDA implementation equivalence, floating-point rounding error, coordinate-descent convergence, or end-to-end KL/PPL bounds.

---

## 7. Exact Reproduction Commands

All builds write strictly to scratch `/tmp` directories outside the repository:

```bash
# 1. Build libeuq_imix & run GCC -Werror, Clang ASan/UBSan (62/62), and Lean v4.37.1 (81/81)
make OUT=/tmp/eureka-quant-build lib-imix test-gcc test-asan test-lean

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

# 4. Export experimental EUQ-12G archive (.eukc + exempt_bf16.safetensors + tensor_map)
#    (Pass --calib-prefix matching step 2 or --load-imatrix to share calibration exactly.)
python3 tools/euq_convert.py \
  --model google/gemma-4-26B-A4B-it \
  --out /tmp/euq-export/gemma4-26b-euq-12gb \
  --tier 12gb --format eukc-12gb \
  --calib-file /path/to/wikitext-2-raw-v1/train.txt \
  --lib /tmp/eureka-quant-build/libeuq_imix.so --verify
```

For cloud export with explicit GPU/host-RAM preflight and tested dependency ranges, see [`notebooks/euq_convert_colab.ipynb`](../notebooks/euq_convert_colab.ipynb).
