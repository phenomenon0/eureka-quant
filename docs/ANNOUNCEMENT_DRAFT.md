# Draft Announcement: Eureka Quant (`EUQ v2.1` Research Preview) — Drop-In `vLLM` NVFP4, Graph-Folded `iMix`, and Formal Lean Invariants

> **Status:** Internal draft only — do not publish externally until reviewed and approved. Every number below traces directly to post-audit v2.1 receipts in [`docs/MULTI_MODEL_BF16_BENCHMARK.md`](MULTI_MODEL_BF16_BENCHMARK.md), [`docs/PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md), [`docs/BENCHMARK_LEDGER.md`](BENCHMARK_LEDGER.md), and `lean/EurekaQuant/`.

---

## Part 1: Research Preview Blog / GitHub Release Draft

### Why Single-User Decoding Waits on Memory — and Where 4-Bit Quantizers Drift

When you run an LLM for one user, the GPU spends most of its time reading weights rather than doing floating-point math. Streaming `48.07 GiB` of dense `BF16` weights over an `800 GB/s` memory bus imposes a `64.52 ms` read floor (`48.07 * 2^30 / 800e9`) before attention or overhead; sparse MoE models read only their active experts per token rather than the full weight file, yet remain memory-bandwidth-bound in single-user decode. Shrinking weight bytes `3.1x–4.0x` directly raises decode throughput — provided quantization error does not distort the model's logits.

Two distinct outlier effects drive 4-bit quantization loss in real transformers. First, heavy-tailed weight entries stretch static per-block weight scales, collapsing normal weights onto coarse bins. Second, activation spikes (`44.6x` above RMS in `Gemma-4-26B-A4B-it`) amplify weight quantization errors along high-energy input channels in `Y = X W^T`, and directly stretch activation block scales when activations are also quantized (`W4A4`).

**`eureka-quant` (`EUQ v2.1`)** is a **research-preview quantization library and exporter**: zero-dependency C11 (`libeuq_imix`), CUDA / Apple Metal 3 & 4.1 / Vulkan / WebGPU kernels, a fail-closed HuggingFace `compressed-tensors` exporter (`tools/euq_convert.py`), and **`81` machine-checked algebraic, bit-packing, and layout theorems in standalone Lean `v4.37.1`** (`0` Mathlib, `0` sorry, `0` custom axioms).

---

### Three Core Formats + One Zero-Overhead Drop-In Profile

To keep deployment clear, `eureka-quant` separates what runs **unmodified in `vLLM 0.15.0` today** from our rotated and mixed-precision research codecs (`EUQ-12G`, `M3U-PEAK`, `BALANCED`, `TURBO`, and `QUALITY` are hardware planner presets mixing these codecs):

- **`EUQ-NVFP4-Stock`** (`--format nvfp4-stock`, `4.50 bpw`) — **Zero-PR `vLLM 0.15.0` drop-in (verified on `OlmoeForCausalLM` W4A16 Marlin FP4 MoE).** Graph-safe RMSNorm folding (`tools/euq_graph.py`), bitwise-identical shared `weight_global_scale` across fused QKV and MoE `gate_proj`/`up_proj` groups, and heuristic `UE4M3FN` tick search with **zero online rotation**.
- **`EUQ-NVFP4+`** (`--format nvfp4-plus --rotation hadamard16`, `4.50 bpw`) — **Rotated Blackwell research codec.** Adds `Block-FWHT-16`, per-channel `iMix` scaling, and ridge-regularized weighted Hadamard coordinate descent (`W4A16` and causal-static `W4A4` numerical simulation; native Blackwell serving throughput remains unmeasured).
- **`EUQ-4`** (`--format eukc-lm4` / `euq_imix_lm4`, `4.25 bpw`) — **All-GPU 4-bit codec.** `Block-FWHT-64` + 16-level Lloyd-Max + `iMix` CD (`5.6%` smaller weight payload than `NVFP4`), shipping natively in our `Inkling-2-Mini` `.eukc v1` engine.
- **`EUQ-3`** (`euq_imix_q3h`, `3.25 bpw`) — **CUDA MoE expert tier.** 3-plane 8-level Lloyd-Max (`q2`/`scales`/`q1`, unpacked via CUDA shifts, masks, `prmt.b32`, and dot products; `27.8%` smaller payload than `NVFP4`). Paired with `EUQ-4` on attention/dense layers as **`EUQ-12G`** (`3.32 bpw` average on `Gemma-4-26B`). On Apple Silicon, our planner selects all-4-bit `EUQ-4` (`M3U-PEAK`) because Apple AGX lacks CUDA's `prmt.b32` + `dp4a` path for sub-4-bit unpack.

---

### How It Works: Graph Folding, Smart Ticks, and the Blender

Three offline steps run during conversion (`329.7 s` calibration + `199.9–255.3 s` quantization for all `7,885` matrices of `Gemma-4-26B-A4B-it` on a 28-core M3 Ultra):

1. **The VIP Spotlight (`EUQ-iMix` graph folding + weighted coordinate descent):** A disjoint `32,768`-token `wikitext-2-raw-v1` train pass records per-channel activation RMS `sqrt(E[x_j^2])`. In `EUQ-NVFP4-Stock`, shared SmoothQuant scales are folded into preceding RMSNorms (`59` groups on `Gemma-4-26B`, `15` on `OLMoE-1B-7B`, with folding invariance verified on synthetic and serialized round-trip fixtures), while keeping unit scale where consumers cannot share a norm (`o_proj`, `down_proj`, MoE routers). In rotated codecs, 2–3 sweeps of ridge-regularized weighted Hadamard CD spend precision on high-energy input channels, while a `CV(d^2) >= 0.35` gate suppresses scaling on low-anisotropy layers. *Where the analogy ends:* small calibration sets can over-weight sink channels without ridge damping (`u_ridge = 0.05`), and a CV threshold reduces rather than eliminates finite-sample overfitting.
2. **Smart Ticks (Heuristic `UE4M3FN` micro-scale search):** Stock `NVFP4` fixes each 16-weight block scale to `absmax / 6`, and exact published `NVFP4-4/6` (`arXiv:2512.02010` §3.1, `A / 1536`) checks two candidates (`4` and `6`). `EUQ-NVFP4-Stock` and `EUQ-NVFP4+` run a deduplicated neighborhood search around preserved `amax/6` and `amax/4` anchors across representable `FP8 UE4M3FN` ticks (minimizing activation-weighted MSE on unrotated blocks and unweighted MSE on rotated blocks) inside the exact same `4.50 bpw` wire layout.
3. **The Blender (`Block-FWHT-16/64` Hadamard rotation, optional research path):** Multiplying each block by an orthogonal Walsh-Hadamard matrix with deterministic `±1` signs disperses weight spikes evenly across the block while preserving dot products (`H^2 = B * I`, certified in `EurekaQuant.Hadamard`). *Where the analogy ends:* in `W4A4` serving, the GPU must execute this `16`-wide transform as an **input-side activation transform** (`64` adds/subs per block plus scale search), whose native Blackwell latency is not yet measured.

---

### Verified Post-Audit Results (v2.1 Receipts)

All numbers below come from post-audit v2.1 receipts using exact `256`-bound `NVFP4-4/6`, common held-out `validation.txt` global energy-ratio SQNR (`valSQNR`) + unweighted SQNR (`uSQNR`), `512`-token greedy prose with isolated Python `merge_intervals` unit tests (`6/6` on prompt 5; executed automatically during the historical v2.1 Gemma/Inkling runs and now opt-in via `--exec-generated-python` on current `HEAD`) and strict `108 loaves` math checks, plus committed regression verification (`tests/test_euq_python_audit.py`: `0/131,072` stock NVFP4 diffs with exact folded RMSNorms and `<= 1e-3` rotated H16 tolerance on a real serialized HF `OlmoeForCausalLM` round-trip, and `0/816` padded `48x17` H16 diffs).

#### 1. Flagship `google/gemma-4-26B-A4B-it` (`48.07 GiB` VLM / `47.00 GiB` Text Raw `BF16`)

| Method | Payload bpw | Total / Text GiB | Common `valSQNR` (dB) | Common `uSQNR` (dB) | WT2 `2,044`-pos KL (`Top-1`) | Entropy `H` (`BF16 = 0.815`) | Prose `160`-pos KL (`Top-1`) | Tasks / EOS |
|---|---:|---:|---:|---:|---|---:|---|---|
| `NVFP4-RTN` | `4.50` | `15.29` / `14.22` | `20.586` | `20.463` | `0.19209` (`85.86%`) | `0.929` | `0.04203` (`94.38%`) | `5/5` / `4/5` |
| `NVFP4-4/6` (`256`-bound) | `4.50` | `15.29` / `14.22` | `21.054` | `21.220` | `0.18795` (`86.45%`) | `0.915` | `0.03507` (`95.62%`) | `5/5` / `4/5` |
| **`EUQ-NVFP4-Stock` (Drop-In)** | `4.50` | `15.29` / `14.22` | **`24.294`** (`+3.24`) | **`21.478`** | **`0.09025`** (`-52%`, `90.46%`) | `0.860` | **`0.01646`** (`-53%`, `97.50%`) | **`5/5` / `5/5`** |
| **`EUQ-NVFP4+` (FWHT-16)** | `4.50` | `15.29` / `14.22` | **`25.278`** (`+4.22`) | `20.885` | **`0.08871`** (`-53%`, `91.14%`) | `0.852` | `0.02313` (`96.88%`) | `5/5` / `4/5` |
| **`EUQ-4` (`euq_imix_lm4`)** | `4.25` | `14.58` / `13.51` | **`25.165`** (`+4.11`) | `20.357` | **`0.08338`** (`-56%`, `91.78%`) | **`0.813`** | `0.03035` (`95.62%`) | `5/5` / `4/5` |
| **`EUQ-12G` (`euq_12g_mix`)** | `3.32` | `11.92` / `10.85` | `20.805` | `14.549` | **`0.18375`** (`86.84%`) | `0.882` | `0.05256` (`95.62%`) | **`5/5` / `5/5`** |
| `EUQ-3` (`euq_imix_q3h`) | `3.25` | `11.73` / `10.66` | `18.907` | `14.323` | `0.28183` (`83.07%`) | `1.000` | `0.10326` (`93.75%`) | `5/5` / `5/5` |

Even with **zero Hadamard rotation**, `EUQ-NVFP4-Stock` cuts WikiText-2 KL by `52.0%` and prose KL by `53.1%` vs exact `256`-bound `NVFP4-4/6`, while beating `4/6` on both common held-out `valSQNR` (`+3.24 dB`) and unweighted `uSQNR` (`+0.26 dB`). Notice output entropy (`0.813` to `1.000` nats): on several noisier quants of this post-trained instruction model, distortion softens sharp output distributions (reducing raw Wikipedia PPL from `29.11` to `26.44` on `EUQ-3` even as `wt2KL` worsens to `0.2818`), so `wt2KL`, `H`, `valSQNR`, and `5/5` task checks (incl. `6/6` executed Python tests on prompt 5) carry the real quality signal. `EUQ-12G` saves a matched `3.37 GiB` of estimated weight storage vs `NVFP4` (`10.85` vs `14.22 GiB` text-only; `11.92` vs `15.29 GiB` VLM) while matching `4/6`'s WikiText-2 KL (`0.18375` vs `0.18795`).

#### 2. Live Unmodified `vLLM 0.15.0` Serving Proof (`allenai/OLMoE-1B-7B`)

We exported `OLMoE-1B-7B` (`64`-expert MoE, `12.89 GiB` raw `BF16`) with `tools/euq_convert.py --tier p4p --format nvfp4-stock --verify` (`3,136/3,136` disk-reloaded matrices `max_abs_err = 1.00e-7`, `1,040/1,040` QKV and MoE `gate_proj`/`up_proj` fusion groups bitwise-matched) and loaded it directly into stock **`vLLM 0.15.0`** (`compressed-tensors 0.13.0`, Marlin FP4 MoE on RTX 3090):
- **`0` schema errors and `0` fused-scale warnings** (including `0` `w1/w3` mismatch warnings; `--w4a4` export also passes `compressed-tensors 0.13.0` and `vLLM 0.15.0` config validation with `3,136` calibrated `input_global_scale` tensors).
- **`3.90 GiB` vs `12.89 GiB` `BF16` (`3.31x` smaller)**, **`44.09 s` vs `190.22 s` model load**, and **`1,076.16 tok/s` vs `435.86 tok/s`** in a single batched `llm.generate()` run including prompt processing (`2.47x` on RTX 3090).
- **Live `vLLM` WikiText-2 logprob check (`16,352` scored tokens):** `10.7122` vs `BF16` `10.3696` (`+3.30%` PPL, `91.21%` exact Top-1 agreement `14,914/16,352`), confirming live Marlin FP4 MoE compatibility and expected quantization-level fidelity alongside our `1.00e-7` disk-reload `--verify` check. *(Honest note: `OLMoE-1B-7B` is a pre-trained base model without chat tuning, so greedy instruction prompts loop `5/5` times in both `BF16` and `EUQ-NVFP4-Stock`.)*

#### 3. Native `.eukc v1` Flagship: `Inkling-2-Mini` (~55B Looped MoE, RTX 3090 Real Weights)

Across all `6` evaluated cartridges (`SQ-20` `18.02 GiB` ref + `5` EUQ tiers, `ctx=4096`, `max_tokens=512`), every tier passes `5/5` surface integrity, `5/5` EOS, and `5/5` task checks (incl. `6/6` executed Python `merge_intervals` unit tests on prompt 5 & strict `108 loaves`) on **both** `plain_b1` and `dspark_tree5`:
- **`EUQ-iMix-BALANCED` (`12.48 GiB`, `13.46 / 13.85 GiB` exclusive PID VRAM):** `171.1 tok/s` plain / `190.9 tok/s` Tree-5, lowest balanced `160`-position KL (`0.03064`, `94.38%` Top-1).
- **`EUQ-iMix-TURBO` (`10.86 GiB`, `H4`/`LM4`/`Q3H`/`Q25H` — distinct from Gemma `EUQ-12G`):** **`181.9 tok/s` plain (`1.68x` vs `SQ-20` `108.2`) / `212.8 tok/s` Tree-5 (`1.69x` vs `126.2`)**, `160`-pos KL `0.04587` (`-6.4%` vs uncalibrated `LoopMix-TURBO`, `p99` `-23.7%`, `95.62%` Top-1). Exclusive per-PID VRAM is **`11.84 GiB`** for plain decode at `ctx=4096` (`11.78 GiB` at `ctx=2048`, fitting `< 12.0 GiB` with a tight headless margin), while `+DSpark Tree-5` uses `12.22 GiB` (`12.13 GiB` at `ctx=2048`, exceeding `12.0 GiB`).
- Separate Apple M3 Ultra Metal 4.1 **synthetic cold-DRAM** benchmarks measure `75.46` wall / `84.17` GPU tok/s B=1 for all-4-bit `M3U-PEAK` (`EUQ-4`) and `715–751 GB/s` on `Q8_SPLIT` micro-kernels; real-weight M3 Ultra `Inkling-2-Mini` inference remains queued.

---

### Runtime Compatibility: Bucket 1 (Verified Today) vs Bucket 2 (Roadmap)

| Runtime | Bucket 1 — Verified Today (Zero Upstream PR) | Bucket 2 — Plugin / Upstream Roadmap |
|---|---|---|
| **`vLLM 0.15.0`** | **Live-verified on `OlmoeForCausalLM` W4A16 Marlin FP4 MoE** via `tools/euq_convert.py --tier p4p --format nvfp4-stock --verify` (`compressed-tensors 0.13.0`, `0` schema/fusion warnings; `--w4a4` schema validated for unrotated stock export). | Fuse input-side `Block-FWHT-16` + scaling into `scaled_fp4_quant` for Blackwell `EUQ-NVFP4+` `W4A4`, or ship a custom op plugin for `EUQ-4`/`EUQ-3`. |
| **`SGLang` / `TensorRT-LLM`** | Schema-aligned `compressed-tensors` `nvfp4-pack-quantized` output (not yet live-load verified in this repo). | Collect live `SGLang` / `TRT-LLM` load + logprob receipts and add optional Hadamard input transform. |
| **`eureka-engine`** | **Real-weight native `.eukc v1` on CUDA** for `Inkling-2-Mini` (`EUQ-4`, `EUQ-3`, `H4`, `Q25H`); Metal 4.1 verified via synthetic cold-DRAM suite; Vulkan/WebGPU kernels ship in `kernels/`. | Add generic HF Gemma/OLMoE `.eukc` loaders consuming `model.eukc` + `exempt_bf16.safetensors` + `tensor_map`, plus real-weight Metal/Vulkan/WebGPU receipts. |
| **`llama.cpp`** | Not yet integrated (`euq_convert.py` emits `nvfp4-stock`, `nvfp4-plus`, `eukc-lm4`, and `eukc-12gb` only). | Add `GGML_TYPE_EUQ4` block type or dedicated pre-folded safetensors export path. |

---

### Machine-Checked Formal Invariants (`Lean v4.37.1`)

`eureka-quant` includes a standalone **`lean/`** proof library (`0` Mathlib dependencies, cold-builds in `~6.5–7.3 s` on x86_64 and Apple Silicon) with compile-time `Lean.collectAxioms` auditing over **`81` machine-checked algebraic, bit-packing, and layout theorems** (`0` `sorry`, `0` custom axioms, `0` `ofReduceBool`):

| Lean Module | Public Theorems | Certified Invariants |
|---|---:|---|
| `EurekaQuant.Hadamard` | `23` | Integer `H_k` symmetry, `H_k^2 = 2^k I`, dot-product invariance, radix-2 butterfly commutativity, subgroup factoring (`8..128`) |
| `EurekaQuant.QuantBit` | `48` | `E2M1` / `UE4M3FN` monotonicity & bounds, `DP4A`, `K8V4` asymmetric KV stride, borrow-free `SWAR` sign negation, GGML `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q8_SPLIT`/`IQ*` plane bounds |
| `EurekaQuant.EuqCartridge` | `10` | `48 B` `EuqBlockQ8_1` `3 x uint4` layout, `EUQ-MM4` outlier bijection, `16x128` XOR swizzle, `EUQ-StepMix` discrete bounds, `.eukc v1` `16 KiB` arena partition, 5-format LLM split-plane bit conservation |

These proofs verify exact algebraic and representation specifications; they do **not** verify C/CUDA implementation equivalence, FP32 rounding, coordinate-descent convergence, or end-to-end KL/PPL bounds.

---

### Honest Caveats & What Comes Next

1. **Missing external competitive baselines:** We have not yet benchmarked `EUQ v2.1` head-to-head against **NVIDIA ModelOpt**, **MR-GPTQ**, **AWQ**, **GPTQ**, **AutoRound**, **QuaRot/SpinQuant**, matched-size **GGUF**, or training-assisted **NVIDIA QAD**. This release is positioned as a verified research preview, not a market-wide superiority claim.
2. **Blackwell `W4A4` throughput is unmeasured:** `bench_bf16_models.py` runs causal static-scale `W4A4` numerical simulation (with dynamic-oracle C11 parity verified at `132–145 dB` and static future-token invariance verified fail-closed); native Blackwell `OMMA.SF` / `tcgen05` kernel latency for input-side `Block-FWHT-16` + activation search remains to be benchmarked.
3. **12 GB physical card boot & generic `.eukc` loaders:** `Gemma-4-26B` `EUQ-12G` (`10.85 GiB` text / `11.92 GiB` VLM) is estimated weight storage and its `.eukc` export is an experimental archive (`exempt_bf16.safetensors` + `tensor_map`) without a generic Gemma engine loader yet. `Inkling-2-Mini` `EUQ-iMix-TURBO` fits `< 12.0 GiB` exclusive PID VRAM for plain decode (`11.84 GiB` @ `ctx=4096`, `11.78 GiB` @ `ctx=2048`), exceeds `12.0 GiB` with `+DSpark` (`12.22`/`12.13 GiB`), and still needs a physical 12 GB card boot receipt.

---

## Part 2: Concise Social / X Thread Draft (6 Posts, Draft Only)

**1/6**
Sharing a research preview of `eureka-quant` (`EUQ v2.1`): a zero-dependency C11 quantization library, multi-backend GPU kernels, a fail-closed HuggingFace `compressed-tensors` exporter, and 81 machine-checked Lean 4.37.1 algebraic/layout theorems.

**2/6**
The surprise from our post-audit rerun on flagship `Gemma-4-26B-A4B-it` (`48.07 GiB` BF16 -> `15.29 GiB`, `97.0%` LM quantized):
Our zero-rotation **`EUQ-NVFP4-Stock`** profile (graph-folded RMSNorms + shared QKV/MoE fusion global scales + `UE4M3FN` tick search) cuts `2,044`-pos WikiText-2 KL by **`52.0%`** (`0.0903` vs `0.1880`) and prose KL by **`53.1%`** (`0.0165` vs `0.0351`) vs exact `256`-bound `NVFP4-4/6`, while gaining **`+3.24 dB`** on common held-out `validation.txt` SQNR (`24.29` vs `21.05 dB`) — and `+0.26 dB` even unweighted.

**3/6**
Does the stock export actually load in unmodified `vLLM 0.15.0`? Yes — we tested `OLMoE-1B-7B` (`64`-expert MoE) live on RTX 3090 (Marlin FP4 MoE):
- `0` schema errors, `0` fused QKV or `w1/w3` scale warnings across `1,040` fusion groups
- `3.90 GiB` vs `12.89 GiB` BF16 (`3.31x` smaller), `44.1 s` vs `190.2 s` load
- `1,076.2` vs `435.9 tok/s` single batched `llm.generate()` (`2.47x`)
- `16,352`-token live WikiText-2 PPL `10.7122` vs `10.3696` (`91.21%` exact Top-1)

**4/6**
On `Gemma-4-26B`, adding `Block-FWHT-16` (`EUQ-NVFP4+`) lifts held-out `valSQNR` to `25.28 dB`, and `4.25 bpw` `EUQ-4` (`14.58 GiB` VLM) hits the lowest WikiText-2 KL (`0.0834`, `-55.6%` vs `4/6`) with entropy `H = 0.813` vs BF16 `0.815`.
Our mixed `EUQ-12G` recipe (`EUQ-4` attn + `EUQ-3` MoE, `3.32 bpw`, `10.85 GiB` est. text / `11.92 GiB` VLM — `3.37 GiB` smaller than NVFP4) matches `4.50 bpw` `4/6` on WikiText-2 KL (`0.1838` vs `0.1880`) with `5/5` task checks (incl. `6/6` executed Python tests on prompt 5 & strict `108 loaves` math).

**5/6**
On native `.eukc v1` `Inkling-2-Mini` (~55B Looped MoE, RTX 3090 real weights, balanced `160`-pos KL, `5/5` task checks incl. `6/6` executed Python tests on prompt 5 on both plain and Tree-5):
- `EUQ-iMix-BALANCED` (`12.48 GiB`): `171.1 / 190.9 tok/s`, `0.0306` KL
- `EUQ-iMix-TURBO` (`10.86 GiB`): `181.9 tok/s` plain (`1.68x` vs `SQ-20`) / `212.8 tok/s` Tree-5 (`1.69x`), `11.84 GiB` exclusive per-PID VRAM plain (`<12 GiB` @ `ctx=4096`, `11.78 GiB` @ `ctx=2048`; `+DSpark` `12.22 GiB` > `12 GiB`).

**6/6**
What is NOT proved yet (published upfront):
- External baselines (`ModelOpt`, `MR-GPTQ`, `AWQ`, `GPTQ`, `AutoRound`, `QuaRot`/`SpinQuant`, matched-size `GGUF`, `QAD`) are next.
- Native Blackwell `W4A4` throughput for online `Block-FWHT-16` is unmeasured.
- Generic Gemma `.eukc` export is an archive (native engine currently `Inkling-2-Mini`), and physical 12 GB card boot testing is queued.
Code, `tools/euq_convert.py`, Colab notebook, and 81 Lean 4.37.1 algebraic/layout theorems are in the repo.
