# Eureka Quant — Silicon Benchmark Ledger & Receipts

Every number in this ledger comes from a real-hardware run with its source receipt, hardware configuration, and measurement protocol (commit SHAs recorded where pinned by the receipt). Synthetic-tensor cold-DRAM micro-suites, live `vLLM` serving runs, and real-weight native inference runs are strictly separated.

---

## 1. NVIDIA RTX 3090 (SM86, 24 GB GDDR6X) — Real `Inkling-2-Mini` Weights

- **Architecture:** `Inkling-2-Mini` (24 physical layers, 48 visits/token via `3×` looped core `L6..17`, 128 MoE experts / top-8 active, `V = 201k` vocab; baseline `Inkling-2-Mini-SQ-20.strata`, `18.0180 GiB` — itself a quantized baseline).
- **Receipts:** `prose_results_v21.json` (v2.1 balanced 5-prompt `160`-pos KL, `512`-tok executed Python + `108 loaves` on both plain and Tree-5, exclusive per-PID `nvidia-smi` VRAM) and historical throughput matrix `peak_results.json`.

### 1.1 v2.1 Real-Weight `Inkling-2-Mini` Speed, Balanced `160`-Pos KL, Task Checks & Exclusive PID VRAM (`ctx=4096`)

| Cartridge | File (GiB) | Exclusive PID VRAM (Load / +DSpark) | Plain Coh / Task / EOS | Tree-5 Coh / Task / EOS | Plain B=1 (tok/s) | Tree-5 (tok/s) | Tree-5 Exact | `160`-pos KL (`p99`) | `160`-pos Top-1 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| **`SQ-20` (Baseline)** | `18.02` | `19.35 / 19.59 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `108.2` | `126.2` | `1/5` | `0.00000` (ref) | `100.00%` |
| `EUQ-LoopMix-QUALITY` | `12.61` | `13.58 / 13.97 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `171.5` | `183.6` | `0/5` | `0.03740` (`0.324`) | `92.50%` (`148/160`) |
| `EUQ-LoopMix-BALANCED` | `12.48` | `13.46 / 13.85 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `172.9` | `190.5` | `1/5` | `0.03150` (`0.212`) | `96.25%` (`154/160`) |
| **`EUQ-iMix-BALANCED`** | `12.48` | `13.46 / 13.85 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `171.1` | `190.9` | `1/5` | **`0.03064`** (`0.220`) | `94.38%` (`151/160`) |
| `EUQ-LoopMix-TURBO` | `10.86` | `11.83 / 12.22 GiB` | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | `182.0` | `199.0` | `1/5` | `0.04900` (`0.487`) | `94.38%` (`151/160`) |
| **`EUQ-iMix-TURBO`** | `10.86` | **`11.83 / 12.22 GiB`** | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | **`181.9`** (`1.68×`) | **`212.8`** (`1.69×`) | `0/5` | **`0.04587`** (`0.371`) | `95.62%` (`153/160`) |

*Exclusive 12 GB boundary (`EUQ-iMix-TURBO`, `H4`/`LM4`/`Q3H`/`Q25H`):* `11.83 GiB` Load / `11.84 GiB` Plain B=1 (`< 12.0 GiB`, tight headless margin) / `12.22 GiB` `+DSpark` (`> 12.0 GiB`) at `ctx=4096`; `11.77 GiB` Load / `11.78 GiB` Plain (`181.5 tok/s`) / `12.13 GiB` `+DSpark` (`212.3 tok/s`) at `ctx=2048`. Physical 12 GB card boot testing remains queued.

*Live Bend App / `eureka-engine` 112-case E2E corpus (`0` OOM, RTX 3090):* `Inkling-2-Mini-EUQ-iMix-{TURBO,BALANCED}.eukc` verified end-to-end through the native desktop server at **`115–296.4 tok/s`** (with exact `1,580`-token needle recall), alongside `Inkling-2-Mini-SQ-10.strata` at `214.5 tok/s`. See [omenworks.dev/eureka-engine](https://omenworks.dev/eureka-engine/).

### 1.2 Historical Multi-Mode CUDA Graph & Speculative Sweep (`peak_results.json`, 5-Prompt Median)

| Tier | CUDA Graph M=1 (`ms`) | `plain_b1` Mean tok/s | `dspark_q8_t5` Mean tok/s (`mean α`) | `dspark_euq_t5_q2h` Mean tok/s (`mean α`) | `dspark_q8_t8` Mean tok/s (`mean α`) | `draft_4l_k4` Mean tok/s (`mean α`) |
|---|---:|---:|---:|---:|---:|---:|
| **`SQ-20` (Baseline)** | `103.05` (`9.704 ms`) | `99.42` | `124.74` (`2.462`) | — | `110.59` (`2.681`) | — |
| **`QUALITY`** (`12.61 GiB`) | `154.18` (`6.486 ms`) | `148.53` | `172.85` (`2.599`) | `172.85` (`2.562`) | `165.47` (`2.872`) | `60.53` (`1.089`) — *pruned* |
| **`BALANCED`** (`12.48 GiB`) | `158.32` (`6.316 ms`) | `149.91` | `187.90` (`2.780`, peak `215.84`) | `182.04` (`2.656`, peak `213.56`) | `181.69` (`3.102`) | `62.03` (`1.091`) — *pruned* |
| **`TURBO`** (`10.86 GiB`) | `162.71` (`6.146 ms`) | `155.38` | `195.34` (`2.772`, peak `224.70`) | `191.56` (`2.675`, peak `216.43`) | `183.69` (`3.002`) | `66.87` (`1.124`) — *pruned* |

---

## 2. Live Unmodified `vLLM 0.15.0` Serving Receipt (RTX 3090, `OLMoE-1B-7B`)

- **Artifact:** `vllm_live_load_receipt.json` (`vLLM 0.15.0`, `compressed-tensors 0.13.0`, `torch 2.9.1+cu128`, `MARLIN` NvFp4 MoE backend on RTX 3090 `sm_86`, unmodified stock `vLLM`).

| Metric | `BF16` Baseline (`vLLM 0.15.0`) | **`EUQ-NVFP4-Stock` (`vLLM 0.15.0`)** | Delta |
|---|---:|---:|---|
| O(1)-RAM Disk `--verify` | — | `3,136/3,136` + `83` exempt PASS | `max_abs_err = 1.00e-7`, `1,040/1,040` fusion groups `0` mismatches |
| Schema & Fused-Scale Warnings | `0` | **`0`** | `0` `w1/w3` mismatch warnings; `--w4a4` also schema-validated |
| Model GPU Memory (`gpu_model_runner`) | `12.89 GiB` | **`3.90 GiB`** | **`3.31×` smaller** |
| Model Weight Load Time | `190.22 s` (`207.37 s` init) | **`44.09 s`** (`73.67 s` init) | **`4.31×` faster load** |
| Single Batched `llm.generate()` (`5 × 512 = 2,560` tok, incl. prompt) | `435.86 tok/s` (`5.87 s`) | **`1,076.16 tok/s`** (`2.38 s`) | **`2.47×` batched serving throughput** |
| Live WikiText-2 Test PPL (`16,352` tok) | `10.3696` | **`10.7122`** (`ΔPPL = +0.3426`) | **`91.21%` exact Top-1 (`14,914/16,352`; `1,438` diffs vs BF16)** |

---

## 3. Flagship Raw-`BF16` Evaluation (`google/gemma-4-26B-A4B-it`, Apple M3 Ultra)

- **Artifact:** `v21_gemma4_26b_a4b_it.json` (Apple M3 Ultra 96 GB unified, 28-core POSIX `pthread` `libeuq_imix.dylib` + MPS; disjoint `train.txt` fit `329.66 s`, `validation.txt` common SQNR `149.89 s`, full `291,270`-token framed `test.txt`, `512`-tok task checks incl. `6/6` executed Python tests on prompt 5; historical `ea648f3` startup self-tests `126/126` E4M3FN midpoints, `137.28–144.61 dB` dynamic W4A4 C11-vs-MPS oracle, `0` C-interface batch-vs-scalar diffs on `48×128`; committed regression suite `tests/test_euq_python_audit.py` verifies `0/131,072` stock NVFP4 diffs with exact folded RMSNorms and `<= 1e-3` rotated H16 tolerance on a real serialized HF `OlmoeForCausalLM` round-trip plus `0/816` padded `48×17` H16 diffs).

| Method | Payload bpw | Total / Text GiB | Quant (s) | Common `valSQNR` (dB) | Common `uSQNR` (dB) | Framed WT2 PPL | Entropy `H` | WT2 `2,044`-pos KL (`Top-1`) | Prose `160`-pos KL (`Top-1`) | Surf / Task / EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **`BF16` (Raw)** | `16.00` | `48.07` / `47.00` | `16.8` | ref | ref | `29.1076` | `0.8153` | `0.00000` (`100.00%`) | `0.00000` (`100.00%`) | `5/5` / `5/5` / `4/5` |
| `NVFP4-RTN` | `4.50` | `15.29` / `14.22` | `104.0` | `20.586` | `20.463` | `27.9235` | `0.9290` | `0.19209` (`85.86%`) | `0.04203` (`94.38%`) | `5/5` / `5/5` / `4/5` |
| `NVFP4-4/6` (`256`-bound) | `4.50` | `15.29` / `14.22` | `119.0` | `21.054` | `21.220` | `27.8993` | `0.9153` | `0.18795` (`86.45%`) | `0.03507` (`95.62%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-NVFP4-Stock`** | `4.50` | `15.29` / `14.22` | `199.9` | **`24.294`** | **`21.478`** | `28.3034` | `0.8602` | **`0.09025` (`90.46%`)** | **`0.01646` (`97.50%`)** | **`5/5` / `5/5` / `5/5`** |
| **`EUQ-NVFP4+`** | `4.50` | `15.29` / `14.22` | `255.3` | **`25.278`** | `20.885` | `27.8596` | `0.8521` | **`0.08871` (`91.14%`)** | `0.02313` (`96.88%`) | `5/5` / `5/5` / `4/5` |
| `EUQ-LM4` (0-calib) | `4.25` | `14.58` / `13.51` | `128.6` | `20.751` | **`21.560`** | `30.1731` | `0.8520` | `0.22342` (`85.57%`) | `0.05626` (`94.38%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-4` (`euq_imix_lm4`)** | `4.25` | `14.58` / `13.51` | `244.3` | **`25.165`** | `20.357` | `30.0782` | **`0.8127`** | **`0.08338` (`91.78%`)** | `0.03035` (`95.62%`) | `5/5` / `5/5` / `4/5` |
| **`EUQ-12G` (`euq_12g_mix`)** | `3.32` | `11.92` / `10.85` | `209.5` | `20.805` | `14.549` | `28.5880` | `0.8817` | **`0.18375` (`86.84%`)** | `0.05256` (`95.62%`) | **`5/5` / `5/5` / `5/5`** |
| `EUQ-3` (`euq_imix_q3h`) | `3.25` | `11.73` / `10.66` | `203.0` | `18.907` | `14.323` | `26.4444` | `1.0001` | `0.28183` (`83.07%`) | `0.10326` (`93.75%`) | `5/5` / `5/5` / `5/5` |

---

## 4. Apple M3 Ultra (60-Core Metal 4.1) — Synthetic Cold-DRAM & Standalone Micro-Kernels

*Classification note:* All throughput rows in Section 4.1 execute on **cold-DRAM synthetic tensors** matching `Inkling-2-Mini`'s exact 48-visit geometry (`m3u_peak_v5_m41_receipt.json`, `eureka-engine` `0e8dd8d8`), NOT real-weight inference. Keep strictly separate from Section 1 real-weight RTX 3090 runs.

### 4.1 Synthetic-Tensor 48-Visit Cold-DRAM Metal 4.1 Suite (`74` PSOs, `1675/1675 PASS`, `0` NaNs)
- **DSpark Tree-5 Draft (v4 → v5 SGMM):** `3.104 ms` wall / `2.493 ms` GPU → `1.430 ms` wall / `1.125 ms` GPU (`2.17×` / `2.22×`).
- **Minsky 64-Slot Paged-SWA-CoW:** `100/100` GPU ShortConv4 bit-exact, `98.44%` CoW memory savings (`96 MiB` live vs `6144 MiB` virtual), `fork = 2.62 us`, `rollback = 0.17 us`.

| Configuration (Synthetic Cold-DRAM) | Active GB/tok (M=1) | M=1 Wall / GPU (`ms`) | M=1 Wall / GPU (`tok/s`) | M=5 Verify Wall / GPU (`ms`) | M=8 Verify Wall / GPU (`ms`) | M=16 Verify Wall / GPU (`ms`) |
|---|---:|---:|---:|---:|---:|---:|
| **`SQ-20` Upstream** | `4.760` | `37.00` / `35.53` | `27.03` / `28.15` | `60.05` / `59.37` | `78.66` / `77.40` | — |
| **`SQ-20` (+FastGQA/Router)** | `4.760` | `17.13` / `16.65` | `58.36` / `60.07` | `42.88` / `42.16` | `63.52` / `61.92` | — |
| **`v5 QUALITY` (MTL4 + SGMM)** | `2.396` | `13.88` / `12.67` | `72.07` / `78.94` | `28.56` / `28.11` | `35.93` / `35.51` | `59.94` / `59.59` |
| **`v5 BALANCED` (MTL4 + SGMM)** | `2.384` | `14.14` / `12.53` | `70.71` / `79.78` | `27.29` / `26.99` | `35.19` / `34.58` | `58.91` / `57.73` |
| **`v5 TURBO` (MTL4 + SGMM)** | `2.101` | `14.74` / `13.34` | `67.82` / `74.94` | `30.54` / `30.29` | `38.68` / `38.08` | `65.51` / `64.80` |
| **`v5 M3U-PEAK` (All-4b MTL4 + SGMM)** | `2.459` | **`13.25` / `11.88`** | **`75.46` / `84.17`** | **`27.22` / `26.93`** | **`34.19` / `33.79`** | **`55.44` / `55.12`** |

*Hardware finding:* On Apple AGX, all-4-bit `v5 M3U-PEAK` (`EUQ-4`/`H4`) beats sub-4-bit `v5 TURBO` (`EUQ-3`/`Q25H`) by `+11.3%` in M=1 decode (`75.46` vs `67.82 tok/s`) and `+12.2%` in M=5 verify (`27.22` vs `30.54 ms`) with strictly higher weight precision.

### 4.2 Standalone Quantized Micro-Kernels & Metal 4.1 MPP (`effortless-eureka` `e81ab6a7`)

| Kernel / Format | Shape | Median (`us`) | Achieved BW / Compute | Paired AB/BA Gain | Max Err vs FP64 |
|---|---|---:|---:|---:|---:|
| **`Q8_SPLIT` (fmt 108, 16 B `uint4`)** | `M=1, 14336×4096` | `87.21` | **`715.42 GB/s`** (`89.4%` peak; peak `751 GB/s`) | `1.51×` (`14/15` wins) | `6.10e-5` |
| **`Q5_K` (16 B `uint4` + FP32 AGX dot)** | `M=1, 14336×4096` | `109.58` | **`368.40 GB/s`** | `1.75×` (`12/15` wins) | `0.0` (bit-exact) |
| **`Q4_K` (FP32 AGX dot)** | `M=1, 14336×4096` | `102.50` | **`322.25 GB/s`** | `1.48–1.65×` | `0.0` (bit-exact) |
| **Metal 4.1 MPP (`dynamic_extent`) LLM** | `64×4096×4096` FP16→FP32 | `182.50` | **`11.77 TFLOP/s`** | `1.19×` (`11/15` wins) | `0.0` |
| **Metal 4.1 MPP (`dynamic_extent`) DiT** | `1024×3840×3840` FP16→FP32 | `1734.83` | **`17.41 TFLOP/s`** | `1.06×` (`10/15` wins) | `0.0` |

---

## 5. NVIDIA Datacenter & Workstation Micro-Kernels (`effortless-eureka/telemetry/silicon_cost/rows.jsonl`)

192 MiB L2 flush, 51-rep median, `0` `compute-sanitizer` memcheck errors:

| Hardware | `Q8_SPLIT` M=1 (`4096²`) | `NVFP4` M=1 (`4096²`) | `Q4_K` M=7 (`4096²`) | `K8V4` Rotated Attn (`ctx=2048`) | Native Matrix ISA |
|---|---:|---:|---:|---:|---|
| **NVIDIA B200 (`SM100`)** | **`1452.42 GB/s`** (`12.29 us`) | **`460.96 GB/s`** (`20.54 us`) | `360.12 GB/s` (`26.62 us`) | `48.13 us` (`err=9.54e-7`) | `tcgen05` `73.91 TFLOP/s` (`232.45 us`) |
| **NVIDIA H100 (`SM90a`)** | **`1236.65 GB/s`** (`14.43 us`) | **`431.39 GB/s`** (`21.95 us`) | `293.45 GB/s` (`32.67 us`) | `51.84 us` (`err=9.54e-7`) | `WGMMA` **`102.18 TFLOP/s`** (`168.13 us`) |
| **RTX PRO 6000 (`SM120a`)** | **`671.15 GB/s`** (`26.59 us`) | **`369.92 GB/s`** (`25.60 us`) | `275.38 GB/s` (`34.82 us`) | `29.66 us` (`err=1.43e-6`) | `OMMA.SF` **`55.23 TFLOP/s`** (`38.88 us`) |
| **RTX 3090 (`SM86`)** | **`651.48 GB/s`** (`27.40 us`) | — | `254.09 GB/s` (`37.73 us`) | `29.52 us` (`err=2.38e-6`) | `Qwen4-VL IQ4_XS`: `514.9 GB/s` B=1 / `598.4 GB/s` B=8 |

---

## 6. Open Measurement Gaps

1. **External Competitive Baselines (P1):** Direct matched-size comparisons against `NVIDIA ModelOpt`, `MR-GPTQ`, `AWQ`, `GPTQ`, `AutoRound`, `QuaRot`/`SpinQuant`, `llama.cpp` GGUF (`Q4_K_M`/`IQ4_XS`/`IQ4_NL`/`UD-Q4_K_XL`/`IQ3_M`), and `NVIDIA QAD` are not yet collected.
2. **Native Blackwell `W4A4` Serving Speed:** `EUQ-NVFP4+` input-side `Block-FWHT-16` + candidate search has not yet been timed in native `SM100`/`SM120a` serving kernels.
3. **Real-Weight Apple M3 Ultra & Physical 12 GB Card Boots:** Real-weight `.eukc` `Inkling-2-Mini` inference on M3 Ultra, live `SGLang`/`TRT-LLM` loading of `EUQ-NVFP4-Stock`, and physical 12 GB GPU boots remain queued.
