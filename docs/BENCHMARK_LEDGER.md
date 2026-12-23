# Eureka Quant — Silicon Benchmark Ledger & Receipts

Every number in this ledger comes verbatim from a real-hardware run with its exact source artifact, commit SHA, hardware configuration, and measurement protocol. Zero interpolated or fabricated rows.

---

## 1. NVIDIA RTX 3090 (SM86, 24 GB GDDR6X) — Real `Inkling-2-Mini` Weights

- **Artifact:** `peak_results.json` & `repack_quality.log` (3-rep median across 5 real prompts: `code_128`, `math_128`, `prose_128`, `code_long_256`, `code_binsearch_128`; baseline `Inkling-2-Mini-SQ-20.strata`, `18.0180 GiB`), plus 6-tier verbatim prose & 64-pos KL receipts in [`docs/PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md).
- **Architecture:** `Inkling-2-Mini` (24 physical layers, 48 visits/token via `3×` looped core `L6..17`, 128 MoE experts / top-8 active, `V = 201k` vocab).

### 1.1 Cartridge Size, Weight Quality & End-to-End Logit Quality (`n_pos = 64` vs `SQ-20`)

| Tier | File Size (GiB) | Compression vs `SQ-20` | Load Time (s) | Free VRAM (GiB) | Mean / Min Weight SQNR (dB) | Weight Cosine | Logit Top-1 Agree | Mean / p99 KL (nats) | Logit Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SQ-20` (Baseline)** | `18.018` | `1.00×` | `9.96` | `2.692` | ref | ref | `100.0%` | `0.000` | `1.0000` |
| **`EUQ-LoopMix QUALITY`** | `12.607` | `1.43×` | `7.42` | `8.450` | `20.39` / `15.27` | `0.99461` | `87.50%` (`56/64`) | `0.2094` / `1.8126` | `0.9679` |
| **`EUQ-LoopMix BALANCED`** | `12.485` | `1.44×` | `6.63` | `8.478` | `20.02` / `12.48` | `0.99390` | **`90.62%`** (`58/64`) | `0.2153` / `1.8468` | `0.9676` |
| **`EUQ-LoopMix TURBO`** | `10.859` | `1.66×` | `6.27` | `10.200` | `18.76` / `12.48` | `0.99107` | `87.50%` (`56/64`) | `0.3018` / `2.2209` | `0.9457` |

### 1.2 End-to-End Throughput Across Decode & Speculative Modes (5-Prompt Mean tok/s)

| Tier | CUDA Graph M=1 (`ms`) | `plain_b1` Mean tok/s | `dspark_q8_t5` Mean tok/s (`mean α`) | `dspark_euq_t5_q2h` Mean tok/s (`mean α`) | `dspark_q8_t8` Mean tok/s (`mean α`) | `draft_4l_k4` Mean tok/s (`mean α`) |
|---|---:|---:|---:|---:|---:|---:|
| **`SQ-20` (Baseline)** | `103.05` (`9.704 ms`) | `99.42` | `124.74` (`2.462`) | — | `110.59` (`2.681`) | — |
| **`QUALITY`** | `154.18` (`6.486 ms`) | `148.53` | `172.85` (`2.599`) | `172.85` (`2.562`) | `165.47` (`2.872`) | `60.53` (`1.089`) — *pruned* |
| **`BALANCED`** *(sweet spot)* | `158.32` (`6.316 ms`) | `149.91` | **`187.90`** (`2.780`, peak `215.84`) | `182.04` (`2.656`, peak `213.56`) | `181.69` (`3.102`) | `62.03` (`1.091`) — *pruned* |
| **`TURBO`** | `162.71` (`6.146 ms`) | `155.38` | **`195.34`** (`2.772`, peak `224.70`) | `191.56` (`2.675`, peak `216.43`) | `183.69` (`3.002`) | `66.87` (`1.124`) — *pruned* |

### 1.3 Real-Activation `EUQ-iMix` 5-Prompt Prose & 64-Position Softcap-30 KL Receipts (RTX 3090)

| Cartridge (Tier) | Size (GiB) | Avg bpw | Coherent / Tasks | Plain B=1 (tok/s) | Tree-5 (tok/s) | 64-pos Mean KL | 64-pos Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SQ-20` (Baseline)** | `18.02` | — | `5/5` / `5/5` | `96.8` | `113.2` | `0.00000` | `100.00%` (64/64) |
| `EUQ-LoopMix-QUALITY` (uncalib) | `12.61` | `3.96` | `5/5` / `5/5` | `146.0` | `154.6` | `0.33317` | `82.81%` (53/64) |
| `EUQ-LoopMix-BALANCED` (uncalib) | `12.48` | `3.94` | `5/5` / `5/5` | `147.5` | `163.7` | `0.26762` | `89.06%` (57/64) |
| **`EUQ-iMix-BALANCED` (Tier 1)** | **`12.48`** | **`3.94`** | **`5/5` / `5/5`** | **`144.2`** | **`154.2`** | **`0.25622`** | **`89.06%` (57/64)** |
| `EUQ-LoopMix-TURBO` (uncalib) | `10.86` | `3.41` | `5/5` / `5/5` | `153.7` | `166.0` | `0.42684` | `79.69%` (51/64) |
| **`EUQ-iMix-TURBO` (Tier 2 — 12 GB Card)** | **`10.86`** | **`3.41`** | **`5/5` / `5/5`** | **`156.7`** | **`180.8`** | **`0.34686`** | **`87.50%` (56/64)** |

*Note:* `draft_4l_k4` (`α ≈ 1.09–1.12`, `60–67 tok/s`) fails the speculative break-even inequality `α * t_decode > t_draft + t_verify` and is automatically pruned by `effortless-eureka`'s Lean-certified `speculative_breakeven_ok()` gate.

---

## 2. Apple M3 Ultra (60-Core Metal 4.1 GPU, 96 GB Unified, 800 GB/s Peak)

- **Platform:** Apple M3 Ultra Mac Studio (macOS 27.0 Build `26A428`, Xcode 27.3, Apple clang 21.0.0, `is_paravirtual = false`, exclusive GPU lock).

### 2.1 `Inkling-2-Mini` Full 48-Visit Cold-DRAM Suite (`eureka-engine` `0e8dd8d8`)
- **Artifact:** `m3u_peak_v5_m41_receipt.json` (`74` PSOs, `1675/1675 PASS`, `0` fails, `0` NaNs, MTL4 vs MTL3 bit-exact `diff = 0`).
- **DSpark Tree-5 Draft Speedup (v4 → v5 SGMM):** `3.104 ms` wall / `2.493 ms` GPU → **`1.430 ms` wall / `1.125 ms` GPU** (**`2.17×` / `2.22×`**).
- **Minsky 64-Slot Paged-SWA-CoW:** `100/100` GPU ShortConv4 bit-exact, **`98.44%` CoW memory savings** (`96 MiB` live vs `6144 MiB` virtual), `fork = 2.62 us`, `rollback = 0.17 us`.

| Configuration | Active GB/tok (M=1) | M=1 Wall / GPU (`ms`) | M=1 Wall / GPU (`tok/s`) | M=5 Verify Wall / GPU (`ms`) | M=8 Verify Wall / GPU (`ms`) | M=16 Verify Wall / GPU (`ms`) |
|---|---:|---:|---:|---:|---:|---:|
| **`SQ-20` Upstream (Baseline)** | `4.760` | `37.00` / `35.53` | `27.03` / `28.15` | `60.05` / `59.37` | `78.66` / `77.40` | — |
| **`SQ-20` (+FastGQA/Router)** | `4.760` | `17.13` / `16.65` | `58.36` / `60.07` | `42.88` / `42.16` | `63.52` / `61.92` | — |
| **`v4 BALANCED` (`984a2088` MTL3)** | `2.384` | `16.91` / `16.56` | `59.14` / `60.38` | `31.13` / `30.33` | `43.86` / `43.08` | `71.39` / `70.66` |
| **`v5 QUALITY` (MTL4 + SGMM)** | `2.396` | `13.88` / `12.67` | `72.07` / `78.94` | `28.56` / `28.11` | `35.93` / `35.51` | `59.94` / `59.59` |
| **`v5 BALANCED` (MTL4 + SGMM)** | `2.384` | `14.14` / `12.53` | `70.71` / `79.78` | `27.29` / `26.99` | `35.19` / `34.58` | `58.91` / `57.73` |
| **`v5 TURBO` (MTL4 + SGMM)** | `2.101` | `14.74` / `13.34` | `67.82` / `74.94` | `30.54` / `30.29` | `38.68` / `38.08` | `65.51` / `64.80` |
| **`v5 M3U-PEAK` (All-4b MTL4 + SGMM)** | `2.459` | **`13.25` / `11.88`** | **`75.46` / `84.17`** | **`27.22` / `26.93`** | **`34.19` / `33.79`** | **`55.44` / `55.12`** |

*Architectural takeaway:* On Apple M3 Ultra, **`v5 M3U-PEAK` (All-4-bit `EUQ-4`/`H4`) beats `v5 TURBO` (`EUQ-3`/`Q25H`) by `+11.3%` in B=1 speed (`75.46` vs `67.82 tok/s`) AND `+12.2%` in M=5 verify (`27.22` vs `30.54 ms`) while carrying strictly higher precision**, because Apple AGX lacks CUDA's 1-instruction `prmt.b32` + `dp4a` for non-power-of-2 bit-unpack. Combining the measured `1.430 ms` wall / `1.125 ms` GPU DSpark draft + `27.220 ms` wall / `26.929 ms` GPU M=5 verify at `α = 2.54` (`QUALITY` `α = 2.599`) projects **`88.7` wall / `90.5` GPU** (up to `90.7` / `92.7`) eff tok/s (`~3.3×` vs Upstream `SQ-20` B=1).

### 2.2 Standalone Quantized Micro-Kernels & Metal 4.1 MPP (`effortless-eureka` `e81ab6a7`)
- **Artifact:** `effortless-eureka/telemetry/silicon_cost/rows.jsonl` (15-pair interleaved AB/BA vs `640b228`, FP64 parity verified).

| Kernel / Format | Shape | Median (`us`) | Achieved BW / Compute | Paired AB/BA Gain | Max Err vs FP64 |
|---|---|---:|---:|---:|---:|
| **`Q8_SPLIT` (fmt 108, 16 B `uint4`)** | `M=1, 14336×4096` | `87.21` | **`715.42 GB/s`** (`89.4%` peak; peak `751 GB/s`) | `1.51×` (`14/15` wins) | `6.10e-5` |
| **`Q5_K` (16 B `uint4` + FP32 AGX dot)** | `M=1, 14336×4096` | `109.58` | **`368.40 GB/s`** | `1.75×` (`12/15` wins) | `0.0` (bit-exact) |
| **`Q4_K` (FP32 AGX dot)** | `M=1, 14336×4096` | `102.50` | **`322.25 GB/s`** | `1.48–1.65×` | `0.0` (bit-exact) |
| **`Q4_K` M=7** | `M=7, 14336×4096` | `405.25` | `81.51 GB/s` (weight BW) | `2.21–2.28×` | `0.0` (bit-exact) |
| **Metal 4.1 MPP (`dynamic_extent`) LLM** | `64×4096×4096` FP16→FP32 | `182.50` | **`11.77 TFLOP/s`** | `1.19×` (`11/15` wins) | `0.0` |
| **Metal 4.1 MPP (`dynamic_extent`) DiT** | `1024×3840×3840` FP16→FP32 | `1734.83` | **`17.41 TFLOP/s`** | `1.06×` (`10/15` wins) | `0.0` |
| **`simdgroup_float8x8` SIMT16 GEMM** | `1024×1024×1024` FP32 | `555.29` | **`3.87 TFLOP/s`** | `1.80×` (`14/15` wins) | `2.00e-5` |
| **EE-KernelIR `FusedLoRALinearOp` (`r=16`, SiLU)** | `64×1024×1024` FP32 | `219.00` | `0.61 TFLOP/s` | **`18.84×`** (`15/15` wins) | `3.58e-6` |

*Creative Engine Metal 4.1 receipt (`eureka-engine` `eca9e30b`, `ec-bench` paired `B1->A1->B2` on M3 Ultra):* `19.0 TFLOP/s` BF16 MPP GEMM, `16.6 TOPS` INT8 MPP, and `139.30 s (4 FAIL) -> 5.13 s (0 FAIL, 27.15×)` end-to-end Creative pipeline speedup.

---

## 3. NVIDIA Datacenter & Workstation Receipts (`effortless-eureka/telemetry/silicon_cost/rows.jsonl`)

All CUDA datacenter receipts run under 192 MiB L2 flush, 51-rep median, `0` `compute-sanitizer` memcheck errors:

| Hardware | `Q8_SPLIT` M=1 (`4096²`) | `NVFP4` M=1 (`4096²`) | `Q4_K` M=7 (`4096²`) | `K8V4` Rotated Attn (`ctx=2048`) | Native Matrix ISA |
|---|---:|---:|---:|---:|---|
| **NVIDIA B200 (`SM100`)** | **`1452.42 GB/s`** (`12.29 us`) | **`460.96 GB/s`** (`20.54 us`) | `360.12 GB/s` (`26.62 us`) | `48.13 us` (`err=9.54e-7`) | `tcgen05` `73.91 TFLOP/s` (`232.45 us`) |
| **NVIDIA H100 (`SM90a`)** | **`1236.65 GB/s`** (`14.43 us`) | **`431.39 GB/s`** (`21.95 us`) | `293.45 GB/s` (`32.67 us`) | `51.84 us` (`err=9.54e-7`) | `WGMMA` **`102.18 TFLOP/s`** (`168.13 us`) |
| **RTX PRO 6000 (`SM120a`)** | **`671.15 GB/s`** (`26.59 us`) | **`369.92 GB/s`** (`25.60 us`) | `275.38 GB/s` (`34.82 us`) | `29.66 us` (`err=1.43e-6`) | `OMMA.SF` **`55.23 TFLOP/s`** (`38.88 us`) |
| **RTX 3090 (`SM86`)** | **`651.48 GB/s`** (`27.40 us`) | — | `254.09 GB/s` (`37.73 us`) | `29.52 us` (`err=2.38e-6`) | `Qwen4-VL IQ4_XS`: `514.9 GB/s` B=1 / `598.4 GB/s` B=8 |

---

## 4. Multi-Model Raw-BF16 Head-to-Head Receipts (`tools/bench_bf16_models.py`)

Compiled C11 `libeuq_imix` codecs evaluated head-to-head against raw `BF16`, Stock `NVFP4-RTN` (`4.50 bpw`), and Published `NVFP4-4/6` (`4.50 bpw`) across four raw-BF16 architectures (strictly disjoint `32,768`-token `wikitext-2-raw-v1` train calibration vs full `285k–325k`-token test split, `160`-position KL/Top-1, `5 x 192` verbatim prose). Full breakdown in [`docs/MULTI_MODEL_BF16_BENCHMARK.md`](MULTI_MODEL_BF16_BENCHMARK.md).

| Model (Hardware, Outliers) | Regime | `BF16` PPL (GiB) | `NVFP4-4/6` (`4.50`) | **`EUQ-NVFP4+` (`4.50`)** | **`EUQ-4` (`4.25`)** | **`EUQ-12G` / `EUQ-3`** |
|---|---|---:|---|---|---|---|
| **`Gemma-4-26B-A4B-it`** (M3 Ultra MPS, `44.6x`, `97.0%` LM) | W4A16 | `29.1076` (`48.07` VLM / `47.00` text) | KL `0.04785`, Top1 `93.75%`, `21.22 dB` (`15.29` VLM) | **KL `0.03167` (`-34%`), Top1 `97.50%`, `22.97 dB`** | **KL `0.03071` (`-36%`), Top1 `95.62%`, `22.86 dB`** (`14.58` VLM) | **`EUQ-12G` (`3.32` bpw, `10.85` text / `11.92` VLM): KL `0.05169`, Top1 `95.62%`** |
| **`Mistral-7B-Instruct-v0.3`** (RTX 3090, `115.8x`, `96.3%`) | W4A16 | `7.5772` (`13.50`) | `7.9621` (`+0.385`), KL `0.01981` | **`7.6727` (`+0.096`, `4.03x` less), KL `0.01240`** | **`7.6555` (`+0.078`, `4.92x` less), Top1 `97.50%`** (`3.95` GiB) | `EUQ-3` (`3.25`, `3.14` GiB): `8.0253` (`+0.448`), P4 math PASS |
| **`Mistral-7B-Instruct-v0.3`** | **W4A4** | `7.5772` | `8.0834` (`+0.506`), KL `0.04441` | **`7.7597` (`+0.183`, beats W4A16 `4/6`), KL `0.02461` (`-45%`)** | — | — |
| **`OLMoE-1B-7B`** (RTX 3090, `20.8x`, `97.0%` 64-exp) | W4A16 | `9.9465` (`12.89`) | `10.3304` (`+0.384`), KL `0.01670` | **`10.1934` (`+0.247`), KL `0.01164`** | **`10.1974` (`+0.251`), KL `0.01098`, Top1 `95.00%`** (`3.71` GiB) | `EUQ-3` (`3.25`, `2.93` GiB): `11.2482` (`+1.302`) |
| **`OLMoE-1B-7B`** | **W4A4** | `9.9465` | `10.6436` (`+0.697`), KL `0.03323` | **`10.4424` (`+0.496`), KL `0.01935` (`-42%`)** | — | — |
| **`Qwen3.5-4B`** (RTX 3090, `53.5x`, `84.9%` LM) | W4A16 | `11.9308` (`8.46`) | `12.2187` (`+0.288`), KL `0.03330` | **`12.2163` (`+0.286`), KL `0.02367` (`-29%`)** | `12.2530` (`+0.322`), **KL `0.02789` (`-16%`)** (`3.57` GiB) | `EUQ-3` (`3.25`, `3.16` GiB): `13.9110` (`+1.980`) |
| **`Qwen3.5-4B`** | **W4A4** | `11.9308` | `12.7028` (`+0.772`), KL `0.06109` | **`12.5843` (`+0.654`, beats W4A16 RTN), KL `0.04785` (`-22%`)** | — | — |

---

## 5. Honest Gaps & Comparison Notes vs. External SOTA

We deliberately report what is **not** yet closed so engineering effort stays focused on real bottlenecks:

1. **Blackwell `W4A4` Online Activation Fusion (Bucket 1 vs Bucket 2):**
   - `tools/euq_convert.py --rotation none` emits standard `compressed-tensors` `nvfp4-pack-quantized` weights loadable on unmodified `vLLM` / `SGLang` / `TensorRT-LLM` today (capturing our exact 16-tick `UE4M3FN` scale search). Capturing the full `--rotation hadamard16` `W4A4` gains (`-22%` to `-45%` KL) in production Blackwell `OMMA.SF`/`tcgen05` kernels requires fusing a tiny online `Block-FWHT-16` epilogue into `scaled_fp4_quant` (**Track Q5**).
2. **Sub-3-bpw Scalar vs. `QTIP` / `QuIP#` (`E8P` / trellis):**
   - `EUQ-3` (`3.25 bpw`) works cleanly inside `EUQ-12G` MoE experts (`Gemma-4-26B` `10.85 GiB`, `Inkling-2-Mini` `10.86 GiB`) and 7B dense `Mistral-7B`, but scalar sub-3-bpw (`Q25H`) trails 2–8D lattice/trellis quantizers (`QTIP`, `QuIP#`). **Track Q3 (`EUQ-E8` / `D4`)** targets register-resident structured lattices.
3. **Apple Silicon Real-Weight Native Engine Run:**
   - Single-kernel M3 Ultra bandwidth is already at hardware roofline (`715–751 GB/s` = `89–94%` of `800 GB/s` on `Q8_SPLIT`, `17.4–19.0 TFLOP/s` on Metal 4.1 MPP), and `Gemma-4-26B-A4B-it` (`48.07 GiB` raw BF16) was benchmarked live on M3 Ultra (`24.48B` quantized in `< 2 min`). Full end-to-end real-weight `.eukc` `Inkling-2-Mini` inference on M3 Ultra (complementing the synthetic-tensor cold-DRAM `v5 M3U-PEAK` suite above) remains queued for runtime integration.
4. **Hardware-Divergent Sub-4b Efficiency:**
   - Never assume a sub-4b format that wins on CUDA (`EUQ-3`/`Q25H`) wins on Apple Silicon; always rely on paired AB/BA micro-benchmarks and let `euq_planner` (**Track Q2**) select all-4-bit `M3U-PEAK` (`EUQ-4`) on Apple AGX vs `LoopMix`/`EUQ-12G` on CUDA.
