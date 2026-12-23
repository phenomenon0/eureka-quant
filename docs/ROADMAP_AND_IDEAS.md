# Eureka Quant — Research Roadmap & Engineering Priorities

This roadmap is grounded directly in our post-audit v2.1 receipts (`Gemma-4-26B-A4B-it`, live `vLLM 0.15.0` `OLMoE-1B-7B`, native `.eukc v1` `Inkling-2-Mini`, and NVIDIA/Apple micro-kernels) and explicitly prioritizes the remaining external baseline, serving, and runtime gaps.

---

## Current Status & Open Gaps

| Axis | Verified v2.1 Status | Open Gap | Next Track |
|---|---|---|---|
| **Zero-PR `vLLM` NVFP4 Drop-In (`EUQ-NVFP4-Stock`)** | **Live-verified:** `0` schema/fusion warnings in unmodified `vLLM 0.15.0` (`OLMoE-1B-7B` Marlin FP4 MoE, `3.31x` smaller, `2.47x` batched generation, `91.21%` live WT2 Top-1); cuts `Gemma-4-26B` WT2 KL `-52.0%` & prose KL `-53.1%` vs exact `256`-bound `NVFP4-4/6` (`+3.24 dB` held-out `valSQNR`) | Live-load verification on `SGLang` and `TensorRT-LLM`, plus `vLLM` support once `Gemma4*` lands upstream | **Track Q5** |
| **External Competitive Baselines (P1)** | Verified head-to-head against raw `BF16`, Stock `NVFP4-RTN`, and exact `256`-bound `NVFP4-4/6` with common `validation.txt` global SQNR | Missing direct matched-size runs against **NVIDIA ModelOpt**, **MR-GPTQ**, **AWQ**, **GPTQ**, **AutoRound**, **QuaRot/SpinQuant**, **GGUF (`Q4_K_M`/`IQ4_XS`/`IQ4_NL`/`IQ3_M`)**, and **NVIDIA QAD** | **Track Q1-P1** |
| **Blackwell `W4A4` Native Serving (`EUQ-NVFP4+`)** | Dynamic-oracle `W4A4` C11-vs-GPU parity (`132–145 dB`, `126/126` E4M3FN midpoints), fail-closed causal static-scale future-token invariance (`allow_dynamic_fallback=False`), and `--w4a4` schema validation for unrotated `nvfp4-stock` in `compressed-tensors 0.13.0` + `vLLM 0.15.0` | Rotated `hadamard16` `--w4a4` export disabled until transformed activation calibration is wired; native `SM100`/`SM120a` throughput for input-side `Block-FWHT-16` + scale search is unmeasured | **Track Q5** |
| **Low-VRAM MoE Execution (`EUQ-12G` & `.eukc`)** | `Inkling-2-Mini` `EUQ-iMix-TURBO` (`10.86 GiB`) measured at `11.84 GiB` exclusive PID VRAM plain (`<12 GiB` @ `ctx=4096`) and `181.9 / 212.8 tok/s`; `Gemma-4-26B` `EUQ-12G` (`10.85 GiB` est. text) edges out `4/6` WT2 KL (`0.1838` vs `0.1880`) | Generic HF `.eukc` export is an experimental archive (`exempt_bf16.safetensors` + `tensor_map`); needs generic Gemma/OLMoE `.eukc` engine loader & physical 12 GB GPU boot receipt | **Track Q2 / Q5** |
| **Sub-3-bpw Lattice Quantization & Rotated KV** | Scalar `Q25H` (`2.75 bpw`) and `K8V4` (`416 B/head`) implemented and partially Lean-certified | Register-resident `D4`/`E8` lattices for `2–3 bpw` and unified `K4V4` + Minsky Paged-SWA-CoW | **Track Q3 / Q4** |

---

## Track Q1-P1 (Next Priority): Competitive External Baseline Suite

**Goal:** Establish apples-to-apples positioning against the major shipping PTQ methods at identical serialized model size, exempt-layer set, and held-out evaluation splits.

- Add reproducible harness wrappers comparing `EUQ-NVFP4-Stock`, `EUQ-NVFP4+`, `EUQ-4`, and `EUQ-12G` against:
  1. **NVIDIA ModelOpt NVFP4** and **MR-GPTQ** (`arXiv:2509.23202`, microscaling FP4 + block Hadamard).
  2. **Rotation & Scaling Ablations:** Rotated `NVFP4-RTN`, rotated `NVFP4-4/6`, SmoothQuant-only `NVFP4`, and tick-search-only `NVFP4` to isolate every component's marginal contribution.
  3. **Weight-Only & Consumer Baselines:** `AWQ`, `GPTQ`, `AutoRound`, `QuaRot`/`SpinQuant`, and matched-size `llama.cpp` GGUF (`Q4_K_M`, `IQ4_XS`, `IQ4_NL`, `UD-Q4_K_XL`, `IQ3_M`), plus separately labeled training-assisted **NVIDIA QAD** where public checkpoints exist.
- Report exact serialized bytes, total-model bpw, calibration cost, common held-out `valSQNR` + direct layer-output MSE, paired per-position KL/Top-1 bootstrap intervals, and executed downstream benchmarks.

---

## Track Q2 (Core Completed, Loaders Next): Hardware-Adaptive Planner & Generic `.eukc` Loaders

**Completed (`euq_planner.{h,c}`, `tools/euq_graph.py`, `tools/euq_convert.py`, `notebooks/euq_convert_colab.ipynb`):**
- `euq_hw_codec_prior()` + `euq_planner_build_{inkling,qwen4}()` + convex-hull greedy marginal-gain heuristic (`euq_knapsack_allocate`, not a globally optimal discrete IP solver).
- Graph-aware RMSNorm folding + shared QKV & MoE `gate_proj`/`up_proj` fusion-group global scales (`0` mismatches in `vLLM 0.15.0`) + O(1)-RAM shard-by-shard fail-closed disk `--verify` (name/shape/dtype SHA-256 + exact equality of disk-reloaded `config.json` `quantization_config` & mode-matched `input_global_scale` validation) + committed HF round-trip audit suite (`tests/test_euq_python_audit.py`).
- Complete `.eukc` archive serialization (`model.eukc` stamped `EUQ_VERDICT_UNVERIFIED` + `exempt_bf16.safetensors` + conditional `euq_chan_scales.safetensors` when nonzero `alpha` scaling is active + reversible `tensor_map` + `codec_histogram` + `max_abs_err: null`, structurally verified with companion safetensors SHA-256/shape/dtype checks).

**Next:**
- Ship a generic `Gemma-4` / `OLMoE` `.eukc v1` inference loader consuming `model.eukc` + `exempt_bf16.safetensors` + `tensor_map`, and verify real-weight execution on both a physical 12 GB CUDA GPU and Apple M3 Ultra.

---

## Track Q3: Register-Resident Sub-3-bpw Lattice / Vector Quantization (`EUQ-E8` / `EUQ-Trellis2D`)

**Goal:** Close the `2–3 bpw` quality gap to `QTIP` / `QuIP#` (`+1.5–2.5 dB` SQNR over scalar `Q25H`) without shared-memory LUT pressure on high-occupancy decode warps.

- **2D / 4D Sign-Symmetry Structured Codebooks (`EUQ-D4` / `EUQ-2D-Lattice`):** Decodable via in-register arithmetic / `prmt.b32` / AGX bit-extract with zero LDS/threadgroup LUT.
- **2-Step Bit-Shift Trellis (`QTIP`-lite):** 8-bit shift-register state decoded by a 4-instruction ALU hash with zero table reads on CUDA and Metal 4.1.
- **Lean `v4.37.1` Proof Extension:** Extend `EurekaQuant.QuantBit` with bijective lattice pack/unpack and rounding/candidate-anchor specification proofs paired with differential C tests.

---

## Track Q4: Unified `EUQ-KV` Hadamard-Rotated `K8V4` / `K4V4` + Minsky Paged-SWA-CoW

**Goal:** Unify long-context KV compression (`K8V4`: `416 B/head`, `-59.4%` vs F16) with Minsky Register Runtime's 64-slot Paged-SWA-CoW rollback (`98.44%` CoW memory savings, `0.17 us` rollback).

- Extend `QuantBit.lean`'s `k8v4_asymmetric_stride` theorem to `K4V4` (`288 B/head`, `-71.9%` vs F16) with per-page Hadamard-256 rotation and FP16 sink/tail protection.

---

## Track Q5: Runtime Ecosystem Plugins & Native Blackwell `W4A4` Benchmarking (Bucket 2)

**Goal:** Measure real native Blackwell `W4A4` serving speed and bring `EUQ-NVFP4+`, `EUQ-4`, and `EUQ-12G` to external runtimes.

- **Blackwell `SM100` / `SM120a` (`vLLM` / `SGLang` / `TensorRT-LLM`):**
  - Benchmark live `SGLang` and `TensorRT-LLM` loading of `EUQ-NVFP4-Stock` alongside `vLLM 0.15.0`.
  - Implement and time an input-side `Block-FWHT-16` + diagonal scaling transform fused into `scaled_fp4_quant`, comparing rotation-only vs full candidate-search `W4A4` throughput (TTFT, ITL, prefill, and batch decode) on physical Blackwell silicon.
  - Ship a Marlin-style custom PyTorch op plugin for `EUQ-4` (`4.25 bpw`) and `EUQ-3` (`3.25 bpw`).
- **`llama.cpp`:** Add a native `GGML_TYPE_EUQ4` block type (or dedicated SmoothQuant pre-folded BF16 exporter flag in `tools/euq_convert.py` once verified end-to-end).
- **Apple M3 Ultra / M4 / M5 (Metal 4.1 MPP):** Fuse on-the-fly `EUQ-4` / `W4A8` dequant into `MTL4ComputeCommandEncoder` MPP pipelines and benchmark real-weight `Inkling-2-Mini` end-to-end on Apple Silicon.
