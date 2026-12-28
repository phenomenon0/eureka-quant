# Eureka Quant (`eureka-quant`)

**Activation-Aware Quantization Library (`EUQ v2.1`), Live `vLLM` NVFP4 Exporter & Standalone Lean `v4.37.1` Formal Invariants.**

`eureka-quant` is a focused, zero-dependency C11 quantization library (`libeuq_imix`), `.eukc v1` split-plane container and `euq-cli` verifier, fail-closed HuggingFace exporter (`tools/euq_convert.py` + `tools/euq_graph.py`), and `26` machine-checked core algebraic, bit-codec, and layout theorems in standalone Lean `v4.37.1` (`0` Mathlib, `0` sorry, `0` custom axioms). GPU inference runtimes and device kernels live in their dedicated engines (`vLLM`, `eureka-engine`), keeping this repository strictly responsible for quantization, export, format specification, and verification.

### 3-Line Unmodified `vLLM 0.15.0` Drop-In Quickstart

```bash
# Export any dense or MoE HuggingFace model to drop-in compressed-tensors NVFP4
# (graph-folded RMSNorms, aligned QKV / w1+w3 shared scales, zero online rotation)
python tools/euq_convert.py --model allenai/OLMoE-1B-7B-0924 --tier p4p --format nvfp4-stock --verify --out ./olmoe-euq-nvfp4

# Serve directly in unmodified vLLM 0.15.0 (0 fused-scale warnings across 1,040 groups; 3.31x smaller; 2.47x batched tok/s)
vllm serve ./olmoe-euq-nvfp4 --quantization compressed-tensors
```

---

## Formats & Deployment Profiles

| Format / Profile | `euq_convert.py` Flag | Payload bpw | Total-Model Size Note | Serving Status |
|---|---|---:|---|---|
| **`EUQ-NVFP4-Stock`** | `--tier p4p --format nvfp4-stock` | `4.50` | Same wire size as stock `NVFP4` (`5.09` total bpw on `Gemma-4-26B` incl. BF16 exempt params) | **Live-verified on `OlmoeForCausalLM` (W4A16 Marlin FP4 MoE) in unmodified `vLLM 0.15.0`** (`compressed-tensors 0.13.0`, `0` schema/fusion warnings); `--w4a4` schema validated for unrotated stock export |
| **`EUQ-NVFP4+`** | `--tier p4p --format nvfp4-plus --rotation hadamard16` | `4.50` | Same `4.50` weight payload + per-layer scale metadata | Research export (`W4A16` & causal-static `W4A4` numerical simulation; `--w4a4` export disabled for rotated `hadamard16` until transformed activation calibration is wired; native Blackwell throughput unmeasured) |
| **`EUQ-4`** | `--tier p4p --format eukc-lm4` | `4.25` | `-5.6%` payload bits vs `NVFP4` (`14.58` vs `15.29 GiB` VLM on `Gemma-4-26B`) | Native `.eukc v1` in dedicated `Inkling-2-Mini` engine (`eureka-engine`); experimental archive (`model.eukc` + `exempt_bf16.safetensors` + `euq_manifest.json`) for generic HF models |
| **`EUQ-3`** / **`EUQ-12G`** | `--tier 12gb --format eukc-12gb` | `3.25` / `3.32` | `-27.8%` payload vs `NVFP4`; `EUQ-12G` (`EUQ-4` attn + `EUQ-3` MoE) saves a matched `3.37 GiB` on `Gemma-4-26B` (`10.85 GiB` est. text / `11.92 GiB` VLM) | Native `.eukc v1` MoE tier in `eureka-engine`; experimental archive for generic HF models (verify target model/runtime memory separately before assuming 12 GB device fit) |

---

## Verified Post-Audit Receipts (EUQ v2.1)

Full 9-method tables, entropy/KL analysis, methodology, historical startup self-tests (`126/126` E4M3FN midpoints, `137–145 dB` dynamic-oracle `W4A4`), committed audit regression suite (`tests/test_euq_python_audit.py`), and explicit missing-baseline limitations live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`docs/PROSE_EVAL_RECEIPTS.md`](docs/PROSE_EVAL_RECEIPTS.md).

### 1. Flagship `google/gemma-4-26B-A4B-it` (`48.07 GiB` VLM / `47.00 GiB` Text Raw `BF16`, Apple M3 Ultra)

Disjoint `train.txt` calibration (`32,768` corpus tokens), common held-out `validation.txt` global energy-ratio `valSQNR` + unweighted `uSQNR` (`16,384` corpus tokens), full `291,270`-token framed WikiText-2 test, `2,044`-position WikiText-2 KL, `160`-position prose KL, and `512`-token greedy prose (`5/5` task checks incl. `6/6` subprocess-executed Python `merge_intervals` tests on prompt 5 & strict `108 loaves` math):

| Method | Payload bpw | Total / Text GiB | Common `valSQNR` (dB) | Common `uSQNR` (dB) | WT2 `2,044`-pos KL (`Top-1`) | Entropy `H` (`BF16 = 0.815`) | Prose `160`-pos KL (`Top-1`) |
|---|---:|---:|---:|---:|---|---:|---|
| `NVFP4-RTN` | `4.50` | `15.29` / `14.22` | `20.586` | `20.463` | `0.19209` (`85.86%`) | `0.929` | `0.04203` (`94.38%`) |
| `NVFP4-4/6` (`256`-bound) | `4.50` | `15.29` / `14.22` | `21.054` | `21.220` | `0.18795` (`86.45%`) | `0.915` | `0.03507` (`95.62%`) |
| **`EUQ-NVFP4-Stock` (Drop-In)** | `4.50` | `15.29` / `14.22` | **`24.294`** (`+3.24`) | **`21.478`** | **`0.09025`** (`-52%`, `90.46%`) | `0.860` | **`0.01646`** (`-53%`, `97.50%`) |
| **`EUQ-NVFP4+` (FWHT-16)** | `4.50` | `15.29` / `14.22` | **`25.278`** (`+4.22`) | `20.885` | **`0.08871`** (`-53%`, `91.14%`) | `0.852` | `0.02313` (`96.88%`) |
| **`EUQ-4` (`euq_imix_lm4`)** | `4.25` | `14.58` / `13.51` | **`25.165`** (`+4.11`) | `20.357` | **`0.08338`** (`-56%`, `91.78%`) | **`0.813`** | `0.03035` (`95.62%`) |
| **`EUQ-12G` (`euq_12g_mix`)** | `3.32` | `11.92` / `10.85` | `20.805` | `14.549` | **`0.18375`** (`86.84%`) | `0.882` | `0.05256` (`95.62%`) |

### 2. Live Unmodified `vLLM 0.15.0` Proof (`allenai/OLMoE-1B-7B`, RTX 3090 Marlin FP4 MoE)

- **Export & Disk `--verify`:** `3,136/3,136` matrices + `83` exempt keys PASS (`max_abs_err = 1.00e-7`), `1,040/1,040` QKV and MoE `gate_proj`/`up_proj` fusion groups `0` mismatches, `15` folded RMSNorms (`--w4a4` also schema-validated with `3,136` calibrated `input_global_scale` tensors).
- **Live `vLLM 0.15.0` Serving:** `0` schema errors, `0` fused-scale warnings, **`3.90 GiB`** vs `12.89 GiB` `BF16` (`3.31x` smaller), **`44.09 s`** vs `190.22 s` load, **`1,076.16 tok/s`** vs `435.86 tok/s` single batched `llm.generate()` incl. prompt (`2.47x`), and **`16,352`-token live WikiText-2 PPL `10.7122` vs `10.3696` (`91.21%` exact Top-1)**.

### 3. Native `.eukc v1` in `eureka-engine` (`Inkling-2-Mini` ~55B Looped MoE, RTX 3090 Real Weights)

All `6` cartridges pass `5/5` surface coherence, `5/5` EOS, and `5/5` task checks (incl. `6/6` executed Python unit tests on prompt 5 & strict `108 loaves`) on both `plain_b1` and `dspark_tree5` (`ctx=4096`, `max_tokens=512`, balanced 5-prompt `160`-pos KL):
- **`EUQ-iMix-BALANCED` (`12.48 GiB`, `13.46 / 13.85 GiB` exclusive PID VRAM):** `171.1` plain / `190.9` Tree-5 tok/s, `160`-pos KL `0.03064` (best overall), `94.38%` Top-1.
- **`EUQ-iMix-TURBO` (`10.86 GiB`, `H4`/`LM4`/`Q3H`/`Q25H`):** **`181.9 tok/s` plain (`1.68x` vs `SQ-20` `108.2`) / `212.8 tok/s` Tree-5 (`1.69x` vs `126.2`)**, `160`-pos KL `0.04587` (`-6.4%` vs uncalibrated `TURBO`, `p99` `-23.7%`, `95.62%` Top-1); `11.84 GiB` exclusive PID VRAM plain (`< 12.0 GiB` @ `ctx=4096`, `11.78 GiB` @ `ctx=2048`; `+DSpark` `12.22` / `12.13 GiB` `> 12.0 GiB`; physical 12 GB card boot queued).
- **Live Bend App / `eureka-engine` 112-case E2E corpus (`0` OOM, RTX 3090):** `Inkling-2-Mini-EUQ-iMix-{TURBO,BALANCED}.eukc` verified end-to-end in the native desktop server at **`115–296.4 tok/s`** with exact `1,580`-token needle recall (`SQ-10.strata` baseline `214.5 tok/s`).

---

## Quickstart & 1-Command Conversion

All builds target scratch directories outside the repository tree (`OUT=/tmp/eureka-quant-build`):

```bash
# 1. Build euq-cli + libeuq_imix & run GCC/Clang OpenMP+CRC32C, Python audit, and Lean 4.37.1 (26 core theorems)
make OUT=/tmp/eureka-quant-build build lib-imix test-gcc test-asan test-python test-lean

# 2. Export vLLM-ready EUQ-NVFP4-Stock checkpoint with O(1)-RAM fail-closed disk --verify
python3 tools/euq_convert.py --model allenai/OLMoE-1B-7B-0924 \
  --out /tmp/euq-export/olmoe-euq-nvfp4-stock --tier p4p --format nvfp4-stock \
  --calib-file /path/to/wikitext2_train.txt --lib /tmp/eureka-quant-build/libeuq_imix.so --verify

# 3. Export experimental EUQ-12G archive (.eukc + exempt_bf16.safetensors + euq_manifest.json)
python3 tools/euq_convert.py --model google/gemma-4-26B-A4B-it \
  --out /tmp/euq-export/gemma4-26b-euq-12gb --tier 12gb --format eukc-12gb \
  --calib-file /path/to/wikitext2_train.txt --lib /tmp/eureka-quant-build/libeuq_imix.so --verify
```

For cloud conversion with tested dependency ranges and GPU/host-RAM preflight, open [`notebooks/euq_convert_colab.ipynb`](notebooks/euq_convert_colab.ipynb).

---

## Documentation & Repository Map

- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): Authoritative post-audit v2.1 benchmark report (`Gemma-4-26B-A4B-it`, live `vLLM 0.15.0` `OLMoE-1B-7B`, native `eureka-engine` `Inkling-2-Mini`, synthetic silicon references, limitations, and exact reproduction commands).
- [`docs/SPEC.md`](docs/SPEC.md): Normative `.eukc v1` wire format, `EUQ-NVFP4` / `EUQ-4` / `EUQ-3` / `Q8_SPLIT` math and codebooks, shared Python/C11 integration contract, and standalone Lean `v4.37.1` proof inventory (`26` core theorems).
- [`docs/PROSE_EVAL_RECEIPTS.md`](docs/PROSE_EVAL_RECEIPTS.md): Verbatim v2.1 `Inkling-2-Mini` `512`-token prose outputs, executed Python tests, balanced `160`-pos KL, and exclusive PID VRAM receipts.
- [`include/`](include/) & [`src/`](src/): Zero-dependency C11 `.eukc v1` container (`euq_cartridge.h`), LLM split-plane codecs and CPU reference oracles (`euq_llm.{h,c}`), activation-aware `EUQ-iMix` / `EUQ-NVFP4` library (`euq_imix.{h,c}`), and `euq-cli` (`inspect` / `verify`).
- [`tools/`](tools/) & [`notebooks/`](notebooks/): Shared C11/HF binding & calibration helpers (`euq_common.py`), unified target discovery and RMSNorm folding planner (`euq_graph.py`), fail-closed HF exporter (`euq_convert.py`), multi-method BF16 evaluator (`bench_bf16_models.py`), and Colab notebook.
- [`tests/`](tests/): C11 unit, OpenMP parity, SSE4.2/ARMv8 CRC32C differential, and 128-case `.eukc` tamper/fuzz suites (`test_euq_llm.c`, `test_euq_imix.c`), plus standalone Python HF round-trip and negative-control suite (`test_euq_python_audit.py`).
- [`lean/`](lean/): Standalone Lean `v4.37.1` core proof library (`EurekaQuant.{Hadamard,QuantBit,EuqCartridge,Audit}` — `26` audited theorems, `0` Mathlib, `0` sorry, `0` custom axioms).

---

## Related OmenWorks Ecosystem

| Project | Role |
|---|---|
| [`eureka-engine`](https://github.com/phenomenon0/eureka-engine) | Native CUDA and Apple Metal inference engine (including `.eukc v1` `Inkling-2-Mini` serving and the Bend desktop server) |
| `effortless-eureka` | Formally verified kernel synthesis and cross-ISA compiler stack (private research repo) |
| [omenworks.dev](https://omenworks.dev) | Project portal and engineering notes |
