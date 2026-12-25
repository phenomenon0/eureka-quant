# Eureka Quant — Wire Format, Codec & Formal Proof Specification

This specification is normative for the surviving `eureka-quant` core (`include/euq_cartridge.h`, `include/euq_llm.h`, `include/euq_imix.h`, `src/euq_llm.c`, `src/euq_imix.c`, `src/euq_cli.c`, `tools/euq_{common,graph,convert}.py`) and maps 1:1 to the `26` machine-checked core theorems in `lean/EurekaQuant/`.

---

## 1. Universal Container: `.eukc v1` (`include/euq_cartridge.h`)

A zero-dependency, little-endian, `mmap`-able binary container designed for multi-GB MoE weights:

| Section | Alignment / Size | Purpose & Invariants |
|---|---|---|
| **Fixed Header (`euq_header_t`)** | `4096 B` at offset `0` | Magic `0x434B5545` (`"EUKC"`), version `1.0`, domain enum (`EUQ_DOMAIN_*`), header flags (`HAS_QUALITY_GATE`, `HAS_DATA_CRC`, `CROSS_MODAL_SAFE`, `W4A4_CALIBRATED`), `128 B` `euq_cartridge_quality_t` summary, Castagnoli CRC32C (`SSE4.2` / `ARMv8` hardware accelerated with portable fallback). |
| **Metadata JSON Blob** | `meta_offset` (`0` if empty, else `4096`) | Optional UTF-8 tokenizer/config/provenance metadata, bounds-checked against TOC start. |
| **Table of Contents (`euq_tensor_desc_t[]`)** | `256 B` per entry (max `2^20`) | Up to `6` split planes (`plane_off[0..5]`, `plane_bytes[0..5]`), 64-bit offsets, `euq_fmt_t`, `EUQ_TFLAG_*`, `aux_param0` (`euq_codebook_id_t`), `32 B` `euq_tensor_quality_t` (`sqnr_db`, `cosine_sim`, `rms_rel_err`, `max_abs_err`, `effective_bpw`, `aux_metric`), per-tensor CRC32C. |
| **Payload Arena** | `16384 B` (`EUQ_PAGE_ALIGN`) | Zero-copy `mmap` on Linux 4 KiB and Apple Silicon 16 KiB pages. Every non-empty tensor plane is `256 B` (`EUQ_TENSOR_ALIGN`) aligned and pairwise disjoint. |

**Quality & Integrity Gate (`euq_open()` / `euq_open_from_buffer()`, `include/euq_cartridge.h:629,800`):**
- By default, `euq_open()` verifies header CRC32C, TOC CRC32C, file bounds, alignment, and non-overflowing spans, and rejects `EUQ_VERDICT_REJECTED` plus declared quality floors (when `EUQ_HFLAG_HAS_QUALITY_GATE` is set) unless `EUQ_OPEN_ALLOW_DEGRADED` is passed for forensic inspection.
- Per-tensor payload CRC32C is checked when `EUQ_OPEN_VERIFY_DATA_CRC` is set (and `EUQ_HFLAG_HAS_DATA_CRC` is present). `EUQ_VERDICT_UNVERIFIED` cartridges are refused when `EUQ_OPEN_STRICT_QUALITY` is passed (`euq-cli verify --strict`).
- **Reserved Wire IDs:** `euq_fmt_t` preserves all numeric format IDs (`0..3` dense, `10` `Q8_SPLIT`, `11` reserved `Q4_SPLIT`, `20..23` LLM split-plane formats, and `30..32` / `40..41` reserved non-LLM modality IDs) so `.eukc v1` binary ABI never shifts across versions.
- **CLI Inspection & Verification (`src/euq_cli.c`):** `euq-cli inspect <file.eukc> [--json]` reports header, metadata, and tensor geometry; `euq-cli verify <file.eukc> [--strict] [--json]` verifies header/TOC/payload CRC32C, split-plane layout invariants, and verdict class.

---

## 2. Core Quantization Algorithms (`include/euq_imix.h`, `src/euq_imix.c`, `tools/euq_graph.py`)

1. **`EUQ-NVFP4-Stock` (`4.50 bpw`, OCP `FP4 E2M1` + `g=16` `FP8 UE4M3FN`, zero online rotation):**
   - Computes per-input-channel activation RMS `d_j = sqrt(E[x_j^2])` from calibration tokens (`MIN_CALIB_OBS = 1` unified across benchmark and exporter in `tools/euq_graph.py`).
   - Folds shared SmoothQuant scales `s_j = clip((d_j / median(d))^alpha, s_min, s_max)` (gated by anisotropy `CV(d^2) >= 0.35`) algebraically into preceding RMSNorms via `tools/euq_graph.py`, leaving unit scale where consumers cannot share a norm (`o_proj`, `down_proj`, MoE routers).
   - Enforces bitwise-identical shared `weight_global_scale` across fused QKV and MoE `gate_proj`/`up_proj` groups (`0` mismatches in unmodified `vLLM 0.15.0`).
   - Replaces stock RTN (`absmax / 6`) and exact published Four Over Six (`arXiv:2512.02010` §3.1, `A / 1536`, `{4, 6}` candidates) with a deduplicated neighborhood search around preserved `amax/6` and `amax/4` anchors over representable `UE4M3FN` scale ticks minimizing activation-weighted MSE inside the identical `4.50 bpw` wire layout.
2. **`EUQ-NVFP4+` (`4.50 bpw`, research rotated profile):**
   - Adds deterministic `Block-FWHT-16` with Rademacher signs (`±1`) and 2–3 sweeps of ridge-regularized weighted Hadamard Coordinate Descent (`iMix-CD`, `u_ridge = 0.05` default) minimizing `sum_j u_j (W_B (w_rot - q))_j^2` with constant diagonal curvature `c_k = mean(u)`.
   - `--w4a4` export is explicitly disabled for rotated `hadamard16` until transformed activation calibration is wired in the exporter.
3. **`EUQ-4` (`EUQ_FMT_NF4_PRMT` + `EUQ_CB_LM4`, `4.25 bpw` at `G=64`) & `EUQ-3` (`EUQ_FMT_Q3H` + `EUQ_CB_LM3`, `3.25 bpw` at `G=64`):**
   - Apply the same `iMix` channel scaling, `Block-FWHT-64/128`, and `iMix-CD`, then encode bit-exact `.eukc v1` split planes through the single shared wire encoder `euq_llm_emit_packed_row()`.
   - Both `EuqNvfp4Opts` (`48 B`) and `EuqImixOpts` (`24 B`) preserve their frozen C11 ABI; per-calling-thread OpenMP concurrency is controlled via thread-local `euq_imix_set_num_threads()` / `euq_imix_get_num_threads()` (`0` = default OpenMP team with pre-team scratch pools and `N >= 64` guard; `1` = serial, used inside Python `ThreadPoolExecutor` expert loops to avoid nested thread oversubscription).

---

## 3. LLM Split-Plane Wire Formats & Codebooks (`include/euq_llm.h`, `src/euq_llm.c`)

### 3.1 Activation Block (`EuqBlockQ8_1`, `48 B`)

```c
typedef struct EuqBlockQ8_1 {
  int8_t   qs[32];   // [0..31]  32 quantized activations
  float    d;        // [32..35] block scale
  float    s;        // [36..39] block sum (sum(x_i) in C11 oracle)
  uint64_t pad;      // [40..47] explicit 16 B alignment -> 3 x uint4 LDG.128
} EuqBlockQ8_1;      // _Static_assert(sizeof == 48)
```

### 3.2 Deterministic Block-FWHT-64 / FWHT-128

Forward `v' = (1 / sqrt(B)) * H_B * diag(sgn) * v` and inverse `v = (1 / sqrt(B)) * diag(sgn) * H_B * v'` (`B ∈ {64, 128}`, default `seed = 0x51A7F00D`) preserve inner products identically (`⟨Fwd(x), Fwd(w)⟩ = ⟨x, w⟩`) while dispersing outliers into near-Gaussian blocks suited to Lloyd-Max codebooks.

### 3.3 Split-Plane LLM Weight Formats

All 5 C11-validated `.eukc v1` LLM formats keep **Plane 1 = FP16 group scales** (`N * (K / G) * 2` bytes, `G ∈ {64, 128}`, `K % G == 0`; `K % 256 == 0` with even `N` is required specifically when `EUQ_TFLAG_PAIR_GATE_UP` is set, per `src/euq_llm.c:155–164`):

| Format (`euq_fmt_t`) | Codebook (`aux_param0`) | Planes | Plane Layout | Effective bpw (`G=64` / `G=128`) | Role |
|---|---|---:|---|---:|---|
| **`EUQ_FMT_NF4_PRMT` (`22`)** | `LM4` (`2`), `NF4` (`1`), `FP4_E2M1` (`3`), `E3M0` (`4`) | 2 | P0: packed 4-bit codes (`N*K/2` B); P1: FP16 scales | `4.25` / `4.125` | Primary `EUQ-4` (`LM4`) 4-bit codec |
| **`EUQ_FMT_Q3H` (`21`)** | `EUQ_CB_LM3` (`5`) | 3 | P0: `q2` (2b lo, `N*K/4` B); P1: FP16 scales; P2: `q1` (1b hi, `N*K/8` B) | `3.25` / `3.125` | Primary `EUQ-3` sub-4-bit MoE codec |
| **`EUQ_FMT_Q8_SPLIT` (`10`)** | `EUQ_CB_NONE` (`0`) | 2 | P0: `int8_t[N, K]`; P1: FP16 scales (`G ∈ {64, 128}`; external GGUF fmt `101`/`108` `G=32` is a separate layout) | `8.25` / `8.125` | High-precision split-plane INT8 |
| `EUQ_FMT_H4_SWIZZLE` (`20`) | `EUQ_CB_NONE` (`0`) | 2 | P0: 128 B warp-swizzled INT4 `qs`; P1: FP16 scales | `4.25` / `4.125` | Retained `.eukc v1` ABI codec (`eureka-engine`) |
| `EUQ_FMT_Q25H` (`23`) | `EUQ_CB_DUAL25` (`6`) | 3 | P0: `q2` (`N*K/4` B); P1: FP16 scales; P2: `qm` pair-zone bits (`N*K/16` B) | `2.75` / `2.625` | Retained `.eukc v1` ABI codec (`eureka-engine`) |

**Exact Integer Codebook Tables (`src/euq_llm.c`):**
- `EUQ_TABLE_LM4[16]` (`norm = 127`, `std_max = 2.7326`): `{-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127}`
- `EUQ_TABLE_LM3[8]` (`norm = 127`, `Q3H`): `{-127, -79, -45, -14, 14, 45, 79, 127}` (7-point RMS scale search `{1.85..3.05}`)
- `EUQ_TABLE_E2M1[16]` (`norm = 12`, `2 x OCP FP4 E2M1`): `{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}`
- `EUQ_TABLE_NF4[16]` (`norm = 127`): `{-127, -88, -67, -50, -36, -23, -12, 0, 10, 20, 31, 43, 56, 71, 92, 127}`
- `EUQ_TABLE_E3M0[16]` (`norm = 64`): `{0, 1, 2, 4, 8, 16, 32, 64, 0, -1, -2, -4, -8, -16, -32, -64}`
- `EUQ_TABLE_Q25_INNER[4]` / `OUTER[4]` (`norm = 127`, `Q25H`): `{-73, -18, 18, 73}` / `{-127, -38, 38, 127}`

---

## 4. Python Exporter & Verification Contract (`tools/`)

`tools/euq_common.py` owns the C11 `ctypes` bindings (`EuqNvfp4Opts` 48 B, `EuqImixOpts` 24 B, `EuqBatchOpts` 48 B, plus thread-local `euq_imix_set_num_threads()`, ABI-verified against live C11 `sizeof`/`offsetof` and guarded mixed-version canaries in `tests/test_euq_python_audit.py`), shared-library resolution, and unified calibration (`collect_imatrix` with `try/finally` hook cleanup). `tools/euq_graph.py` owns unified target discovery (`is_quant_linear`, `is_quant_fused_experts`, `discover_quant_targets`), `build_compressed_tensors_ignore_list()`, RMSNorm folding, and fusion-group scale planning.

For NVFP4 exports, `tools/euq_convert.py --verify` reloads every shard on disk, verifies exact tensor-name/shape/dtype `tensor_meta_sha256` equality, asserts exact equality between disk-reloaded `config.json["quantization_config"]` and intended `qcfg`, checks non-empty `config_groups`, enforces mode-matched `input_global_scale` counts (`0` for W4A16; equal to quantized matrix count for W4A4), and validates against `compressed-tensors` (failing closed unless `--allow-unvalidated-schema` is passed, which stamps `verified: false`).

For experimental `.eukc` archives, `--tier 12gb` accepts only `--format eukc-12gb` and requires `q3h_count > 0` on detected MoE models. Exports write `model.eukc` (stamped `EUQ_VERDICT_UNVERIFIED`), `exempt_bf16.safetensors` (deduplicated via `untyped_storage().data_ptr()`), conditional `euq_chan_scales.safetensors` (written when nonzero `alpha` scaling is active), and `euq_manifest.json` (`tensor_map`, `codec_histogram`, and `max_abs_err: null` on archive and any skipped-verify path).

---

## 5. Standalone Lean `v4.37.1` Formal Proof Inventory (`lean/EurekaQuant/`)

Cold-builds in `~5 s` with zero Mathlib dependencies (`make OUT=/tmp/eureka-quant-build test-lean`). `EurekaQuant.Audit` mechanically runs `Lean.collectAxioms` over every public core theorem at build time, asserting **26 theorems verified (`0` sorry, `0` custom axioms, `0` `ofReduceBool`)**:

| Lean Module | Core Theorems | Certified Invariants |
|---|---:|---|
| `EurekaQuant.Hadamard` | `9` | `hadamard_symm`, `hadamard_sq` (`H_k^2 = 2^k I`), `hadamard_involution`, `hadamard_dot_inv`, `butterflyStage_comm`, `applyStages_stage_comm`, `applyStages_append_comm`, `applyStages_range_eq_H`, `hadamard_factor_equiv` |
| `EurekaQuant.QuantBit` | `13` | `pack_unpack_e2m1x2`, `unpack_pack_e2m1x2`, `pack_unpack_dp4a`, `unpack_pack_dp4a`, `ue4m3_{nan_zero,zero,pos,strict_mono,mono}`, `e2m1_{sign_symm,pos_strict_mono,nonzero_injective,bounds}` |
| `EurekaQuant.EuqCartridge` | `4` | `euq_block_q8_1_48b_layout` (`48 B`, `3 x uint4`), `euq_fwht_norm_and_involutive` (Rademacher + FWHT orthogonality and forward/inverse composition `H_s^-1 (H_s x) = x` for all `2^k`), `euq_cartridge_contiguous_partition` (16 KiB arena, 256 B pairwise-disjoint spans + 4 negative witnesses), `euq_llm_split_plane_256b_partition` (`G ∈ {64, 128}`, `K % G = 0`, exact `effective_bpw` conservation) |
| `EurekaQuant.Audit` | Compile gate | Verifies all `26` theorem declarations against `[propext, Classical.choice, Quot.sound]` |

**Scope:** These proofs certify exact algebraic, bit-codec, and layout specifications. They do **not** verify C/CUDA implementation equivalence, FP32 rounding error, coordinate-descent convergence, or end-to-end KL/PPL bounds.
