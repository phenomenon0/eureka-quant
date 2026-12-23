# Eureka Quant — Format Catalog & Technical Specification

Every format, byte offset, codebook table, alignment rule, and invariant documented here maps 1:1 to `include/euq_*.h`, `src/euq_*.c`, `kernels/*`, and the machine-checked Lean 4.37.1 proofs in `lean/EurekaQuant/`.

---

## 1. Universal Container: `.eukc v1` (`include/euq_cartridge.h`)

A single zero-dependency, little-endian, `mmap`-able binary format shared across LLM, DiT/Video/Audio, and Vision/Multimodal cartridges:

| Section | Alignment / Size | Purpose & Invariants |
|---|---|---|
| **Fixed Header (`euq_header_t`)** | `4096 B` at offset `0` | Magic `0x434B5545` (`"EUKC"`), version `1.0`, domain enum (`EUQ_DOMAIN_*`), header flags (`HAS_QUALITY_GATE`, `HAS_DATA_CRC`, `CROSS_MODAL_SAFE`, `W4A4_CALIBRATED`), `128 B` `euq_cartridge_quality_t` Verdict Gates v2 summary, header Castagnoli CRC32C. |
| **Metadata JSON Blob** | `meta_offset` (`>= 4096`) | Optional UTF-8 tokenizer/config/provenance metadata, bounds-checked against TOC start. |
| **Table of Contents (`euq_tensor_desc_t[]`)** | `256 B` per entry (max `2^20`) | Up to `6` split planes (`plane_off[0..5]`, `plane_bytes[0..5]`), 64-bit offsets (multi-GB MoE safe), `euq_fmt_t`, `EUQ_TFLAG_*`, `aux_param0` (`euq_codebook_id_t`), `32 B` `euq_tensor_quality_t` (`sqnr_db`, `cosine_sim`, `rms_rel_err`, `max_abs_err`, `effective_bpw`, `aux_metric`), per-tensor CRC32C. |
| **Payload Arena** | `16384 B` (`EUQ_PAGE_ALIGN`) | Zero-copy `mmap` on Linux 4 KiB and Apple Silicon 16 KiB pages. Every non-empty tensor plane is `256 B` (`EUQ_TENSOR_ALIGN`) aligned and pairwise disjoint. |

**Quality & Integrity Gate (`euq_open()`, `include/euq_cartridge.h:450,743`):**
- By default, `euq_open()` checks header CRC32C, TOC CRC32C, bounds, alignment, and non-overlap, and rejects `EUQ_VERDICT_REJECTED` plus declared quality floors (when `EUQ_HFLAG_HAS_QUALITY_GATE` is set) unless `EUQ_OPEN_ALLOW_DEGRADED` is requested for forensic inspection.
- Per-tensor payload CRC32C is verified when `EUQ_OPEN_VERIFY_DATA_CRC` is set (and `EUQ_HFLAG_HAS_DATA_CRC` is present), and `EUQ_VERDICT_UNVERIFIED` cartridges are refused when `EUQ_OPEN_STRICT_QUALITY` is passed (`euq-cli verify --strict`).
- **Lean 4.37.1 proof:** `EurekaQuant.EuqCartridge.euq_cartridge_contiguous_partition` proves strict non-overlapping contiguous layout of `header -> metadata -> TOC -> 16 KiB arena -> 256 B-aligned pairwise-disjoint tensor payloads`, with concrete negative witnesses for overlap, unaligned arena, bad `metaOffset`, and OOB spans.

---

## 2. LLM Quantization Formats (`include/euq_llm.h`, `src/euq_llm.c`)

### 2.1 Shared Activation Block: `EuqBlockQ8_1` (`48 B`)
```c
typedef struct EuqBlockQ8_1 {
  int8_t   qs[32];   // [0..31]  32 quantized activations
  float    d;        // [32..35] block scale
  float    s;        // [36..39] block sum (d * sum(qs)) for asymmetric bias/zero-point
  uint64_t pad;      // [40..47] explicit 16B alignment padding -> exact 3 x uint4 LDG.128!
} EuqBlockQ8_1;      // _Static_assert(sizeof == 48)
```
- **Lean 4.37.1 proof:** `EurekaQuant.EuqCartridge.euq_block_q8_1_48b_layout` (`48 % 16 = 0`, `3 × uint4`, group-32 bijection, payload/metadata isolation, inter-block disjointness).

### 2.2 Deterministic Block-FWHT-64 / FWHT-128 Rotation
Every LLM weight row `w` and activation vector `x` can be rotated in blocks of `B ∈ {64, 128}` via deterministic Rademacher sign flips (`seed = 0x51A7F00D`) followed by Sylvester Walsh-Hadamard transform `H_B`:
- Forward: `v' = (1 / sqrt(B)) * H_B * diag(sgn) * v`
- Inverse: `v = (1 / sqrt(B)) * diag(sgn) * H_B * v'`
- Because `H_B` is symmetric orthogonal (`H_B^2 = B * I`), dot products are preserved identically: `⟨Fwd(x), Fwd(w)⟩ = ⟨x, w⟩` while spreading weight/activation outliers across all `B` coordinates into near-Gaussian distributions ideal for Lloyd-Max codebooks.
- **Lean 4.37.1 proofs:** `EurekaQuant.Hadamard.{hadamard_sq,hadamard_involution,hadamard_dot_inv,hadamard_linear_inv,hadamard_factor_equiv,hadamard_256_all_subgroups}` and `EurekaQuant.EuqCartridge.euq_fwht_norm_and_involutive`.

### 2.3 Split-Plane LLM Weight Formats
All 5 LLM `.eukc` formats keep **Plane 1 = FP16 group scales** (`N * (K / G) * 2` bytes, `G ∈ {64, 128}`, `K % G == 0`; `K % 256 == 0` with even `N` is required specifically when `EUQ_TFLAG_PAIR_GATE_UP` is set, per `src/euq_llm.c:155–164`) so GPU descriptor bindings stay uniform across every format:

| Format (`euq_fmt_t`) | Codebook (`aux_param0`) | Planes | Plane Layout | Effective bpw (`G=64` / `G=128`) | Kernel Decode Primitive |
|---|---|---:|---|---:|---|
| **`EUQ_FMT_H4_SWIZZLE` (`20`)** | `EUQ_CB_NONE` (`0`) | 2 | P0: 128 B warp-swizzled INT4 `qs`; P1: FP16 scales | `4.25` / `4.125` | Direct `dp4a` / `sdot` (optional `EUQ_TFLAG_PAIR_GATE_UP` 128 B stripe) |
| **`EUQ_FMT_NF4_PRMT` (`22`)** | `LM4` (`2`), `NF4` (`1`), `FP4_E2M1` (`3`), `E3M0` (`4`) | 2 | P0: packed 4-bit codes (`N*K/2` B); P1: FP16 scales | `4.25` / `4.125` | CUDA 0-LDS 4-reg `prmt.b32`; Metal `char4` LUT or pre-normalized FP16 `kEuqLm4H` for SGMM |
| **`EUQ_FMT_Q3H` (`21`)** | `EUQ_CB_LM3` (`5`) | 3 | P0: `q2` (2b lo, `N*K/4` B); P1: FP16 scales; P2: `q1` (1b hi, `N*K/8` B) | `3.25` / `3.125` | CUDA shifts/masks/`prmt.b32` 8-level Lloyd-Max LUT decode + `dp4a` |
| **`EUQ_FMT_Q25H` (`23`)** | `EUQ_CB_DUAL25` (`6`) | 3 | P0: `q2` (2b lo, `N*K/4` B); P1: FP16 scales; P2: `qm` (1 zone bit per weight pair, `N*K/16` B) | `2.75` / `2.625` | CUDA shifts/masks/`prmt.b32` pair-shared dual-zone (`INNER`/`OUTER`) LUT decode + `dp4a` |
| **`EUQ_FMT_Q8_SPLIT` (`10`)** | `EUQ_CB_NONE` (`0`) | 2 | P0: `int8_t[N, K]`; P1: FP16 scales (`.eukc` C validator accepts `G ∈ {64, 128}` per `src/euq_llm.c:155–158`; external GGUF fmt `101`/`108` uses a separate `G=32` 16 B-aligned layout) | `8.25` / `8.125` (`8.5` ext. GGUF `G=32`) | Coalesced 16 B `uint4` loads (`715–751 GB/s` M3 Ultra, `1452 GB/s` B200) |

**Exact Integer Codebook Tables (`src/euq_llm.c`, bit-exact across C11/CUDA/Metal/Vulkan/WGSL):**
- **`EUQ_TABLE_LM4[16]`** (`norm = 127`, `std_max = 2.7326`): `{-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127}` — also materialized in FP16 as `kEuqLm4H` (`entry / 127.0h`) in `kernels/metal/llb_inkling_peak_metal.metal` for direct `simdgroup_half8x8` SGMM dequant.
- **`EUQ_TABLE_NF4[16]`** (`norm = 127`, `std_max = 2.90`): `{-127, -88, -67, -50, -36, -23, -12, 0, 10, 20, 31, 43, 56, 71, 92, 127}`.
- **`EUQ_TABLE_E2M1[16]`** (`norm = 12`, `std_max = 3.00`, `2 × OCP FP4 E2M1`): `{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}`.
- **`EUQ_TABLE_E3M0[16]`** (`norm = 64`, `std_max = 3.10`): `{0, 1, 2, 4, 8, 16, 32, 64, 0, -1, -2, -4, -8, -16, -32, -64}`.
- **`EUQ_TABLE_LM3[8]`** (`norm = 127`, `Q3H`): `{-127, -79, -45, -14, 14, 45, 79, 127}` (7-point RMS scale search `{1.85..3.05}`).
- **`EUQ_TABLE_Q25_INNER[4]` / `OUTER[4]`** (`norm = 127`, `Q25H`): `{-73, -18, 18, 73}` / `{-127, -38, 38, 127}` (7-point RMS scale search `{1.80..3.30}`).
- **Lean 4.37.1 proof:** `EurekaQuant.EuqCartridge.euq_llm_split_plane_256b_partition` certifies plane counts, Plane-1 scale layout, exact unpadded bit-width conservation `16 * rawBytes * G = N * K * (weightHalfBits * G + 32)`, and 256 B pairwise-disjoint planes across all 5 LLM formats.

### 2.4 `EUQ-LoopMix` Depth & Sensitivity-Aware Tiers
Looped-core architectures (e.g., Inkling-2-Mini: 24 physical layers, 48 visits/token with core layers `L6..17` visited `3×` per token) amplify quantization noise in the recurrent core and final boundary layers `L20..23`:

| Tier | Attention Trunk | Looped Core (`L6..17`, 3×) | Early Outer (`L0..5`) | Post-Core Outer (`L18..19`) | Final Boundary (`L20..23`) | Target Hardware |
|---|---|---|---|---|---|---|
| **`QUALITY`** | `LM4` (L0/core/final), `H4` (`G=64`) else | GU: `LM4`, DN: `Q3H` | GU: `Q3H`, DN: `Q3H` | GU: `Q3H`, DN: `Q3H` | GU: `LM4`, DN: `LM4` | CUDA SM86–120a (`12.61 GiB`, `src/euq_llm.c:1466–1493` — [`PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md)) |
| **`BALANCED`** | `LM4` (core/final), `H4` (`G=128`) else | GU: `H4`, DN: `Q3H` | GU: `Q3H`, DN: `Q25H` | GU: `Q3H`, DN: `Q3H` | GU: `H4`, DN: `H4` | CUDA SM86–120a (`12.48 GiB`, `src/euq_llm.c:1466–1504`, v2.1 `171.1–172.9` plain / `190.5–190.9 tok/s` Tree-5 — [`PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md)) |
| **`TURBO`** | `LM4` (L0/final), `H4` (`G=128`) else | GU: `Q3H`, DN: `Q25H` | GU: `Q25H`, DN: `Q25H` | GU: `Q3H`, DN: `Q25H` | GU: `H4`, DN: `Q3H` | CUDA max speed / low VRAM (`10.86 GiB`, `src/euq_llm.c:1466–1516`, v2.1 `181.9–182.0` plain / `199.0–212.8 tok/s` Tree-5, `11.83 GiB` load / `11.84 GiB` plain PID VRAM — [`PROSE_EVAL_RECEIPTS.md`](PROSE_EVAL_RECEIPTS.md)) |
| **`M3U-PEAK`** | `LM4` (`G=64`, all layers `L0..23`) | GU: `H4`, DN: `H4` (`G=64`) | GU: `H4`, DN: `H4` (`G=64`) | GU: `H4`, DN: `H4` (`G=64`) | GU: `H4`, DN: `H4` (`G=64`) | Apple Silicon AGX (`src/euq_planner.c:182–190`, avoids sub-4b `Q3H`/`Q25H` ALU unpack drag; beats `TURBO` in M3 Ultra synthetic cold-DRAM speed and precision — [`BENCHMARK_LEDGER.md`](BENCHMARK_LEDGER.md)) |

### 2.5 Serving Formats Certified in `QuantBit.lean`
- **`NVFP4` (`E2M1` + `UE4M3FN` group-16 scales)**: `pack_unpack_e2m1x2`, `unpack_pack_e2m1x2`, `e2m1_{sign_symm,pos_strict_mono,nonzero_injective,bounds}`, `ue4m3_{nan_zero,zero,pos,strict_mono,mono}`.
- **`K8V4` Asymmetric KV Cache (`272 B` Q8_0 K + `144 B` NVFP4-G16 V = `416 B/head`, `-23.5%` vs Q8_0, `-59.4%` vs F16)**: `k8v4_align_16`, `k8v4_asymmetric_stride` (`(((k_bytes >>> 4) / 17) * 9) <<< 4 = v_bytes`), `k8v4_memory_savings`.
- **`Q6_K_BP3` / GGML K-Quants & I-Quants**: `Q4_K` (`144 B/256`), `Q5_K` (`176 B/256`), `Q6_K` (`210 B/256`), `Q8_0` (`34 B/32`), `Q8_SPLIT` (`34 B/32` split planes), `IQ4_XS` (`136 B/256`), `IQ4_NL` (`18 B/32`), `IQ3_XXS` (`98 B/256`), `IQ3_S` (`110 B/256`), `IQ2_S` (`82 B/256`) — all bit-plane indices, metadata roundtrips, bounds, and borrow-free 4-byte `swarSignNeg4` negation proved in `EurekaQuant.QuantBit`.

---

## 3. Creative DiT, Video & Audio Formats (`include/euq_dit.h`, `src/euq_dit.c`)

### 3.1 `EUQ-SVD4` (`EUQ_FMT_SVD4_S4 = 30`)
Solves heavy-tailed activation/weight outliers in Diffusion Transformers (FLUX, Wan, LTX-2, SD3) while targeting 4-bit tensor cores (`m16n8k64.s4` on CUDA, Metal 4.1 MPP on Apple Silicon):
1. **SmoothQuant migration**: `s[j] = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)` (`alpha = 0.5`), storing `1/s` in Plane 2.
2. **Truncated SVD FP16 outlier branch**: randomized SVD (`rank ∈ {16, 32}`, `2` power iterations) absorbs principal outlier subspace into `U[N_pad, R]` (Plane 3a) and `V_eff = V * diag(1/s)` (Plane 3b) in FP16.
3. **Residual rotation + 128 B XOR-swizzled INT4**: remaining matrix `W_res = W * diag(s) - U @ V` is rotated via Block-64 FWHT and packed into `16 × 128` tiles (`1024 B/tile`) using bank-conflict-free XOR swizzle `(r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4)` (Plane 0) + per-row FP32 or group-128 FP16 scales (Plane 1).
- **Lean 4.37.1 proof:** `EurekaQuant.EuqCartridge.euq_q4_xor_swizzle_16x128_bijection`.

### 3.2 `EUQ-StepMix` (`EUQ_FMT_SVD4_STEP6 = 31`)
Timestep-progressive nested residual quantization with **zero weight reload and zero extra scale factors**:
- **Early high-noise diffusion steps (`t >= t_step_threshold`, default `0.25`)**: executes fast `EUQ-SVD4` W4A4 (`Plane 0..3`).
- **Final fine-detail steps (`t < t_step_threshold`)**: streams optional **Plane 4** (`step_r2_tiles`, `16 × 128 -> 512 B/tile` XOR-swizzled 2-bit residual `u2 ∈ {0..3}`) and reconstructs exact 6-bit weights in registers:
  `q6 = 4 * q4 + (u2 - 2) ∈ [-30..29]`
  using the *same* `q4` scales (`scale_q6 = scale_q4 / 4`), collapsing base quantization error by `4×` (`|q6 - 4*q4| <= 2` -> `0`) for `W6A8` (`m16n8k32.s8`) detail refinement.
- **Lean 4.37.1 proof:** `EurekaQuant.EuqCartridge.euq_stepmix_precision_bounds` (lossless pack/unpack via `euqFloorDiv4(q6 + 2)`, strict monotonicity, `4×` error collapse, refusal witnesses).

### 3.3 `EUQ-VAE3D` (`EUQ_FMT_VAE3D_MIX = 32`), `W4A8` & `Q8_G64`
- **3D Causal Video VAE (`EUQ-VAE3D`)**: classifies layers via `EuqVaeLayerKind`; keeps `BOUNDARY_IN` (`conv_in`), `BOUNDARY_OUT` (`conv_out`), and high-kurtosis `TEMPORAL_UP` (`time_conv`) in FP16/W8A8 while compressing `INTERIOR_3D` residual convs to `EUQ-SVD4`/`W4A8`, gated by inter-frame temporal flicker metrics (`dt_l1_mean`, `dt_psnr_db`, `flicker_ratio`).
- **48 kHz Audio Vocoders (Oobleck / BigVGAN / Kokoro)**: `AUDIO_RESBLOCK` Conv1D weights compress cleanly to `W4A8` / `Q8_G64`, while **Snake/Snake-beta `alpha`/`beta` parameters and stereo phase accumulation MUST remain strict FP32** (enforced across `euq_dit.h` and `effortless-eureka`'s `stereo_phase_strict` gate) to prevent stereo phase smear.
- **`W4A8` & `Q8_G64`**: group-64 quantized linear/conv weights lowered to CUDA `m16n8k64` and Apple Metal 4.1 MPP `64×32×128` cooperative tensor matmul (`16.6 TOPS` INT8 MPP on M3 Ultra).

---

## 4. Multimodal, Vision & Perception Formats (`include/euq_mm.h`, `src/euq_mm.c`)

Vision Transformers (`mmproj`, ViT-L/G, SigLIP, SAM 3) exhibit extreme `100×–500×` activation spikes on `[CLS]` and register tokens concentrated in ~`1%` of input channels. Uniform INT4/INT8 destroys downstream mask/box/depth accuracy.

### `EUQ-MM4` (`EUQ_FMT_MM4_OUTLIER = 40`) & `EUQ-MM8` (`EUQ_FMT_MM8_OUTLIER = 41`)
1. **Outlier-Channel-Split (4 split planes, `K <= 65535`)**:
   - **Plane 2 (`hot_w_f16`)**: top `hot_frac = 1.2%` channels (`K_hot` rounded up to multiple of `16`, min `16`) stored as coalesced dense FP16 `[N_pad, K_hot]`.
   - **Plane 0 (`bulk_q`) & Plane 1 (`bulk_scales`)**: remaining `K_bulk = K - K_hot` channels padded to `64` (`K_bulk_pad`), rotated via Block-64 FWHT, and MSE-clip quantized to signed INT4 `[-7..+7]` (`MM4`) or INT8 (`MM8`).
   - **Plane 3 (`chan_map`)**: `uint16_t hot_idx[K_hot]` followed by `uint16_t bulk_idx[K_bulk]` (exact ascending disjoint partition of `[0, K)`).
   - **Exact Split-Lane GEMM**: `Y = X_hot @ W_hot^T + Q_act(FWHT64(X_bulk)) @ W_bulk^T + bias`.
2. **Cross-Modal Attention-Bridge Preservation (`euq_mm_is_bridge_tensor()`)**:
   - Automatically identifies Vision-to-LLM projectors (`mm.*`, `multi_modal_projector`, `merger`), SAM 3 Presence Head / Mask Decoder / Prompt Encoder, and Detector/Pose/OBB/Depth prediction heads, holding them in `EUQ-MM8` or `FP16` (`EUQ_TFLAG_CROSS_MODAL_BRIDGE`) while the ViT backbone runs in `EUQ-MM4`.
- **Lean 4.37.1 proof:** `EurekaQuant.EuqCartridge.euq_mm4_outlier_partition_bijection` proves `K_hot + K_bulk = K`, `Nodup`, `uint16_t` index safety (`< 65536`), `64`-alignment padding, and exact split-lane dot-product conservation `⟨X_hot, W_hot⟩ + ⟨X_bulk, W_bulk⟩ = ⟨X, W⟩`.

---

## 5. Lean 4.37.1 Formal Verification Coverage (`lean/EurekaQuant/`)

| Module | Public Theorems | Key Certified Properties |
|---|---:|---|
| `EurekaQuant.Hadamard` | 23 | Sylvester `H_k` symmetry, `H_k^2 = 2^k I`, dot-product invariance, V-accumulation linearity, radix-2 butterfly commutativity, arbitrary subgroup factoring (`s ∈ {3..7}` -> subgroup sizes `8, 16, 32, 64, 128`) |
| `EurekaQuant.QuantBit` | 48 | `E2M1` pack/unpack + sign/monotonicity/bounds, `UE4M3FN` positivity/monotonicity/NaN=0, `DP4A` pack/unpack, `K8V4` 16 B alignment + asymmetric stride + `-23.5%/-59.4%` savings, borrow-free `swarSignNeg4`, bit-exact `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q8_SPLIT`/`IQ4_XS`/`IQ4_NL`/`IQ3_XXS`/`IQ3_S`/`IQ2_S` layouts & bounds |
| `EurekaQuant.EuqCartridge` | 10 | `euqAlignUp` properties, `EuqBlockQ8_1` 48 B `3×uint4` layout, Rademacher+FWHT orthogonality & involution, `EUQ-MM4` outlier partition bijection, `16×128` Q4 & R2 XOR-swizzle bijections, `EUQ-StepMix` `q6` roundtrip + 4× error collapse, `.eukc v1` non-overlapping arena partition, 5-format LLM split-plane 256 B partition & `effective_bpw` conservation |
| `EurekaQuant.Audit` | Compile-time gate | Mechanically runs `Lean.collectAxioms` over all **81** public theorems during `lake build` — fails compilation on any `sorryAx`, `Lean.ofReduceBool`, or non-standard axiom |
