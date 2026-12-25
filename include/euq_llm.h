// include/euq_llm.h — Eureka v2 LLM Split-Plane Formats, Deterministic
// Block-FWHT-64/128, 128B Warp-Swizzled Split-Plane Layouts, and
// 0-LDS Register-PRMT Codebooks (NF4 / LM4 / FP4-E2M1 / E3M0 / LM3 / DUAL25).
//
// Aligned 1:1 with `include/euq_cartridge.h` (`.eukc` v1, 16 KiB mmap arena,
// 256 B plane alignment, Castagnoli CRC32C, Verdict Gates v2 quality headers).
#ifndef EUQ_LLM_H
#define EUQ_LLM_H

#include "euq_cartridge.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Alignment & Transform Constants (1:1 with include/euq_cartridge.h) -----
#define EUQ_LLM_PAGE_ALIGN    16384ull
#define EUQ_LLM_PLANE_ALIGN   256ull
#define EUQ_LLM_STRIPE_BYTES  128ull
#define EUQ_LLM_RHT_SEED      0x51A7F00Du

// Activation quantization block (exact 48 B, 16B-aligned for uint4 LDG.128, matches InkBlockQ8_1)
typedef struct EuqBlockQ8_1 {
  int8_t   qs[32];
  float    d;
  float    s;
  uint64_t pad;
} EuqBlockQ8_1;

#ifdef __cplusplus
static_assert(sizeof(EuqBlockQ8_1) == 48, "EuqBlockQ8_1 must be 48 bytes");
#else
_Static_assert(sizeof(EuqBlockQ8_1) == 48, "EuqBlockQ8_1 must be 48 bytes");
#endif

// Quantization / Repacking Descriptor (maps 1:1 to `euq_tensor_desc_t` in `.eukc` v1)
typedef struct EuqLlmSpec {
  uint32_t fmt;            // euq_fmt_t (20=H4_SWIZZLE, 21=Q3H, 22=NF4_PRMT, 23=Q25H, 10=Q8_SPLIT)
  uint32_t flags;          // EUQ_TFLAG_* bitmask
  uint32_t group_size;     // 64 or 128
  uint32_t hadamard_blk;   // 0 (ablation/off), 64, or 128
  uint32_t rht_seed;       // default EUQ_LLM_RHT_SEED (0x51A7F00Du)
  uint32_t codebook_id;    // euq_codebook_id_t (stored in euq_tensor_desc_t.aux_param0)
} EuqLlmSpec;

// Split-Plane Byte Geometry for a 2D matrix [N, K] (or single MoE expert slice)
// Plane convention (1:1 with euq_cartridge.h plane_off[0..2]):
//   - H4_SWIZZLE / NF4_PRMT / Q8_SPLIT: plane 0 = qs, plane 1 = scales
//   - Q3H:  plane 0 = q2 (2b lo), plane 1 = scales, plane 2 = q1 (1b hi)
//   - Q25H: plane 0 = q2 (2b lo), plane 1 = scales, plane 2 = qm (pair-zone bits)
// Keeping plane 1 = scales across ALL LLM formats ensures uniform GPU descriptor binding!
typedef struct EuqLlmLayout {
  uint64_t plane_off[3];   // Relative to tensor base (256B aligned if size > 0)
  uint64_t plane_bytes[3]; // Exact byte length of each plane
  uint32_t n_planes;       // 2 for H4/NF4/Q8, 3 for Q3H/Q25H
  uint32_t reserved;
  uint64_t total_bytes;    // 256B aligned total footprint
  double   effective_bpw;  // Exact bits per weight (excluding alignment padding)
} EuqLlmLayout;

// Quality Telemetry Record (maps directly to euq_tensor_quality_t)
typedef struct EuqLlmQuality {
  double effective_bpw;
  double sqnr_db;          // 10 * log10(E[ref^2] / E[(ref - approx)^2])
  double cosine_sim;       // Global cosine similarity
  double rms_rel_err;      // ||ref - approx||_2 / ||ref||_2
  double max_rel_err;      // max_i |ref_i - approx_i| / (rms(ref) + 1e-12)
  double max_abs_err;      // max_i |ref_i - approx_i|
} EuqLlmQuality;

// ---- Exact IEEE-754 Half / BF16 Helpers -------------------------------------
uint16_t euq_f32_to_f16(float f);
float    euq_f16_to_f32(uint16_t h);
float    euq_bf16_to_f32(uint16_t b);

// ---- Codebook Tables (bit-exact with CUDA 0-LDS register-PRMT constants!) ---
extern const int8_t EUQ_TABLE_NF4[16];
extern const int8_t EUQ_TABLE_LM4[16];
extern const int8_t EUQ_TABLE_E2M1[16];
extern const int8_t EUQ_TABLE_E3M0[16];
extern const int8_t EUQ_TABLE_LM3[8];
extern const int8_t EUQ_TABLE_Q25_INNER[4];
extern const int8_t EUQ_TABLE_Q25_OUTER[4];

// ---- Spec Validation & Layout Calculation -----------------------------------
int euq_llm_validate_spec(const EuqLlmSpec* spec, uint64_t N, uint64_t K);
int euq_llm_mat_layout(const EuqLlmSpec* spec, uint64_t N, uint64_t K, EuqLlmLayout* out);

// ---- Deterministic Block-FWHT-64 / FWHT-128 (bit-exact with CUDA!) ----------
float euq_rht_sign(uint32_t k, uint32_t seed);
int   euq_fwht_forward(float* v, uint64_t K, uint32_t block_size, uint32_t seed);
int   euq_fwht_inverse(float* v, uint64_t K, uint32_t block_size, uint32_t seed);

// ---- Activation Q8_1 Quantizer (with optional fused FWHT!) ------------------
int euq_quantize_act_q8_1(const float* x, uint64_t K, uint32_t hadamard_blk,
                          uint32_t seed, EuqBlockQ8_1* out_q8);

// ---- Single Shared Wire Row Encoder (used by euq_llm.c & euq_imix.c) --------
void euq_llm_emit_packed_row(const EuqLlmSpec* spec, uint64_t r, uint64_t K,
                             const uint8_t* code_buf, const uint8_t* zone_buf,
                             const uint16_t* sc_h16,
                             uint8_t* p0, uint8_t* p1, uint8_t* p2);

// ---- Matrix Packers (FP32 [N, K] -> EUQ Split-Plane Buffer) -----------------
// For Pair-Interleaved Gate+Up (EUQ_TFLAG_PAIR_GATE_UP), input W has shape
// [2*N_out, K] with Gate rows at 2*j and Up rows at 2*j+1.
int euq_llm_pack_matrix(const float* W_f32, uint64_t N, uint64_t K,
                        const EuqLlmSpec* spec, uint8_t* dst, size_t dst_cap);

// ---- Exact CPU Reference Dequantizer (EUQ -> FP32 [N, K] in ORIGINAL space) -
int euq_llm_dequant_matrix(const uint8_t* src, size_t src_bytes, uint64_t N, uint64_t K,
                           const EuqLlmSpec* spec, float* dst_f32);

// ---- Exact CPU Reference GEMV Oracles (Q8_1 x) ------------------------------
int euq_llm_gemv_q8(const uint8_t* W_euq, size_t W_bytes, uint64_t N, uint64_t K,
                    const EuqLlmSpec* spec, const EuqBlockQ8_1* x_q8, float* y_out);

// Fused Gate+Up+Activation CPU Oracle (act_kind: 0=SiTU(4,25), 1=SwiGLU)
int euq_llm_moe_gu_q8(const uint8_t* W_euq, size_t W_bytes, uint64_t N_inter, uint64_t K,
                      const EuqLlmSpec* spec, const EuqBlockQ8_1* x_q8,
                      int act_kind, float* act_out);

// ---- Quality Evaluation & Verdict Metrics -----------------------------------
void euq_llm_eval_array(const float* ref, const float* approx, size_t n,
                        double effective_bpw, EuqLlmQuality* out);

// Human-readable names
const char* euq_llm_fmt_name(uint32_t fmt);
const char* euq_llm_cb_name(uint32_t cb);

#ifdef __cplusplus
}
#endif

#endif // EUQ_LLM_H
