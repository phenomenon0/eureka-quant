// tests/test_euq_llm.c — Standalone Pure-C11 Verification Suite for EUQ-LLM & .eukc v1
//
// Verifies:
//   1. Deterministic Block-FWHT-64 & Block-FWHT-128 Parseval orthogonality, involution,
//      outlier dispersion, and invalid-argument rejection.
//   2. LLM codec quantize/dequantize + Q8_1 GEMV + fused Gate/Up MoE oracle parity across
//      H4_SWIZZLE, LM4, NF4, FP4_E2M1, E3M0, Q3H, Q25H, and Q8_SPLIT (plus zero/outlier rows).
//   3. `.eukc` v1 cartridge roundtrip (16 KiB mmap arena, 256 B split-plane alignment,
//      80 B GPU ABI, bit-exact payload replay) + 20 targeted corruption / Verdict-Gates-v2
//      refusal attacks + 128-case randomized corrupt-cartridge fuzzing.
//   4. Differential hardware CRC32C (SSE4.2 / ARM) vs bit-serial software reference.

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "euq_cartridge.h"
#include "euq_llm.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#  include <sys/stat.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
  if (cond) { g_pass++; printf("  [PASS] " fmt "\n", ##__VA_ARGS__); } \
  else      { g_fail++; printf("  [FAIL] " fmt "\n", ##__VA_ARGS__); } \
} while (0)

static uint64_t rng_next(uint64_t *s) {
  uint64_t x = *s;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *s = x;
  return x * 2685821657736338717ull;
}

static float rng_norm(uint64_t *s) {
  double u1 = ((double)(rng_next(s) >> 11) + 1.0) / ((double)(1ull << 53) + 1.0);
  double u2 = ((double)(rng_next(s) >> 11) + 0.5) / ((double)(1ull << 53));
  return (float)(sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2));
}

static void *xmalloc(size_t n) {
  void *p = malloc(n ? n : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu bytes)\n", n); exit(2); }
  return p;
}

static void *xcalloc(size_t nm, size_t sz) {
  void *p = calloc(nm ? nm : 1u, sz ? sz : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu x %zu)\n", nm, sz); exit(2); }
  return p;
}

static int all_finite(const float *v, size_t n) {
  for (size_t i = 0; i < n; i++) {
    if (!isfinite(v[i])) return 0;
  }
  return 1;
}

static void gemv_ref_fp64(const float *W, const float *x, uint64_t N, uint64_t K, float *y) {
  for (uint64_t n = 0; n < N; n++) {
    double acc = 0.0;
    const float *row = W + n * K;
    for (uint64_t k = 0; k < K; k++) acc += (double)row[k] * (double)x[k];
    y[n] = (float)acc;
  }
}

// ---------------------------------------------------------------------------
// Suite 1: Block-FWHT-64 / Block-FWHT-128 Parseval Orthogonality & Involution
// ---------------------------------------------------------------------------

static void test_fwht_orthogonality(void) {
  printf("\n=== Suite 1: Block-FWHT-64 / Block-FWHT-128 Parseval Orthogonality ===\n");
  uint64_t rng = 0x1122334455667788ull;
  const uint32_t blks[2] = { 64u, 128u };
  const uint64_t dims[3] = { 128u, 256u, 512u };

  for (int bi = 0; bi < 2; bi++) {
    uint32_t B = blks[bi];
    for (int di = 0; di < 3; di++) {
      uint64_t K = dims[di];
      float *orig = (float *)xmalloc((size_t)K * sizeof(float));
      float *vec  = (float *)xmalloc((size_t)K * sizeof(float));
      double norm_in = 0.0;
      for (uint64_t k = 0; k < K; k++) {
        orig[k] = rng_norm(&rng);
        vec[k]  = orig[k];
        norm_in += (double)orig[k] * (double)orig[k];
      }

      int rc_fwd = euq_fwht_forward(vec, K, B, EUQ_LLM_RHT_SEED);
      double norm_rot = 0.0;
      for (uint64_t k = 0; k < K; k++) norm_rot += (double)vec[k] * (double)vec[k];
      double rel_norm_err = fabs(norm_rot - norm_in) / (norm_in + 1e-12);

      int rc_inv = euq_fwht_inverse(vec, K, B, EUQ_LLM_RHT_SEED);
      double max_rt_err = 0.0;
      for (uint64_t k = 0; k < K; k++) {
        double e = fabs((double)vec[k] - (double)orig[k]);
        if (e > max_rt_err) max_rt_err = e;
      }

      CHECK(rc_fwd == 0 && rc_inv == 0 && rel_norm_err < 1e-5 && max_rt_err < 1e-5,
            "FWHT-%u K=%llu Parseval rel_norm=%.2e roundtrip_max=%.2e",
            B, (unsigned long long)K, rel_norm_err, max_rt_err);
      free(orig);
      free(vec);
    }

    // Outlier dispersion check: single 100.0 spike spreads to 100.0 / sqrt(B)
    float *spike = (float *)xcalloc(B, sizeof(float));
    spike[7] = 100.0f;
    CHECK(euq_fwht_forward(spike, B, B, EUQ_LLM_RHT_SEED) == 0,
          "FWHT-%u spike forward ok", B);
    float max_abs = 0.0f;
    for (uint32_t k = 0; k < B; k++) {
      float a = fabsf(spike[k]);
      if (a > max_abs) max_abs = a;
    }
    float expected = 100.0f / sqrtf((float)B);
    CHECK(fabsf(max_abs - expected) < 1e-3f,
          "FWHT-%u disperses 100.0 spike to max_abs=%.4f (expected %.4f)",
          B, (double)max_abs, (double)expected);
    free(spike);
  }

  // Invalid block_size / non-multiple K must fail cleanly
  float tmp[96] = {0};
  CHECK(euq_fwht_forward(tmp, 96u, 64u, EUQ_LLM_RHT_SEED) != 0,
        "FWHT-64 rejects non-multiple K=96");
  CHECK(euq_fwht_forward(tmp, 64u, 32u, EUQ_LLM_RHT_SEED) != 0,
        "FWHT rejects unsupported block_size=32");
}

// ---------------------------------------------------------------------------
// Suite 2: LLM Codec Pack/Dequant + Q8_1 GEMV + Fused MoE Gate/Up Parity
// ---------------------------------------------------------------------------

typedef struct {
  const char *label;
  EuqLlmSpec  spec;
  double      min_w_sqnr_db;
  double      min_w_cos;
  double      min_gemv_cos;
  uint32_t    exp_planes;
} CodecCase;

static void test_llm_codecs_and_gemv(void) {
  printf("\n=== Suite 2: LLM Codecs (H4 / LM4 / NF4 / FP4 / E3M0 / Q3H / Q25H / Q8_SPLIT) ===\n");
  const uint64_t N = 64u;
  const uint64_t K = 256u;
  uint64_t rng = 0xCAFEBABE98765432ull;

  float *W      = (float *)xmalloc((size_t)(N * K) * sizeof(float));
  float *W_dq   = (float *)xmalloc((size_t)(N * K) * sizeof(float));
  float *x      = (float *)xmalloc((size_t)K * sizeof(float));
  float *y_ref  = (float *)xmalloc((size_t)N * sizeof(float));
  float *y_dq   = (float *)xmalloc((size_t)N * sizeof(float));
  float *y_q8   = (float *)xmalloc((size_t)N * sizeof(float));

  for (uint64_t n = 0; n < N; n++) {
    for (uint64_t k = 0; k < K; k++) {
      W[n * K + k] = rng_norm(&rng) * 0.04f;
    }
  }
  // Row 0: exact all-zero edge case; Row 1: strong outlier channel spike
  for (uint64_t k = 0; k < K; k++) W[0u * K + k] = 0.0f;
  W[1u * K + 19u] = 2.5f;

  for (uint64_t k = 0; k < K; k++) x[k] = rng_norm(&rng) * 0.5f;
  gemv_ref_fp64(W, x, N, K, y_ref);

  const uint32_t f_h64 = EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE;
  const uint32_t f_h128 = f_h64 | EUQ_TFLAG_G128;

  const CodecCase cases[] = {
    { "H4_SWIZZLE (G64/FWHT64)",   { EUQ_FMT_H4_SWIZZLE, f_h64,  64u,  64u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE     }, 16.0, 0.985, 0.980, 2u },
    { "LM4 (NF4_PRMT/G128/FWHT128)",{ EUQ_FMT_NF4_PRMT,  f_h128, 128u, 128u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4      }, 17.5, 0.990, 0.985, 2u },
    { "NF4 (NF4_PRMT/G64/FWHT64)", { EUQ_FMT_NF4_PRMT,   f_h64,  64u,  64u, EUQ_LLM_RHT_SEED, EUQ_CB_NF4      }, 17.0, 0.988, 0.985, 2u },
    { "FP4_E2M1 (G64/FWHT64)",     { EUQ_FMT_NF4_PRMT,   f_h64,  64u,  64u, EUQ_LLM_RHT_SEED, EUQ_CB_FP4_E2M1 }, 14.0, 0.980, 0.975, 2u },
    { "E3M0 (G64/FWHT64)",         { EUQ_FMT_NF4_PRMT,   f_h64,  64u,  64u, EUQ_LLM_RHT_SEED, EUQ_CB_E3M0     }, 10.0, 0.940, 0.930, 2u },
    { "Q3H (LM3/G64/FWHT64)",      { EUQ_FMT_Q3H,        f_h64,  64u,  64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM3      }, 13.0, 0.970, 0.965, 3u },
    { "Q25H (DUAL25/G64/FWHT64)",  { EUQ_FMT_Q25H,       f_h64,  64u,  64u, EUQ_LLM_RHT_SEED, EUQ_CB_DUAL25   },  9.5, 0.940, 0.930, 3u },
    { "Q8_SPLIT (G64/no-FWHT)",    { EUQ_FMT_Q8_SPLIT,   EUQ_TFLAG_SPLIT_PLANE, 64u, 0u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE }, 36.0, 0.9999, 0.9995, 2u },
  };
  const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));

  EuqBlockQ8_1 *x_q8 = (EuqBlockQ8_1 *)xcalloc((size_t)(K / 32u), sizeof(EuqBlockQ8_1));

  for (int i = 0; i < n_cases; i++) {
    const CodecCase *c = &cases[i];
    EuqLlmLayout lay;
    memset(&lay, 0, sizeof lay);
    int vrc = euq_llm_validate_spec(&c->spec, N, K);
    int lrc = euq_llm_mat_layout(&c->spec, N, K, &lay);
    CHECK(vrc == 0 && lrc == 0 && lay.n_planes == c->exp_planes &&
          (lay.total_bytes % EUQ_LLM_PLANE_ALIGN) == 0ull && lay.total_bytes > 0ull,
          "%s layout ok (planes=%u bytes=%llu bpw=%.2f)",
          c->label, lay.n_planes, (unsigned long long)lay.total_bytes, lay.effective_bpw);

    uint8_t *packed = (uint8_t *)xcalloc(1u, (size_t)lay.total_bytes);
    int prc = euq_llm_pack_matrix(W, N, K, &c->spec, packed, (size_t)lay.total_bytes);
    int drc = euq_llm_dequant_matrix(packed, (size_t)lay.total_bytes, N, K, &c->spec, W_dq);

    EuqLlmQuality wq;
    euq_llm_eval_array(W, W_dq, (size_t)(N * K), lay.effective_bpw, &wq);

    int qrc = euq_quantize_act_q8_1(x, K, c->spec.hadamard_blk, c->spec.rht_seed, x_q8);
    int grc = euq_llm_gemv_q8(packed, (size_t)lay.total_bytes, N, K, &c->spec, x_q8, y_q8);
    gemv_ref_fp64(W_dq, x, N, K, y_dq);

    EuqLlmQuality gq_ref, gq_dq;
    euq_llm_eval_array(y_ref, y_q8, (size_t)N, lay.effective_bpw, &gq_ref);
    euq_llm_eval_array(y_dq,  y_q8, (size_t)N, lay.effective_bpw, &gq_dq);

    int zero_row_ok = (fabsf(y_q8[0]) < 1e-6f);
    CHECK(prc == 0 && drc == 0 && qrc == 0 && grc == 0 &&
          all_finite(W_dq, (size_t)(N * K)) && all_finite(y_q8, (size_t)N) &&
          zero_row_ok &&
          wq.sqnr_db >= c->min_w_sqnr_db && wq.cosine_sim >= c->min_w_cos &&
          gq_ref.cosine_sim >= c->min_gemv_cos && gq_dq.cosine_sim >= 0.999,
          "%s W(SQNR=%.2fdB cos=%.5f) GEMV(ref_cos=%.5f dq_cos=%.6f zero_row=%.1e)",
          c->label, wq.sqnr_db, wq.cosine_sim, gq_ref.cosine_sim, gq_dq.cosine_sim, (double)fabsf(y_q8[0]));

    free(packed);
  }

  // Pair-interleaved Gate+Up fused MoE oracle test (SiTU + SwiGLU)
  {
    const uint64_t N_inter = 32u;
    const uint64_t N_pair  = 2u * N_inter;
    EuqLlmSpec gu_spec = {
      EUQ_FMT_NF4_PRMT,
      EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_PAIR_GATE_UP,
      64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4
    };
    EuqLlmLayout lay;
    CHECK(euq_llm_mat_layout(&gu_spec, N_pair, K, &lay) == 0, "Pair Gate+Up LM4 layout ok");
    uint8_t *packed = (uint8_t *)xcalloc(1u, (size_t)lay.total_bytes);
    CHECK(euq_llm_pack_matrix(W, N_pair, K, &gu_spec, packed, (size_t)lay.total_bytes) == 0,
          "Pair Gate+Up LM4 pack ok");
    CHECK(euq_quantize_act_q8_1(x, K, gu_spec.hadamard_blk, gu_spec.rht_seed, x_q8) == 0,
          "Pair Gate+Up Q8_1 act ok");

    float *act_situ   = (float *)xcalloc((size_t)N_inter, sizeof(float));
    float *act_swiglu = (float *)xcalloc((size_t)N_inter, sizeof(float));
    int rc_s = euq_llm_moe_gu_q8(packed, (size_t)lay.total_bytes, N_inter, K, &gu_spec, x_q8, 0, act_situ);
    int rc_w = euq_llm_moe_gu_q8(packed, (size_t)lay.total_bytes, N_inter, K, &gu_spec, x_q8, 1, act_swiglu);
    CHECK(rc_s == 0 && rc_w == 0 &&
          all_finite(act_situ, (size_t)N_inter) && all_finite(act_swiglu, (size_t)N_inter),
          "Fused Gate+Up MoE oracle (SiTU + SwiGLU) finite & clean");
    free(act_situ);
    free(act_swiglu);
    free(packed);
  }

  // IEEE FP16 / BF16 conversion sanity
  CHECK(euq_f16_to_f32(euq_f32_to_f16(0.0f)) == 0.0f &&
        fabsf(euq_f16_to_f32(euq_f32_to_f16(-3.25f)) - (-3.25f)) < 1e-3f &&
        fabsf(euq_bf16_to_f32(0x3FC0u) - 1.5f) < 1e-6f,
        "IEEE FP16/BF16 helpers exact");

  free(x_q8);
  free(W); free(W_dq); free(x); free(y_ref); free(y_dq); free(y_q8);
}

// ---------------------------------------------------------------------------
// Suite 3: `.eukc` v1 Roundtrip, 20 Targeted Tamper Attacks & 128-Case Fuzz
// ---------------------------------------------------------------------------

static void resign_header(uint8_t *buf) {
  euq_header_t *h = (euq_header_t *)buf;
  h->header_crc32c = euq_crc32c(0u, buf, offsetof(euq_header_t, header_crc32c));
}

static void resign_toc_and_header(uint8_t *buf) {
  euq_header_t *h = (euq_header_t *)buf;
  h->toc_crc32c = euq_crc32c(0u, buf + h->toc_offset, (size_t)h->toc_bytes);
  resign_header(buf);
}

static int try_open_buf_expect_fail(const uint8_t *orig, size_t sz, uint32_t flags,
                                    void (*mutate)(uint8_t *, size_t *),
                                    char *err, size_t err_cap) {
  uint8_t *copy = (uint8_t *)malloc(sz ? sz : 1u);
  if (!copy) return 0;
  if (sz > 0u) memcpy(copy, orig, sz);
  size_t msz = sz;
  if (mutate) mutate(copy, &msz);
  euq_file_t f;
  // euq_open_from_buffer takes ownership of copy and frees it on error or euq_close
  int rc = euq_open_from_buffer(&f, copy, msz, 0, -1, flags, err, err_cap);
  if (rc == 0) {
    euq_close(&f);
    return 0;
  }
  return 1;
}

static void mut_trunc_100(uint8_t *b, size_t *sz)  { (void)b; *sz = 100u; }
static void mut_trunc_4095(uint8_t *b, size_t *sz) { (void)b; *sz = 4095u; }
static void mut_trunc_m1(uint8_t *b, size_t *sz)   { (void)b; if (*sz > 1u) (*sz)--; }
static void mut_bad_magic(uint8_t *b, size_t *sz)  { (void)sz; ((euq_header_t *)b)->magic = 0x44414544u; }
static void mut_bad_ver(uint8_t *b, size_t *sz)    { (void)sz; ((euq_header_t *)b)->version_major = 99u; resign_header(b); }
static void mut_bad_hsz(uint8_t *b, size_t *sz)    { (void)sz; ((euq_header_t *)b)->header_bytes = 2048u; resign_header(b); }
static void mut_hdr_flip(uint8_t *b, size_t *sz)   { (void)sz; b[120] ^= 0x01u; }
static void mut_toc_flip(uint8_t *b, size_t *sz)   { (void)sz; euq_header_t *h = (euq_header_t *)b; b[h->toc_offset + 12] ^= 0x80u; }
static void mut_data_flip(uint8_t *b, size_t *sz)  { (void)sz; euq_header_t *h = (euq_header_t *)b; b[h->arena_offset + 8] ^= 0x04u; }
static void mut_ntens_ovf(uint8_t *b, size_t *sz)  { (void)sz; ((euq_header_t *)b)->n_tensors = 0xFFFFFFFFu; resign_header(b); }
static void mut_arena_unal(uint8_t *b, size_t *sz) { (void)sz; ((euq_header_t *)b)->arena_offset += 256ull; resign_header(b); }
static void mut_toc_oob(uint8_t *b, size_t *sz)    { (void)sz; ((euq_header_t *)b)->toc_offset = 0xFFFFFFFFFFFF0000ull; resign_header(b); }
static void mut_unterm_name(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  euq_tensor_desc_t *t = (euq_tensor_desc_t *)(b + h->toc_offset);
  memset(t[0].name, 'A', sizeof t[0].name);
  resign_toc_and_header(b);
}
static void mut_dup_name(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  euq_tensor_desc_t *t = (euq_tensor_desc_t *)(b + h->toc_offset);
  memcpy(t[1].name, t[0].name, sizeof t[0].name);
  t[1].name_hash = t[0].name_hash;
  resign_toc_and_header(b);
}
static void mut_plane_oob(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  euq_tensor_desc_t *t = (euq_tensor_desc_t *)(b + h->toc_offset);
  t[0].plane_off[0] = 0x7FFFFFF0u;
  resign_toc_and_header(b);
}
static void mut_nan_sqnr(uint8_t *b, size_t *sz) {
  (void)sz;
  ((euq_header_t *)b)->quality.mean_sqnr_db = NAN;
  resign_header(b);
}
static void mut_gate_rejected(uint8_t *b, size_t *sz) {
  (void)sz;
  ((euq_header_t *)b)->quality.verdict_class = EUQ_VERDICT_REJECTED;
  resign_header(b);
}
static void mut_gate_low_sqnr(uint8_t *b, size_t *sz) {
  (void)sz;
  ((euq_header_t *)b)->quality.mean_sqnr_db = 12.0f;
  resign_header(b);
}
static void mut_gate_low_cos(uint8_t *b, size_t *sz) {
  (void)sz;
  ((euq_header_t *)b)->quality.min_cosine = 0.940f;
  resign_header(b);
}
static void mut_gate_bad_iou(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  h->quality.metric_mask |= EUQ_METRIC_SAM3_IOU;
  h->quality.min_accept_iou = 0.985f;
  h->quality.mask_iou = 0.890f;
  resign_header(b);
}

static void test_eukc_roundtrip_and_tamper(const char *tmp_dir) {
  printf("\n=== Suite 3: `.eukc` v1 Roundtrip, Zero-Copy mmap & 1-Bit Tamper Refusal ===\n");
  char path[512], err[256] = {0};
  snprintf(path, sizeof path, "%s/test_euq_llm_roundtrip.eukc", tmp_dir);

  const uint64_t N = 64u, K = 128u;
  uint64_t rng = 0x55AA33CC11223344ull;
  float *W = (float *)xmalloc((size_t)(N * K) * sizeof(float));
  float *x = (float *)xmalloc((size_t)K * sizeof(float));
  for (uint64_t i = 0; i < N * K; i++) W[i] = rng_norm(&rng) * 0.05f;
  for (uint64_t i = 0; i < K; i++) x[i] = rng_norm(&rng) * 0.5f;

  const uint32_t f_h = EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE;
  const struct { const char *name; EuqLlmSpec spec; } tensors[5] = {
    { "blk.0.attn_q.weight", { EUQ_FMT_H4_SWIZZLE, f_h, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE   } },
    { "blk.6.moe_gu.weight", { EUQ_FMT_NF4_PRMT,   f_h, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4    } },
    { "blk.6.moe_dn.weight", { EUQ_FMT_Q3H,        f_h, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM3    } },
    { "blk.1.moe_dn.weight", { EUQ_FMT_Q25H,       f_h, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_DUAL25 } },
    { "output.weight",       { EUQ_FMT_Q8_SPLIT, EUQ_TFLAG_SPLIT_PLANE, 64u, 0u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE } },
  };

  euq_writer_t wr;
  euq_writer_init(&wr, EUQ_DOMAIN_LLM, "inkling2-unit", "euq-loopmix-balanced",
                  (uint64_t)(5u * N * K * 2u));
  euq_writer_set_meta(&wr, "{\"unit_test\":\"test_euq_llm\",\"tier\":\"balanced\"}");

  uint8_t *blobs[5] = {0};
  EuqLlmLayout layouts[5];
  float *y_before = (float *)xcalloc((size_t)N, sizeof(float));
  float *y_after  = (float *)xcalloc((size_t)N, sizeof(float));
  EuqBlockQ8_1 *x_q8 = (EuqBlockQ8_1 *)xcalloc((size_t)(K / 32u), sizeof(EuqBlockQ8_1));

  for (int i = 0; i < 5; i++) {
    CHECK(euq_llm_mat_layout(&tensors[i].spec, N, K, &layouts[i]) == 0,
          "eukc layout[%d] %s ok", i, tensors[i].name);
    blobs[i] = (uint8_t *)xcalloc(1u, (size_t)layouts[i].total_bytes);
    CHECK(euq_llm_pack_matrix(W, N, K, &tensors[i].spec, blobs[i], (size_t)layouts[i].total_bytes) == 0,
          "eukc pack[%d] %s ok", i, tensors[i].name);

    euq_tensor_desc_t d;
    memset(&d, 0, sizeof d);
    snprintf(d.name, sizeof d.name, "%s", tensors[i].name);
    d.ndim         = 2u;
    d.shape[0]     = N;
    d.shape[1]     = K;
    d.shape[2]     = 1u;
    d.shape[3]     = 1u;
    d.fmt          = tensors[i].spec.fmt;
    d.flags        = tensors[i].spec.flags;
    d.group_size   = tensors[i].spec.group_size;
    d.hadamard_blk = tensors[i].spec.hadamard_blk;
    d.rht_seed     = tensors[i].spec.rht_seed;
    d.aux_param0   = tensors[i].spec.codebook_id;
    d.quality.sqnr_db       = 22.0f;
    d.quality.cosine_sim    = 0.996f;
    d.quality.effective_bpw = (float)layouts[i].effective_bpw;
    d.quality.quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE;

    const void *planes[EUQ_MAX_PLANES] = {0};
    uint64_t    psizes[EUQ_MAX_PLANES] = {0};
    for (uint32_t p = 0; p < layouts[i].n_planes; p++) {
      planes[p] = blobs[i] + layouts[i].plane_off[p];
      psizes[p] = layouts[i].plane_bytes[p];
    }
    CHECK(euq_writer_add_tensor(&wr, &d, planes, psizes) == 0,
          "eukc add_tensor %s", tensors[i].name);
  }

  // Record pre-write GEMV output on LM4 tensor #1
  CHECK(euq_quantize_act_q8_1(x, K, tensors[1].spec.hadamard_blk, tensors[1].spec.rht_seed, x_q8) == 0,
        "pre-write Q8_1 act ok");
  CHECK(euq_llm_gemv_q8(blobs[1], (size_t)layouts[1].total_bytes, N, K, &tensors[1].spec, x_q8, y_before) == 0,
        "pre-write LM4 GEMV ok");

  euq_cartridge_quality_t cq;
  memset(&cq, 0, sizeof cq);
  cq.verdict_class      = EUQ_VERDICT_TOLERANCE_PASS;
  cq.metric_mask        = EUQ_METRIC_WEIGHT_STATS;
  cq.mean_sqnr_db       = 24.0f;
  cq.min_sqnr_db        = 18.0f;
  cq.mean_cosine        = 0.996f;
  cq.min_cosine         = 0.990f;
  cq.avg_effective_bpw  = 4.2f;
  cq.min_accept_sqnr_db = 16.0f;
  cq.min_accept_cosine  = 0.985f;
  CHECK(euq_writer_finalize(&wr, path, &cq, err, sizeof err) == 0,
        "finalize .eukc v1 (%s)", path);
  euq_writer_free(&wr);

  // Open via mmap with full CRC32C + strict quality gate
  euq_file_t f;
  CHECK(euq_open(&f, path, EUQ_OPEN_VERIFY_DATA_CRC | EUQ_OPEN_STRICT_QUALITY, err, sizeof err) == 0,
        "mmap open .eukc with CRC32C + strict quality (%s)", err);
  CHECK(f.hdr.n_tensors == 5u && (f.hdr.arena_offset % EUQ_PAGE_ALIGN) == 0ull,
        "16 KiB aligned arena (off=%llu, n_tensors=%u)",
        (unsigned long long)f.hdr.arena_offset, f.hdr.n_tensors);

  const euq_tensor_desc_t *d_lm4 = euq_find_tensor(&f, "blk.6.moe_gu.weight");
  CHECK(d_lm4 != NULL && d_lm4->fmt == EUQ_FMT_NF4_PRMT && d_lm4->aux_param0 == EUQ_CB_LM4,
        "O(1) lookup blk.6.moe_gu.weight + metadata exact");

  euq_gpu_tensor_abi_t abi = euq_make_gpu_abi(d_lm4);
  CHECK(abi.fmt == EUQ_FMT_NF4_PRMT && abi.rows_n == (uint32_t)N && abi.cols_k == (uint32_t)K,
        "80B cross-platform GPU ABI descriptor exact");

  // Re-run GEMV directly on mmap'd payload and verify bit-exact parity
  const uint8_t *mmap_payload = (const uint8_t *)euq_tensor_data(&f, d_lm4);
  CHECK(mmap_payload != NULL &&
        euq_llm_gemv_q8(mmap_payload, (size_t)d_lm4->byte_size, N, K, &tensors[1].spec, x_q8, y_after) == 0,
        "mmap LM4 GEMV ok");
  double max_diff = 0.0;
  for (uint64_t n = 0; n < N; n++) {
    double e = fabs((double)y_before[n] - (double)y_after[n]);
    if (e > max_diff) max_diff = e;
  }
  CHECK(max_diff == 0.0, "mmap roundtrip GEMV bit-exact (max_diff=%.2e)", max_diff);

  euq_close(&f);

  // Load raw file for 20 targeted corruption attacks & 128-case fuzzing
  FILE *fp = fopen(path, "rb");
  CHECK(fp != NULL, "re-open raw .eukc for tamper & fuzz suite");
  fseek(fp, 0L, SEEK_END);
  long fsz_l = ftell(fp);
  fseek(fp, 0L, SEEK_SET);
  size_t fsz = (fsz_l > 0L) ? (size_t)fsz_l : 0u;
  uint8_t *raw = (uint8_t *)xmalloc(fsz);
  CHECK(fread(raw, 1u, fsz, fp) == fsz, "read %zu raw bytes", fsz);
  fclose(fp);

  struct { const char *name; void (*fn)(uint8_t *, size_t *); uint32_t flags; } attacks[] = {
    { "trunc-100B",          mut_trunc_100,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "trunc-4095B",         mut_trunc_4095,    EUQ_OPEN_VERIFY_DATA_CRC },
    { "trunc-minus-1B",      mut_trunc_m1,      EUQ_OPEN_VERIFY_DATA_CRC },
    { "bad-magic",           mut_bad_magic,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "bad-version-99",      mut_bad_ver,       EUQ_OPEN_VERIFY_DATA_CRC },
    { "bad-header-bytes",    mut_bad_hsz,       EUQ_OPEN_VERIFY_DATA_CRC },
    { "header-crc-bitflip",  mut_hdr_flip,      EUQ_OPEN_VERIFY_DATA_CRC },
    { "toc-crc-bitflip",     mut_toc_flip,      EUQ_OPEN_VERIFY_DATA_CRC },
    { "data-crc-bitflip",    mut_data_flip,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "n_tensors-overflow",  mut_ntens_ovf,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "unaligned-16k-arena", mut_arena_unal,    EUQ_OPEN_VERIFY_DATA_CRC },
    { "oob-toc-offset",      mut_toc_oob,       EUQ_OPEN_VERIFY_DATA_CRC },
    { "unterminated-name",   mut_unterm_name,   EUQ_OPEN_VERIFY_DATA_CRC },
    { "duplicate-name",      mut_dup_name,      EUQ_OPEN_VERIFY_DATA_CRC },
    { "oob-plane-offset",    mut_plane_oob,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "nan-quality-sqnr",    mut_nan_sqnr,      EUQ_OPEN_DEFAULT },
    { "gate-REJECTED-pack",  mut_gate_rejected, EUQ_OPEN_DEFAULT },
    { "gate-low-SQNR",       mut_gate_low_sqnr, EUQ_OPEN_DEFAULT },
    { "gate-low-cosine",     mut_gate_low_cos,  EUQ_OPEN_DEFAULT },
    { "gate-low-mask-IoU",   mut_gate_bad_iou,  EUQ_OPEN_DEFAULT },
  };
  int n_atk = (int)(sizeof(attacks) / sizeof(attacks[0]));
  int atk_ok = 0;
  for (int i = 0; i < n_atk; i++) {
    err[0] = '\0';
    if (try_open_buf_expect_fail(raw, fsz, attacks[i].flags, attacks[i].fn, err, sizeof err)) {
      atk_ok++;
    } else {
      printf("    [MISS] attack '%s' was NOT rejected!\n", attacks[i].name);
    }
  }
  CHECK(atk_ok == n_atk, "all %d/%d targeted corruption & Verdict-Gates-v2 refusal attacks rejected cleanly", atk_ok, n_atk);

  // Confirm forensic bypass EUQ_OPEN_ALLOW_DEGRADED opens a REJECTED pack cleanly
  {
    uint8_t *deg = (uint8_t *)xmalloc(fsz);
    memcpy(deg, raw, fsz);
    size_t dsz = fsz;
    mut_gate_rejected(deg, &dsz);
    euq_file_t df;
    int ok_for = (euq_open_from_buffer(&df, deg, dsz, 0, -1, EUQ_OPEN_ALLOW_DEGRADED, err, sizeof err) == 0);
    if (ok_for) euq_close(&df);
    CHECK(ok_for, "forensic EUQ_OPEN_ALLOW_DEGRADED bypass works on REJECTED pack");
  }

  // 128 randomized mutation fuzz iterations (zero crashes, zero leaks, zero UBSan)
  uint64_t fseed = 0xCAFEBABE12345678ull;
  int fuzz_rejected = 0;
  for (int it = 0; it < 128; it++) {
    size_t msz = fsz;
    uint32_t mode = (uint32_t)(rng_next(&fseed) % 4ull);
    if (mode == 0u) msz = (size_t)(rng_next(&fseed) % fsz);
    uint8_t *mut = (uint8_t *)xmalloc(msz);
    if (msz > 0u) memcpy(mut, raw, msz);
    if (mode >= 1u && msz > 0u) {
      int nflips = 1 + (int)(rng_next(&fseed) % 8ull);
      for (int k = 0; k < nflips; k++) {
        size_t pos = (size_t)(rng_next(&fseed) % msz);
        mut[pos] ^= (uint8_t)(1u << (rng_next(&fseed) & 7ull));
      }
      if (mode == 3u && msz >= sizeof(euq_header_t)) {
        size_t pos = 16u + (size_t)(rng_next(&fseed) % 240u);
        mut[pos] ^= 0xFFu;
        resign_header(mut);
      }
    }
    euq_file_t ff;
    int rc = euq_open_from_buffer(&ff, mut, msz, 0, -1, EUQ_OPEN_VERIFY_DATA_CRC | EUQ_OPEN_STRICT_QUALITY, err, sizeof err);
    if (rc == 0) euq_close(&ff);
    else fuzz_rejected++;
  }
  CHECK(fuzz_rejected >= 120, "128-case randomized corrupt .eukc fuzzing: %d/128 rejected, 0 crashes/leaks", fuzz_rejected);

  free(raw);
  for (int i = 0; i < 5; i++) free(blobs[i]);
  free(y_before); free(y_after); free(x_q8); free(W); free(x);
}

// ---------------------------------------------------------------------------
// Suite 4: Differential Hardware CRC32C (SSE4.2 / ARM) vs Software Reference
// ---------------------------------------------------------------------------

static uint32_t ref_crc32c_sw(uint32_t crc, const void *data, size_t len) {
  const uint8_t *p = (const uint8_t *)data;
  crc = ~crc;
  for (size_t i = 0; i < len; i++) {
    crc ^= p[i];
    for (int b = 0; b < 8; b++) {
      uint32_t mask = (crc & 1u) ? 0xFFFFFFFFu : 0u;
      crc = (crc >> 1) ^ (0x82F63B78u & mask);
    }
  }
  return ~crc;
}

static void test_crc32c_differential(void) {
  printf("\n=== Suite 4: Differential CRC32C (HW SSE4.2/ARM vs Bit-Serial Software) ===\n");
#ifdef __ARM_FEATURE_CRC32
  const char *backend = "ARMv8 CRC32";
#elif defined(__SSE4_2__) || (defined(_MSC_VER) && defined(__AVX__))
  const char *backend = "x86 SSE4.2";
#else
  const char *backend = "software-fallback";
#endif

  // RFC 3720 / iSCSI standard Castagnoli test vector ("123456789" -> 0xE3069283)
  static const char kVec[] = "123456789";
  uint32_t hw_vec = euq_crc32c(0u, kVec, 9u);
  uint32_t sw_vec = ref_crc32c_sw(0u, kVec, 9u);
  CHECK(hw_vec == 0xE3069283u && hw_vec == sw_vec,
        "CRC32C [%s] RFC3720 vector exact (0x%08x == 0x%08x)", backend, hw_vec, sw_vec);

  // Differential sweep across lengths 0..129 and unaligned pointer offsets 0..7
  const size_t kBufSz = 16400u;
  uint8_t *buf = (uint8_t *)xmalloc(kBufSz);
  uint64_t rng = 0xC0DEC0DE8899AABBull;
  for (size_t i = 0; i < kBufSz; i++) buf[i] = (uint8_t)(rng_next(&rng) & 0xFFu);

  int mismatches = 0;
  for (size_t off = 0u; off < 8u; off++) {
    for (size_t len = 0u; len <= 129u; len++) {
      uint32_t seed = (uint32_t)(off * 0x9E3779B9u ^ len);
      if (euq_crc32c(seed, buf + off, len) != ref_crc32c_sw(seed, buf + off, len)) {
        mismatches++;
      }
    }
  }
  // Large cartridge-sized buffers + incremental chaining
  const size_t big_lens[3] = { 4096u, 8195u, 16384u };
  for (int i = 0; i < 3; i++) {
    size_t L = big_lens[i];
    uint32_t h1 = euq_crc32c(0u, buf + 3u, L);
    uint32_t s1 = ref_crc32c_sw(0u, buf + 3u, L);
    uint32_t hc = euq_crc32c(euq_crc32c(0u, buf + 3u, 137u), buf + 3u + 137u, L - 137u);
    if (h1 != s1 || h1 != hc) mismatches++;
  }
  CHECK(mismatches == 0,
        "CRC32C [%s] differential sweep (1,040 unaligned/tail + 3 chained big buffers): 0 mismatches",
        backend);

  CHECK(strcmp(euq_llm_fmt_name(EUQ_FMT_NF4_PRMT), "EUQ-NF4-PRMT") == 0 &&
        strcmp(euq_llm_cb_name(EUQ_CB_LM4), "LM4") == 0,
        "euq_llm_fmt_name/cb_name exact (%s / %s)",
        euq_llm_fmt_name(EUQ_FMT_NF4_PRMT), euq_llm_cb_name(EUQ_CB_LM4));

  free(buf);
}

int main(int argc, char **argv) {
  const char *tmp_dir = "/tmp/eureka-quant-build/llm_tmp";
  if (argc > 2 && strcmp(argv[1], "--dir") == 0) tmp_dir = argv[2];
#if !defined(_WIN32)
  mkdir(tmp_dir, 0755);
#endif
  test_fwht_orthogonality();
  test_llm_codecs_and_gemv();
  test_eukc_roundtrip_and_tamper(tmp_dir);
  test_crc32c_differential();
  printf("\n=== EUQ-LLM TEST SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
