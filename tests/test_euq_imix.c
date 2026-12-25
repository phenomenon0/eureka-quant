// tests/test_euq_imix.c — Pure-C11 Verification & Head-to-Head Benchmark Suite
// for EUQ-iMix & EUQ-NVFP4+ (Serial & OpenMP Parity)
//
// Suites:
//   1. Edge cases & sanitizer torture (FP4 E2M1 / FP8 E4M3FN exact ticks, zero rows,
//      subnormal 1e-5 scales, 1000x spikes, NaN/Inf rejection, non-aligned K rejection).
//   2. Bit-exact `.eukc v1` CRC32C roundtrip + unchanged `euq_llm_gemv_q8` parity for
//      EUQ-iMix-LM4 (4.25 bpw), EUQ-iMix-Q3H (3.25 bpw), and EUQ-iMix-Q25H (2.75 bpw),
//      plus padded 48x17 H16, 4/6 A/1536, anchor tick 111, and FFI `.eukc` writer checks.
//   3. Serial (`n_threads=1`) vs OpenMP (`n_threads=4`) exact bit-for-bit parity across
//      `euq_nvfp4_quantize`, `euq_imix_pack_llm_matrix`, and `euq_imix_batch_quant_dequant`.
//   4. Benchmark A (Reproducible Synthetic, held-out X_eval):
//      Stock RTN NVFP4 (4.50) vs NVFP4 4/6 (4.50) vs EUQ-NVFP4+ (4.50) vs
//      Plain EUQ-LM4 (4.25) vs EUQ-iMix-LM4 (4.25) vs EUQ-iMix-Q3H (3.25)
//      across Heavy-Tailed, Extreme-200x, and Pure-Gaussian regimes in W4A16 & W4A4.

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE 1
#endif
#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "euq_cartridge.h"
#include "euq_imix.h"
#include "euq_llm.h"

#include <float.h>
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

static void* xmalloc(size_t n) {
  void* p = malloc(n ? n : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu bytes)\n", n); exit(2); }
  return p;
}

static void* xcalloc(size_t nm, size_t sz) {
  void* p = calloc(nm ? nm : 1u, sz ? sz : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu x %zu)\n", nm, sz); exit(2); }
  return p;
}

static uint64_t rng_next(uint64_t* s) {
  uint64_t x = *s;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *s = x;
  return x * 2685821657736338717ull;
}

static float rng_norm(uint64_t* s) {
  double u1 = ((double)(rng_next(s) >> 11) + 1.0) / ((double)(1ull << 53) + 1.0);
  double u2 = ((double)(rng_next(s) >> 11) + 0.5) / ((double)(1ull << 53));
  return (float)(sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2));
}

static int all_finite(const float* v, size_t n) {
  for (size_t i = 0u; i < n; i++) {
    if (!isfinite(v[i])) return 0;
  }
  return 1;
}

static void matmul_ref_fp64(const float* X, const float* W, uint64_t M, uint64_t N, uint64_t K, float* Y) {
  for (uint64_t m = 0ull; m < M; m++) {
    const float* xm = X + (size_t)m * (size_t)K;
    for (uint64_t n = 0ull; n < N; n++) {
      const float* wn = W + (size_t)n * (size_t)K;
      double acc = 0.0;
      for (uint64_t k = 0ull; k < K; k++) acc += (double)xm[k] * (double)wn[k];
      Y[(size_t)m * (size_t)N + (size_t)n] = (float)acc;
    }
  }
}

// Generate realistic activation tensor X[M, K] with fixed outlier channels
// mode: 0 = pure Gaussian, 1 = heavy-tailed LLM (2% 65x-150x + Student-t),
//       2 = extreme (1% 200x), 3 = moderate correlated (5% 6x-15x + rank-8 factor correlation)
static void gen_activations(float* X, uint64_t M, uint64_t K, int mode, uint64_t* rng) {
  float* col_scale = (float*)xmalloc((size_t)K * sizeof(float));
  for (uint64_t k = 0ull; k < K; k++) {
    col_scale[k] = 1.0f;
    if (mode == 1) {
      if ((k % 50ull) == 3ull)       col_scale[k] = 65.0f + 85.0f * (float)((k * 17ull) % 11ull) / 10.0f;
      else if ((k % 19ull) == 5ull)  col_scale[k] = 5.0f + 10.0f * (float)((k * 7ull) % 5ull) / 4.0f;
    } else if (mode == 2) {
      if ((k % 100ull) == 7ull)      col_scale[k] = 200.0f;
      else if ((k % 33ull) == 2ull)  col_scale[k] = 18.0f;
    } else if (mode == 3) {
      if ((k % 20ull) == 1ull)       col_scale[k] = 6.0f + 9.0f * (float)((k * 13ull) % 7ull) / 6.0f;
      else if ((k % 9ull) == 4ull)   col_scale[k] = 2.5f;
    }
  }
  // Fixed low-rank loadings (rank-8) for mode == 3 inter-channel correlation
  float load[8][64];
  if (mode == 3) {
    uint64_t lrng = 0x9988776655443322ull;
    for (int f = 0; f < 8; f++) {
      for (int j = 0; j < 64; j++) load[f][j] = rng_norm(&lrng) * 0.35f;
    }
  }
  for (uint64_t m = 0ull; m < M; m++) {
    float* xm = X + (size_t)m * (size_t)K;
    float fac[8] = {0};
    if (mode == 3) {
      for (int f = 0; f < 8; f++) fac[f] = rng_norm(rng);
    }
    for (uint64_t k = 0ull; k < K; k++) {
      float z = rng_norm(rng);
      if (mode == 1) {
        float g1 = rng_norm(rng), g2 = rng_norm(rng), g3 = rng_norm(rng), g4 = rng_norm(rng), g5 = rng_norm(rng);
        float chi = sqrtf((g1*g1 + g2*g2 + g3*g3 + g4*g4 + g5*g5) * 0.2f + 0.05f);
        z = z / chi;
        if (z > 12.0f) z = 12.0f;
        if (z < -12.0f) z = -12.0f;
      } else if (mode == 3) {
        float corr = 0.0f;
        for (int f = 0; f < 8; f++) corr += fac[f] * load[f][k & 63ull];
        z = 0.75f * z + 0.66f * corr;
      }
      xm[k] = z * col_scale[k];
    }
  }
  free(col_scale);
}

// ---- Suite 1: Scalar Codecs & Edge-Case Sanitizer Torture -------------------

static void test_scalar_and_edge_cases(void) {
  printf("\n=== Suite 1: FP4 E2M1 / FP8 E4M3FN & Edge-Case Sanitizer Torture ===\n");

  // 1a. Exact E4M3FN monotone ticks 0x00..0x7E + NaN/Inf/neg guards
  int mono_ok = 1;
  float prev = -1.0f;
  for (uint32_t b = 0u; b <= 0x7Eu; b++) {
    float v = euq_e4m3fn_u_to_f32((uint8_t)b);
    uint8_t rt = euq_f32_to_e4m3fn_u(v);
    if (!(v > prev) || rt != (uint8_t)b) mono_ok = 0;
    prev = v;
  }
  CHECK(mono_ok && fabsf(euq_e4m3fn_u_to_f32(0x7Eu) - 448.0f) == 0.0f &&
        euq_e4m3fn_u_to_f32(0x01u) == ldexpf(1.0f, -9) &&
        euq_f32_to_e4m3fn_u(NAN) == 0u &&
        euq_f32_to_e4m3fn_u(-5.0f) == 0u &&
        euq_f32_to_e4m3fn_u(INFINITY) == 0x7Eu &&
        euq_e4m3fn_u_to_f32(0x7Fu) == 0.0f,
        "FP8 E4M3FN 127 monotone ticks exact [0..448], NaN/Inf/subnormal safe");

  // 1b. Exact FP4 E2M1 round-to-nearest-even & NaN/Inf guards
  CHECK(euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(0.0f)) == 0.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(0.25f)) == 0.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(0.75f)) == 1.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(2.50f)) == 2.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(5.00f)) == 4.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(-6.50f)) == -6.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(NAN)) == 0.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(-INFINITY)) == -6.0f,
        "FP4 E2M1 IEEE RN-even thresholds & NaN/Inf clamping exact");

  // 1c. Block-FWHT-16 Parseval orthogonality & involution
  {
    uint64_t rng = 0x1616161616161616ull;
    float orig[64], vec[64];
    double n0 = 0.0, n1 = 0.0;
    for (int i = 0; i < 64; i++) { orig[i] = rng_norm(&rng); vec[i] = orig[i]; n0 += (double)orig[i] * orig[i]; }
    int rc1 = euq_imix_fwht_forward(vec, 64u, 16u, EUQ_LLM_RHT_SEED);
    for (int i = 0; i < 64; i++) n1 += (double)vec[i] * vec[i];
    int rc2 = euq_imix_fwht_inverse(vec, 64u, 16u, EUQ_LLM_RHT_SEED);
    float max_e = 0.0f;
    for (int i = 0; i < 64; i++) { float e = fabsf(vec[i] - orig[i]); if (e > max_e) max_e = e; }
    CHECK(rc1 == 0 && rc2 == 0 && fabs(n1 - n0) / (n0 + 1e-12) < 1e-5 && max_e < 1e-5f,
          "Block-FWHT-16 Parseval rel=%.2e inv_err=%.2e", fabs(n1 - n0) / (n0 + 1e-12), (double)max_e);
  }

  // 1d. Pathological matrix edge cases: all-zero row, tiny 1e-5 row, 1000x spike, NaN/Inf rejection, non-aligned K
  {
    const uint64_t N = 16u, K = 128u;
    uint64_t rng = 0xED6E0001ull;
    float* W    = (float*)xcalloc((size_t)(N * K), sizeof(float));
    float* W_dq = (float*)xcalloc((size_t)(N * K), sizeof(float));
    float* rms  = (float*)xmalloc((size_t)K * sizeof(float));
    for (uint64_t k = 0ull; k < K; k++) rms[k] = (k == 7u) ? 1000.0f : 1.0f;
    // Row 0: exact all-zero; Row 1: tiny 1e-5 weights; Row 2..15: normal + spike
    for (uint64_t k = 0ull; k < K; k++) W[1u * K + k] = rng_norm(&rng) * 1e-5f;
    for (uint64_t r = 2ull; r < N; r++) {
      for (uint64_t k = 0ull; k < K; k++) W[r * K + k] = rng_norm(&rng) * 0.05f;
    }
    W[2u * K + 7u] = 4.0f;

    EuqNvfp4Opts o; euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &o);
    EuqNvfp4Matrix mat;
    int rc = euq_nvfp4_quantize(W, N, K, rms, &o, &mat);
    int drc = (rc == 0) ? euq_nvfp4_dequant(&mat, W_dq) : -1;
    float zero_err = 0.0f;
    for (uint64_t k = 0ull; k < K; k++) zero_err = fmaxf(zero_err, fabsf(W_dq[k]));
    CHECK(rc == 0 && drc == 0 && all_finite(W_dq, (size_t)(N * K)) && zero_err < 1e-7f,
          "EUQ-NVFP4+ handles all-zero row, 1e-5 tiny row & 1000x spike cleanly (zero_err=%.1e)",
          (double)zero_err);
    euq_nvfp4_free(&mat);

    // Reject NaN weight, Inf weight, negative RMS, and non-aligned K=100
    float W_nan[128] = {0}; W_nan[5] = NAN;
    float W_inf[128] = {0}; W_inf[5] = INFINITY;
    float rms_neg[128]; for (int i = 0; i < 128; i++) rms_neg[i] = 1.0f; rms_neg[3] = -0.1f;
    CHECK(euq_nvfp4_quantize(W_nan, 1u, 128u, rms, &o, &mat) != 0 &&
          euq_nvfp4_quantize(W_inf, 1u, 128u, rms, &o, &mat) != 0 &&
          euq_nvfp4_quantize(W, 1u, 128u, rms_neg, &o, &mat) != 0 &&
          euq_nvfp4_quantize(W, 1u, 100u, NULL, &o, &mat) != 0,
          "EUQ-NVFP4+ rejects NaN, Inf, negative RMS & non-aligned K=100 fail-closed");

    // Reject NaN in EUQ-iMix LLM packer too
    EuqLlmSpec lm4 = { EUQ_FMT_NF4_PRMT, EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE,
                       64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
    EuqLlmLayout lay; (void)euq_llm_mat_layout(&lm4, 1u, 128u, &lay);
    uint8_t* buf = (uint8_t*)xcalloc(1u, (size_t)lay.total_bytes);
    CHECK(euq_imix_pack_llm_matrix(W_nan, 1u, 128u, rms, &lm4, NULL, buf, (size_t)lay.total_bytes, NULL, NULL) != 0 &&
          euq_imix_pack_llm_matrix(W, 1u, 128u, rms_neg, &lm4, NULL, buf, (size_t)lay.total_bytes, NULL, NULL) != 0,
          "EUQ-iMix LLM packer rejects NaN weights & negative RMS fail-closed");
    free(buf); free(W); free(W_dq); free(rms);
  }
}

// ---- Suite 2: `.eukc v1` Wire Compatibility & Bit-Exact GEMV Roundtrip ------

static void test_eukc_v1_compat(const char* tmp_dir) {
  printf("\n=== Suite 2: EUQ-iMix `.eukc v1` CRC32C & Unchanged `euq_llm_gemv_q8` Parity ===\n");
  const uint64_t N = 64u, K = 256u;
  uint64_t rng = 0xE0C12026ull;

  float* W   = (float*)xmalloc((size_t)(N * K) * sizeof(float));
  float* X   = (float*)xmalloc((size_t)(16u * K) * sizeof(float));
  float* rms = (float*)xmalloc((size_t)K * sizeof(float));
  for (uint64_t i = 0ull; i < N * K; i++) W[i] = rng_norm(&rng) * 0.04f;
  gen_activations(X, 16u, K, 1, &rng);
  CHECK(euq_imix_compute_act_rms(X, 16u, K, rms) == 0, "euq_imix_compute_act_rms ok");

  const uint32_t f_h64 = EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE;
  const struct { const char* name; EuqLlmSpec spec; } fmts[3] = {
    { "EUQ-iMix-LM4",  { EUQ_FMT_NF4_PRMT, f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4    } },
    { "EUQ-iMix-Q3H",  { EUQ_FMT_Q3H,      f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM3    } },
    { "EUQ-iMix-Q25H", { EUQ_FMT_Q25H,     f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_DUAL25 } },
  };

  char path[512];
  snprintf(path, sizeof path, "%s/test_euq_imix_v1.eukc", tmp_dir);
  euq_writer_t wr;
  char err[256] = {0};
  euq_writer_init(&wr, EUQ_DOMAIN_LLM, "euq_imix_v2", "euq_imix_test", (uint64_t)(3u * N * K * 2u));
  euq_writer_set_meta(&wr, "{\"imix\":true}");

  uint8_t* payloads[3] = { NULL, NULL, NULL };
  EuqLlmLayout lays[3];
  float* s_vecs[3] = { NULL, NULL, NULL };
  double sum_sqnr = 0.0, min_sqnr = 999.0;

  for (int i = 0; i < 3; i++) {
    CHECK(euq_llm_mat_layout(&fmts[i].spec, N, K, &lays[i]) == 0, "%s layout ok", fmts[i].name);
    payloads[i] = (uint8_t*)xcalloc(1u, (size_t)lays[i].total_bytes);
    s_vecs[i]   = (float*)xmalloc((size_t)K * sizeof(float));
    EuqImixOpts io; euq_imix_opts_default(&io);
    EuqImixStats st;
    int prc = euq_imix_pack_llm_matrix(W, N, K, rms, &fmts[i].spec, &io,
                                       payloads[i], (size_t)lays[i].total_bytes, s_vecs[i], &st);
    CHECK(prc == 0 && isfinite(st.weighted_sqnr_db) && st.weighted_sqnr_db > 10.0,
          "%s packed (alpha=%.2f, wSQNR=%.2f dB, bpw=%.2f)",
          fmts[i].name, (double)st.chosen_alpha, st.weighted_sqnr_db, st.effective_bpw);
    sum_sqnr += st.weighted_sqnr_db;
    if (st.weighted_sqnr_db < min_sqnr) min_sqnr = st.weighted_sqnr_db;

    euq_tensor_desc_t td;
    memset(&td, 0, sizeof td);
    snprintf(td.name, sizeof td.name, "blk.0.%s.weight", fmts[i].name);
    td.fmt          = fmts[i].spec.fmt;
    td.flags        = fmts[i].spec.flags;
    td.ndim         = 2u;
    td.shape[0]     = N;
    td.shape[1]     = K;
    td.shape[2]     = 1u;
    td.shape[3]     = 1u;
    td.group_size   = fmts[i].spec.group_size;
    td.hadamard_blk = fmts[i].spec.hadamard_blk;
    td.rht_seed     = fmts[i].spec.rht_seed;
    td.aux_param0   = fmts[i].spec.codebook_id;
    td.quality.sqnr_db       = (float)st.weighted_sqnr_db;
    td.quality.cosine_sim    = 0.995f;
    td.quality.effective_bpw = (float)lays[i].effective_bpw;
    td.quality.quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE;

    const void* planes[EUQ_MAX_PLANES] = {0};
    uint64_t    psizes[EUQ_MAX_PLANES] = {0};
    for (uint32_t p = 0u; p < lays[i].n_planes; p++) {
      planes[p] = payloads[i] + lays[i].plane_off[p];
      psizes[p] = lays[i].plane_bytes[p];
    }
    CHECK(euq_writer_add_tensor(&wr, &td, planes, psizes) == 0,
          "euq_writer_add_tensor(%s) ok", fmts[i].name);
  }

  euq_cartridge_quality_t cq;
  memset(&cq, 0, sizeof cq);
  cq.verdict_class      = EUQ_VERDICT_TOLERANCE_PASS;
  cq.metric_mask        = EUQ_METRIC_WEIGHT_STATS;
  cq.mean_sqnr_db       = (float)(sum_sqnr / 3.0);
  cq.min_sqnr_db        = (float)min_sqnr;
  cq.mean_cosine        = 0.995f;
  cq.min_cosine         = 0.990f;
  cq.avg_effective_bpw  = 3.42f;
  cq.min_accept_sqnr_db = 10.0f;
  cq.min_accept_cosine  = 0.950f;
  CHECK(euq_writer_finalize(&wr, path, &cq, err, sizeof err) == 0,
        "euq_writer_finalize ok (%s)", path);
  euq_writer_free(&wr);

  euq_file_t ef;
  int orc = euq_open(&ef, path, EUQ_OPEN_VERIFY_DATA_CRC | EUQ_OPEN_STRICT_QUALITY, err, sizeof err);
  CHECK(orc == 0 && ef.hdr.n_tensors == 3u, "euq_open CRC32C + strict quality verified (%s)", err);

  if (orc == 0) {
    float* W_dq  = (float*)xmalloc((size_t)(N * K) * sizeof(float));
    float* x_scl = (float*)xmalloc((size_t)K * sizeof(float));
    float* y_dq  = (float*)xmalloc((size_t)N * sizeof(float));
    float* y_q8  = (float*)xmalloc((size_t)N * sizeof(float));
    EuqBlockQ8_1* x_q8 = (EuqBlockQ8_1*)xcalloc((size_t)(K / 32u), sizeof(EuqBlockQ8_1));

    for (int i = 0; i < 3; i++) {
      char tname[64];
      snprintf(tname, sizeof tname, "blk.0.%s.weight", fmts[i].name);
      const euq_tensor_desc_t* td = euq_find_tensor(&ef, tname);
      const uint8_t* ptr = td ? euq_tensor_data(&ef, td) : NULL;
      CHECK(td != NULL && ptr != NULL && memcmp(ptr, payloads[i], (size_t)lays[i].total_bytes) == 0,
            "%s mmap payload bit-exact after .eukc v1 roundtrip", fmts[i].name);

      // Verify UNCHANGED euq_llm_dequant_matrix & euq_llm_gemv_q8 consume EUQ-iMix bytes seamlessly!
      int drc = euq_llm_dequant_matrix(ptr, (size_t)lays[i].total_bytes, N, K, &fmts[i].spec, W_dq);
      for (uint64_t r = 0ull; r < N; r++) {
        for (uint64_t k = 0ull; k < K; k++) W_dq[r * K + k] /= s_vecs[i][k];
      }
      for (uint64_t k = 0ull; k < K; k++) x_scl[k] = X[k] / s_vecs[i][k];
      int qrc = euq_quantize_act_q8_1(x_scl, K, fmts[i].spec.hadamard_blk, fmts[i].spec.rht_seed, x_q8);
      int grc = euq_llm_gemv_q8(ptr, (size_t)lays[i].total_bytes, N, K, &fmts[i].spec, x_q8, y_q8);
      matmul_ref_fp64(X, W_dq, 1u, N, K, y_dq);
      EuqLlmQuality gq;
      euq_llm_eval_array(y_dq, y_q8, (size_t)N, lays[i].effective_bpw, &gq);
      CHECK(drc == 0 && qrc == 0 && grc == 0 && gq.cosine_sim > 0.999 && gq.sqnr_db > 30.0,
            "%s unchanged euq_llm_gemv_q8 vs dequant exact (cos=%.6f, SQNR=%.2f dB)",
            fmts[i].name, gq.cosine_sim, gq.sqnr_db);
    }
    free(x_q8); free(W_dq); free(x_scl); free(y_dq); free(y_q8);
    euq_close(&ef);
  }

  for (int i = 0; i < 3; i++) { free(payloads[i]); free(s_vecs[i]); }
  free(W); free(X); free(rms);

  // EIMX v1 imatrix loader roundtrip & fail-closed corruption tests
  {
    char eimx_path[512];
    snprintf(eimx_path, sizeof eimx_path, "%s/test_unit.eimx", tmp_dir);
    uint32_t hdr[8] = { EUQ_EIMX_MAGIC, 1u, 2u, 64u, 64u, 32u, 128u, 0u };
    size_t n_floats = 2u * (64u * 3u + 64u + 64u + 32u) + 64u;
    float* vals = (float*)xmalloc(n_floats * sizeof(float));
    for (size_t i = 0u; i < n_floats; i++) vals[i] = 1.0f + (float)(i % 7u);
    FILE* fp = fopen(eimx_path, "wb");
    CHECK(fp != NULL, "create test EIMX file");
    if (fp) {
      fwrite(hdr, sizeof(uint32_t), 8u, fp);
      fwrite(vals, sizeof(float), n_floats, fp);
      fclose(fp);
    }
    EuqImatrix im;
    char ierr[128] = {0};
    int lrc = euq_imatrix_load(eimx_path, &im, ierr, sizeof ierr);
    CHECK(lrc == 0 && im.n_phys == 2u && im.hidden == 64u && im.n_tokens == 128u &&
          fabsf(im.attn_q_u[1] - 4.0f) < 1e-5f,
          "euq_imatrix_load EIMX v1 roundtrip exact (tokens=%u)", im.n_tokens);
    euq_imatrix_free(&im);

    // Corrupt magic & negative RMS must fail closed
    char bad_path[512];
    snprintf(bad_path, sizeof bad_path, "%s/test_bad.eimx", tmp_dir);
    FILE* bfp = fopen(bad_path, "wb");
    if (bfp) {
      hdr[0] = 0xDEADBEEFu;
      fwrite(hdr, sizeof(uint32_t), 8u, bfp);
      fwrite(vals, sizeof(float), n_floats, bfp);
      fclose(bfp);
    }
    int brc1 = euq_imatrix_load(bad_path, &im, ierr, sizeof ierr);
    bfp = fopen(bad_path, "wb");
    if (bfp) {
      hdr[0] = EUQ_EIMX_MAGIC;
      vals[5] = -1.0f;
      fwrite(hdr, sizeof(uint32_t), 8u, bfp);
      fwrite(vals, sizeof(float), n_floats, bfp);
      fclose(bfp);
    }
    int brc2 = euq_imatrix_load(bad_path, &im, ierr, sizeof ierr);
    CHECK(brc1 != 0 && brc2 != 0, "euq_imatrix_load rejects bad magic & negative RMS fail-closed");
    free(vals);
  }

  // Defensive hblk guard in euq_imix_refine_row_u (must ignore invalid hblk=256 without OOB)
  {
    float row_d[64] = {0}, u_d[64];
    for (int i = 0; i < 64; i++) u_d[i] = 1.0f;
    uint16_t sc_d[1] = { 0x3C00u };
    uint8_t c_d[64] = {0};
    EuqLlmSpec bad_sp = { EUQ_FMT_H4_SWIZZLE, 0u, 64u, 256u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE };
    euq_imix_refine_row_u(row_d, 64ull, u_d, NULL, &bad_sp, sc_d, c_d, NULL, 2, NULL);
    CHECK(c_d[0] == 0u, "euq_imix_refine_row_u rejects out-of-range hblk=256 cleanly");
  }

  // Batch quant+dequant API: arbitrary non-aligned K=100, W4A16 & W4A4 rotated parity, and zero-quant identity round-trip
  {
    const uint64_t NB = 32ull, KB = 100ull, MB = 8ull;
    uint64_t brng = 0xB47C4123456789ABull;
    float* Wb  = (float*)xmalloc((size_t)(NB * KB) * sizeof(float));
    float* Xb  = (float*)xmalloc((size_t)(MB * KB) * sizeof(float));
    float* rmb = (float*)xmalloc((size_t)KB * sizeof(float));
    for (uint64_t i = 0ull; i < NB * KB; i++) Wb[i] = rng_norm(&brng) * 0.04f;
    for (uint64_t m = 0ull; m < MB; m++) {
      for (uint64_t k = 0ull; k < KB; k++) {
        float sc = (k == 7ull || k == 53ull) ? 60.0f : 1.0f;
        Xb[m * KB + k] = rng_norm(&brng) * sc;
      }
    }
    euq_imix_compute_act_rms(Xb, MB, KB, rmb);

    // 1. Non-aligned K=100 across EUQ-NVFP4+ (pad->112) & EUQ-iMix-LM4 (pad->128)
    EuqBatchOpts bopt;
    EuqBatchResult bres_nv, bres_lm4, bres_rot;
    float* W_dq_nv  = (float*)xmalloc((size_t)(NB * KB) * sizeof(float));
    float* W_dq_lm4 = (float*)xmalloc((size_t)(NB * KB) * sizeof(float));
    euq_batch_opts_default(EUQ_BATCH_EUQ_NVFP4_PLUS, &bopt);
    int r1 = euq_imix_batch_quant_dequant(Wb, NB, KB, rmb, &bopt, W_dq_nv, NULL, &bres_nv);
    euq_batch_opts_default(EUQ_BATCH_EUQ_IMIX_LM4, &bopt);
    int r2 = euq_imix_batch_quant_dequant(Wb, NB, KB, rmb, &bopt, W_dq_lm4, NULL, &bres_lm4);
    CHECK(r1 == 0 && bres_nv.padded_k == 112ull && bres_nv.weighted_sqnr_db > 30.0 &&
          r2 == 0 && bres_lm4.padded_k == 128ull && bres_lm4.weighted_sqnr_db > 30.0,
          "Batch API handles arbitrary non-aligned K=100 (NVFP4+ pad=%llu %.2fdB, iMix-LM4 pad=%llu %.2fdB)",
          (unsigned long long)bres_nv.padded_k, bres_nv.weighted_sqnr_db,
          (unsigned long long)bres_lm4.padded_k, bres_lm4.weighted_sqnr_db);

    // 2. Zero-quant identity round-trip: (H_16(x/s)) @ (H_16(W*s))^T == x @ W^T (< 1e-5 max abs err)
    uint64_t K16 = 112ull;
    float* s_id   = (float*)xmalloc((size_t)K16 * sizeof(float));
    float* signs  = (float*)xmalloc((size_t)K16 * sizeof(float));
    float* H16    = (float*)xmalloc(16u * 16u * sizeof(float));
    float* W_rot  = (float*)xcalloc((size_t)(NB * K16), sizeof(float));
    float* X_rot  = (float*)xcalloc((size_t)(MB * K16), sizeof(float));
    float* Y_ref  = (float*)xmalloc((size_t)(MB * NB) * sizeof(float));
    float* Y_id   = (float*)xmalloc((size_t)(MB * NB) * sizeof(float));
    euq_imix_channel_scales(rmb, KB, 0.50f, 0.25f, 16.0f, s_id);
    for (uint64_t k = KB; k < K16; k++) s_id[k] = 1.0f;
    euq_imix_fill_rht_signs(K16, EUQ_LLM_RHT_SEED, signs);
    euq_imix_fill_wht_matrix(16u, H16);
    for (uint64_t r = 0ull; r < NB; r++) {
      for (uint64_t k = 0ull; k < KB; k++) W_rot[r * K16 + k] = Wb[r * KB + k] * s_id[k];
      euq_imix_fwht_forward(W_rot + r * K16, K16, 16u, EUQ_LLM_RHT_SEED);
    }
    for (uint64_t m = 0ull; m < MB; m++) {
      for (uint64_t k = 0ull; k < KB; k++) X_rot[m * K16 + k] = (Xb[m * KB + k] / s_id[k]) * signs[k];
      for (uint64_t b = 0ull; b < K16; b += 16ull) {
        float tmp[16] = {0};
        for (int i = 0; i < 16; i++) {
          float acc = 0.0f;
          for (int j = 0; j < 16; j++) acc += X_rot[m * K16 + b + (uint64_t)j] * H16[i * 16 + j];
          tmp[i] = acc;
        }
        memcpy(X_rot + m * K16 + b, tmp, sizeof tmp);
      }
    }
    matmul_ref_fp64(Xb, Wb, MB, NB, KB, Y_ref);
    matmul_ref_fp64(X_rot, W_rot, MB, NB, K16, Y_id);
    float max_id_err = 0.0f;
    for (uint64_t i = 0ull; i < MB * NB; i++) {
      float e = fabsf(Y_ref[i] - Y_id[i]);
      if (e > max_id_err) max_id_err = e;
    }
    CHECK(max_id_err < 1e-5f, "Zero-quant W4A4 identity round-trip (s + 1/s + signs + H16) max_err=%.2e",
          (double)max_id_err);

    // 3. Batch return_rotated=1 matches return_rotated=0 after inv_FWHT / s
    float* W_rq = (float*)xmalloc((size_t)(NB * K16) * sizeof(float));
    float* s_rq = (float*)xmalloc((size_t)K16 * sizeof(float));
    euq_batch_opts_default(EUQ_BATCH_EUQ_NVFP4_PLUS, &bopt);
    bopt.return_rotated = 1;
    bopt.w4a4_mode = 1;
    int r3 = euq_imix_batch_quant_dequant(Wb, NB, KB, rmb, &bopt, W_rq, s_rq, &bres_rot);
    CHECK(r3 == 0 && bres_rot.padded_k == K16 && bres_rot.hadamard_blk == 16u && bres_rot.weighted_sqnr_db > 30.0,
          "Batch return_rotated=1 W4A4 output valid (hblk=%u, alpha=%.2f, wSQNR=%.2fdB)",
          bres_rot.hadamard_blk, (double)bres_rot.chosen_alpha, bres_rot.weighted_sqnr_db);

    // 4. Batched 3D MoE expert API matches 2D API bit-for-bit across threads
    {
      const uint64_t E3 = 8ull, N3 = 16ull, K3 = 100ull;
      float* W3   = (float*)xmalloc((size_t)(E3 * N3 * K3) * sizeof(float));
      float* rms3 = (float*)xmalloc((size_t)(E3 * K3) * sizeof(float));
      float* out3 = (float*)xmalloc((size_t)(E3 * N3 * K3) * sizeof(float));
      float* ref3 = (float*)xmalloc((size_t)(N3 * K3) * sizeof(float));
      EuqBatchResult res3[8];
      for (uint64_t i = 0ull; i < E3 * N3 * K3; i++) W3[i] = rng_norm(&brng) * 0.04f;
      for (uint64_t e = 0ull; e < E3; e++) {
        for (uint64_t k = 0ull; k < K3; k++) rms3[e * K3 + k] = (k == 5ull) ? 50.0f : 1.0f;
      }
      EuqBatchOpts opt3;
      euq_batch_opts_default(EUQ_BATCH_EUQ_NVFP4_PLUS, &opt3);
      opt3.n_threads = 4;
      int rc3 = euq_imix_batch_quant_dequant_3d(W3, E3, N3, K3, rms3, &opt3, out3, NULL, res3);
      float max_diff3 = 0.0f;
      EuqBatchOpts opt1 = opt3;
      opt1.n_threads = 1;
      for (uint64_t e = 0ull; e < E3 && rc3 == 0; e++) {
        EuqBatchResult r1e;
        if (euq_imix_batch_quant_dequant(W3 + e * N3 * K3, N3, K3, rms3 + e * K3, &opt1, ref3, NULL, &r1e) != 0) {
          rc3 = -1;
          break;
        }
        for (uint64_t i = 0ull; i < N3 * K3; i++) {
          float d = fabsf(out3[e * N3 * K3 + i] - ref3[i]);
          if (d > max_diff3) max_diff3 = d;
        }
      }
      CHECK(rc3 == 0 && max_diff3 == 0.0f && res3[0].weighted_sqnr_db > 30.0,
            "Batch 3D MoE API (E=%llu, n_threads=4) matches 2D bit-for-bit (max_diff=%.2e, wSQNR=%.2fdB)",
            (unsigned long long)E3, (double)max_diff3, res3[0].weighted_sqnr_db);
      free(W3); free(rms3); free(out3); free(ref3);
    }

    // 5. FFI `.eukc v1` LLM cartridge writer round-trip + CRC32C strict open
    {
      char ffi_path[512], ffi_err[256] = {0};
      snprintf(ffi_path, sizeof ffi_path, "%s/test_ffi_writer.eukc", tmp_dir);
      EuqLlmSpec sp4 = {
        EUQ_FMT_NF4_PRMT,
        EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE,
        64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4
      };
      EuqLlmLayout lay4;
      euq_llm_mat_layout(&sp4, 16ull, 128ull, &lay4);
      uint8_t* pb4 = (uint8_t*)xcalloc(1u, (size_t)lay4.total_bytes);
      float* W128 = (float*)xmalloc(16u * 128u * sizeof(float));
      for (int i = 0; i < 16 * 128; i++) W128[i] = rng_norm(&brng) * 0.05f;
      int pk = euq_llm_pack_matrix(W128, 16ull, 128ull, &sp4, pb4, (size_t)lay4.total_bytes);
      EuqLlmEukcWriter* ew = euq_llm_eukc_begin("ffi-unit", "euq-12gb", 16ull * 128ull * 2ull, "{\"unit\":true}");
      int add_rc = ew ? euq_llm_eukc_add_tensor(ew, "L0.q_proj", 16ull, 128ull, &sp4, pb4, (size_t)lay4.total_bytes,
                                                22.0f, 0.996f, 0.08f, (float)lay4.effective_bpw) : -1;
      int fin_rc = ew ? euq_llm_eukc_finalize(ew, ffi_path, (float)lay4.effective_bpw, 22.0f, 22.0f, 0.996f, 0.996f,
                                              ffi_err, sizeof ffi_err) : -1;
      euq_llm_eukc_free(ew);
      euq_file_t ef;
      int op_rc = euq_open(&ef, ffi_path, EUQ_OPEN_VERIFY_DATA_CRC, ffi_err, sizeof ffi_err);
      int ok_ffi = (pk == 0 && add_rc == 0 && fin_rc == 0 && op_rc == 0 &&
                    ef.hdr.n_tensors == 1u && ef.hdr.quality.verdict_class == EUQ_VERDICT_UNVERIFIED);
      if (op_rc == 0) euq_close(&ef);
      euq_file_t ef_strict;
      char strict_err[256] = {0};
      int strict_rc = euq_open(&ef_strict, ffi_path,
                               EUQ_OPEN_VERIFY_DATA_CRC | EUQ_OPEN_STRICT_QUALITY,
                               strict_err, sizeof strict_err);
      if (strict_rc == 0) euq_close(&ef_strict);
      CHECK(ok_ffi && strict_rc != 0,
            "FFI euq_llm_eukc archive verifies CRC32C as UNVERIFIED and strict mode refuses (%s)", strict_err);
      free(pb4); free(W128);
    }

    // 6. Astra P0 regression tests:
    //    (a) Exact published Four-Over-Six global_scale = A / (6*256) = A / 1536 (arXiv:2512.02010 §3.1)
    //    (b) EUQ-NVFP4+ anchor preservation across candidate deduplication (amax/4 +/-1 ULP kept!)
    //    (c) Zero benchmark-vs-exporter drift between euq_nvfp4_quantize & euq_imix_batch_quant_dequant
    //    (d) Fusion-group shared global_scale_override exact parity
    {
      const uint64_t NA = 48ull, KA = 128ull;
      uint64_t arng = 0xA572A20261223ull;
      float* Wa = (float*)xmalloc((size_t)(NA * KA) * sizeof(float));
      float* ra = (float*)xmalloc((size_t)KA * sizeof(float));
      float amax_a = 0.0f;
      for (uint64_t i = 0ull; i < NA * KA; i++) {
        Wa[i] = rng_norm(&arng) * 0.05f;
        if (fabsf(Wa[i]) > amax_a) amax_a = fabsf(Wa[i]);
      }
      for (uint64_t k = 0ull; k < KA; k++) ra[k] = (k == 3ull || k == 41ull || k == 97ull) ? 80.0f : 1.0f;

      // (a) Published 4/6 exact 6*256 = 1536 bound
      EuqNvfp4Opts o46;
      euq_nvfp4_opts_default(EUQ_NVFP4_FOUR_OVER_SIX, &o46);
      EuqNvfp4Matrix m46;
      int rc46 = euq_nvfp4_quantize(Wa, NA, KA, NULL, &o46, &m46);
      float exp_gs46 = amax_a / (6.0f * 256.0f);
      CHECK(rc46 == 0 && fabsf(m46.global_scale - exp_gs46) <= 1e-7f * exp_gs46,
            "Published NVFP4-4/6 uses exact 6*256=1536 bound (got %.7e, exp %.7e)",
            (double)m46.global_scale, (double)exp_gs46);
      euq_nvfp4_free(&m46);

      // (b) Deduplication anchor preservation: construct block where amax/4.3 and amax/4.0 both round to
      // tick 112 (128.0) -> dedup collapses cands[] so old cands[4] bug dropped anchor_a4 - 1 (tick 111 = 120.0)!
      // Block [532, 240x8, 180x7] with gs=1.0:
      //   kAmaxDiv ticks: /6=107, /5.4=108, /4.8=110, /4.3=112, /4.0=112 (collision!), /3.6=113, /3.2=114, /2.8=116
      //   kRmsMult ticks (rms=250.3): {109, 112, 113, 115} -> NONE hit tick 111!
      //   Only anchor_a4 - 1 reaches tick 111 (MSE=2704 vs next best tick 112 MSE=3456).
      float gs_col = 1.0f;
      float blk16[16];
      blk16[0] = 532.0f;
      for (int i = 1; i <= 8; i++) blk16[i] = (i & 1) ? 240.0f : -240.0f;
      for (int i = 9; i < 16; i++) blk16[i] = (i & 1) ? 180.0f : -180.0f;
      EuqNvfp4Opts ocol;
      euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &ocol);
      ocol.hadamard_blk = 0u;
      ocol.alpha_override = 0.0f;
      ocol.cd_iters = 0;
      ocol.global_scale_override = gs_col;
      EuqNvfp4Matrix mcol;
      int rcc = euq_nvfp4_quantize(blk16, 1ull, 16ull, NULL, &ocol, &mcol);
      CHECK(rcc == 0 && mcol.scales[0] == 111u,
            "EUQ-NVFP4+ preserves amax/4 anchor before dedup (selected tick=%u, expected 111)",
            (unsigned)mcol.scales[0]);
      euq_nvfp4_free(&mcol);

      // (c) Zero benchmark-vs-exporter drift (euq_nvfp4_quantize vs euq_imix_batch_quant_dequant)
      EuqNvfp4Opts oexp;
      euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &oexp);
      oexp.hadamard_blk = 16u;
      oexp.s_min = 0.25f; oexp.s_max = 16.0f;
      oexp.cd_iters = 2; oexp.u_ridge = 0.05f;
      EuqNvfp4Matrix mexp;
      float* dq_exp = (float*)xmalloc((size_t)(NA * KA) * sizeof(float));
      float* dq_bat = (float*)xmalloc((size_t)(NA * KA) * sizeof(float));
      int rce = euq_nvfp4_quantize(Wa, NA, KA, ra, &oexp, &mexp);
      int rcd = (rce == 0) ? euq_nvfp4_dequant(&mexp, dq_exp) : -1;
      EuqBatchOpts obat;
      euq_batch_opts_default(EUQ_BATCH_EUQ_NVFP4_PLUS, &obat);
      obat.hadamard_blk = 16u; obat.cd_iters = 2; obat.u_ridge = 0.05f;
      EuqBatchResult rbat;
      int rcb = euq_imix_batch_quant_dequant(Wa, NA, KA, ra, &obat, dq_bat, NULL, &rbat);
      int n_diff = 0;
      float max_ed = 0.0f;
      for (uint64_t i = 0ull; i < NA * KA; i++) {
        float d = fabsf(dq_exp[i] - dq_bat[i]);
        if (d > 0.0f) n_diff++;
        if (d > max_ed) max_ed = d;
      }
      CHECK(rce == 0 && rcd == 0 && rcb == 0 && n_diff == 0,
            "Zero exporter-vs-benchmark drift (euq_nvfp4_quantize vs batch hblk=16: %d/%llu diffs, max=%.2e)",
            n_diff, (unsigned long long)(NA * KA), (double)max_ed);
      euq_nvfp4_free(&mexp);

      // (c2) Zero Stock-vLLM unrotated (hblk=0) exporter-vs-benchmark drift
      EuqNvfp4Opts ost;
      euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &ost);
      ost.hadamard_blk = 0u; ost.alpha_override = 0.0f; ost.cd_iters = 0; ost.u_ridge = 0.05f;
      EuqNvfp4Matrix mst;
      int rcst1 = euq_nvfp4_quantize(Wa, NA, KA, ra, &ost, &mst);
      int rcst2 = (rcst1 == 0) ? euq_nvfp4_dequant(&mst, dq_exp) : -1;
      EuqBatchOpts obst;
      euq_batch_opts_default(EUQ_BATCH_EUQ_NVFP4_STOCK, &obst);
      obst.alpha_override = 0.0f; obst.cd_iters = 0; obst.u_ridge = 0.05f;
      EuqBatchResult rbst;
      int rcst3 = euq_imix_batch_quant_dequant(Wa, NA, KA, ra, &obst, dq_bat, NULL, &rbst);
      int n_diff_st = 0;
      for (uint64_t i = 0ull; i < NA * KA; i++) if (dq_exp[i] != dq_bat[i]) n_diff_st++;
      CHECK(rcst1 == 0 && rcst2 == 0 && rcst3 == 0 && rbst.hadamard_blk == 0u && n_diff_st == 0,
            "Zero Stock-vLLM exporter-vs-benchmark drift (hblk=0: %d/%llu diffs)",
            n_diff_st, (unsigned long long)(NA * KA));
      euq_nvfp4_free(&mst);

      // (c3) Zero padded H16 (48x17 -> K_pad=32) exporter-vs-benchmark drift via orig_k
      {
        const uint64_t NP = 48ull, KP = 17ull, KPP = 32ull;
        float* Wp = (float*)xcalloc((size_t)(NP * KPP), sizeof(float));
        float* Wp_orig = (float*)xmalloc((size_t)(NP * KP) * sizeof(float));
        float* rp = (float*)xcalloc((size_t)KPP, sizeof(float));
        for (uint64_t r = 0ull; r < NP; r++) {
          for (uint64_t k = 0ull; k < KP; k++) {
            float v = rng_norm(&arng) * 0.05f;
            Wp[r * KPP + k] = v;
            Wp_orig[r * KP + k] = v;
          }
        }
        for (uint64_t k = 0ull; k < KP; k++) rp[k] = (k == 2ull || k == 11ull) ? 35.0f : 1.0f;
        EuqNvfp4Opts opad;
        euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &opad);
        opad.hadamard_blk = 16u; opad.s_min = 0.25f; opad.s_max = 16.0f;
        opad.cd_iters = 2; opad.u_ridge = 0.05f; opad.orig_k = KP;
        EuqNvfp4Matrix mpad;
        float* dq_pe = (float*)xmalloc((size_t)(NP * KPP) * sizeof(float));
        float* dq_pb = (float*)xmalloc((size_t)(NP * KP) * sizeof(float));
        int rp1 = euq_nvfp4_quantize(Wp, NP, KPP, rp, &opad, &mpad);
        int rp2 = (rp1 == 0) ? euq_nvfp4_dequant(&mpad, dq_pe) : -1;
        EuqBatchOpts obp;
        euq_batch_opts_default(EUQ_BATCH_EUQ_NVFP4_PLUS, &obp);
        obp.hadamard_blk = 16u; obp.cd_iters = 2; obp.u_ridge = 0.05f;
        EuqBatchResult rbp;
        int rp3 = euq_imix_batch_quant_dequant(Wp_orig, NP, KP, rp, &obp, dq_pb, NULL, &rbp);
        int n_diff_p = 0;
        for (uint64_t r = 0ull; r < NP; r++) {
          for (uint64_t k = 0ull; k < KP; k++) {
            if (dq_pe[r * KPP + k] != dq_pb[r * KP + k]) n_diff_p++;
          }
        }
        CHECK(rp1 == 0 && rp2 == 0 && rp3 == 0 && n_diff_p == 0,
              "Zero padded H16 (48x17) exporter-vs-benchmark drift via orig_k (%d/%llu diffs)",
              n_diff_p, (unsigned long long)(NP * KP));
        euq_nvfp4_free(&mpad);
        free(Wp); free(Wp_orig); free(rp); free(dq_pe); free(dq_pb);
      }

      // (d) Shared fusion-group global_scale_override exact parity
      float shared_gs = amax_a / (3.5f * 448.0f) * 1.25f;
      oexp.global_scale_override = shared_gs;
      obat.global_scale_override = shared_gs;
      EuqNvfp4Matrix msh;
      int rsh1 = euq_nvfp4_quantize(Wa, NA, KA, ra, &oexp, &msh);
      int rsh2 = euq_imix_batch_quant_dequant(Wa, NA, KA, ra, &obat, dq_bat, NULL, &rbat);
      CHECK(rsh1 == 0 && rsh2 == 0 && msh.global_scale == shared_gs && rbat.global_scale == shared_gs,
            "Shared fusion-group global_scale_override exact (exp=%.6e, bat=%.6e)",
            (double)msh.global_scale, (double)rbat.global_scale);
      euq_nvfp4_free(&msh);
      free(Wa); free(ra); free(dq_exp); free(dq_bat);
    }

    free(Wb); free(Xb); free(rmb); free(W_dq_nv); free(W_dq_lm4);
    free(s_id); free(signs); free(H16); free(W_rot); free(X_rot); free(Y_ref); free(Y_id);
    free(W_rq); free(s_rq);
  }
}

// ---- Suite 3: Frozen 48B/24B ABI Canary & Serial vs OpenMP Exact Parity -----

#if defined(EUQ_REQUIRE_OPENMP) && !defined(_OPENMP)
#error "EUQ_REQUIRE_OPENMP is set, but _OPENMP is not defined in test_euq_imix.c."
#endif

_Static_assert(sizeof(EuqNvfp4Opts) == 48u, "EuqNvfp4Opts ABI must stay 48 bytes");
_Static_assert(sizeof(EuqImixOpts)  == 24u, "EuqImixOpts ABI must stay 24 bytes");
_Static_assert(sizeof(EuqBatchOpts) == 48u, "EuqBatchOpts ABI must stay 48 bytes");

static int canary_intact(const uint8_t* buf, size_t len, uint8_t pat) {
  for (size_t i = 0u; i < len; i++) {
    if (buf[i] != pat) return 0;
  }
  return 1;
}

static void test_serial_vs_openmp_parity(void) {
  printf("\n=== Suite 3: Frozen 48B/24B ABI Canary & Serial vs OpenMP Exact Parity ===\n");
  const uint64_t N = 128ull, K = 256ull;
  uint64_t rng = 0x20261225ABCDull;
  float* W   = (float*)xmalloc((size_t)(N * K) * sizeof(float));
  float* rms = (float*)xmalloc((size_t)K * sizeof(float));
  for (uint64_t i = 0ull; i < N * K; i++) W[i] = rng_norm(&rng) * 0.08f;
  for (uint64_t k = 0ull; k < K; k++) {
    rms[k] = 0.25f + ((k % 17ull == 0ull) ? 14.0f : fabsf(rng_norm(&rng)));
  }

  // 0. Mixed-version ABI canary: verify 0 bytes written past 48B EuqNvfp4Opts / 24B EuqImixOpts
  {
    struct { EuqNvfp4Opts opts; uint8_t canary[32]; } nv_box;
    memset(&nv_box, 0xA5, sizeof nv_box);
    euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &nv_box.opts);
    nv_box.opts.hadamard_blk = 16u;
    nv_box.opts.cd_iters = 1;
    EuqNvfp4Matrix mc;
    int rcc = euq_nvfp4_quantize(W, 16ull, 64ull, rms, &nv_box.opts, &mc);
    CHECK(rcc == 0 && sizeof(EuqNvfp4Opts) == 48u && canary_intact(nv_box.canary, 32u, 0xA5u),
          "EuqNvfp4Opts frozen 48B ABI canary untouched (0 bytes written past 48B)");
    euq_nvfp4_free(&mc);

    struct { EuqImixOpts opts; uint8_t canary[32]; } im_box;
    memset(&im_box, 0x5A, sizeof im_box);
    euq_imix_opts_default(&im_box.opts);
    im_box.opts.cd_iters = 1;
    const EuqLlmSpec sp = {
      EUQ_FMT_NF4_PRMT, EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE,
      64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4
    };
    EuqLlmLayout lay;
    (void)euq_llm_mat_layout(&sp, 16ull, 64ull, &lay);
    uint8_t* pb = (uint8_t*)xcalloc(1u, (size_t)lay.total_bytes);
    int rci = euq_imix_pack_llm_matrix(W, 16ull, 64ull, rms, &sp, &im_box.opts,
                                       pb, (size_t)lay.total_bytes, NULL, NULL);
    CHECK(rci == 0 && sizeof(EuqImixOpts) == 24u && canary_intact(im_box.canary, 32u, 0x5Au),
          "EuqImixOpts frozen 24B ABI canary untouched (0 bytes written past 24B)");
    free(pb);

    euq_imix_set_num_threads(3);
    int g3 = euq_imix_get_num_threads();
    euq_imix_set_num_threads(-1);
    int g0 = euq_imix_get_num_threads();
    CHECK(g3 == 3 && g0 == 0, "euq_imix_set/get_num_threads TLS control round-trip (3->%d, -1->%d)", g3, g0);
  }

  // 1. euq_nvfp4_quantize (Stock RTN + EUQ-NVFP4+ H16) via thread-local euq_imix_set_num_threads
  for (int m_idx = 0; m_idx < 2; m_idx++) {
    EuqNvfp4Mode mode = (m_idx == 0) ? EUQ_NVFP4_STOCK_RTN : EUQ_NVFP4_EUQ_PLUS;
    EuqNvfp4Opts o1;
    euq_nvfp4_opts_default(mode, &o1);
    if (mode == EUQ_NVFP4_EUQ_PLUS) { o1.hadamard_blk = 16u; o1.cd_iters = 2; }
    EuqNvfp4Matrix m1, m4;
    euq_imix_set_num_threads(1);
    int rc1 = euq_nvfp4_quantize(W, N, K, rms, &o1, &m1);
    euq_imix_set_num_threads(4);
    int rc4 = euq_nvfp4_quantize(W, N, K, rms, &o1, &m4);
    euq_imix_set_num_threads(0);
    int eq = (rc1 == 0 && rc4 == 0 &&
              m1.global_scale == m4.global_scale &&
              m1.chosen_alpha == m4.chosen_alpha &&
              memcmp(m1.qs, m4.qs, (size_t)(N * (K / 2ull))) == 0 &&
              memcmp(m1.scales, m4.scales, (size_t)(N * (K / 16ull))) == 0 &&
              memcmp(m1.chan_scale, m4.chan_scale, (size_t)K * sizeof(float)) == 0);
    CHECK(eq, "euq_nvfp4_quantize (%s): tls_threads=1 vs 4 bit-exact",
          mode == EUQ_NVFP4_STOCK_RTN ? "STOCK_RTN" : "EUQ_PLUS_H16");
    euq_nvfp4_free(&m1);
    euq_nvfp4_free(&m4);
  }

  // Small N=1 edge case under auto threads (must stay serial, zero crash/leak)
  {
    EuqNvfp4Opts o1;
    euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &o1);
    o1.hadamard_blk = 16u;
    euq_imix_set_num_threads(4);
    EuqNvfp4Matrix ms;
    int rcs = euq_nvfp4_quantize(W, 1ull, 64ull, rms, &o1, &ms);
    euq_imix_set_num_threads(0);
    CHECK(rcs == 0 && ms.N == 1ull && ms.K == 64ull, "euq_nvfp4_quantize N=1 guard ok");
    euq_nvfp4_free(&ms);
  }

  // 2. euq_imix_pack_llm_matrix (LM4 + Q3H) via thread-local euq_imix_set_num_threads
  const EuqLlmSpec specs[2] = {
    { EUQ_FMT_NF4_PRMT, EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 },
    { EUQ_FMT_Q3H,      EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM3 },
  };
  for (int si = 0; si < 2; si++) {
    EuqLlmLayout lay;
    (void)euq_llm_mat_layout(&specs[si], N, K, &lay);
    uint8_t* b1 = (uint8_t*)xcalloc(1u, (size_t)lay.total_bytes);
    uint8_t* b4 = (uint8_t*)xcalloc(1u, (size_t)lay.total_bytes);
    float*   c1 = (float*)xcalloc((size_t)K, sizeof(float));
    float*   c4 = (float*)xcalloc((size_t)K, sizeof(float));
    EuqImixOpts o1;
    euq_imix_opts_default(&o1);
    o1.cd_iters = 2;
    EuqImixStats st1, st4;
    euq_imix_set_num_threads(1);
    int rc1 = euq_imix_pack_llm_matrix(W, N, K, rms, &specs[si], &o1, b1, (size_t)lay.total_bytes, c1, &st1);
    euq_imix_set_num_threads(4);
    int rc4 = euq_imix_pack_llm_matrix(W, N, K, rms, &specs[si], &o1, b4, (size_t)lay.total_bytes, c4, &st4);
    euq_imix_set_num_threads(0);
    int eq = (rc1 == 0 && rc4 == 0 &&
              memcmp(b1, b4, (size_t)lay.total_bytes) == 0 &&
              memcmp(c1, c4, (size_t)K * sizeof(float)) == 0 &&
              fabs(st1.weighted_sqnr_db - st4.weighted_sqnr_db) < 1e-9 &&
              fabs(st1.unweighted_sqnr_db - st4.unweighted_sqnr_db) < 1e-9);
    CHECK(eq, "euq_imix_pack_llm_matrix (%s): tls_threads=1 vs 4 bit-exact (valSQNR=%.3fdB)",
          si == 0 ? "LM4" : "Q3H", st4.weighted_sqnr_db);
    free(b1); free(b4); free(c1); free(c4);
  }

  // 3. euq_imix_batch_quant_dequant (EUQ-NVFP4+ H16 + EUQ-iMix-LM4)
  const EuqBatchCodec bcodecs[2] = { EUQ_BATCH_EUQ_NVFP4_PLUS, EUQ_BATCH_EUQ_IMIX_LM4 };
  for (int bi = 0; bi < 2; bi++) {
    float* dq1 = (float*)xmalloc((size_t)(N * K) * sizeof(float));
    float* dq4 = (float*)xmalloc((size_t)(N * K) * sizeof(float));
    float* s1  = (float*)xmalloc((size_t)K * sizeof(float));
    float* s4  = (float*)xmalloc((size_t)K * sizeof(float));
    EuqBatchOpts o1, o4;
    euq_batch_opts_default(bcodecs[bi], &o1);
    o4 = o1;
    o1.n_threads = 1;
    o4.n_threads = 4;
    EuqBatchResult r1, r4;
    int rc1 = euq_imix_batch_quant_dequant(W, N, K, rms, &o1, dq1, s1, &r1);
    int rc4 = euq_imix_batch_quant_dequant(W, N, K, rms, &o4, dq4, s4, &r4);
    int eq = (rc1 == 0 && rc4 == 0 &&
              r1.global_scale == r4.global_scale &&
              r1.chosen_alpha == r4.chosen_alpha &&
              memcmp(dq1, dq4, (size_t)(N * K) * sizeof(float)) == 0 &&
              memcmp(s1, s4, (size_t)K * sizeof(float)) == 0);
    CHECK(eq, "euq_imix_batch_quant_dequant (%s): n_threads=1 vs n_threads=4 bit-exact",
          bi == 0 ? "EUQ_NVFP4_PLUS" : "EUQ_IMIX_LM4");
    free(dq1); free(dq4); free(s1); free(s4);
  }

  free(W); free(rms);
}

// ---- Head-to-Head Evaluator Helper (All 6 Single-Matrix Codecs) -------------

typedef struct BenchRow {
  const char* name;
  double      bpw;
  double      w4a16_sqnr;
  double      w4a16_cos;
  double      w4a16_rel;
  double      w4a4_sqnr;
  double      w4a4_cos;
  double      w4a4_rel;
  float       alpha;
  double      w4a16_mse;
} BenchRow;

static void eval_all_codecs_on_matrix(
    const float* W, uint64_t N, uint64_t K,
    const float* X_cal, uint64_t M_cal,
    const float* X_eval, uint64_t M_eval,
    BenchRow out_rows[6]) {
  float* rms   = (float*)xmalloc((size_t)K * sizeof(float));
  float* Y_ref = (float*)xmalloc((size_t)(M_eval * N) * sizeof(float));
  float* Y_hat = (float*)xmalloc((size_t)(M_eval * N) * sizeof(float));
  (void)euq_imix_compute_act_rms(X_cal, M_cal, K, rms);
  matmul_ref_fp64(X_eval, W, M_eval, N, K, Y_ref);

  // 0: Stock RTN NVFP4 (4.50 bpw)
  // 1: Published NVFP4 4/6 (4.50 bpw)
  // 2: EUQ-NVFP4+ (4.50 bpw, Blackwell-native)
  const EuqNvfp4Mode nv_modes[3] = {
    EUQ_NVFP4_STOCK_RTN, EUQ_NVFP4_FOUR_OVER_SIX, EUQ_NVFP4_EUQ_PLUS
  };
  const char* nv_names[3] = {
    "Stock RTN NVFP4 (4.50)", "NVFP4 4/6       (4.50)", "EUQ-NVFP4+      (4.50)"
  };
  for (int i = 0; i < 3; i++) {
    EuqNvfp4Opts o16; euq_nvfp4_opts_default(nv_modes[i], &o16);
    o16.w4a4_mode = 0;
    EuqNvfp4Matrix m16;
    if (euq_nvfp4_quantize(W, N, K, rms, &o16, &m16) != 0) { fprintf(stderr, "nvfp4 quant failed\n"); exit(2); }
    (void)euq_nvfp4_matmul_w4a16(&m16, X_eval, M_eval, Y_hat);
    EuqLlmQuality q16; euq_imix_eval_output(Y_ref, Y_hat, (size_t)(M_eval * N), m16.effective_bpw, &q16);
    double mse16 = 0.0;
    for (size_t z = 0u; z < (size_t)(M_eval * N); z++) {
      double d = (double)Y_ref[z] - (double)Y_hat[z];
      mse16 += d * d;
    }

    // W4A4 uses W4A4-optimized alpha for EUQ-NVFP4+
    EuqNvfp4Opts o4; euq_nvfp4_opts_default(nv_modes[i], &o4);
    o4.w4a4_mode = 1;
    EuqNvfp4Matrix m4;
    if (euq_nvfp4_quantize(W, N, K, rms, &o4, &m4) != 0) { fprintf(stderr, "nvfp4 w4a4 failed\n"); exit(2); }
    (void)euq_nvfp4_matmul_w4a4(&m4, X_eval, M_eval, Y_hat);
    EuqLlmQuality q4; euq_imix_eval_output(Y_ref, Y_hat, (size_t)(M_eval * N), m4.effective_bpw, &q4);

    out_rows[i] = (BenchRow){
      nv_names[i], m16.effective_bpw,
      q16.sqnr_db, q16.cosine_sim, q16.rms_rel_err,
      q4.sqnr_db,  q4.cosine_sim,  q4.rms_rel_err,
      m4.chosen_alpha, mse16 / (double)(M_eval * N)
    };
    euq_nvfp4_free(&m16);
    euq_nvfp4_free(&m4);
  }

  // 3: Plain EUQ-LM4 (4.25 bpw, weight-only baseline)
  // 4: EUQ-iMix-LM4 (4.25 bpw, .eukc v1 zero-overhead)
  // 5: EUQ-iMix-Q3H (3.25 bpw, .eukc v1 zero-overhead)
  const uint32_t f_h64 = EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE;
  const struct { const char* name; EuqLlmSpec spec; int use_imix; } llm_c[3] = {
    { "Plain EUQ-LM4   (4.25)", { EUQ_FMT_NF4_PRMT, f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 }, 0 },
    { "EUQ-iMix-LM4    (4.25)", { EUQ_FMT_NF4_PRMT, f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 }, 1 },
    { "EUQ-iMix-Q3H    (3.25)", { EUQ_FMT_Q3H,      f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM3 }, 1 },
  };
  float* W_dq  = (float*)xmalloc((size_t)(N * K) * sizeof(float));
  float* s_vec = (float*)xmalloc((size_t)K * sizeof(float));
  for (int i = 0; i < 3; i++) {
    EuqLlmLayout lay;
    if (euq_llm_mat_layout(&llm_c[i].spec, N, K, &lay) != 0) { fprintf(stderr, "llm lay failed\n"); exit(2); }
    uint8_t* packed = (uint8_t*)xcalloc(1u, (size_t)lay.total_bytes);
    float chosen_a = 0.0f;
    if (!llm_c[i].use_imix) {
      (void)euq_llm_pack_matrix(W, N, K, &llm_c[i].spec, packed, (size_t)lay.total_bytes);
      for (uint64_t k = 0ull; k < K; k++) s_vec[k] = 1.0f;
    } else {
      EuqImixOpts io; euq_imix_opts_default(&io);
      EuqImixStats st;
      (void)euq_imix_pack_llm_matrix(W, N, K, rms, &llm_c[i].spec, &io,
                                     packed, (size_t)lay.total_bytes, s_vec, &st);
      chosen_a = st.chosen_alpha;
    }
    (void)euq_llm_dequant_matrix(packed, (size_t)lay.total_bytes, N, K, &llm_c[i].spec, W_dq);
    for (uint64_t r = 0ull; r < N; r++) {
      for (uint64_t k = 0ull; k < K; k++) W_dq[r * K + k] /= s_vec[k];
    }
    matmul_ref_fp64(X_eval, W_dq, M_eval, N, K, Y_hat);
    EuqLlmQuality q16; euq_imix_eval_output(Y_ref, Y_hat, (size_t)(M_eval * N), lay.effective_bpw, &q16);
    double mse16 = 0.0;
    for (size_t z = 0u; z < (size_t)(M_eval * N); z++) {
      double d = (double)Y_ref[z] - (double)Y_hat[z];
      mse16 += d * d;
    }
    out_rows[3 + i] = (BenchRow){
      llm_c[i].name, lay.effective_bpw,
      q16.sqnr_db, q16.cosine_sim, q16.rms_rel_err,
      0.0, 0.0, 0.0, chosen_a, mse16 / (double)(M_eval * N)
    };
    free(packed);
  }

  free(W_dq); free(s_vec); free(rms); free(Y_ref); free(Y_hat);
}

static void print_bench_table(const char* title, const BenchRow rows[6]) {
  printf("\n  --- %s ---\n", title);
  printf("  %-24s | %5s | %10s | %8s | %8s | %10s | %8s | %5s\n",
         "Method", "bpw", "W4A16 SQNR", "W4A16Cos", "W4A16Rel", "W4A4 SQNR", "W4A4 Cos", "alpha");
  printf("  -------------------------+-------+------------+----------+----------+------------+----------+------\n");
  for (int i = 0; i < 6; i++) {
    if (i < 3) {
      printf("  %-24s | %5.2f | %7.2f dB | %8.5f | %8.4f | %7.2f dB | %8.5f | %5.2f\n",
             rows[i].name, rows[i].bpw, rows[i].w4a16_sqnr, rows[i].w4a16_cos, rows[i].w4a16_rel,
             rows[i].w4a4_sqnr, rows[i].w4a4_cos, (double)rows[i].alpha);
    } else {
      printf("  %-24s | %5.2f | %7.2f dB | %8.5f | %8.4f | %10s | %8s | %5.2f\n",
             rows[i].name, rows[i].bpw, rows[i].w4a16_sqnr, rows[i].w4a16_cos, rows[i].w4a16_rel,
             "n/a (A16)", "n/a", (double)rows[i].alpha);
    }
  }
}

// ---- Suite 4: Benchmark A (Reproducible Heavy-Tailed + Extreme + Gaussian) --

static void run_benchmark_a(void) {
  printf("\n=== Suite 4: Benchmark A — Head-to-Head Synthetic LLM Regimes (Held-Out X_eval) ===\n");
  const uint64_t N = 256u, K = 512u, M_cal = 64u, M_eval = 64u;
  uint64_t rng = 0xBEEFCAFE20261222ull;

  float* W      = (float*)xmalloc((size_t)(N * K) * sizeof(float));
  float* X_cal  = (float*)xmalloc((size_t)(M_cal * K) * sizeof(float));
  float* X_eval = (float*)xmalloc((size_t)(M_eval * K) * sizeof(float));
  for (uint64_t i = 0ull; i < N * K; i++) W[i] = rng_norm(&rng) * 0.035f;

  const struct { const char* tag; const char* title; int mode; } regimes[4] = {
    { "A1", "A1: Heavy-Tailed LLM Outliers (2% 65x-150x + Student-t, N=256, K=512)",      1 },
    { "A2", "A2: Extreme LLM Outliers (1% 200x spikes, N=256, K=512)",                     2 },
    { "A3", "A3: Moderate Correlated LLM (5% 6x-15x + rank-8 corr, N=256, K=512)",         3 },
    { "A4", "A4: Pure i.i.d. Gaussian Baseline (0 outliers, N=256, K=512)",                0 },
  };

  for (int ri = 0; ri < 4; ri++) {
    gen_activations(X_cal,  M_cal,  K, regimes[ri].mode, &rng);
    gen_activations(X_eval, M_eval, K, regimes[ri].mode, &rng);
    BenchRow rows[6];
    eval_all_codecs_on_matrix(W, N, K, X_cal, M_cal, X_eval, M_eval, rows);
    print_bench_table(regimes[ri].title, rows);

    // Core scientific claims verified on held-out X_eval:
    // 1. EUQ-NVFP4+ (4.50) strictly beats BOTH Stock RTN NVFP4 & NVFP4 4/6 in W4A16 AND W4A4!
    CHECK(rows[2].w4a16_sqnr > rows[0].w4a16_sqnr + 0.4 && rows[2].w4a16_sqnr > rows[1].w4a16_sqnr + 0.2,
          "%s W4A16: EUQ-NVFP4+ (%.2f dB) > 4/6 (%.2f dB) & RTN (%.2f dB)",
          regimes[ri].tag, rows[2].w4a16_sqnr, rows[1].w4a16_sqnr, rows[0].w4a16_sqnr);
    CHECK(rows[2].w4a4_sqnr > rows[0].w4a4_sqnr + 0.4 && rows[2].w4a4_sqnr > rows[1].w4a4_sqnr + 0.2,
          "%s W4A4:  EUQ-NVFP4+ (%.2f dB) > 4/6 (%.2f dB) & RTN (%.2f dB)",
          regimes[ri].tag, rows[2].w4a4_sqnr, rows[1].w4a4_sqnr, rows[0].w4a4_sqnr);
    // 2. EUQ-iMix-LM4 (4.25 bpw) beats Stock NVFP4 (4.50), NVFP4 4/6 (4.50) & >= Plain EUQ-LM4 (4.25)!
    CHECK(rows[4].w4a16_sqnr > rows[0].w4a16_sqnr + 0.8 &&
          rows[4].w4a16_sqnr > rows[1].w4a16_sqnr + 0.2 &&
          rows[4].w4a16_sqnr >= rows[3].w4a16_sqnr - 0.02,
          "%s W4A16: EUQ-iMix-LM4 4.25bpw (%.2f dB) > 4/6 4.50 (%.2f) & Plain LM4 (%.2f)",
          regimes[ri].tag, rows[4].w4a16_sqnr, rows[1].w4a16_sqnr, rows[3].w4a16_sqnr);
  }

  free(W); free(X_cal); free(X_eval);
}

int main(int argc, char** argv) {
  const char* tmp_dir = "/tmp/eureka-quant-build/tmp_imix";
  for (int i = 1; i + 1 < argc; i++) {
    if (strcmp(argv[i], "--dir") == 0) tmp_dir = argv[i + 1];
  }
#if !defined(_WIN32)
  (void)mkdir(tmp_dir, 0755);
#endif

  test_scalar_and_edge_cases();
  test_eukc_v1_compat(tmp_dir);
  test_serial_vs_openmp_parity();
  run_benchmark_a();

  printf("\n=== SUMMARY: %d/%d checks PASS (%d fails) ===\n", g_pass, g_pass + g_fail, g_fail);
  return g_fail == 0 ? 0 : 1;
}
