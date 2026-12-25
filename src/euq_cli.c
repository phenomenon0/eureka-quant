// src/euq_cli.c — Standalone `.eukc` v1 Cartridge Inspector & Verifier (`euq-cli`)
//
// Zero-dependency strict C11 CLI:
//   euq-cli inspect <file.eukc> [--json] [--tensors] [--allow-degraded]
//   euq-cli verify  <file.eukc> [--json] [--strict]

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "euq_cartridge.h"
#include "euq_llm.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EUQ_CLI_VERSION "2.1.0"

static double cli_now_ms(void) {
#if defined(CLOCK_MONOTONIC)
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#else
  return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#endif
}

static double safe_f(double v) {
  return isfinite(v) ? v : 0.0;
}

static void json_str(FILE *fp, const char *s) {
  fputc('"', fp);
  if (s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
      unsigned char c = *p;
      if (c == '"')       fputs("\\\"", fp);
      else if (c == '\\') fputs("\\\\", fp);
      else if (c == '\n') fputs("\\n", fp);
      else if (c == '\r') fputs("\\r", fp);
      else if (c == '\t') fputs("\\t", fp);
      else if (c < 0x20u) fprintf(fp, "\\u%04x", (unsigned)c);
      else                fputc((int)c, fp);
    }
  }
  fputc('"', fp);
}

static const char *euq_domain_name(uint32_t d) {
  switch (d) {
    case EUQ_DOMAIN_LLM:           return "llm";
    case EUQ_DOMAIN_DIT_VIDEO:     return "dit_video";
    case EUQ_DOMAIN_DIT_IMAGE:     return "dit_image";
    case EUQ_DOMAIN_VAE_AUDIO:     return "vae_audio";
    case EUQ_DOMAIN_VISION_MMPROJ: return "vision_mmproj";
    case EUQ_DOMAIN_PERCEPTION:    return "perception";
    case EUQ_DOMAIN_UNIFIED:       return "unified";
    default:                       return "unknown";
  }
}

static const char *euq_verdict_name(uint32_t v) {
  switch (v) {
    case EUQ_VERDICT_EXACT:          return "EXACT";
    case EUQ_VERDICT_TOLERANCE_PASS: return "TOLERANCE_PASS";
    case EUQ_VERDICT_REJECTED:       return "REJECTED";
    default:                         return "UNVERIFIED";
  }
}

static void print_usage(FILE *fp) {
  fprintf(fp,
    "euq-cli %s — Eureka Universal Quantization Cartridge (.eukc v1) CLI\n\n"
    "Usage:\n"
    "  euq-cli inspect <file.eukc> [--json] [--tensors] [--allow-degraded]\n"
    "  euq-cli verify  <file.eukc> [--json] [--strict]\n",
    EUQ_CLI_VERSION);
}

static int euq_copy_cstr_bounded(char *dst, size_t dst_cap, const char *src, size_t src_cap) {
  if (!dst || dst_cap == 0u) return 0;
  if (!src || src_cap == 0u) {
    dst[0] = '\0';
    return 1;
  }
  const void *nul = memchr(src, '\0', src_cap);
  size_t n = nul ? (size_t)((const char *)nul - src) : src_cap;
  if (n >= dst_cap) n = dst_cap - 1u;
  if (n > 0u) memcpy(dst, src, n);
  dst[n] = '\0';
  return nul != NULL;
}

static void emit_error(int json_out, const char *cmd, const char *path, const char *msg) {
  if (json_out) {
    fputs("{\"ok\":false,\"command\":", stdout);
    json_str(stdout, cmd);
    if (path) {
      fputs(",\"path\":", stdout);
      json_str(stdout, path);
    }
    fputs(",\"error\":", stdout);
    json_str(stdout, msg ? msg : "unknown error");
    fputs("}\n", stdout);
  } else {
    fprintf(stderr, "euq-cli %s: error: %s\n", cmd, msg ? msg : "unknown error");
  }
}

// ---------------------------------------------------------------------------
// 1. `inspect` — Validate & Print Cartridge Header, Telemetry & Tensor TOC
// ---------------------------------------------------------------------------

static int cmd_inspect(int argc, char **argv) {
  const char *path = NULL;
  int json_out = 0, show_tensors = 0, allow_degraded = 0;

  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--json")) json_out = 1;
    else if (!strcmp(argv[i], "--tensors")) show_tensors = 1;
    else if (!strcmp(argv[i], "--allow-degraded")) allow_degraded = 1;
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      print_usage(stdout);
      return 0;
    } else if (argv[i][0] == '-') {
      char msg[128];
      snprintf(msg, sizeof msg, "unknown flag '%s'", argv[i]);
      emit_error(json_out, "inspect", path, msg);
      return 2;
    } else if (!path) {
      path = argv[i];
    } else {
      emit_error(json_out, "inspect", path, "unexpected extra argument");
      return 2;
    }
  }
  if (!path) {
    emit_error(json_out, "inspect", NULL, "usage: euq-cli inspect <file.eukc> [--json] [--tensors]");
    return 2;
  }

  uint32_t open_flags = EUQ_OPEN_DEFAULT;
  if (allow_degraded) open_flags |= EUQ_OPEN_ALLOW_DEGRADED;

  euq_file_t f;
  char err[256] = {0};
  if (euq_open(&f, path, open_flags, err, sizeof err) != 0) {
    emit_error(json_out, "inspect", path, err);
    return 1;
  }

  uint32_t fmt_counts[64];
  memset(fmt_counts, 0, sizeof fmt_counts);
  uint32_t n_bridge = 0u, n_hadamard = 0u, n_swizzle = 0u;
  for (uint32_t i = 0u; i < f.hdr.n_tensors; i++) {
    const euq_tensor_desc_t *d = &f.toc[i];
    if (d->fmt < 64u) fmt_counts[d->fmt]++;
    if (d->flags & EUQ_TFLAG_CROSS_MODAL_BRIDGE) n_bridge++;
    if (d->flags & EUQ_TFLAG_HADAMARD) n_hadamard++;
    if (d->flags & EUQ_TFLAG_WARP_SWIZZLE) n_swizzle++;
  }

  const euq_header_t *h = &f.hdr;
  char arch_safe[sizeof(h->arch) + 1u];
  char prof_safe[sizeof(h->profile) + 1u];
  int arch_ok = euq_copy_cstr_bounded(arch_safe, sizeof arch_safe, h->arch, sizeof h->arch);
  int prof_ok = euq_copy_cstr_bounded(prof_safe, sizeof prof_safe, h->profile, sizeof h->profile);
  if ((!arch_ok || !prof_ok) && !allow_degraded) {
    euq_close(&f);
    emit_error(json_out, "inspect", path, "eukc header arch/profile string is not NUL-terminated");
    return 1;
  }

  const euq_cartridge_quality_t *q = &h->quality;
  double ratio = (q->compression_ratio > 0.0f)
      ? (double)q->compression_ratio
      : ((h->file_bytes > 0ull && h->source_bytes > 0ull)
             ? ((double)h->source_bytes / (double)h->file_bytes)
             : 0.0);

  if (json_out) {
    fputs("{\"ok\":true,\"command\":\"inspect\",\"path\":", stdout);
    json_str(stdout, path);
    fprintf(stdout,
            ",\"magic\":\"EUKC\",\"version\":\"%u.%u\",\"header_bytes\":%u,"
            "\"header_crc32c\":\"0x%08x\",\"toc_crc32c\":\"0x%08x\","
            "\"domain\":",
            (unsigned)h->version_major, (unsigned)h->version_minor,
            h->header_bytes, h->header_crc32c, h->toc_crc32c);
    json_str(stdout, euq_domain_name(h->domain));
    fputs(",\"arch\":", stdout);
    json_str(stdout, arch_safe);
    fputs(",\"profile\":", stdout);
    json_str(stdout, prof_safe);
    fprintf(stdout,
            ",\"abi_mask\":%u,\"flags\":%u,\"n_tensors\":%u,"
            "\"n_bridge_tensors\":%u,\"n_hadamard_tensors\":%u,\"n_swizzled_tensors\":%u,"
            "\"file_bytes\":%llu,\"source_bytes\":%llu,\"arena_offset\":%llu,\"arena_bytes\":%llu,"
            "\"compression_ratio\":%.4f,\"avg_effective_bpw\":%.4f,\"verdict\":",
            h->abi_mask, h->flags, h->n_tensors, n_bridge, n_hadamard, n_swizzle,
            (unsigned long long)h->file_bytes, (unsigned long long)h->source_bytes,
            (unsigned long long)h->arena_offset, (unsigned long long)h->arena_bytes,
            safe_f(ratio), safe_f((double)q->avg_effective_bpw));
    json_str(stdout, euq_verdict_name(q->verdict_class));
    fprintf(stdout,
            ",\"quality\":{\"mean_sqnr_db\":%.3f,\"min_sqnr_db\":%.3f,"
            "\"mean_cosine\":%.6f,\"min_cosine\":%.6f,\"psnr_db\":%.3f,\"ssim\":%.5f,"
            "\"kl_div_mean\":%.6f,\"mask_iou\":%.5f,\"box_iou\":%.5f}",
            safe_f((double)q->mean_sqnr_db), safe_f((double)q->min_sqnr_db),
            safe_f((double)q->mean_cosine), safe_f((double)q->min_cosine),
            safe_f((double)q->psnr_db), safe_f((double)q->ssim),
            safe_f((double)q->kl_div_mean), safe_f((double)q->mask_iou), safe_f((double)q->box_iou));

    fputs(",\"formats\":{", stdout);
    int first_fmt = 1;
    for (uint32_t fi = 0u; fi < 64u; fi++) {
      if (fmt_counts[fi] > 0u) {
        if (!first_fmt) fputc(',', stdout);
        json_str(stdout, euq_fmt_name(fi));
        fprintf(stdout, ":%u", fmt_counts[fi]);
        first_fmt = 0;
      }
    }
    fputc('}', stdout);

    if (show_tensors) {
      fputs(",\"tensors\":[", stdout);
      for (uint32_t i = 0u; i < h->n_tensors; i++) {
        const euq_tensor_desc_t *d = &f.toc[i];
        if (i > 0u) fputc(',', stdout);
        fputs("{\"name\":", stdout);
        json_str(stdout, d->name);
        fputs(",\"fmt\":", stdout);
        json_str(stdout, euq_fmt_name(d->fmt));
        fprintf(stdout,
                ",\"shape\":[%llu,%llu],\"bytes\":%llu,\"bpw\":%.3f,"
                "\"sqnr_db\":%.2f,\"cosine\":%.6f,\"crc32c\":\"0x%08x\"}",
                (unsigned long long)d->shape[0], (unsigned long long)d->shape[1],
                (unsigned long long)d->byte_size, safe_f((double)d->quality.effective_bpw),
                safe_f((double)d->quality.sqnr_db), safe_f((double)d->quality.cosine_sim),
                d->data_crc32c);
      }
      fputc(']', stdout);
    }
    fputs("}\n", stdout);
  } else {
    printf("EUKC v%u.%u Cartridge: %s\n", (unsigned)h->version_major, (unsigned)h->version_minor, path);
    printf("  Domain / Arch   : %s / %s (profile=%s)\n",
           euq_domain_name(h->domain), arch_safe[0] ? arch_safe : "-", prof_safe[0] ? prof_safe : "-");
    printf("  Integrity       : header_crc32c=0x%08x toc_crc32c=0x%08x (16 KiB arena @ %llu)\n",
           h->header_crc32c, h->toc_crc32c, (unsigned long long)h->arena_offset);
    printf("  Size / Ratio    : %.2f MiB (source %.2f MiB, %.2fx compression, %.2f avg bpw)\n",
           (double)h->file_bytes / (1024.0 * 1024.0),
           (double)h->source_bytes / (1024.0 * 1024.0),
           safe_f(ratio), safe_f((double)q->avg_effective_bpw));
    printf("  Tensors         : %u total (%u bridge, %u Hadamard, %u swizzled)\n",
           h->n_tensors, n_bridge, n_hadamard, n_swizzle);
    printf("  Quality Gate    : %s | mean SQNR=%.2f dB (min %.2f dB) | mean cos=%.5f (min %.5f)\n",
           euq_verdict_name(q->verdict_class),
           safe_f((double)q->mean_sqnr_db), safe_f((double)q->min_sqnr_db),
           safe_f((double)q->mean_cosine), safe_f((double)q->min_cosine));
    printf("  Format Mix      :");
    for (uint32_t fi = 0u; fi < 64u; fi++) {
      if (fmt_counts[fi] > 0u) printf(" %s=%u", euq_fmt_name(fi), fmt_counts[fi]);
    }
    printf("\n");
    if (show_tensors) {
      printf("  Tensor TOC:\n");
      for (uint32_t i = 0u; i < h->n_tensors; i++) {
        const euq_tensor_desc_t *d = &f.toc[i];
        printf("    [%3u] %-44s %-12s %5llu x %-5llu  %8llu B  bpw=%4.2f  SQNR=%5.2f dB  cos=%.5f\n",
               i, d->name, euq_fmt_name(d->fmt),
               (unsigned long long)d->shape[0], (unsigned long long)d->shape[1],
               (unsigned long long)d->byte_size, safe_f((double)d->quality.effective_bpw),
               safe_f((double)d->quality.sqnr_db), safe_f((double)d->quality.cosine_sim));
      }
    }
  }

  euq_close(&f);
  return 0;
}

// ---------------------------------------------------------------------------
// 2. `verify` — Deep CRC32C, Structural Alignment, Plane & Quality Gate Check
// ---------------------------------------------------------------------------

static int is_llm_quant_fmt(uint32_t fmt) {
  return (fmt == EUQ_FMT_Q8_SPLIT || fmt == EUQ_FMT_H4_SWIZZLE ||
          fmt == EUQ_FMT_Q3H || fmt == EUQ_FMT_NF4_PRMT || fmt == EUQ_FMT_Q25H);
}

static int cmd_verify(int argc, char **argv) {
  const char *path = NULL;
  int json_out = 0, strict = 0;

  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--json")) json_out = 1;
    else if (!strcmp(argv[i], "--strict")) strict = 1;
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      print_usage(stdout);
      return 0;
    } else if (argv[i][0] == '-') {
      char msg[128];
      snprintf(msg, sizeof msg, "unknown flag '%s'", argv[i]);
      emit_error(json_out, "verify", path, msg);
      return 2;
    } else if (!path) {
      path = argv[i];
    } else {
      emit_error(json_out, "verify", path, "unexpected extra argument");
      return 2;
    }
  }
  if (!path) {
    emit_error(json_out, "verify", NULL, "usage: euq-cli verify <file.eukc> [--json] [--strict]");
    return 2;
  }

  double t0 = cli_now_ms();
  uint32_t open_flags = EUQ_OPEN_VERIFY_DATA_CRC | (strict ? EUQ_OPEN_STRICT_QUALITY : 0u);
  euq_file_t f;
  char err[256] = {0};
  if (euq_open(&f, path, open_flags, err, sizeof err) != 0) {
    emit_error(json_out, "verify", path, err);
    return 1;
  }
  if (!memchr(f.hdr.arch, '\0', sizeof f.hdr.arch) ||
      !memchr(f.hdr.profile, '\0', sizeof f.hdr.profile)) {
    euq_close(&f);
    emit_error(json_out, "verify", path, "eukc header arch/profile string is not NUL-terminated");
    return 1;
  }

  uint32_t verified_planes = 0u;
  uint32_t verified_views  = 0u;
  for (uint32_t i = 0u; i < f.hdr.n_tensors; i++) {
    const euq_tensor_desc_t *d = &f.toc[i];
    if (euq_find_tensor(&f, d->name) != d) {
      snprintf(err, sizeof err, "hash lookup mismatch on tensor %u (%s)", i, d->name);
      euq_close(&f);
      emit_error(json_out, "verify", path, err);
      return 1;
    }
    if (euq_verify_tensor_crc(&f, d) != 0) {
      snprintf(err, sizeof err, "tensor %u (%s) payload CRC32C mismatch", i, d->name);
      euq_close(&f);
      emit_error(json_out, "verify", path, err);
      return 1;
    }
    for (uint32_t p = 0u; p < EUQ_MAX_PLANES; p++) {
      if (d->plane_size[p] > 0u) {
        if (!euq_tensor_plane(&f, d, p)) {
          snprintf(err, sizeof err, "tensor %u (%s) plane %u OOB", i, d->name, p);
          euq_close(&f);
          emit_error(json_out, "verify", path, err);
          return 1;
        }
        verified_planes++;
      }
    }
    if (is_llm_quant_fmt(d->fmt) && d->ndim == 2u) {
      EuqLlmSpec sp;
      sp.fmt          = d->fmt;
      sp.flags        = d->flags;
      sp.group_size   = d->group_size;
      sp.hadamard_blk = d->hadamard_blk;
      sp.rht_seed     = d->rht_seed;
      sp.codebook_id  = d->aux_param0;
      EuqLlmLayout lay;
      if (euq_llm_mat_layout(&sp, d->shape[0], d->shape[1], &lay) != 0 ||
          d->byte_size < lay.total_bytes) {
        snprintf(err, sizeof err, "tensor %u (%s) invalid LLM split-plane geometry", i, d->name);
        euq_close(&f);
        emit_error(json_out, "verify", path, err);
        return 1;
      }
      for (uint32_t p = 0u; p < lay.n_planes; p++) {
        if (d->plane_size[p] != lay.plane_bytes[p]) {
          snprintf(err, sizeof err, "tensor %u (%s) plane %u byte-size mismatch (%llu != %llu)",
                   i, d->name, p, (unsigned long long)d->plane_size[p],
                   (unsigned long long)lay.plane_bytes[p]);
          euq_close(&f);
          emit_error(json_out, "verify", path, err);
          return 1;
        }
      }
      verified_views++;
    }
  }

  double ms = cli_now_ms() - t0;
  if (json_out) {
    fputs("{\"ok\":true,\"command\":\"verify\",\"path\":", stdout);
    json_str(stdout, path);
    fprintf(stdout, ",\"domain\":");
    json_str(stdout, euq_domain_name(f.hdr.domain));
    fputs(",\"verdict\":", stdout);
    json_str(stdout, euq_verdict_name(f.hdr.quality.verdict_class));
    fprintf(stdout,
            ",\"n_tensors\":%u,\"verified_planes\":%u,\"verified_views\":%u,"
            "\"file_bytes\":%llu,\"header_crc32c\":\"0x%08x\",\"toc_crc32c\":\"0x%08x\","
            "\"verify_ms\":%.2f}\n",
            f.hdr.n_tensors, verified_planes, verified_views,
            (unsigned long long)f.hdr.file_bytes, f.hdr.header_crc32c, f.hdr.toc_crc32c, ms);
  } else {
    printf("PASS verify %s: %u tensors, %u planes, %u LLM split-plane views verified (CRC32C + bounds + %s) in %.2f ms\n",
           path, f.hdr.n_tensors, verified_planes, verified_views,
           euq_verdict_name(f.hdr.quality.verdict_class), ms);
  }
  euq_close(&f);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    print_usage(stdout);
    return 0;
  }
  const char *sub = argv[1];
  if (!strcmp(sub, "--help") || !strcmp(sub, "-h") || !strcmp(sub, "help")) {
    print_usage(stdout);
    return 0;
  }
  if (!strcmp(sub, "--version") || !strcmp(sub, "-V") || !strcmp(sub, "version")) {
    printf("euq-cli %s (EUKC v%u.%u)\n", EUQ_CLI_VERSION, EUQ_VERSION_MAJOR, EUQ_VERSION_MINOR);
    return 0;
  }
  if (!strcmp(sub, "inspect")) return cmd_inspect(argc - 2, argv + 2);
  if (!strcmp(sub, "verify"))  return cmd_verify(argc - 2, argv + 2);

  fprintf(stderr, "euq-cli: unknown subcommand '%s' (run `euq-cli --help`)\n", sub);
  return 2;
}
