#!/usr/bin/env python3
"""1-Command HuggingFace Exporter for `eureka-quant` (EUQ v2.1 Research Preview).

Converts HuggingFace raw-BF16 causal LMs / VLMs (dense or MoE) using the
compiled zero-dependency C11 `libeuq_imix` engine into two export tiers:

  1. Tier 1 — NVFP4 & 4.25-bpw Exports (`--tier p4p`):
     - `--format nvfp4-stock` (default): Canonical `compressed-tensors` NVFP4
       (`format: "nvfp4-pack-quantized"`, `quant_method: "compressed-tensors"`)
       sharded safetensors (`weight_packed` uint8 E2M1, `weight_scale` float8_e4m3fn,
       `weight_global_scale` float32 reciprocal `1 / global_scale`), shared
       fusion-group global scales across QKV (`q_proj,k_proj,v_proj`) and MLP /
       MoE (`gate_proj,up_proj`), graph-safe RMSNorm folding matching
       `bench_bf16_models.py:euq_nvfp4_stock`, canonical
       `config.json["quantization_config"]`, `euq_manifest.json`, and `README.md`.
       - Default W4A16 (`input_activations: None`): live-verified in unmodified
         `vLLM 0.15.0` Marlin FP4 MoE on `OLMoE-1B-7B` (`OlmoeForCausalLM`).
       - `--w4a4`: `strategy: "tensor_group"`, `dynamic: "local"`, `group_size: 16`
         plus calibrated static `<layer>.input_global_scale` tensors (schema-
         validated against `compressed-tensors 0.13.0` + `vLLM 0.15.0`; native
         Blackwell serving throughput unmeasured).
     - `--format nvfp4-plus --rotation hadamard16`: Research EUQ-NVFP4+ W4A16
       export (`iMix` diagonal channel scaling + `Block-FWHT-16` + UE4M3FN tick
       search + `iMix-CD`) storing per-layer `euq_chan_scale` for Hadamard-enabled
       runtimes (`--w4a4` is disabled for rotated export until transformed
       activation calibration is wired).
     - `--format eukc-lm4`: Experimental `.eukc v1` split-plane archive (`EUQ-iMix-LM4`,
       `4.25 bpw`) + companion `exempt_bf16.safetensors`.

  2. Tier 2 — Hybrid 12 GB-Class Archive (`--tier 12gb`):
     - Experimental sensitivity-aware `.eukc v1` archive (`EUQ-4` [`EUQ-iMix-LM4`,
       `4.25 bpw`] on attention/dense layers + `EUQ-3` [`EUQ-iMix-Q3H`,
       `3.25 bpw`] on fused and unfused MoE experts) + companion
       `exempt_bf16.safetensors` preserving 100% of exempt BF16 parameters +
       reversible `euq_manifest.json` tensor map + `config.json` + tokenizer/
       processor files + `README.md`.

Supports optional `--push-to-hub <org/repo> [--private]` (disabled by default).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euq_graph

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


# ============================================================================
# C11 `libeuq_imix` ctypes Bindings (NVFP4 + Batch + `.eukc v1` Writer)
# ============================================================================

EUQ_NVFP4_STOCK_RTN = 0
EUQ_NVFP4_FOUR_OVER_SIX = 1
EUQ_NVFP4_EUQ_PLUS = 2

EUQ_BATCH_EUQ_NVFP4_PLUS = 2
EUQ_BATCH_EUQ_NVFP4_STOCK = 7

EUQ_FMT_Q3H = 21
EUQ_FMT_NF4_PRMT = 22
EUQ_CB_LM4 = 2
EUQ_CB_LM3 = 5
EUQ_TFLAG_HADAMARD = 1 << 0
EUQ_TFLAG_WARP_SWIZZLE = 1 << 1
EUQ_TFLAG_SPLIT_PLANE = 1 << 9
EUQ_LLM_RHT_SEED = 0x51A7F00D


class EuqNvfp4Opts(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("hadamard_blk", ctypes.c_uint32),
        ("rht_seed", ctypes.c_uint32),
        ("w4a4_mode", ctypes.c_int),
        ("alpha_override", ctypes.c_float),
        ("s_min", ctypes.c_float),
        ("s_max", ctypes.c_float),
        ("cd_iters", ctypes.c_int),
        ("u_ridge", ctypes.c_float),
        ("global_scale_override", ctypes.c_float),
        ("orig_k", ctypes.c_uint64),
    ]


class EuqNvfp4Matrix(ctypes.Structure):
    _fields_ = [
        ("N", ctypes.c_uint64),
        ("K", ctypes.c_uint64),
        ("mode", ctypes.c_uint32),
        ("hadamard_blk", ctypes.c_uint32),
        ("rht_seed", ctypes.c_uint32),
        ("global_scale", ctypes.c_float),
        ("chosen_alpha", ctypes.c_float),
        ("effective_bpw", ctypes.c_double),
        ("qs", ctypes.POINTER(ctypes.c_uint8)),
        ("scales", ctypes.POINTER(ctypes.c_uint8)),
        ("chan_scale", ctypes.POINTER(ctypes.c_float)),
    ]


class EuqBatchOpts(ctypes.Structure):
    _fields_ = [
        ("codec", ctypes.c_int),
        ("hadamard_blk", ctypes.c_uint32),
        ("rht_seed", ctypes.c_uint32),
        ("w4a4_mode", ctypes.c_int),
        ("return_rotated", ctypes.c_int),
        ("alpha_override", ctypes.c_float),
        ("s_min", ctypes.c_float),
        ("s_max", ctypes.c_float),
        ("cd_iters", ctypes.c_int),
        ("u_ridge", ctypes.c_float),
        ("n_threads", ctypes.c_int),
        ("global_scale_override", ctypes.c_float),
    ]


class EuqBatchResult(ctypes.Structure):
    _fields_ = [
        ("padded_k", ctypes.c_uint64),
        ("hadamard_blk", ctypes.c_uint32),
        ("rht_seed", ctypes.c_uint32),
        ("global_scale", ctypes.c_float),
        ("chosen_alpha", ctypes.c_float),
        ("effective_bpw", ctypes.c_double),
        ("weighted_sqnr_db", ctypes.c_double),
        ("unweighted_sqnr_db", ctypes.c_double),
    ]


class EuqLlmSpec(ctypes.Structure):
    _fields_ = [
        ("fmt", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("hadamard_blk", ctypes.c_uint32),
        ("rht_seed", ctypes.c_uint32),
        ("codebook_id", ctypes.c_uint32),
    ]


class EuqLlmLayout(ctypes.Structure):
    _fields_ = [
        ("plane_off", ctypes.c_uint64 * 3),
        ("plane_bytes", ctypes.c_uint64 * 3),
        ("n_planes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("total_bytes", ctypes.c_uint64),
        ("effective_bpw", ctypes.c_double),
    ]


class EuqImixOpts(ctypes.Structure):
    _fields_ = [
        ("alpha_override", ctypes.c_float),
        ("s_min", ctypes.c_float),
        ("s_max", ctypes.c_float),
        ("cd_iters", ctypes.c_int),
        ("w4a4_mode", ctypes.c_int),
        ("u_ridge", ctypes.c_float),
    ]


class EuqImixStats(ctypes.Structure):
    _fields_ = [
        ("chosen_alpha", ctypes.c_float),
        ("effective_bpw", ctypes.c_double),
        ("weighted_sqnr_db", ctypes.c_double),
        ("unweighted_sqnr_db", ctypes.c_double),
        ("weighted_mse", ctypes.c_double),
        ("unweighted_cosine", ctypes.c_double),
        ("weighted_cosine", ctypes.c_double),
        ("rms_rel_err", ctypes.c_double),
    ]


class EuqConvertLib:
    def __init__(self, lib_path: str):
        self.path = lib_path
        lib = ctypes.CDLL(lib_path)
        self.lib = lib

        lib.euq_e4m3fn_u_to_f32.argtypes = [ctypes.c_uint8]
        lib.euq_e4m3fn_u_to_f32.restype = ctypes.c_float

        lib.euq_imix_fill_rht_signs.argtypes = [
            ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
        ]
        lib.euq_imix_fill_rht_signs.restype = ctypes.c_int

        lib.euq_imix_fill_wht_matrix.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        lib.euq_imix_fill_wht_matrix.restype = ctypes.c_int

        lib.euq_batch_opts_default.argtypes = [ctypes.c_int, ctypes.POINTER(EuqBatchOpts)]
        lib.euq_batch_opts_default.restype = None

        lib.euq_batch_padded_k.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64]
        lib.euq_batch_padded_k.restype = ctypes.c_uint64

        lib.euq_imix_batch_quant_dequant.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(EuqBatchOpts),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(EuqBatchResult),
        ]
        lib.euq_imix_batch_quant_dequant.restype = ctypes.c_int

        lib.euq_nvfp4_opts_default.argtypes = [ctypes.c_int, ctypes.POINTER(EuqNvfp4Opts)]
        lib.euq_nvfp4_opts_default.restype = None

        lib.euq_nvfp4_quantize.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(EuqNvfp4Opts),
            ctypes.POINTER(EuqNvfp4Matrix),
        ]
        lib.euq_nvfp4_quantize.restype = ctypes.c_int

        lib.euq_nvfp4_dequant.argtypes = [ctypes.POINTER(EuqNvfp4Matrix), ctypes.POINTER(ctypes.c_float)]
        lib.euq_nvfp4_dequant.restype = ctypes.c_int

        lib.euq_nvfp4_free.argtypes = [ctypes.POINTER(EuqNvfp4Matrix)]
        lib.euq_nvfp4_free.restype = None

        lib.euq_llm_mat_layout.argtypes = [
            ctypes.POINTER(EuqLlmSpec), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(EuqLlmLayout),
        ]
        lib.euq_llm_mat_layout.restype = ctypes.c_int

        lib.euq_imix_opts_default.argtypes = [ctypes.POINTER(EuqImixOpts)]
        lib.euq_imix_opts_default.restype = None

        lib.euq_imix_pack_llm_matrix.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(EuqLlmSpec),
            ctypes.POINTER(EuqImixOpts), ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(EuqImixStats),
        ]
        lib.euq_imix_pack_llm_matrix.restype = ctypes.c_int

        lib.euq_llm_eukc_begin.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p
        ]
        lib.euq_llm_eukc_begin.restype = ctypes.c_void_p

        lib.euq_llm_eukc_add_tensor.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(EuqLlmSpec), ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ]
        lib.euq_llm_eukc_add_tensor.restype = ctypes.c_int

        lib.euq_llm_eukc_finalize.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.euq_llm_eukc_finalize.restype = ctypes.c_int

        lib.euq_llm_eukc_free.argtypes = [ctypes.c_void_p]
        lib.euq_llm_eukc_free.restype = None

    def rht_signs(self, k: int, seed: int = EUQ_LLM_RHT_SEED) -> np.ndarray:
        arr = np.empty(k, dtype=np.float32)
        rc = self.lib.euq_imix_fill_rht_signs(
            ctypes.c_uint64(k), ctypes.c_uint32(seed),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"euq_imix_fill_rht_signs failed (k={k})")
        return arr

    def wht_matrix(self, b: int) -> np.ndarray:
        arr = np.empty((b, b), dtype=np.float32)
        rc = self.lib.euq_imix_fill_wht_matrix(
            ctypes.c_uint32(b), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"euq_imix_fill_wht_matrix failed (b={b})")
        return arr

    def batch_quant_dequant(
        self,
        w_f32: np.ndarray,
        act_rms: np.ndarray | None,
        codec: int,
        *,
        hadamard_blk: int = 0,
        w4a4_mode: int = 0,
        return_rotated: int = 0,
        cd_iters: int = -1,
        u_ridge: float = 0.05,
        n_threads: int = 0,
        alpha_override: float = -1.0,
        global_scale_override: float = 0.0,
    ):
        w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
        n, k = w_c.shape
        opts = EuqBatchOpts()
        self.lib.euq_batch_opts_default(codec, ctypes.byref(opts))
        if hadamard_blk > 0:
            opts.hadamard_blk = hadamard_blk
        opts.w4a4_mode = int(w4a4_mode)
        opts.return_rotated = int(return_rotated)
        opts.alpha_override = float(alpha_override)
        if cd_iters >= 0:
            opts.cd_iters = int(cd_iters)
        opts.u_ridge = float(u_ridge)
        opts.n_threads = int(n_threads)
        opts.global_scale_override = float(global_scale_override)

        k_pad = int(self.lib.euq_batch_padded_k(codec, opts.hadamard_blk, k))
        out_cols = k_pad if return_rotated else k
        w_out = np.empty((n, out_cols), dtype=np.float32)
        s_out = np.empty(out_cols, dtype=np.float32)
        res = EuqBatchResult()
        rms_ptr = None
        rms_c = None
        if act_rms is not None:
            rms_c = np.ascontiguousarray(act_rms, dtype=np.float32)
            rms_ptr = rms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = self.lib.euq_imix_batch_quant_dequant(
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(n), ctypes.c_uint64(k),
            rms_ptr, ctypes.byref(opts),
            w_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"euq_imix_batch_quant_dequant failed for ({n},{k})")
        return w_out, s_out, res

    def pack_nvfp4(
        self,
        w_f32: np.ndarray,
        act_rms: np.ndarray | None,
        *,
        hadamard_blk: int = 0,
        w4a4_mode: int = 0,
        cd_iters: int = 2,
        alpha_override: float = -1.0,
        u_ridge: float = 0.05,
        global_scale_override: float = 0.0,
        keep_dq_ref: bool = True,
    ) -> dict:
        w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
        n, k = w_c.shape
        align = max(16, hadamard_blk)
        k_pad = ((k + align - 1) // align) * align
        if k_pad != k:
            w_pad = np.zeros((n, k_pad), dtype=np.float32)
            w_pad[:, :k] = w_c
            w_c = w_pad
        rms_ptr = None
        rms_pad = None
        if act_rms is not None:
            rms_pad = np.zeros(k_pad, dtype=np.float32)
            rms_pad[:k] = np.ascontiguousarray(act_rms, dtype=np.float32)
            rms_ptr = rms_pad.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        opts = EuqNvfp4Opts()
        self.lib.euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, ctypes.byref(opts))
        opts.hadamard_blk = int(hadamard_blk)
        opts.rht_seed = EUQ_LLM_RHT_SEED
        opts.w4a4_mode = int(w4a4_mode)
        opts.alpha_override = float(alpha_override)
        opts.s_min = 0.25
        opts.s_max = 16.0
        opts.cd_iters = int(cd_iters if hadamard_blk > 0 else 0)
        opts.u_ridge = float(u_ridge)
        opts.global_scale_override = float(global_scale_override)
        opts.orig_k = int(k)

        mat = EuqNvfp4Matrix()
        rc = self.lib.euq_nvfp4_quantize(
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(n),
            ctypes.c_uint64(k_pad),
            rms_ptr,
            ctypes.byref(opts),
            ctypes.byref(mat),
        )
        if rc != 0:
            raise RuntimeError(f"euq_nvfp4_quantize failed for shape=({n},{k_pad})")

        try:
            qs = np.ctypeslib.as_array(mat.qs, shape=(n, k_pad // 2)).copy()
            scales_u8 = np.ctypeslib.as_array(mat.scales, shape=(n, k_pad // 16)).copy()
            chan_scale = np.ctypeslib.as_array(mat.chan_scale, shape=(k_pad,)).copy()
            gs = float(mat.global_scale)
            alpha = float(mat.chosen_alpha)
            eff_bpw = float(mat.effective_bpw) * (float(k_pad) / float(k))

            dq = np.empty((n, k_pad), dtype=np.float32)
            rc_dq = self.lib.euq_nvfp4_dequant(
                ctypes.byref(mat), dq.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            if rc_dq != 0:
                raise RuntimeError("euq_nvfp4_dequant failed")
        finally:
            self.lib.euq_nvfp4_free(ctypes.byref(mat))

        w_orig = w_c[:, :k].astype(np.float64)
        w_hat = dq[:, :k].astype(np.float64)
        diff = w_orig - w_hat
        u_sig = float(np.sum(w_orig ** 2))
        u_err = float(np.sum(diff ** 2))
        if act_rms is not None:
            d = act_rms.astype(np.float64) ** 2
            w_sig = float(np.sum((w_orig ** 2) * d[None, :]))
            w_err = float(np.sum((diff ** 2) * d[None, :]))
        else:
            w_sig, w_err = u_sig, u_err
        sqnr_db = 10.0 * math.log10((w_sig + 1e-30) / max(w_err, 1e-30)) if w_err > 1e-30 else 99.0

        # compressed-tensors / vLLM convention stores weight_global_scale = 1 / global_scale
        ct_global_scale = (1.0 / gs) if gs > 1e-30 else 1.0
        return {
            "qs": qs,
            "scales_u8": scales_u8,
            "global_scale_mul": gs,
            "weight_global_scale": np.array([ct_global_scale], dtype=np.float32),
            "chan_scale": chan_scale[:k],
            "chan_scale_pad": chan_scale,
            "chosen_alpha": alpha,
            "effective_bpw": eff_bpw,
            "weighted_sqnr_db": sqnr_db,
            "u_sig": u_sig,
            "u_err": u_err,
            "w_sig": w_sig,
            "w_err": w_err,
            "n": n,
            "k": k,
            "k_pad": k_pad,
            "dq_ref": dq[:, :k].copy() if keep_dq_ref else None,
        }

    def pack_eukc_llm(
        self,
        w_f32: np.ndarray,
        act_rms: np.ndarray | None,
        *,
        is_q3h: bool = False,
        cd_iters: int = 2,
        u_ridge: float = 0.05,
    ) -> dict:
        w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
        n, k = w_c.shape
        k_pad = ((k + 63) // 64) * 64
        if k_pad != k:
            w_pad = np.zeros((n, k_pad), dtype=np.float32)
            w_pad[:, :k] = w_c
            w_c = w_pad
        rms_ptr = None
        rms_pad = None
        if act_rms is not None:
            rms_pad = np.zeros(k_pad, dtype=np.float32)
            rms_pad[:k] = np.ascontiguousarray(act_rms, dtype=np.float32)
            rms_ptr = rms_pad.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        spec = EuqLlmSpec()
        spec.fmt = EUQ_FMT_Q3H if is_q3h else EUQ_FMT_NF4_PRMT
        spec.flags = EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE
        spec.group_size = 64
        spec.hadamard_blk = 64
        spec.rht_seed = EUQ_LLM_RHT_SEED
        spec.codebook_id = EUQ_CB_LM3 if is_q3h else EUQ_CB_LM4

        lay = EuqLlmLayout()
        if self.lib.euq_llm_mat_layout(ctypes.byref(spec), n, k_pad, ctypes.byref(lay)) != 0:
            raise RuntimeError(f"euq_llm_mat_layout failed for ({n},{k_pad})")

        opts = EuqImixOpts()
        self.lib.euq_imix_opts_default(ctypes.byref(opts))
        opts.s_min = 0.25
        opts.s_max = 16.0
        opts.cd_iters = int(cd_iters if act_rms is not None else 0)
        opts.u_ridge = float(u_ridge)
        if act_rms is None:
            opts.alpha_override = 0.0

        dst = np.empty(int(lay.total_bytes), dtype=np.uint8)
        chan_scale = np.ones(k_pad, dtype=np.float32)
        stats = EuqImixStats()
        rc = self.lib.euq_imix_pack_llm_matrix(
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(n),
            ctypes.c_uint64(k_pad),
            rms_ptr,
            ctypes.byref(spec),
            ctypes.byref(opts),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(dst.size),
            chan_scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"euq_imix_pack_llm_matrix failed for ({n},{k_pad})")

        return {
            "spec": spec,
            "packed": dst,
            "chan_scale": chan_scale[:k],
            "chosen_alpha": float(stats.chosen_alpha),
            "effective_bpw": float(stats.effective_bpw) * (float(k_pad) / float(k)),
            "weighted_sqnr_db": float(stats.weighted_sqnr_db),
            "unweighted_sqnr_db": float(stats.unweighted_sqnr_db),
            "unweighted_cosine": float(stats.unweighted_cosine),
            "weighted_cosine": float(stats.weighted_cosine),
            "rms_rel_err": float(stats.rms_rel_err),
            "n": n,
            "k": k,
            "k_pad": k_pad,
        }


# ============================================================================
# Helpers: Library Resolution, Target Discovery, Calibration, Verification
# ============================================================================

EXCLUDE_PATH_SUBSTRS = (
    "vision", "visual", "audio", "image", "multimodal", "merger",
    "embed", "lm_head", "norm", "per_layer", ".ple.", "router",
    "hyper_connection",
)


def is_quant_linear(name: str) -> bool:
    if ".layers." not in name:
        return False
    low = name.lower()
    if low.startswith("mtp.") or ".mtp." in low:
        return False
    if any(b in low for b in EXCLUDE_PATH_SUBSTRS):
        return False
    leaf = name.rsplit(".", 1)[-1]
    return leaf not in ("gate", "router", "shared_expert_gate", "in_proj_a", "in_proj_b")


def is_quant_fused_experts(name: str, mod: nn.Module) -> bool:
    if ".layers." not in name:
        return False
    low = name.lower()
    if low.startswith("mtp.") or ".mtp." in low:
        return False
    if any(b in low for b in EXCLUDE_PATH_SUBSTRS):
        return False
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    return (
        isinstance(gu, nn.Parameter) and gu.ndim == 3
        and isinstance(dn, nn.Parameter) and dn.ndim == 3
        and hasattr(mod, "act_fn") and hasattr(mod, "num_experts")
    )


def resolve_model_dir_for_loading(model_arg: str) -> tuple[str, str | None]:
    """If a local directory has sharded model-00001-of-*.safetensors without an index JSON,
    create a zero-copy symlink dir in /tmp with a synthesized model.safetensors.index.json."""
    if not os.path.isdir(model_arg):
        return model_arg, None
    if os.path.isfile(os.path.join(model_arg, "model.safetensors")) or \
       os.path.isfile(os.path.join(model_arg, "model.safetensors.index.json")) or \
       os.path.isfile(os.path.join(model_arg, "pytorch_model.bin")):
        return model_arg, None
    shards = sorted(glob.glob(os.path.join(model_arg, "model-*-of-*.safetensors")))
    if not shards:
        return model_arg, None
    from safetensors import safe_open
    tmp_dir = tempfile.mkdtemp(prefix="euq_convert_idx_")
    for entry in os.listdir(model_arg):
        os.symlink(os.path.join(model_arg, entry), os.path.join(tmp_dir, entry))
    weight_map = {}
    total_size = 0
    for sp in shards:
        bn = os.path.basename(sp)
        total_size += os.path.getsize(sp)
        with safe_open(sp, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                weight_map[k] = bn
    with open(os.path.join(tmp_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, f, indent=2)
    return tmp_dir, tmp_dir


def resolve_or_build_lib(lib_arg: str | None) -> str:
    if lib_arg and os.path.isfile(lib_arg):
        return lib_arg
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(tempfile.gettempdir()) / "euq-convert-lib"
    ext = "dll" if sys.platform == "win32" else ("dylib" if sys.platform == "darwin" else "so")
    lib_path = out_dir / f"libeuq_imix.{ext}"
    subprocess.run(["make", "-C", str(repo_root), f"OUT={out_dir}", "lib-imix"], check=True)
    return str(lib_path)


def dequant_nvfp4_from_disk_tensors(
    euq: EuqConvertLib,
    t_packed: torch.Tensor,
    t_scale: torch.Tensor,
    t_gscale: torch.Tensor,
    k_orig: int,
    *,
    hblk: int = 0,
    t_chan_scale: torch.Tensor | None = None,
) -> np.ndarray:
    """Independently unpacks reloaded compressed-tensors NVFP4 (uint8 + float8_e4m3fn
    + float32 1/gs, plus optional Block-FWHT-16 & euq_chan_scale) back to FP32."""
    e2m1 = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    qs = t_packed.detach().cpu().numpy().astype(np.uint8)
    n, half_k = qs.shape
    k_pad = half_k * 2
    lo = qs & 0x0F
    hi = (qs >> 4) & 0x0F
    vals = np.empty((n, k_pad), dtype=np.float32)
    vals[:, 0::2] = e2m1[lo]
    vals[:, 1::2] = e2m1[hi]
    sc_f32 = t_scale.detach().to(torch.float32).cpu().numpy()
    gs_inv = float(t_gscale.detach().cpu().reshape(-1)[0].item())
    gs_mul = (1.0 / gs_inv) if gs_inv > 1e-30 else 0.0
    sc_exp = np.repeat(sc_f32 * gs_mul, 16, axis=1)
    recon = vals * sc_exp

    if hblk > 0:
        wht = euq.wht_matrix(hblk)
        signs = euq.rht_signs(k_pad, EUQ_LLM_RHT_SEED)
        recon = (recon.reshape(n, k_pad // hblk, hblk) @ wht).reshape(n, k_pad)
        recon = recon * signs[None, :]
    if t_chan_scale is not None:
        cs = t_chan_scale.detach().to(torch.float32).cpu().numpy()
        recon[:, :k_orig] = recon[:, :k_orig] / cs[None, :k_orig]
    return recon[:, :k_orig]


def tensor_meta_sha256(name: str, t: torch.Tensor) -> str:
    """SHA-256 digest binding tensor name, shape, dtype, AND exact raw bytes
    (catches silent reshapes such as 16x16 -> 8x32 with identical payload bytes!)."""
    h = hashlib.sha256()
    h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode("utf-8"))
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    h.update(raw)
    return h.hexdigest()


def iter_safetensors_shards(out_dir: str):
    """Yields (shard_filename, state_dict) one shard at a time for O(1)-RAM verification."""
    idx_path = os.path.join(out_dir, "model.safetensors.index.json")
    single_path = os.path.join(out_dir, "model.safetensors")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        expected_map = dict(idx["weight_map"])
        shard_files = sorted(set(expected_map.values()))
        seen: set[str] = set()
        for sf in shard_files:
            sd = st_load_file(os.path.join(out_dir, sf), device="cpu")
            for k in sd:
                if expected_map.get(k) != sf:
                    raise RuntimeError(f"Index-vs-shard mismatch: key {k} in {sf}, index expects {expected_map.get(k)}")
            seen.update(sd.keys())
            yield sf, sd
            del sd
            gc.collect()
        if seen != set(expected_map.keys()):
            missing = sorted(set(expected_map.keys()) - seen)
            raise RuntimeError(f"Index keys missing from shards: {missing[:8]}")
    elif os.path.isfile(single_path):
        sd = st_load_file(single_path, device="cpu")
        yield "model.safetensors", sd
        del sd
        gc.collect()
    else:
        raise RuntimeError(f"No model.safetensors or model.safetensors.index.json found in {out_dir}")


def collect_imatrix_from_text(
    model: nn.Module,
    tokenizer,
    calib_txt: str,
    linears: list,
    fused_experts: list,
    device: torch.device,
    n_seqs: int,
    seq_len: int,
    prefix_ids: list[int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Collects per-channel RMS `sqrt(E[x_j^2])` AND exact per-channel `max_t |x_{t,j}|`
    (so folded input amax `max_j(chan_amax_j / s_j)` is exact without a 2nd forward pass!)."""
    with open(calib_txt, "r", encoding="utf-8") as f:
        text = f.read()
    char_budget = max(n_seqs * seq_len * 8, 512_000)
    ids = tokenizer.encode(text[:char_budget], add_special_tokens=False)
    while len(ids) < n_seqs * seq_len and char_budget < len(text):
        char_budget = min(len(text), char_budget * 2)
        ids = tokenizer.encode(text[:char_budget], add_special_tokens=False)
    n_avail = min(n_seqs, len(ids) // seq_len)
    if n_avail < 1:
        raise RuntimeError(f"Insufficient tokens in {calib_txt}: got {len(ids)}, need >= {seq_len}")

    lin_ss_dev: dict[str, torch.Tensor] = {}
    lin_camax_dev: dict[str, torch.Tensor] = {}
    lin_ss: dict[str, torch.Tensor] = {}
    lin_camax: dict[str, np.ndarray] = {}
    lin_cnt: dict[str, int] = {}
    hooks = []

    def make_lin_hook(name: str):
        def hook(_m, inputs):
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            x2 = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
            ss = x2.square().sum(dim=0)
            cm = x2.abs().amax(dim=0)
            lin_ss_dev[name] = ss if name not in lin_ss_dev else (lin_ss_dev[name] + ss)
            lin_camax_dev[name] = cm if name not in lin_camax_dev else torch.maximum(lin_camax_dev[name], cm)
            lin_cnt[name] = lin_cnt.get(name, 0) + int(x2.shape[0])
        return hook

    for name, mod in linears:
        hooks.append(mod.register_forward_pre_hook(make_lin_hook(name)))

    exp_gu_dev, exp_dn_dev = {}, {}
    exp_gu_amax_dev, exp_dn_amax_dev = {}, {}
    exp_gu_ss, exp_dn_ss = {}, {}
    exp_gu_amax, exp_dn_amax = {}, {}
    exp_cnt = {}

    def make_exp_hook(name: str, mod: nn.Module):
        n_exp = int(mod.num_experts)
        k_gu, k_dn = int(mod.gate_up_proj.shape[-1]), int(mod.down_proj.shape[-1])
        exp_gu_ss[name] = torch.zeros((n_exp, k_gu), dtype=torch.float64)
        exp_dn_ss[name] = torch.zeros((n_exp, k_dn), dtype=torch.float64)
        exp_gu_amax[name] = np.zeros((n_exp, k_gu), dtype=np.float32)
        exp_dn_amax[name] = np.zeros((n_exp, k_dn), dtype=np.float32)
        exp_cnt[name] = torch.zeros(n_exp, dtype=torch.int64)

        def hook(m_self, inputs):
            hidden_states, top_k_index = inputs[0], inputs[1]
            if top_k_index.is_floating_point() and len(inputs) >= 3 and not inputs[2].is_floating_point():
                top_k_index = inputs[2]
            dev_e = hidden_states.device
            if name not in exp_gu_dev:
                exp_gu_dev[name] = torch.zeros((n_exp, k_gu), device=dev_e, dtype=torch.float32)
                exp_dn_dev[name] = torch.zeros((n_exp, k_dn), device=dev_e, dtype=torch.float32)
                exp_gu_amax_dev[name] = torch.zeros((n_exp, k_gu), device=dev_e, dtype=torch.float32)
                exp_dn_amax_dev[name] = torch.zeros((n_exp, k_dn), device=dev_e, dtype=torch.float32)
            with torch.no_grad():
                mask = F.one_hot(top_k_index.long(), num_classes=n_exp + 1).permute(2, 1, 0)
                cnt = mask[:n_exp].sum(dim=(-1, -2)).cpu().to(torch.int64)
                exp_cnt[name] += cnt
                hits = (cnt > 0).nonzero(as_tuple=False).flatten().tolist()
                gu_w = m_self.gate_up_proj
                for e in hits:
                    _, tok_idx = torch.where(mask[e])
                    xs = hidden_states[tok_idx]
                    xs_f = xs.to(torch.float32)
                    exp_gu_dev[name][e] += xs_f.square().sum(dim=0)
                    exp_gu_amax_dev[name][e] = torch.maximum(exp_gu_amax_dev[name][e], xs_f.abs().amax(dim=0))
                    w_e = gu_w[e] if gu_w.device == xs.device else gu_w[e].to(xs.device)
                    g, u = F.linear(xs, w_e).chunk(2, dim=-1)
                    act = (m_self.act_fn(g) * u).to(torch.float32)
                    exp_dn_dev[name][e] += act.square().sum(dim=0)
                    exp_dn_amax_dev[name][e] = torch.maximum(exp_dn_amax_dev[name][e], act.abs().amax(dim=0))
        return hook

    for name, mod in fused_experts:
        hooks.append(mod.register_forward_pre_hook(make_exp_hook(name, mod)))

    t0 = time.time()
    pref = list(prefix_ids) if prefix_ids else []
    try:
        inp_dev = model.get_input_embeddings().weight.device
    except Exception:
        inp_dev = device
    if inp_dev.type == "meta":
        inp_dev = device
    model.eval()
    with torch.inference_mode():
        for i in range(n_avail):
            chunk = pref + ids[i * seq_len : (i + 1) * seq_len]
            inp = torch.tensor([chunk], dtype=torch.long, device=inp_dev)
            model(input_ids=inp, use_cache=False)
            for name, t_dev in lin_ss_dev.items():
                tc = t_dev.detach().cpu().to(torch.float64).clone()
                lin_ss[name] = tc if name not in lin_ss else (lin_ss[name] + tc)
                t_dev.zero_()
            for name, cm_dev in lin_camax_dev.items():
                # CRITICAL: .copy() prevents CPU zero-copy aliasing with cm_dev.zero_()!
                cm_np = cm_dev.detach().cpu().numpy().copy()
                lin_camax[name] = cm_np if name not in lin_camax else np.maximum(lin_camax[name], cm_np)
                cm_dev.zero_()
            for name in exp_gu_dev:
                exp_gu_ss[name] += exp_gu_dev[name].detach().cpu().to(torch.float64)
                exp_gu_dev[name].zero_()
                exp_dn_ss[name] += exp_dn_dev[name].detach().cpu().to(torch.float64)
                exp_dn_dev[name].zero_()
                exp_gu_amax[name] = np.maximum(exp_gu_amax[name], exp_gu_amax_dev[name].detach().cpu().numpy().copy())
                exp_gu_amax_dev[name].zero_()
                exp_dn_amax[name] = np.maximum(exp_dn_amax[name], exp_dn_amax_dev[name].detach().cpu().numpy().copy())
                exp_dn_amax_dev[name].zero_()
    for h in hooks:
        h.remove()

    rms_map: dict[str, np.ndarray] = {}
    camax_map: dict[str, np.ndarray] = {}
    for name, _ in linears:
        if name in lin_ss and lin_cnt.get(name, 0) >= euq_graph.MIN_CALIB_OBS:
            rms_map[name] = torch.sqrt((lin_ss[name] / float(lin_cnt[name])).clamp(min=0.0)).to(torch.float32).numpy()
            if name in lin_camax:
                camax_map[name] = lin_camax[name].astype(np.float32)
    for name, mod in fused_experts:
        n_exp = int(mod.num_experts)
        tot = max(1.0, float(exp_cnt[name].sum().item()))
        gu_sh = torch.sqrt((exp_gu_ss[name].sum(dim=0) / tot).clamp(min=0.0)).to(torch.float32).numpy()
        dn_sh = torch.sqrt((exp_dn_ss[name].sum(dim=0) / tot).clamp(min=0.0)).to(torch.float32).numpy()
        gu_am_sh = np.max(exp_gu_amax[name], axis=0).astype(np.float32)
        dn_am_sh = np.max(exp_dn_amax[name], axis=0).astype(np.float32)
        for e in range(n_exp):
            c = int(exp_cnt[name][e].item())
            if c >= euq_graph.MIN_FUSED_EXPERT_CALIB_OBS:
                rms_map[f"{name}.gate_up_proj.{e}"] = torch.sqrt((exp_gu_ss[name][e] / float(c)).clamp(min=0.0)).to(torch.float32).numpy()
                rms_map[f"{name}.down_proj.{e}"] = torch.sqrt((exp_dn_ss[name][e] / float(c)).clamp(min=0.0)).to(torch.float32).numpy()
                camax_map[f"{name}.gate_up_proj.{e}"] = exp_gu_amax[name][e].astype(np.float32)
                camax_map[f"{name}.down_proj.{e}"] = exp_dn_amax[name][e].astype(np.float32)
            else:
                rms_map[f"{name}.gate_up_proj.{e}"] = gu_sh
                rms_map[f"{name}.down_proj.{e}"] = dn_sh
                camax_map[f"{name}.gate_up_proj.{e}"] = gu_am_sh
                camax_map[f"{name}.down_proj.{e}"] = dn_am_sh
    return rms_map, camax_map, {
        "source": os.path.basename(calib_txt),
        "n_seqs": n_avail,
        "seq_len": seq_len,
        "prefix_len": len(pref),
        "corpus_tokens": n_avail * seq_len,
        "total_tokens": n_avail * seq_len,
        "total_forward_positions": n_avail * (seq_len + len(pref)),
        "n_recorded_tensors": len(rms_map),
        "elapsed_s": round(time.time() - t0, 2),
    }


def copy_auxiliary_hf_files(model_src: str, model: nn.Module, out_dir: str) -> list[str]:
    """Preserves generation_config.json and VLM processor/preprocessor files when present."""
    copied = []
    if getattr(model, "generation_config", None) is not None:
        try:
            model.generation_config.save_pretrained(out_dir)
            if os.path.isfile(os.path.join(out_dir, "generation_config.json")):
                copied.append("generation_config.json")
        except Exception:
            pass
    if os.path.isdir(model_src):
        aux_names = (
            "processor_config.json",
            "preprocessor_config.json",
            "image_processor_config.json",
            "video_preprocessor_config.json",
            "feature_extractor_config.json",
            "chat_template.jinja",
            "chat_template.json",
        )
        for fn in aux_names:
            src_p = os.path.join(model_src, fn)
            dst_p = os.path.join(out_dir, fn)
            if os.path.isfile(src_p) and not os.path.isfile(dst_p):
                shutil.copy2(src_p, dst_p)
                copied.append(fn)
    return copied


def _shard_group_key(tensor_name: str) -> str:
    """Keeps companion NVFP4 tensors (packed/scale/global_scale/input_global_scale/chan_scale)
    co-located in the exact same safetensors shard for O(1)-RAM shard-by-shard verify."""
    for sfx in (
        ".weight_packed", ".weight_scale", ".weight_global_scale",
        ".input_global_scale", ".euq_chan_scale",
    ):
        if tensor_name.endswith(sfx):
            return tensor_name[: -len(sfx)]
    m = re.sub(r"_(?:packed|scale|global_scale|input_global_scale|euq_chan_scale)$", "", tensor_name)
    return m


def save_sharded_safetensors(tensors: dict[str, torch.Tensor], out_dir: str, max_shard_bytes: int = 4 << 30):
    """Writes tensors into 1 or more safetensors shards (keeping companion scales
    co-located with their packed weights) + standard HF index JSON."""
    grouped: list[list[tuple[str, torch.Tensor]]] = []
    grp_idx: dict[str, int] = {}
    for k, v in tensors.items():
        gk = _shard_group_key(k)
        if gk not in grp_idx:
            grp_idx[gk] = len(grouped)
            grouped.append([])
        grouped[grp_idx[gk]].append((k, v))

    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    for items in grouped:
        g_bytes = 0
        cpu_items = []
        for k, v in items:
            v_cpu = v.detach().cpu().contiguous()
            nb = v_cpu.numel() * v_cpu.element_size()
            g_bytes += nb
            cpu_items.append((k, v_cpu))
        total_bytes += g_bytes
        if cur and cur_bytes + g_bytes > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        for k, v_cpu in cpu_items:
            cur[k] = v_cpu
        cur_bytes += g_bytes
    if cur:
        shards.append(cur)

    if len(shards) == 1:
        st_save_file(shards[0], os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
        return ["model.safetensors"], total_bytes

    weight_map = {}
    shard_files = []
    n_sh = len(shards)
    for idx, sd in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n_sh:05d}.safetensors"
        st_save_file(sd, os.path.join(out_dir, fname), metadata={"format": "pt"})
        shard_files.append(fname)
        for k in sd:
            weight_map[k] = fname
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, f, indent=2)
    return shard_files, total_bytes


def validate_serialized_nvfp4_config(
    disk_cfg: dict,
    expected_qcfg: dict,
    *,
    expected_w4a4: bool,
    verified_tensors: int,
    input_global_scale_count: int,
    allow_unvalidated_schema: bool = False,
) -> bool:
    """Fail-closed validation binding the serialized disk `config.json` to the
    intended quantization recipe, quantized-tensor activation-scale coverage,
    and `compressed_tensors` Pydantic schema."""
    if "quantization_config" not in disk_cfg or not isinstance(disk_cfg["quantization_config"], dict):
        raise RuntimeError("Serialized config.json is missing quantization_config")
    disk_qcfg = disk_cfg["quantization_config"]
    if "euq_metadata" in disk_qcfg:
        raise RuntimeError("Non-standard euq_metadata leaked into serialized config.json quantization_config")
    if disk_qcfg != expected_qcfg:
        raise RuntimeError(
            "Serialized config.json quantization_config does not match intended export recipe"
        )
    cfg_groups = disk_qcfg.get("config_groups")
    if not isinstance(cfg_groups, dict) or len(cfg_groups) == 0:
        raise RuntimeError("Serialized config.json quantization_config.config_groups must be non-empty")

    declared_w4a4 = any(
        isinstance(g, dict) and g.get("input_activations") is not None
        for g in cfg_groups.values()
    )
    if declared_w4a4 != bool(expected_w4a4):
        raise RuntimeError(
            f"Serialized quantization_config activation mode (w4a4={declared_w4a4}) "
            f"disagrees with exported checkpoint mode (w4a4={bool(expected_w4a4)})"
        )
    if declared_w4a4:
        if input_global_scale_count != verified_tensors:
            raise RuntimeError(
                f"W4A4 activation-scale coverage mismatch: found {input_global_scale_count} "
                f"input_global_scale tensors on disk for {verified_tensors} quantized matrices"
            )
    else:
        if input_global_scale_count != 0:
            raise RuntimeError(
                f"W4A16 checkpoint unexpectedly contains {input_global_scale_count} input_global_scale tensors"
            )

    try:
        from compressed_tensors.quantization import QuantizationConfig as CtQuantConfig
        CtQuantConfig.model_validate(disk_qcfg)
        return True
    except ImportError:
        if not allow_unvalidated_schema:
            raise RuntimeError(
                "compressed_tensors package is required to validate serialized config.json during --verify. "
                "Install compressed-tensors or pass --allow-unvalidated-schema (records status=INCOMPLETE)."
            )
        return False


def render_model_card(manifest: dict, base_model_id: str, repo_id: str | None) -> str:
    tier = manifest["tier"]
    fmt = manifest["format"]
    display_repo = repo_id or f"<your-org>/{os.path.basename(base_model_id.rstrip('/'))}-EUQ-{tier.upper()}"
    tags = ["eureka-quant", "euq", "quantized", f"euq-{tier}"]
    if fmt in ("nvfp4-stock", "nvfp4-plus"):
        tags.extend(["nvfp4", "compressed-tensors", "fp4"])
    else:
        tags.extend(["eukc", "hadamard", "lloyd-max", "experimental"])

    if fmt == "nvfp4-stock":
        mode_note = "W4A4 (Blackwell FP4 activations)" if manifest.get("w4a4") else "W4A16 (FP4 weights, BF16/FP16 activations via Marlin FP4)"
        serve_block = f"""### Serve with vLLM (`compressed-tensors` NVFP4 — {mode_note})
> **Runtime compatibility note:** Live end-to-end serving has been verified on
> `OlmoeForCausalLM` (`W4A16` Marlin FP4 MoE) under `vLLM 0.15.0`. Verify that your
> target model architecture and activation mode (`W4A16` vs native Blackwell `W4A4`)
> are registered in your `vLLM` / `SGLang` release before deployment.

```bash
vllm serve {display_repo} \\
  --quantization compressed-tensors
```

### Serve with SGLang (subject to architecture & `compressed-tensors` support)
```bash
python3 -m sglang.launch_server \\
  --model-path {display_repo} \\
  --quantization compressed-tensors
```"""
    elif fmt == "nvfp4-plus":
        serve_block = """### Research Export: EUQ-NVFP4+ (`Block-FWHT-16` + `iMix`)
This research checkpoint exports `compressed-tensors` NVFP4 weights transformed by
per-channel `euq_chan_scale` and `Block-FWHT-16` (`rht_seed=0x51A7F00D`, recorded in
`euq_manifest.json`) for Hadamard-enabled Blackwell runtimes and `eureka-quant`
evaluators. **Unmodified stock vLLM/SGLang cannot serve rotated weights directly** —
for drop-in stock serving, export with `--format nvfp4-stock`."""
    else:
        if manifest["verification"].get("status") == "PASS":
            eukc_line = "- `model.eukc`: CRC32C-verified quantized matrices (`EUQ-4` attention/dense + `EUQ-3` MoE experts for `--tier 12gb`)."
        else:
            eukc_line = "- `model.eukc`: Quantized matrices (`EUQ-4` attention/dense + `EUQ-3` MoE experts for `--tier 12gb`; verification skipped at export — run `euq-cli verify model.eukc --json`)."
        serve_block = f"""### Experimental `.eukc v1` Split-Plane Archive
This directory contains an experimental `.eukc v1` split-plane archive:
{eukc_line}
- `exempt_bf16.safetensors`: 100% of unquantized BF16 parameters (`embed_tokens`, `lm_head`, norms, routers, vision/audio towers).
- `euq_manifest.json`: Full reversible `.eukc` tensor-name & original unpadded shape map.

> **Runtime scope note:** Native end-to-end `eureka-engine` runtime execution is currently
> verified for `Inkling-2-Mini`; general HuggingFace architectures use this archive for
> offline evaluation, integrity verification, and custom `.eukc v1` kernel integration.

```bash
euq-cli verify model.eukc --json
euq-cli inspect model.eukc --json
```"""

    tag_yaml = "\n".join(f"  - {t}" for t in tags)
    max_err_val = manifest["verification"].get("max_abs_err")
    if isinstance(max_err_val, (int, float)):
        err_str = f"`{max_err_val:.2e}`"
    elif manifest["verification"].get("status") == "SKIPPED":
        err_str = "`n/a (verification skipped)`"
    else:
        err_str = "`n/a (structural CRC32C)`"
    return f"""---
base_model: {base_model_id}
library_name: transformers
pipeline_tag: text-generation
tags:
{tag_yaml}
---

# {display_repo}

Quantized with **[eureka-quant](https://github.com/OmenWorks/eureka-quant)** (zero-dependency C11 EUQ v2.1) using **{manifest['tier_label']}** (`{fmt}`).

## Checkpoint Summary

| Metric | Value |
| :--- | :--- |
| Base model | `{base_model_id}` |
| Shipping tier | **{manifest['tier_label']}** (`--tier {tier} --format {fmt}`) |
| Total parameters | `{manifest['total_params']:,}` (`{manifest['total_params']/1e9:.3f}B`) |
| Quantized parameters | `{manifest['quantized_params']:,}` (`{100.0*manifest['quantized_param_fraction']:.1f}%`) across `{manifest['n_quant_matrices']}` matrices |
| Effective bpw (quantized / total) | `{manifest['effective_bpw_quant']:.3f}` / `{manifest['effective_bpw_total']:.3f}` bpw |
| Estimated model footprint | **`{manifest['estimated_total_gib']:.2f} GiB`** (`{manifest['compression_vs_bf16_total']:.2f}x` smaller than `{manifest['bf16_total_gib']:.2f} GiB` BF16) |
| Calibration-weighted / unweighted SQNR | **`{manifest['weighted_output_sqnr_db']:.2f} dB`** / **`{manifest['unweighted_weight_sqnr_db']:.2f} dB`** |
| Calibration (`imatrix`) | `{manifest['calibration'].get('source', 'none')}` (`{manifest['calibration'].get('total_tokens', 0):,}` tokens) |
| Disk-reload verification | `{manifest['verification']['status']}` (`{manifest['verification']['verified_tensors']}/{manifest['verification']['expected_tensors']}` tensors, max err {err_str}) |

{serve_block}

## Reproducibility
Exported via `tools/euq_convert.py` from `eureka-quant`. See `euq_manifest.json` for exact bitrates, fusion-group global scales, excluded layers, provenance SHA-256s, and verification receipts.
"""


# ============================================================================
# Main Conversion Flow
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="1-command HuggingFace exporter for eureka-quant (EUQ v2.1)")
    ap.add_argument("--model", required=True, help="Source HuggingFace model ID or local BF16 directory")
    ap.add_argument("--out", required=True, help="Output directory for exported quantized checkpoint")
    ap.add_argument("--tier", choices=["p4p", "12gb"], default="p4p",
                    help="p4p = Best Pound-for-Pound (NVFP4 / 4.25 bpw); 12gb = 12 GB Card Tier (EUQ-4 attn + EUQ-3 MoE)")
    ap.add_argument("--format", choices=["nvfp4-stock", "nvfp4-plus", "eukc-lm4", "eukc-12gb"], default=None,
                    help="Export format (default: nvfp4-stock for p4p, eukc-12gb for 12gb)")
    ap.add_argument("--rotation", choices=["none", "hadamard16"], default="none",
                    help="For nvfp4-plus: hadamard16 enables Block-FWHT-16 research export; nvfp4-stock always uses none")
    ap.add_argument("--w4a4", action="store_true",
                    help="Emit canonical compressed-tensors W4A4 config + calibrated static input_global_scale tensors")
    ap.add_argument("--no-fold", action="store_true",
                    help="Disable graph-aware RMSNorm folding in nvfp4-stock")
    ap.add_argument("--calib-file", default=None, help="Calibration plain-text file (e.g. wikitext-2-raw-v1/train.txt)")
    ap.add_argument("--load-imatrix", default=None, help="Pre-calibrated imatrix .npz file")
    ap.add_argument("--save-imatrix", default=None, help="Save calibrated imatrix to .npz")
    ap.add_argument("--calib-seqs", type=int, default=64, help="Calibration sequences (default: 64)")
    ap.add_argument("--calib-seq-len", type=int, default=512, help="Calibration sequence length (default: 512)")
    ap.add_argument("--calib-prefix", default="", help="Optional framing prefix prepended to calibration chunks (matches bench --ppl-prefix)")
    ap.add_argument("--no-calib", action="store_true", help="Skip activation calibration (zero-calib mode)")
    ap.add_argument("--device", default="auto", help="Device for calibration (auto / cuda:0 / mps / cpu)")
    ap.add_argument("--lib", default=None, help="Path to libeuq_imix.so / .dylib (auto-built if omitted)")
    ap.add_argument("--base-model-id", default=None, help="Override base_model ID in Model Card YAML")
    ap.add_argument("--verify", action="store_true",
                    help="Fail-closed disk-reload verification of every exported shard, tensor, metadata, and schema")
    ap.add_argument("--allow-unvalidated-schema", action="store_true",
                    help="When --verify runs without compressed_tensors installed, record status=INCOMPLETE instead of failing closed")
    ap.add_argument("--push-to-hub", default=None, help="Optional HF repo ID (e.g. OmenWorks/model-EUQ-NVFP4)")
    ap.add_argument("--private", action="store_true", help="Create private HF repo when using --push-to-hub")
    args = ap.parse_args()

    fmt = args.format
    if fmt is None:
        fmt = "nvfp4-stock" if args.tier == "p4p" else "eukc-12gb"
    if fmt == "nvfp4-plus" and args.rotation == "none":
        raise SystemExit("--format nvfp4-plus requires --rotation hadamard16 (use --format nvfp4-stock for unrotated drop-in NVFP4)")
    if fmt == "nvfp4-stock" and args.rotation != "none":
        raise SystemExit("--format nvfp4-stock requires --rotation none (use --format nvfp4-plus --rotation hadamard16 for research rotated export)")
    if args.tier == "12gb" and fmt != "eukc-12gb":
        raise SystemExit(
            f"--tier 12gb requires --format eukc-12gb (hybrid EUQ-4 attn + EUQ-3 MoE); got --format {fmt}"
        )
    if args.w4a4 and fmt != "nvfp4-stock":
        raise SystemExit(
            "--w4a4 is currently supported only for --format nvfp4-stock (unrotated); "
            "rotated nvfp4-plus (--rotation hadamard16) requires transformed activation calibration (3.5*448 scale) "
            "which is not yet wired in euq_convert.py."
        )

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    lib_path = resolve_or_build_lib(args.lib)
    euq = EuqConvertLib(lib_path)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    base_model_id = args.base_model_id or args.model

    print(
        f"[euq-convert] model={args.model} | tier={args.tier} | format={fmt} | "
        f"rotation={args.rotation} | w4a4={args.w4a4} | device={device}",
        flush=True,
    )
    t0 = time.time()

    load_path, tmp_idx_dir = resolve_model_dir_for_loading(args.model)
    local_only = os.path.exists(load_path)
    cfg = AutoConfig.from_pretrained(load_path, local_files_only=local_only)
    tokenizer = AutoTokenizer.from_pretrained(load_path, local_files_only=local_only)
    archs = " ".join(getattr(cfg, "architectures", []) or [])
    is_vlm = ("ConditionalGeneration" in archs) and (AutoModelForImageTextToText is not None)
    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    model = model_cls.from_pretrained(
        load_path, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=local_only
    )
    if tmp_idx_dir:
        shutil.rmtree(tmp_idx_dir, ignore_errors=True)
    model.eval()

    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and is_quant_linear(n)]
    fused_experts = [(n, m) for n, m in model.named_modules() if is_quant_fused_experts(n, m)]
    if not linears and not fused_experts:
        raise RuntimeError(
            "No quantizable target modules discovered in model (0 nn.Linear, 0 fused MoE blocks) — refusing empty export."
        )
    total_params = sum(p.numel() for p in model.parameters())
    quant_params = sum(m.weight.numel() for _, m in linears) + sum(
        m.gate_up_proj.numel() + m.down_proj.numel() for _, m in fused_experts
    )
    exempt_params = total_params - quant_params

    # Calibration imatrix + per-channel amax (for exact folded W4A4 input_global_scale)
    rms_map: dict[str, np.ndarray] = {}
    camax_map: dict[str, np.ndarray] = {}
    calib_meta = {"source": "none", "total_tokens": 0, "n_recorded_tensors": 0}
    if not args.no_calib:
        if args.load_imatrix and os.path.isfile(args.load_imatrix):
            npz = np.load(args.load_imatrix, allow_pickle=False)
            if any(k.startswith("fit_rms::") for k in npz.files):
                rms_map = {k[len("fit_rms::"):]: npz[k].astype(np.float32) for k in npz.files if k.startswith("fit_rms::")}
                camax_map = {k[len("fit_camax::"):]: npz[k].astype(np.float32) for k in npz.files if k.startswith("fit_camax::")}
            else:
                rms_map = {k: npz[k].astype(np.float32) for k in npz.files if k != "__meta_json__"}
            calib_meta = json.loads(str(npz["__meta_json__"].item())) if "__meta_json__" in npz.files else {
                "source": os.path.basename(args.load_imatrix), "n_recorded_tensors": len(rms_map), "total_tokens": 0
            }
        elif args.calib_file:
            prefix_ids = tokenizer.encode(args.calib_prefix, add_special_tokens=False) if args.calib_prefix else []
            dispatched = False
            if device.type == "cuda":
                vram_total = torch.cuda.get_device_properties(device).total_memory
                est_bytes = total_params * 2
                if est_bytes > int(vram_total * 0.85):
                    from accelerate import dispatch_model, infer_auto_device_map
                    from accelerate.hooks import remove_hook_from_submodules
                    gpu_budget_gib = max(4, int((vram_total / (1 << 30)) * 0.80))
                    no_split = list(getattr(model, "_no_split_modules", None) or [])
                    dmap = infer_auto_device_map(
                        model,
                        max_memory={device.index or 0: f"{gpu_budget_gib}GiB", "cpu": "512GiB"},
                        no_split_module_classes=no_split,
                    )
                    print(
                        f"[euq-convert] Model BF16 ({est_bytes/(1<<30):.1f} GiB) > 85% VRAM "
                        f"({vram_total/(1<<30):.1f} GiB); dispatching hybrid GPU({gpu_budget_gib}GiB)+CPU for calibration.",
                        flush=True,
                    )
                    dispatch_model(model, device_map=dmap)
                    dispatched = True
            if not dispatched:
                model.to(device)
            rms_map, camax_map, calib_meta = collect_imatrix_from_text(
                model, tokenizer, args.calib_file, linears, fused_experts, device,
                n_seqs=args.calib_seqs, seq_len=args.calib_seq_len, prefix_ids=prefix_ids,
            )
            if dispatched:
                from accelerate.hooks import remove_hook_from_submodules
                remove_hook_from_submodules(model, recurse=True)
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            if args.save_imatrix:
                os.makedirs(os.path.dirname(os.path.abspath(args.save_imatrix)), exist_ok=True)
                payload = {f"fit_rms::{k}": v for k, v in rms_map.items()}
                payload.update({f"fit_camax::{k}": v for k, v in camax_map.items()})
                payload["__meta_json__"] = np.array(json.dumps(calib_meta))
                np.savez(args.save_imatrix, **payload)

    if args.w4a4 and not camax_map:
        raise SystemExit("--w4a4 requires calibration activation statistics (--calib-file or --load-imatrix with per-channel amax) to emit calibrated input_global_scale tensors.")

    # Save tokenizer & auxiliary VLM/generation files
    tokenizer.save_pretrained(out_dir)
    aux_files = copy_auxiliary_hf_files(args.model, model, out_dir)

    tot_bits = 0.0
    u_sig_tot = 0.0
    u_err_tot = 0.0
    w_sig_tot = 0.0
    w_err_tot = 0.0
    n_mats = 0
    artifacts = list(aux_files)
    extra_manifest: dict = {}
    verification_info: dict = {
        "enabled": bool(args.verify),
        "status": "SKIPPED",
        "verified_tensors": 0,
        "expected_tensors": 0,
        "missing_keys": [],
        "extra_keys": [],
        "max_abs_err": None,
    }

    if fmt in ("nvfp4-stock", "nvfp4-plus"):
        is_stock = (fmt == "nvfp4-stock")
        hblk = 0 if is_stock else 16
        n_workers = min(os.cpu_count() or 1, 32)

        quant_param_names = set()
        for name, _ in linears:
            quant_param_names.add(f"{name}.weight")
        for name, _ in fused_experts:
            quant_param_names.add(f"{name}.gate_up_proj")
            quant_param_names.add(f"{name}.down_proj")

        lin_by_name = dict(linears)
        groups = euq_graph.find_fusion_groups(model, set(lin_by_name.keys())) if is_stock else []
        grouped_names: set[str] = set()
        folded_group_records: list[dict] = []
        shared_gs_groups: list[list[str]] = []

        # O(1)-RAM verification digests (32B SHA-256 per tensor instead of gigabytes of FP32 arrays!)
        expected_tensor_sha256: dict[str, str] = {}
        expected_lin_recon: dict[str, tuple[int, str]] = {}
        expected_exp_recon: dict[str, tuple[int, int, list[str]]] = {}
        inline_verify_max_err = 0.0
        expected_export_keys: set[str] = set()
        export_tensors: dict[str, torch.Tensor] = {}

        def _record_export(k: str, t: torch.Tensor):
            export_tensors[k] = t
            expected_export_keys.add(k)
            if args.verify:
                expected_tensor_sha256[k] = tensor_meta_sha256(k, t)

        # Step 1: Process fusion groups FIRST (so RMSNorm folding updates norm weights BEFORE exempt copy!)
        for grp in groups:
            w_by_m = {m: lin_by_name[m].weight.detach().to(device="cpu", dtype=torch.float32).numpy() for m in grp.member_names}
            for m in grp.member_names:
                lin_by_name[m]._parameters["weight"] = None
            grp_rms = rms_map.get(grp.member_names[0])
            s_j, grp_alpha, shared_gs, w_scaled = euq_graph.compute_stock_group_plan(
                w_by_m, grp_rms, grp, euq.batch_quant_dequant,
                codec_euq_plus=EUQ_BATCH_EUQ_NVFP4_STOCK,
                denom=3.5 * 448.0, allow_fold=(not args.no_fold), u_ridge=0.05, n_threads=n_workers,
            )
            did_fold = False
            if grp.norm_mod is not None and grp.norm_mode is not None and grp_alpha > 0.0 and not args.no_fold:
                euq_graph.apply_rmsnorm_fold(grp.norm_mod, grp.norm_mode, s_j)
                did_fold = True
                folded_group_records.append({
                    "group": grp.name, "norm": grp.norm_name, "norm_mode": grp.norm_mode, "alpha": round(grp_alpha, 4),
                })

            shared_gs_groups.append(list(grp.member_names))
            grp_in_gscale = None
            if args.w4a4:
                am_grp = 0.0
                for m in grp.member_names:
                    cm = camax_map.get(m)
                    if cm is not None and cm.size > 0:
                        am_m = float(np.max(cm / s_j)) if did_fold else float(np.max(cm))
                        if am_m > am_grp:
                            am_grp = am_m
                if not math.isfinite(am_grp) or am_grp <= 1e-30:
                    raise RuntimeError(
                        f"Missing or zero calibration activation amax for fusion group {grp.name} under --w4a4"
                    )
                gs_in_mul = am_grp / (6.0 * 448.0)
                grp_in_gscale = torch.tensor([1.0 / gs_in_mul], dtype=torch.float32)

            for m in grp.member_names:
                grouped_names.add(m)
                w_orig = w_by_m[m]
                rms_m = rms_map.get(m)
                rms_eff = (rms_m / s_j).astype(np.float32) if (rms_m is not None) else None
                res = euq.pack_nvfp4(
                    w_scaled[m], rms_eff, hadamard_blk=0, w4a4_mode=1 if args.w4a4 else 0,
                    cd_iters=0, alpha_override=0.0, u_ridge=0.05,
                    global_scale_override=shared_gs, keep_dq_ref=True,
                )
                t_pk = torch.from_numpy(res["qs"]).to(torch.uint8)
                t_sc = torch.from_numpy(res["scales_u8"]).view(torch.float8_e4m3fn)
                t_gs = torch.from_numpy(res["weight_global_scale"]).to(torch.float32)
                _record_export(f"{m}.weight_packed", t_pk)
                _record_export(f"{m}.weight_scale", t_sc)
                _record_export(f"{m}.weight_global_scale", t_gs)
                if args.w4a4 and grp_in_gscale is not None:
                    _record_export(f"{m}.input_global_scale", grp_in_gscale.clone())
                dq_m = res["dq_ref"]
                if args.verify:
                    recon_m = dequant_nvfp4_from_disk_tensors(euq, t_pk, t_sc, t_gs, res["k"], hblk=0)
                    err_m = float(np.max(np.abs(recon_m - dq_m)))
                    inline_verify_max_err = max(inline_verify_max_err, err_m)
                    if err_m > 1e-4:
                        raise RuntimeError(f"NVFP4 round-trip mismatch on {m}: max_abs_err={err_m:.3e}")
                    expected_lin_recon[m] = (res["k"], hashlib.sha256(recon_m.tobytes()).hexdigest())
                    del recon_m

                w_orig64 = w_orig.astype(np.float64)
                w_hat_eff = (dq_m / s_j[None, :]) if did_fold else dq_m
                diff_u = w_orig64 - w_hat_eff.astype(np.float64)
                u_sig_tot += float(np.sum(w_orig64 ** 2))
                u_err_tot += float(np.sum(diff_u ** 2))
                if rms_m is not None:
                    d2 = rms_m.astype(np.float64) ** 2
                    w_sig_tot += float(np.sum((w_orig64 ** 2) * d2[None, :]))
                    w_err_tot += float(np.sum((diff_u ** 2) * d2[None, :]))
                else:
                    w_sig_tot += float(np.sum(w_orig64 ** 2))
                    w_err_tot += float(np.sum(diff_u ** 2))
                tot_bits += w_orig.size * res["effective_bpw"]
                n_mats += 1
                del dq_m, res
            del w_by_m, w_scaled

        # Step 2: Copy ALL exempt parameters (including any freshly folded RMSNorm weights!)
        exempt_keys: set[str] = set()
        seen_exempt_ptrs: set[int] = set()
        for pname, param in model.named_parameters():
            if pname not in quant_param_names:
                t_ex = param.detach().cpu().contiguous()
                if t_ex.data_ptr() in seen_exempt_ptrs:
                    t_ex = t_ex.clone()
                seen_exempt_ptrs.add(t_ex.data_ptr())
                _record_export(pname, t_ex)
                exempt_keys.add(pname)

        # Step 3: Quantize remaining non-grouped nn.Linear modules (freeing BF16 weight immediately)
        for name, mod in linears:
            if name in grouped_names:
                continue
            w_f32 = mod.weight.detach().to(device="cpu", dtype=torch.float32).numpy()
            mod._parameters["weight"] = None
            rms = rms_map.get(name)
            alpha_ovr = 0.0 if is_stock else -1.0
            cd_it = 0 if (is_stock or rms is None) else 2
            res = euq.pack_nvfp4(
                w_f32, rms, hadamard_blk=hblk, w4a4_mode=1 if args.w4a4 else 0,
                cd_iters=cd_it, alpha_override=alpha_ovr, u_ridge=0.05,
                global_scale_override=0.0, keep_dq_ref=bool(args.verify),
            )
            t_pk = torch.from_numpy(res["qs"]).to(torch.uint8)
            t_sc = torch.from_numpy(res["scales_u8"]).view(torch.float8_e4m3fn)
            t_gs = torch.from_numpy(res["weight_global_scale"]).to(torch.float32)
            _record_export(f"{name}.weight_packed", t_pk)
            _record_export(f"{name}.weight_scale", t_sc)
            _record_export(f"{name}.weight_global_scale", t_gs)
            if args.w4a4:
                cm = camax_map.get(name)
                am = float(np.max(cm)) if (cm is not None and cm.size > 0) else 0.0
                if not math.isfinite(am) or am <= 1e-30:
                    raise RuntimeError(f"Missing or zero calibration activation amax for linear '{name}' under --w4a4")
                gs_in_mul = am / (6.0 * 448.0)
                _record_export(f"{name}.input_global_scale", torch.tensor([1.0 / gs_in_mul], dtype=torch.float32))
            t_cs = None
            if hblk > 0:
                t_cs = torch.from_numpy(res["chan_scale"]).to(torch.float32)
                _record_export(f"{name}.euq_chan_scale", t_cs)
            if args.verify and res["dq_ref"] is not None:
                recon = dequant_nvfp4_from_disk_tensors(
                    euq, t_pk, t_sc, t_gs, res["k"], hblk=hblk, t_chan_scale=t_cs
                )
                err = float(np.max(np.abs(recon - res["dq_ref"])))
                inline_verify_max_err = max(inline_verify_max_err, err)
                if err > 1e-4:
                    raise RuntimeError(f"NVFP4 round-trip mismatch on {name}: max_abs_err={err:.3e}")
                expected_lin_recon[name] = (res["k"], hashlib.sha256(recon.tobytes()).hexdigest())
                del recon

            tot_bits += w_f32.size * res["effective_bpw"]
            u_sig_tot += res["u_sig"]
            u_err_tot += res["u_err"]
            w_sig_tot += res["w_sig"]
            w_err_tot += res["w_err"]
            n_mats += 1
            del w_f32, res

        # Step 4: Quantize fused 3D MoE experts in parallel (inline O(1)-RAM verify per expert!)
        # For stock vLLM/compressed-tensors architectures that expect unfused per-expert keys
        # (e.g. OLMoE/Mixtral/Qwen-MoE/DeepSeek), unfuse gate_up_proj[e] into
        # `{name}.{e}.{gate_proj,up_proj}.weight_*` sharing ONE identical weight_global_scale per expert
        # (zero vLLM w1/w3 global-scale mismatch warnings!) and `{name}.{e}.down_proj.weight_*`.
        model_type = str(getattr(cfg, "model_type", "") or "").lower()
        unfuse_vllm_moe = is_stock and model_type in (
            "olmoe", "mixtral", "qwen2_moe", "qwen3_moe", "qwen4_moe", "deepseek_v2", "deepseek_v3",
        )
        for name, mod in fused_experts:
            n_exp = int(mod.num_experts)
            alpha_ovr = 0.0 if is_stock else -1.0
            for proj_attr in ("gate_up_proj", "down_proj"):
                w3 = getattr(mod, proj_attr).detach().to(device="cpu", dtype=torch.float32).numpy()
                mod._parameters[proj_attr] = None

                def _pack_exp_nv(e_idx: int):
                    rms = rms_map.get(f"{name}.{proj_attr}.{e_idx}")
                    cd_it = 0 if (is_stock or rms is None) else 2
                    r = euq.pack_nvfp4(
                        w3[e_idx], rms, hadamard_blk=hblk, w4a4_mode=1 if args.w4a4 else 0,
                        cd_iters=cd_it, alpha_override=alpha_ovr, u_ridge=0.05,
                        global_scale_override=0.0, keep_dq_ref=bool(args.verify),
                    )
                    e_err = 0.0
                    e_sha = ""
                    e_sha_gate = ""
                    e_sha_up = ""
                    if args.verify and r["dq_ref"] is not None:
                        tp = torch.from_numpy(r["qs"]).to(torch.uint8)
                        ts = torch.from_numpy(r["scales_u8"]).view(torch.float8_e4m3fn)
                        tg = torch.from_numpy(r["weight_global_scale"]).to(torch.float32)
                        tc = torch.from_numpy(r["chan_scale"]).to(torch.float32) if hblk > 0 else None
                        rec = dequant_nvfp4_from_disk_tensors(euq, tp, ts, tg, r["k"], hblk=hblk, t_chan_scale=tc)
                        e_err = float(np.max(np.abs(rec - r["dq_ref"])))
                        if e_err > 1e-4:
                            raise RuntimeError(f"NVFP4 MoE round-trip mismatch on {name}.{proj_attr}[{e_idx}]: {e_err:.3e}")
                        if unfuse_vllm_moe and proj_attr == "gate_up_proj":
                            half_n = rec.shape[0] // 2
                            e_sha_gate = hashlib.sha256(np.ascontiguousarray(rec[:half_n]).tobytes()).hexdigest()
                            e_sha_up = hashlib.sha256(np.ascontiguousarray(rec[half_n:]).tobytes()).hexdigest()
                        else:
                            e_sha = hashlib.sha256(rec.tobytes()).hexdigest()
                        r["dq_ref"] = None
                    r["verify_err"] = e_err
                    r["recon_sha256"] = e_sha
                    r["recon_sha256_gate"] = e_sha_gate
                    r["recon_sha256_up"] = e_sha_up
                    return r

                with ThreadPoolExecutor(max_workers=min(n_workers, n_exp)) as pool:
                    exp_results = list(pool.map(_pack_exp_nv, range(n_exp)))

                if unfuse_vllm_moe:
                    for e, res in enumerate(exp_results):
                        t_pk = torch.from_numpy(res["qs"]).to(torch.uint8)
                        t_sc = torch.from_numpy(res["scales_u8"]).view(torch.float8_e4m3fn)
                        t_gs = torch.from_numpy(res["weight_global_scale"]).to(torch.float32)
                        t_in_gs = None
                        if args.w4a4:
                            cm = camax_map.get(f"{name}.{proj_attr}.{e}")
                            am = float(np.max(cm)) if (cm is not None and cm.size > 0) else 0.0
                            if not math.isfinite(am) or am <= 1e-30:
                                raise RuntimeError(
                                    f"Missing or zero calibration activation amax for MoE expert "
                                    f"'{name}.{proj_attr}.{e}' under --w4a4"
                                )
                            gs_in_mul = am / (6.0 * 448.0)
                            t_in_gs = torch.tensor([1.0 / gs_in_mul], dtype=torch.float32)
                        if proj_attr == "gate_up_proj":
                            half_n = t_pk.shape[0] // 2
                            g_name = f"{name}.{e}.gate_proj"
                            u_name = f"{name}.{e}.up_proj"
                            _record_export(f"{g_name}.weight_packed", t_pk[:half_n].contiguous())
                            _record_export(f"{g_name}.weight_scale", t_sc[:half_n].contiguous())
                            _record_export(f"{g_name}.weight_global_scale", t_gs.clone())
                            _record_export(f"{u_name}.weight_packed", t_pk[half_n:].contiguous())
                            _record_export(f"{u_name}.weight_scale", t_sc[half_n:].contiguous())
                            _record_export(f"{u_name}.weight_global_scale", t_gs.clone())
                            if t_in_gs is not None:
                                _record_export(f"{g_name}.input_global_scale", t_in_gs.clone())
                                _record_export(f"{u_name}.input_global_scale", t_in_gs.clone())
                            shared_gs_groups.append([g_name, u_name])
                            if args.verify:
                                inline_verify_max_err = max(inline_verify_max_err, res["verify_err"])
                                expected_lin_recon[g_name] = (res["k"], res["recon_sha256_gate"])
                                expected_lin_recon[u_name] = (res["k"], res["recon_sha256_up"])
                            n_mats += 2
                        else:
                            d_name = f"{name}.{e}.down_proj"
                            _record_export(f"{d_name}.weight_packed", t_pk.contiguous())
                            _record_export(f"{d_name}.weight_scale", t_sc.contiguous())
                            _record_export(f"{d_name}.weight_global_scale", t_gs.clone())
                            if t_in_gs is not None:
                                _record_export(f"{d_name}.input_global_scale", t_in_gs.clone())
                            if args.verify:
                                inline_verify_max_err = max(inline_verify_max_err, res["verify_err"])
                                expected_lin_recon[d_name] = (res["k"], res["recon_sha256"])
                            n_mats += 1
                        tot_bits += w3[e].size * res["effective_bpw"]
                        u_sig_tot += res["u_sig"]
                        u_err_tot += res["u_err"]
                        w_sig_tot += res["w_sig"]
                        w_err_tot += res["w_err"]
                    del w3, exp_results
                else:
                    qs_list, sc_list, gs_list, cs_list, in_gs_list, sha_list = [], [], [], [], [], []
                    for e, res in enumerate(exp_results):
                        qs_list.append(res["qs"])
                        sc_list.append(res["scales_u8"])
                        gs_list.append(res["weight_global_scale"][0])
                        if hblk > 0:
                            cs_list.append(res["chan_scale"])
                        if args.w4a4:
                            cm = camax_map.get(f"{name}.{proj_attr}.{e}")
                            am = float(np.max(cm)) if (cm is not None and cm.size > 0) else 0.0
                            if not math.isfinite(am) or am <= 1e-30:
                                raise RuntimeError(
                                    f"Missing or zero calibration activation amax for MoE expert "
                                    f"'{name}.{proj_attr}.{e}' under --w4a4"
                                )
                            gs_in_mul = am / (6.0 * 448.0)
                            in_gs_list.append(1.0 / gs_in_mul)
                        if args.verify:
                            inline_verify_max_err = max(inline_verify_max_err, res["verify_err"])
                            sha_list.append(res["recon_sha256"])
                        tot_bits += w3[e].size * res["effective_bpw"]
                        u_sig_tot += res["u_sig"]
                        u_err_tot += res["u_err"]
                        w_sig_tot += res["w_sig"]
                        w_err_tot += res["w_err"]
                        n_mats += 1

                    base_k = f"{name}.{proj_attr}"
                    _record_export(f"{base_k}_packed", torch.from_numpy(np.stack(qs_list, axis=0)).to(torch.uint8))
                    _record_export(f"{base_k}_scale", torch.from_numpy(np.stack(sc_list, axis=0)).view(torch.float8_e4m3fn))
                    _record_export(f"{base_k}_global_scale", torch.tensor(gs_list, dtype=torch.float32))
                    if args.w4a4:
                        _record_export(f"{base_k}_input_global_scale", torch.tensor(in_gs_list, dtype=torch.float32))
                    if hblk > 0:
                        _record_export(f"{base_k}_euq_chan_scale", torch.from_numpy(np.stack(cs_list, axis=0)).to(torch.float32))
                    if args.verify:
                        expected_exp_recon[base_k] = (n_exp, int(w3.shape[-1]), sha_list)
                    del w3, exp_results, qs_list, sc_list, gs_list, cs_list, in_gs_list

        # Release BF16 model skeleton BEFORE writing shards & disk verification (cuts peak RAM!)
        del model, lin_by_name, linears, fused_experts
        gc.collect()

        shard_files, _ = save_sharded_safetensors(export_tensors, out_dir)
        artifacts.extend(shard_files)
        if len(shard_files) > 1:
            artifacts.append("model.safetensors.index.json")

        # Pure canonical compressed-tensors quantization_config (ZERO non-standard keys!)
        cfg_dict = cfg.to_dict()
        ignore_list = [
            "lm_head",
            "re:.*embed.*",
            "re:.*router.*",
            "re:.*\\.mlp\\.gate$",
            "re:.*\\.block_sparse_moe\\.gate$",
            "re:.*vision.*",
            "re:.*visual.*",
            "re:.*audio.*",
            "re:.*hyper_connection.*",
            "re:^mtp\\..*",
            "re:.*\\.ple\\..*",
            "re:.*shared_expert_gate$",
            "re:.*in_proj_[ab]$",
        ]
        input_act_cfg = (
            {
                "num_bits": 4,
                "type": "float",
                "symmetric": True,
                "dynamic": "local",
                "strategy": "tensor_group",
                "group_size": 16,
            }
            if args.w4a4 else None
        )
        qcfg = {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "symmetric": True,
                        "dynamic": False,
                        "strategy": "tensor_group",
                        "group_size": 16,
                    },
                    "input_activations": input_act_cfg,
                }
            },
            "ignore": ignore_list,
        }
        cfg_dict["quantization_config"] = qcfg
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2)
        artifacts.append("config.json")

        extra_manifest = {
            "w4a4": bool(args.w4a4),
            "euq_metadata": {
                "exporter": "eureka-quant/tools/euq_convert.py",
                "codec": "EUQ-NVFP4-Stock" if is_stock else "EUQ-NVFP4+",
                "rotation": "none" if is_stock else "hadamard16",
                "hadamard_blk": hblk,
                "rht_seed": EUQ_LLM_RHT_SEED if hblk > 0 else 0,
                "u_ridge": 0.05,
                "n_folded_rmsnorm_groups": len(folded_group_records),
                "n_shared_global_scale_groups": len(shared_gs_groups),
                "folded_groups": folded_group_records,
            },
        }

        # Fail-closed O(1)-RAM shard-by-shard disk-reload verification of EVERY tensor,
        # EVERY expert, EVERY fusion-group global scale, AND compressed-tensors schema!
        del export_tensors
        gc.collect()
        if args.verify:
            seen_keys: set[str] = set()
            seen_gscales: dict[str, float] = {}
            input_global_scale_count = 0
            v_count = 0

            for _sf, sd in iter_safetensors_shards(out_dir):
                for k, t in sd.items():
                    seen_keys.add(k)
                    exp_h = expected_tensor_sha256.get(k)
                    if exp_h is None:
                        raise RuntimeError(f"Disk-reload verification FAILED: unexpected extra tensor key '{k}'")
                    if tensor_meta_sha256(k, t) != exp_h:
                        raise RuntimeError(f"Disk-reload metadata/SHA-256 mismatch on serialized tensor '{k}' (shape={tuple(t.shape)}, dtype={t.dtype})")
                    if k.endswith(".weight_global_scale"):
                        seen_gscales[k[: -len(".weight_global_scale")]] = float(t.reshape(-1)[0].item())
                    elif k.endswith(".input_global_scale"):
                        vals = t.to(torch.float32).reshape(-1)
                        if vals.numel() != 1 or not bool(torch.isfinite(vals).all()) or float(vals[0].item()) <= 0.0:
                            raise RuntimeError(f"Invalid serialized input_global_scale tensor '{k}': {vals.tolist()}")
                        input_global_scale_count += 1
                    elif k.endswith("_input_global_scale"):
                        vals = t.to(torch.float32).reshape(-1)
                        if vals.numel() == 0 or not bool(torch.isfinite(vals).all()) or float(vals.min().item()) <= 0.0:
                            raise RuntimeError(f"Invalid serialized fused input_global_scale tensor '{k}'")
                        input_global_scale_count += int(vals.numel())

                # Independently dequantize EVERY quantized linear in this shard from disk & check SHA-256!
                for k in list(sd.keys()):
                    if k.endswith(".weight_packed"):
                        name = k[: -len(".weight_packed")]
                        k_orig, exp_recon_sha = expected_lin_recon[name]
                        cs_t = sd.get(f"{name}.euq_chan_scale") if hblk > 0 else None
                        recon = dequant_nvfp4_from_disk_tensors(
                            euq,
                            sd[f"{name}.weight_packed"],
                            sd[f"{name}.weight_scale"],
                            sd[f"{name}.weight_global_scale"],
                            k_orig,
                            hblk=hblk,
                            t_chan_scale=cs_t,
                        )
                        if hashlib.sha256(recon.tobytes()).hexdigest() != exp_recon_sha:
                            raise RuntimeError(f"Disk-reload NVFP4 dequant SHA-256 mismatch on {name}")
                        v_count += 1
                    elif k.endswith("_packed"):
                        base_k = k[: -len("_packed")]
                        if base_k in expected_exp_recon:
                            n_exp, k_orig, sha_list = expected_exp_recon[base_k]
                            pk_all = sd[f"{base_k}_packed"]
                            sc_all = sd[f"{base_k}_scale"]
                            gs_all = sd[f"{base_k}_global_scale"]
                            cs_all = sd.get(f"{base_k}_euq_chan_scale") if hblk > 0 else None
                            for e in range(n_exp):
                                recon = dequant_nvfp4_from_disk_tensors(
                                    euq, pk_all[e], sc_all[e], gs_all[e : e + 1], k_orig,
                                    hblk=hblk, t_chan_scale=(cs_all[e] if cs_all is not None else None),
                                )
                                if hashlib.sha256(recon.tobytes()).hexdigest() != sha_list[e]:
                                    raise RuntimeError(f"Disk-reload NVFP4 MoE dequant SHA-256 mismatch on {base_k}[{e}]")
                                v_count += 1

            missing_keys = sorted(expected_export_keys - seen_keys)
            extra_keys = sorted(seen_keys - expected_export_keys)
            if missing_keys or extra_keys:
                raise RuntimeError(
                    f"Disk-reload key-set mismatch: missing={missing_keys[:8]}, extra={extra_keys[:8]}"
                )

            for members in shared_gs_groups:
                gs_vals = [seen_gscales[m] for m in members]
                if len(set(gs_vals)) != 1:
                    raise RuntimeError(f"Fusion-group weight_global_scale mismatch across {members}: {gs_vals}")

            # Validate the SERIALIZED config.json reloaded from disk against the
            # intended export recipe, activation-scale coverage, AND schema!
            with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as cf:
                disk_cfg = json.load(cf)

            if n_mats == 0 or v_count != n_mats:
                raise RuntimeError(f"Verification coverage incomplete: verified={v_count}, expected={n_mats}")

            ct_schema_ok = validate_serialized_nvfp4_config(
                disk_cfg,
                qcfg,
                expected_w4a4=bool(args.w4a4),
                verified_tensors=v_count,
                input_global_scale_count=input_global_scale_count,
                allow_unvalidated_schema=bool(args.allow_unvalidated_schema),
            )

            verify_status = "PASS" if ct_schema_ok else "INCOMPLETE_NO_SCHEMA_VALIDATOR"
            verification_info = {
                "enabled": True,
                "status": verify_status,
                "reloaded_from_disk": True,
                "o1_ram_streaming_verify": True,
                "verified_tensors": v_count,
                "expected_tensors": n_mats,
                "verified_exempt_keys": len(exempt_keys),
                "verified_fusion_groups": len(shared_gs_groups),
                "verified_input_global_scales": input_global_scale_count,
                "missing_keys": [],
                "extra_keys": [],
                "max_abs_err": round(inline_verify_max_err, 7),
                "compressed_tensors_schema_validated": ct_schema_ok,
            }
    else:
        # Experimental `.eukc v1` split-plane archive (`eukc-lm4` or `eukc-12gb` hybrid EUQ-4 + EUQ-3)
        eukc_path = os.path.join(out_dir, "model.eukc")
        recipe_tag = "euq-12gb-hybrid" if fmt == "eukc-12gb" else "euq-imix-lm4"
        meta_str = json.dumps({"base_model": base_model_id, "tier": args.tier, "format": fmt})
        writer = euq.lib.euq_llm_eukc_begin(
            os.path.basename(base_model_id.rstrip("/")).encode("utf-8"),
            recipe_tag.encode("utf-8"),
            ctypes.c_uint64(total_params * 2),
            meta_str.encode("utf-8"),
        )
        if not writer:
            raise RuntimeError(f"euq_llm_eukc_begin failed for {eukc_path}")

        quant_param_names = set()
        for name, _ in linears:
            quant_param_names.add(f"{name}.weight")
        for name, _ in fused_experts:
            quant_param_names.add(f"{name}.gate_up_proj")
            quant_param_names.add(f"{name}.down_proj")

        exempt_tensors: dict[str, torch.Tensor] = {}
        seen_exempt_ptrs: set[int] = set()
        for pname, param in model.named_parameters():
            if pname not in quant_param_names:
                t_ex = param.detach().cpu().contiguous()
                if t_ex.data_ptr() in seen_exempt_ptrs:
                    t_ex = t_ex.clone()
                seen_exempt_ptrs.add(t_ex.data_ptr())
                exempt_tensors[pname] = t_ex

        chan_scales_out: dict[str, torch.Tensor] = {}
        sqnr_vals: list[float] = []
        cos_vals: list[float] = []
        tensor_map: dict[str, dict] = {}
        used_short_names: set[str] = set()

        def make_unique_eukc_name(full_name: str, idx: int) -> str:
            s = full_name.replace("model.language_model.", "lm.").replace("model.layers.", "L.")
            s = s.replace(".layers.", ".L.").replace(".experts.", ".exp.").replace("gate_up_proj", "gu").replace("down_proj", "dn")
            cand = s[:62]
            if cand in used_short_names:
                suffix = f"#{idx}"
                cand = s[: 62 - len(suffix)] + suffix
            used_short_names.add(cand)
            return cand

        try:
            def commit_eukc_result(tname: str, w2d_size: int, res: dict, codec_label: str):
                nonlocal tot_bits, u_sig_tot, u_err_tot, w_sig_tot, w_err_tot, n_mats
                sq = float(res["weighted_sqnr_db"])
                u_sq = float(res["unweighted_sqnr_db"])
                # Exact C11-measured cosine and RMS relative error (NEVER SQNR-estimated!)
                cos_meas = float(res["weighted_cosine"] if res["weighted_cosine"] > 0.0 else res["unweighted_cosine"])
                rel_meas = float(res["rms_rel_err"])
                ename = make_unique_eukc_name(tname, n_mats)
                rc = euq.lib.euq_llm_eukc_add_tensor(
                    writer,
                    ename.encode("utf-8"),
                    ctypes.c_uint64(res["n"]),
                    ctypes.c_uint64(res["k_pad"]),
                    ctypes.byref(res["spec"]),
                    res["packed"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_size_t(res["packed"].size),
                    ctypes.c_float(sq),
                    ctypes.c_float(cos_meas),
                    ctypes.c_float(rel_meas),
                    ctypes.c_float(res["effective_bpw"]),
                )
                if rc != 0:
                    raise RuntimeError(f"euq_llm_eukc_add_tensor failed for {tname} ({ename})")
                sqnr_vals.append(sq)
                cos_vals.append(cos_meas)
                has_cs = bool(res["chosen_alpha"] > 0.0)
                if has_cs:
                    chan_scales_out[f"{tname}.euq_chan_scale"] = torch.from_numpy(res["chan_scale"]).to(torch.float32)
                tensor_map[ename] = {
                    "hf_name": tname,
                    "shape": [int(res["n"]), int(res["k"])],
                    "padded_shape": [int(res["n"]), int(res["k_pad"])],
                    "codec": codec_label,
                    "effective_bpw": round(float(res["effective_bpw"]), 4),
                    "weighted_sqnr_db": round(sq, 3),
                    "unweighted_sqnr_db": round(u_sq, 3),
                    "measured_cosine": round(cos_meas, 6),
                    "measured_rms_rel_err": round(rel_meas, 6),
                    "has_chan_scale": has_cs,
                }
                tot_bits += w2d_size * res["effective_bpw"]
                # Track weighted parameter-count averages cleanly for summary
                w_sig_tot += w2d_size * sq
                u_sig_tot += w2d_size * u_sq
                n_mats += 1

            moe_is_q3h = (fmt == "eukc-12gb")
            moe_label = "EUQ-iMix-Q3H" if moe_is_q3h else "EUQ-iMix-LM4"
            lm4_count = 0
            q3h_count = 0
            has_unfused_moe_linears = any(euq_graph.is_moe_expert_linear_name(n) for n, _ in linears)
            is_moe_model = bool(fused_experts) or has_unfused_moe_linears or (
                int(getattr(cfg, "num_experts", 0) or getattr(cfg, "num_local_experts", 0) or 0) > 1
            )

            for name, mod in linears:
                w_f32 = mod.weight.detach().to(device="cpu", dtype=torch.float32).numpy()
                mod._parameters["weight"] = None
                rms = rms_map.get(name)
                use_q3h = moe_is_q3h and euq_graph.is_moe_expert_linear_name(name)
                res = euq.pack_eukc_llm(w_f32, rms, is_q3h=use_q3h, cd_iters=2 if rms is not None else 0, u_ridge=0.05)
                commit_eukc_result(name, w_f32.size, res, "EUQ-iMix-Q3H" if use_q3h else "EUQ-iMix-LM4")
                if use_q3h:
                    q3h_count += 1
                else:
                    lm4_count += 1
                del w_f32, res

            n_workers = min(os.cpu_count() or 1, 32)
            for name, mod in fused_experts:
                n_exp = int(mod.num_experts)
                for proj_attr in ("gate_up_proj", "down_proj"):
                    w3 = getattr(mod, proj_attr).detach().to(device="cpu", dtype=torch.float32).numpy()
                    mod._parameters[proj_attr] = None

                    def _pack_exp_eukc(e_idx: int):
                        tname = f"{name}.{proj_attr}.{e_idx}"
                        rms = rms_map.get(tname)
                        return euq.pack_eukc_llm(
                            w3[e_idx], rms, is_q3h=moe_is_q3h, cd_iters=2 if rms is not None else 0, u_ridge=0.05
                        )

                    with ThreadPoolExecutor(max_workers=min(n_workers, n_exp)) as pool:
                        exp_results = list(pool.map(_pack_exp_eukc, range(n_exp)))
                    for e, res in enumerate(exp_results):
                        commit_eukc_result(f"{name}.{proj_attr}.{e}", w3[e].size, res, moe_label)
                        if moe_is_q3h:
                            q3h_count += 1
                        else:
                            lm4_count += 1
                    del w3, exp_results

            if (args.tier == "12gb" or moe_is_q3h) and is_moe_model and q3h_count == 0:
                raise RuntimeError(
                    "EUQ-12G hybrid MoE export assigned 0 matrices to EUQ-iMix-Q3H on an MoE model! "
                    "Check expert module discovery before shipping."
                )

            err_buf = ctypes.create_string_buffer(256)
            rc_fin = euq.lib.euq_llm_eukc_finalize(
                writer,
                eukc_path.encode("utf-8"),
                ctypes.c_float(tot_bits / max(1, quant_params)),
                ctypes.c_float(float(np.mean(sqnr_vals)) if sqnr_vals else 20.0),
                ctypes.c_float(float(np.min(sqnr_vals)) if sqnr_vals else 15.0),
                ctypes.c_float(float(np.mean(cos_vals)) if cos_vals else 0.99),
                ctypes.c_float(float(np.min(cos_vals)) if cos_vals else 0.98),
                err_buf,
                ctypes.c_size_t(256),
            )
            if rc_fin != 0:
                raise RuntimeError(f"euq_llm_eukc_finalize failed: {err_buf.value.decode('utf-8', 'replace')}")
        finally:
            euq.lib.euq_llm_eukc_free(writer)

        artifacts.append("model.eukc")
        # Persist 100% of exempt BF16 parameters in companion safetensors so archive is complete!
        exempt_expected_sha = {k: tensor_meta_sha256(k, t) for k, t in exempt_tensors.items()} if args.verify else {}
        exempt_path = os.path.join(out_dir, "exempt_bf16.safetensors")
        st_save_file(exempt_tensors, exempt_path, metadata={"format": "pt"})
        artifacts.append("exempt_bf16.safetensors")

        cs_expected_sha: dict[str, str] = {}
        cs_path = os.path.join(out_dir, "euq_chan_scales.safetensors")
        if chan_scales_out:
            if args.verify:
                cs_expected_sha = {k: tensor_meta_sha256(k, t) for k, t in chan_scales_out.items()}
            st_save_file(chan_scales_out, cs_path)
            artifacts.append("euq_chan_scales.safetensors")

        cfg_dict = cfg.to_dict()
        cfg_dict["euq_quantization_config"] = {
            "container": "model.eukc",
            "exempt_bf16_file": "exempt_bf16.safetensors",
            "format": fmt,
            "tier": args.tier,
            "experimental_archive": True,
            "attention_dense_codec": "EUQ-iMix-LM4 (4.25 bpw, G64, FWHT-64)",
            "moe_expert_codec": "EUQ-iMix-Q3H (3.25 bpw, G64, FWHT-64)" if moe_is_q3h else "EUQ-iMix-LM4 (4.25 bpw, G64, FWHT-64)",
        }
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2)
        artifacts.append("config.json")

        extra_manifest = {
            "experimental_archive": True,
            "exempt_bf16_file": "exempt_bf16.safetensors",
            "n_exempt_tensors": len(exempt_tensors),
            "codec_histogram": {"lm4_count": lm4_count, "q3h_count": q3h_count},
            "tensor_map": tensor_map,
        }

        if args.verify:
            repo_root = Path(__file__).resolve().parent.parent
            cli_out = Path(tempfile.gettempdir()) / "euq-convert-lib"
            cli_bin = cli_out / "euq-cli"
            if not cli_bin.is_file():
                subprocess.run(["make", "-C", str(repo_root), f"OUT={cli_out}", "build"], check=True)
            # Structural CRC32C verification (experimental archives carry UNVERIFIED runtime verdict)
            vout = subprocess.check_output([str(cli_bin), "verify", eukc_path, "--json"], text=True)
            vjson = json.loads(vout)
            if not vjson.get("ok") or int(vjson.get("n_tensors", -1)) != n_mats or n_mats == 0:
                raise RuntimeError(f"euq-cli verify FAILED: {vout}")
            # Verify companion exempt_bf16.safetensors exact key set + name/shape/dtype/bytes SHA-256
            reloaded_ex = st_load_file(exempt_path, device="cpu")
            if set(reloaded_ex.keys()) != set(exempt_expected_sha.keys()):
                missing_ex = sorted(set(exempt_expected_sha.keys()) - set(reloaded_ex.keys()))
                extra_ex = sorted(set(reloaded_ex.keys()) - set(exempt_expected_sha.keys()))
                raise RuntimeError(f"exempt_bf16.safetensors key mismatch: missing={missing_ex[:8]}, extra={extra_ex[:8]}")
            for k, t in reloaded_ex.items():
                if tensor_meta_sha256(k, t) != exempt_expected_sha[k]:
                    raise RuntimeError(f"exempt_bf16.safetensors metadata/SHA-256 mismatch on '{k}'")
            # Verify companion euq_chan_scales.safetensors if present
            verified_cs = 0
            if cs_expected_sha:
                reloaded_cs = st_load_file(cs_path, device="cpu")
                if set(reloaded_cs.keys()) != set(cs_expected_sha.keys()):
                    raise RuntimeError("euq_chan_scales.safetensors key mismatch on disk reload")
                for k, t in reloaded_cs.items():
                    if tensor_meta_sha256(k, t) != cs_expected_sha[k]:
                        raise RuntimeError(f"euq_chan_scales.safetensors metadata/SHA-256 mismatch on '{k}'")
                verified_cs = len(reloaded_cs)
            verification_info = {
                "enabled": True,
                "status": "PASS",
                "verification_scope": "structural_crc32c_and_companion_sha256",
                "reloaded_from_disk": True,
                "verified_tensors": int(vjson.get("n_tensors", n_mats)),
                "expected_tensors": n_mats,
                "verified_exempt_keys": len(reloaded_ex),
                "verified_chan_scale_keys": verified_cs,
                "missing_keys": [],
                "extra_keys": [],
                "max_abs_err": None,
                "eukc_cli_verify": vjson,
            }

    eff_bpw_q = tot_bits / max(1, quant_params)
    q_bytes = quant_params * (eff_bpw_q / 8.0)
    exempt_bytes = exempt_params * 2.0
    tot_bytes = q_bytes + exempt_bytes
    bf16_tot_bytes = total_params * 2.0
    eff_bpw_all = (tot_bytes * 8.0) / max(1, total_params)

    if fmt in ("nvfp4-stock", "nvfp4-plus"):
        w_sqnr_db = 10.0 * math.log10((w_sig_tot + 1e-30) / max(w_err_tot, 1e-30)) if w_err_tot > 1e-30 else 99.0
        u_sqnr_db = 10.0 * math.log10((u_sig_tot + 1e-30) / max(u_err_tot, 1e-30)) if u_err_tot > 1e-30 else 99.0
    else:
        w_sqnr_db = w_sig_tot / max(1, quant_params)
        u_sqnr_db = u_sig_tot / max(1, quant_params)

    tier_label = "Tier 1: Best Pound-for-Pound" if args.tier == "p4p" else "Tier 2: 12 GB Card Tier"
    manifest = {
        "schema_version": 2,
        "base_model": base_model_id,
        "architecture": archs,
        "tier": args.tier,
        "tier_label": tier_label,
        "format": fmt,
        "rotation": "none" if fmt == "nvfp4-stock" else (args.rotation if fmt == "nvfp4-plus" else "hadamard64"),
        "total_params": int(total_params),
        "quantized_params": int(quant_params),
        "exempt_params": int(exempt_params),
        "quantized_param_fraction": round(quant_params / max(1, total_params), 4),
        "n_quant_matrices": n_mats,
        "effective_bpw_quant": round(eff_bpw_q, 4),
        "effective_bpw_total": round(eff_bpw_all, 4),
        "bf16_total_gib": round(bf16_tot_bytes / (1 << 30), 4),
        "estimated_quant_gib": round(q_bytes / (1 << 30), 4),
        "estimated_total_gib": round(tot_bytes / (1 << 30), 4),
        "compression_vs_bf16_total": round(bf16_tot_bytes / max(1.0, tot_bytes), 3),
        "weighted_output_sqnr_db": round(w_sqnr_db, 3),
        "unweighted_weight_sqnr_db": round(u_sqnr_db, 3),
        "calibration": calib_meta,
        "verified": verification_info["status"] == "PASS",
        "verify_max_abs_err": verification_info["max_abs_err"],
        "verification": verification_info,
        "provenance": {
            "euq_convert_sha256": euq_graph.sha256_file(__file__),
            "euq_graph_sha256": euq_graph.sha256_file(euq_graph.__file__),
            "libeuq_imix_sha256": euq_graph.sha256_file(lib_path),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
        "artifacts": artifacts,
        "elapsed_s": round(time.time() - t0, 2),
        **extra_manifest,
    }

    with open(os.path.join(out_dir, "euq_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(render_model_card(manifest, base_model_id, args.push_to_hub))

    err_disp = (
        f"{verification_info['max_abs_err']:.2e}"
        if isinstance(verification_info.get("max_abs_err"), (int, float))
        else "n/a"
    )
    print(
        f"[euq-convert DONE] {out_dir} | {n_mats} mats | {eff_bpw_q:.3f} bpw quant / {eff_bpw_all:.3f} bpw total | "
        f"{manifest['estimated_total_gib']:.2f} GiB ({manifest['compression_vs_bf16_total']:.2f}x vs BF16) | "
        f"wSQNR={manifest['weighted_output_sqnr_db']:.2f} dB uSQNR={manifest['unweighted_weight_sqnr_db']:.2f} dB | "
        f"verify={verification_info['status']} ({verification_info['verified_tensors']}/{verification_info['expected_tensors']}, err={err_disp}) | "
        f"{manifest['elapsed_s']:.1f}s",
        flush=True,
    )

    if args.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.push_to_hub, private=args.private, exist_ok=True)
        api.upload_folder(
            repo_id=args.push_to_hub,
            folder_path=out_dir,
            commit_message=f"Upload EUQ v2.1 ({tier_label}, {fmt}) quantized checkpoint",
        )
        print(f"[euq-convert] Uploaded checkpoint -> https://huggingface.co/{args.push_to_hub}", flush=True)

    gc.collect()


if __name__ == "__main__":
    main()
