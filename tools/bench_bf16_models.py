#!/usr/bin/env python3
"""Multi-Model Raw-BF16 Benchmark Harness for `eureka-quant` (EUQ v2.1).

Evaluates compiled C11 `eureka-quant` codecs (`libeuq_imix.so` / `.dylib`) head-to-head
against raw BF16, Stock RTN NVFP4 (4.50 bpw), and Published NVFP4 4/6 (4.50 bpw,
arXiv:2512.02010 §3.1 A/1536 bound) across W4A16/W4A8 weight quantization and
causal-static train-calibrated W4A4 activation-quantization simulation on
HuggingFace raw-BF16 checkpoints.

Metrics collected per method (strictly disjoint splits):
  - Calibration: diagonal `imatrix` E[x_j^2] and static amax collected ONLY on
    `wikitext-2-raw-v1/train.txt`.
  - Fair common SQNR: global energy-ratio unweighted SQNR and held-out
    activation-weighted SQNR evaluated identically on disjoint `validation.txt`.
  - Held-out WikiText-2 test PPL, mean predictive entropy, and a matched 4-chunk
    Wikipedia KL/Top-1/NLL probe vs. BF16.
  - Multi-prompt Logit KL(BF16 || quant), p99 KL, Top-1 agreement, and logit cosine
    across 5 diverse prompts starting cleanly at the 1st generated token.
  - Verbatim greedy prose generation (temp=0, default 512 new tokens) with EOS
    tracking, coherence checks, strict final-answer arithmetic grading, Python
    AST parsing, and opt-in `--exec-generated-python` hardened 6-case unit tests.
  - Built-in startup self-tests verifying:
      (0) 126/126 finite positive UE4M3FN RN-even midpoints vs. C11.
      (1) Zero-quant W4A4 identity round-trip (rel < 1e-5, abs < 5e-5).
      (2) Dynamic W4A4 GPU/CPU hook vs. C11 `euq_nvfp4_matmul_w4a4` oracle (>120 dB).
      (3) C11 scalar-vs-batch API parity (hblk=0) & causal-static future-token invariance.
"""

import argparse
import ast
import ctypes
import gc
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euq_graph

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


# ============================================================================
# C11 `libeuq_imix.so` ctypes Bindings
# ============================================================================

EUQ_BATCH_NVFP4_RTN = 0
EUQ_BATCH_NVFP4_46 = 1
EUQ_BATCH_EUQ_NVFP4_PLUS = 2
EUQ_BATCH_EUQ_LM4 = 3
EUQ_BATCH_EUQ_IMIX_LM4 = 4
EUQ_BATCH_EUQ_IMIX_Q3H = 5
EUQ_BATCH_EUQ_IMIX_Q25H = 6
EUQ_BATCH_EUQ_NVFP4_STOCK = 7

EUQ_NVFP4_STOCK_RTN = 0
EUQ_NVFP4_FOUR_OVER_SIX = 1
EUQ_NVFP4_EUQ_PLUS = 2

EUQ_LLM_RHT_SEED = 0  # 0 => C11 resolves canonical EUQ_LLM_RHT_SEED from include/euq_llm.h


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


class EuqLib:
    def __init__(self, lib_path: str):
        self.path = lib_path
        lib = ctypes.CDLL(lib_path)
        self.lib = lib

        lib.euq_e4m3fn_u_to_f32.argtypes = [ctypes.c_uint8]
        lib.euq_e4m3fn_u_to_f32.restype = ctypes.c_float

        lib.euq_f32_to_e4m3fn_u.argtypes = [ctypes.c_float]
        lib.euq_f32_to_e4m3fn_u.restype = ctypes.c_uint8

        lib.euq_batch_opts_default.argtypes = [ctypes.c_int, ctypes.POINTER(EuqBatchOpts)]
        lib.euq_batch_opts_default.restype = None

        lib.euq_batch_padded_k.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64]
        lib.euq_batch_padded_k.restype = ctypes.c_uint64

        lib.euq_imix_fill_rht_signs.argtypes = [
            ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
        ]
        lib.euq_imix_fill_rht_signs.restype = ctypes.c_int

        lib.euq_imix_fill_wht_matrix.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        lib.euq_imix_fill_wht_matrix.restype = ctypes.c_int

        lib.euq_imix_batch_quant_dequant.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(EuqBatchOpts),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(EuqBatchResult),
        ]
        lib.euq_imix_batch_quant_dequant.restype = ctypes.c_int

        lib.euq_imix_batch_quant_dequant_3d.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(EuqBatchOpts),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(EuqBatchResult),
        ]
        lib.euq_imix_batch_quant_dequant_3d.restype = ctypes.c_int

        lib.euq_nvfp4_opts_default.argtypes = [ctypes.c_int, ctypes.POINTER(EuqNvfp4Opts)]
        lib.euq_nvfp4_opts_default.restype = None

        lib.euq_nvfp4_quantize.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(EuqNvfp4Opts),
            ctypes.POINTER(EuqNvfp4Matrix),
        ]
        lib.euq_nvfp4_quantize.restype = ctypes.c_int

        lib.euq_nvfp4_dequant.argtypes = [
            ctypes.POINTER(EuqNvfp4Matrix),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.euq_nvfp4_dequant.restype = ctypes.c_int

        lib.euq_nvfp4_matmul_w4a4.argtypes = [
            ctypes.POINTER(EuqNvfp4Matrix),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.euq_nvfp4_matmul_w4a4.restype = ctypes.c_int

        lib.euq_nvfp4_free.argtypes = [ctypes.POINTER(EuqNvfp4Matrix)]
        lib.euq_nvfp4_free.restype = None

        self.e4m3_lut = np.array(
            [float(lib.euq_e4m3fn_u_to_f32(b)) for b in range(127)], dtype=np.float32
        )

    def rht_signs(self, k: int, seed: int = EUQ_LLM_RHT_SEED) -> np.ndarray:
        arr = np.empty(k, dtype=np.float32)
        rc = self.lib.euq_imix_fill_rht_signs(
            ctypes.c_uint64(k),
            ctypes.c_uint32(seed),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"euq_imix_fill_rht_signs failed (k={k})")
        return arr

    def wht_matrix(self, b: int) -> np.ndarray:
        arr = np.empty((b, b), dtype=np.float32)
        rc = self.lib.euq_imix_fill_wht_matrix(
            ctypes.c_uint32(b),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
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
        assert w_f32.ndim == 2 and w_f32.dtype == np.float32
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
            assert rms_c.shape == (k,)
            rms_ptr = rms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self.lib.euq_imix_batch_quant_dequant(
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(n),
            ctypes.c_uint64(k),
            rms_ptr,
            ctypes.byref(opts),
            w_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"euq_imix_batch_quant_dequant failed (codec={codec}, shape=({n},{k}))")
        return w_out, s_out, res

    def batch_quant_dequant_3d(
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
        assert w_f32.ndim == 3 and w_f32.dtype == np.float32
        w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
        e_cnt, n, k = w_c.shape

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
        w_out = np.empty((e_cnt, n, out_cols), dtype=np.float32)
        s_out = np.empty((e_cnt, out_cols), dtype=np.float32)
        res_arr = (EuqBatchResult * e_cnt)()

        rms_ptr = None
        rms_c = None
        if act_rms is not None:
            rms_c = np.ascontiguousarray(act_rms, dtype=np.float32)
            assert rms_c.shape == (e_cnt, k)
            rms_ptr = rms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self.lib.euq_imix_batch_quant_dequant_3d(
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(e_cnt),
            ctypes.c_uint64(n),
            ctypes.c_uint64(k),
            rms_ptr,
            ctypes.byref(opts),
            w_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            res_arr,
        )
        if rc != 0:
            raise RuntimeError(f"euq_imix_batch_quant_dequant_3d failed (codec={codec}, shape=({e_cnt},{n},{k}))")
        return w_out, s_out, res_arr


# ============================================================================
# Method Specifications
# ============================================================================

METHOD_SPECS = {
    "bf16": {
        "display": "BF16 (Raw)",
        "codec": None,
        "bpw": 16.0,
        "w4a4": False,
        "hblk": 0,
        "use_calib": False,
    },
    "nvfp4_rtn": {
        "display": "NVFP4-RTN (W4A16)",
        "codec": EUQ_BATCH_NVFP4_RTN,
        "bpw": 4.50,
        "w4a4": False,
        "hblk": 0,
        "use_calib": False,
    },
    "nvfp4_46": {
        "display": "NVFP4-4/6 (W4A16, 256-bound)",
        "codec": EUQ_BATCH_NVFP4_46,
        "bpw": 4.50,
        "w4a4": False,
        "hblk": 0,
        "use_calib": False,
    },
    "euq_nvfp4_stock": {
        "display": "EUQ-NVFP4-Stock (W4A16, Stock-vLLM)",
        "codec": EUQ_BATCH_EUQ_NVFP4_STOCK,
        "bpw": 4.50,
        "w4a4": False,
        "hblk": 0,
        "use_calib": True,
        "stock_graph_fold": True,
    },
    "euq_nvfp4_plus": {
        "display": "EUQ-NVFP4+ (W4A16)",
        "codec": EUQ_BATCH_EUQ_NVFP4_PLUS,
        "bpw": 4.50,
        "w4a4": False,
        "hblk": 16,
        "use_calib": True,
    },
    "euq_lm4": {
        "display": "EUQ-LM4 (W4A16)",
        "codec": EUQ_BATCH_EUQ_LM4,
        "bpw": 4.25,
        "w4a4": False,
        "hblk": 64,
        "use_calib": False,
    },
    "euq_imix_lm4": {
        "display": "EUQ-iMix-LM4 (W4A16)",
        "codec": EUQ_BATCH_EUQ_IMIX_LM4,
        "bpw": 4.25,
        "w4a4": False,
        "hblk": 64,
        "use_calib": True,
    },
    "euq_imix_q3h": {
        "display": "EUQ-iMix-Q3H (W4A16)",
        "codec": EUQ_BATCH_EUQ_IMIX_Q3H,
        "bpw": 3.25,
        "w4a4": False,
        "hblk": 64,
        "use_calib": True,
    },
    "euq_12g_mix": {
        "display": "EUQ-12G-Mix (EUQ-4 Attn + EUQ-3 MoE)",
        "codec": EUQ_BATCH_EUQ_IMIX_LM4,
        "moe_codec": EUQ_BATCH_EUQ_IMIX_Q3H,
        "bpw": 3.32,
        "w4a4": False,
        "hblk": 64,
        "use_calib": True,
    },
    "nvfp4_rtn_w4a4": {
        "display": "NVFP4-RTN (W4A4)",
        "codec": EUQ_BATCH_NVFP4_RTN,
        "bpw": 4.50,
        "w4a4": True,
        "w4a4_act_mode": "rtn",
        "hblk": 0,
        "use_calib": False,
    },
    "nvfp4_46_w4a4": {
        "display": "NVFP4-4/6 (W4A4)",
        "codec": EUQ_BATCH_NVFP4_46,
        "bpw": 4.50,
        "w4a4": True,
        "w4a4_act_mode": "46",
        "hblk": 0,
        "use_calib": False,
    },
    "euq_nvfp4_plus_w4a4": {
        "display": "EUQ-NVFP4+ (W4A4)",
        "codec": EUQ_BATCH_EUQ_NVFP4_PLUS,
        "bpw": 4.50,
        "w4a4": True,
        "w4a4_act_mode": "euq_plus",
        "hblk": 16,
        "use_calib": True,
    },
}

DEFAULT_METHODS = [
    "bf16",
    "nvfp4_rtn",
    "nvfp4_46",
    "euq_nvfp4_stock",
    "euq_nvfp4_plus",
    "euq_lm4",
    "euq_imix_lm4",
    "euq_imix_q3h",
    "nvfp4_rtn_w4a4",
    "nvfp4_46_w4a4",
    "euq_nvfp4_plus_w4a4",
]


# ============================================================================
# Exact GPU OCP FP4 E2M1 + UE4M3FN W4A4 Activation Quantizer
# ============================================================================

class GpuW4A4Context:
    """Exact vectorized GPU OCP FP4 E2M1 + g=16 UE4M3FN activation quantizer
    matching `src/euq_imix.c:euq_nvfp4_matmul_w4a4` bit-for-bit."""

    def __init__(self, euq: EuqLib, device: torch.device):
        self.euq = euq
        self.device = device
        self.e4m3_lut = torch.from_numpy(euq.e4m3_lut).to(device=device, dtype=torch.float32)
        self.h16 = torch.from_numpy(euq.wht_matrix(16)).to(device=device, dtype=torch.float32)
        self._signs_cache: dict[int, torch.Tensor] = {}

    def get_signs(self, k_pad: int) -> torch.Tensor:
        t = self._signs_cache.get(k_pad)
        if t is None:
            t = torch.from_numpy(self.euq.rht_signs(k_pad)).to(device=self.device, dtype=torch.float32)
            self._signs_cache[k_pad] = t
        return t

    @staticmethod
    def quant_fp4_e2m1(val: torch.Tensor) -> torch.Tensor:
        """Exact OCP IEEE RN-even FP4 E2M1 quantization matching `euq_f32_to_fp4_e2m1`."""
        sgn = torch.sign(val)
        a = val.abs()
        # Exact tie-to-even thresholds matching src/euq_imix.c:euq_f32_to_fp4_e2m1:
        #   <=0.25 -> 0.0 (even 0), <0.75 -> 0.5 (odd 1), <=1.25 -> 1.0 (even 2),
        #   <1.75 -> 1.5 (odd 3), <=2.50 -> 2.0 (even 4), <3.50 -> 3.0 (odd 5),
        #   <=5.00 -> 4.0 (even 6), >5.00 -> 6.0 (odd 7)
        q = torch.where(a <= 0.25, 0.0,
            torch.where(a < 0.75, 0.5,
            torch.where(a <= 1.25, 1.0,
            torch.where(a < 1.75, 1.5,
            torch.where(a <= 2.50, 2.0,
            torch.where(a < 3.50, 3.0,
            torch.where(a <= 5.00, 4.0, 6.0)))))))
        return q * sgn

    def f32_to_e4m3_idx(self, val: torch.Tensor) -> torch.Tensor:
        """Exact IEEE round-to-nearest-even UE4M3FN index in [0..126] matching `euq_f32_to_e4m3fn_u`."""
        v = val.clamp(min=0.0, max=448.0)
        hi = torch.searchsorted(self.e4m3_lut, v).clamp(max=126)
        lo = (hi - 1).clamp(min=0)
        v_lo = self.e4m3_lut[lo]
        v_hi = self.e4m3_lut[hi]
        d_hi = v_hi - v
        d_lo = v - v_lo
        # IEEE round-to-nearest-even: on exact tie, pick the even code index
        pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((lo & 1) == 1))
        return torch.where(pick_hi, hi, lo)

    def quantize_act(
        self,
        x: torch.Tensor,
        act_mode: str,
        s_inv: torch.Tensor | None = None,
        use_h16: bool = False,
        fixed_gs: float | None = None,
        allow_dynamic_fallback: bool = True,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        k_in = orig_shape[-1]
        x2d = x.reshape(-1, k_in).to(torch.float32)
        k_pad = ((k_in + 15) // 16) * 16
        if k_pad != k_in:
            x2d = F.pad(x2d, (0, k_pad - k_in))

        if s_inv is not None:
            x2d = x2d * s_inv
        if use_h16:
            signs = self.get_signs(k_pad)
            x2d = (x2d * signs).view(-1, k_pad // 16, 16) @ self.h16
            x2d = x2d.reshape(-1, k_pad)

        if fixed_gs is not None:
            gs = float(fixed_gs)
            if not math.isfinite(gs) or gs <= 1e-30:
                if not allow_dynamic_fallback:
                    raise RuntimeError(f"Invalid static causal W4A4 global_scale={gs!r}")
                return torch.zeros((*orig_shape[:-1], k_pad), device=x.device, dtype=orig_dtype)
        else:
            if not allow_dynamic_fallback:
                raise RuntimeError(
                    "Static causal W4A4 evaluation requires a resolved positive fixed_gs; "
                    "dynamic batch-amax fallback is forbidden."
                )
            x_amax = float(x2d.abs().max().item()) if x2d.numel() > 0 else 0.0
            if x_amax <= 1e-30:
                return x2d.reshape(*orig_shape[:-1], k_pad).to(orig_dtype)
            if act_mode == "rtn":
                gs = x_amax / (6.0 * 448.0)
            elif act_mode == "46":
                # Published Four-Over-Six (arXiv:2512.02010 §3.1): max block scale = 256
                gs = x_amax / (6.0 * 256.0)
            else:
                gs = x_amax / (3.5 * 448.0)

        if act_mode == "rtn":
            xb = x2d.view(-1, 16)
            bmax = xb.abs().amax(dim=-1)
            idx = self.f32_to_e4m3_idx(bmax / (6.0 * gs))
            sc = (self.e4m3_lut[idx] * gs).unsqueeze(-1)
            inv = torch.where(sc > 0.0, 1.0 / sc.clamp(min=1e-38), torch.zeros_like(sc))
            xq = self.quant_fp4_e2m1(xb * inv) * sc
            return xq.reshape(*orig_shape[:-1], k_pad).to(orig_dtype)

        if act_mode == "46":
            xb = x2d.view(-1, 16)
            bmax = xb.abs().amax(dim=-1)
            idx6 = self.f32_to_e4m3_idx(bmax / (6.0 * gs))
            sc6 = (self.e4m3_lut[idx6] * gs).unsqueeze(-1)
            inv6 = torch.where(sc6 > 0.0, 1.0 / sc6.clamp(min=1e-38), torch.zeros_like(sc6))
            q6 = self.quant_fp4_e2m1(xb * inv6) * sc6
            e6 = (xb - q6).square().sum(dim=-1)

            idx4 = self.f32_to_e4m3_idx(bmax / (4.0 * gs))
            sc4 = (self.e4m3_lut[idx4] * gs).unsqueeze(-1)
            inv4 = torch.where(sc4 > 0.0, 1.0 / sc4.clamp(min=1e-38), torch.zeros_like(sc4))
            q4 = self.quant_fp4_e2m1(xb * inv4) * sc4
            e4 = (xb - q4).square().sum(dim=-1)

            xq = torch.where((e4 < e6).unsqueeze(-1), q4, q6)
            return xq.reshape(*orig_shape[:-1], k_pad).to(orig_dtype)

        # act_mode == "euq_plus": exact dense UE4M3FN tick search matching nvfp4_quant_blk16_euq_plus
        xb = x2d.view(-1, 16)
        bmax = xb.abs().amax(dim=-1)
        brms = xb.square().mean(dim=-1).sqrt()
        idx_a0 = self.f32_to_e4m3_idx(bmax / (6.0 * gs)).clamp(min=1)
        idx_a4 = self.f32_to_e4m3_idx(bmax / (4.0 * gs)).clamp(min=1)
        all_cands = torch.stack([
            idx_a0,
            self.f32_to_e4m3_idx(bmax / (5.4 * gs)).clamp(min=1),
            self.f32_to_e4m3_idx(bmax / (4.8 * gs)).clamp(min=1),
            self.f32_to_e4m3_idx(bmax / (4.3 * gs)).clamp(min=1),
            idx_a4,
            self.f32_to_e4m3_idx(bmax / (3.6 * gs)).clamp(min=1),
            self.f32_to_e4m3_idx(bmax / (3.2 * gs)).clamp(min=1),
            self.f32_to_e4m3_idx(bmax / (2.8 * gs)).clamp(min=1),
            self.f32_to_e4m3_idx((brms * 0.42) / gs).clamp(min=1),
            self.f32_to_e4m3_idx((brms * 0.50) / gs).clamp(min=1),
            self.f32_to_e4m3_idx((brms * 0.58) / gs).clamp(min=1),
            self.f32_to_e4m3_idx((brms * 0.68) / gs).clamp(min=1),
            (idx_a0 - 1).clamp(min=1, max=126),
            (idx_a0 + 1).clamp(min=1, max=126),
            (idx_a4 - 1).clamp(min=1, max=126),
            (idx_a4 + 1).clamp(min=1, max=126),
        ], dim=0)  # [16, n_blk]
        zero_blk = (bmax <= 1e-30).unsqueeze(-1)
        n_blk = xb.shape[0]
        # Chunk across candidates only for huge prefill tensors to cap peak VRAM < 300 MB
        chunk = 16 if n_blk <= 32768 else 4
        best_err = torch.full((n_blk,), float("inf"), device=self.device, dtype=torch.float32)
        best_q = torch.zeros_like(xb)
        for c0 in range(0, 16, chunk):
            c_idx = all_cands[c0 : c0 + chunk]  # [C, n_blk]
            sc = (self.e4m3_lut[c_idx] * gs).unsqueeze(-1)  # [C, n_blk, 1]
            inv = torch.where(sc > 0.0, 1.0 / sc.clamp(min=1e-38), torch.zeros_like(sc))
            qc = self.quant_fp4_e2m1(xb.unsqueeze(0) * inv) * sc  # [C, n_blk, 16]
            ec = (xb.unsqueeze(0) - qc).square().sum(dim=-1)  # [C, n_blk]
            min_e, arg_e = ec.min(dim=0)  # [n_blk]
            better = min_e < best_err
            best_err = torch.where(better, min_e, best_err)
            picked = qc[arg_e, torch.arange(n_blk, device=self.device)]
            best_q = torch.where(better.unsqueeze(-1), picked, best_q)
        best_q = torch.where(zero_blk, torch.zeros_like(best_q), best_q)
        return best_q.reshape(*orig_shape[:-1], k_pad).to(orig_dtype)


def run_w4a4_self_test(euq: EuqLib, device: torch.device) -> dict:
    """Verify:
      (0) All 126/126 finite positive UE4M3FN midpoints match C11 RN-even bit-for-bit.
      (1) Zero-quant identity round-trip (s + 1/s + signs + H_16): rel < 1e-5 & abs < 5e-5.
      (2) Dynamic W4A4 GPU/CPU hook vs C11 `euq_nvfp4_matmul_w4a4` oracle: max_err <= 1e-4 & SQNR >= 120 dB.
      (3) C11 scalar-vs-batch API parity (`euq_nvfp4_quantize` hblk=0 vs `EUQ_BATCH_EUQ_NVFP4_STOCK`).
      (4) Causal-static W4A4 future-token invariance & fail-closed rejection of `fixed_gs=None`.
    """
    ctx = GpuW4A4Context(euq, device)

    # Test 0: 126/126 finite positive E4M3FN midpoints RN-even parity
    lut = euq.e4m3_lut
    mids = np.array([(float(lut[i]) + float(lut[i + 1])) * 0.5 for i in range(126)], dtype=np.float32)
    c_codes = np.array([int(euq.lib.euq_f32_to_e4m3fn_u(float(v))) for v in mids], dtype=np.int64)
    py_codes = ctx.f32_to_e4m3_idx(torch.from_numpy(mids).to(device)).cpu().numpy()
    mid_matches = int(np.sum(c_codes == py_codes))
    if mid_matches != 126:
        bad = [(i, int(c_codes[i]), int(py_codes[i])) for i in range(126) if c_codes[i] != py_codes[i]][:8]
        raise RuntimeError(f"E4M3FN RN-even midpoint parity FAILED: {mid_matches}/126 (first diffs: {bad})")

    rng = np.random.default_rng(20261222)
    m, n, k = 16, 48, 128
    w_np = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    x_np = rng.standard_normal((m, k)).astype(np.float32)
    x_np[:, [3, 41, 97]] *= 80.0
    rms_np = np.sqrt(np.mean(x_np ** 2, axis=0)).astype(np.float32)

    # Test 1: Exact zero-quant identity round-trip: H16(x/s) @ H16(W*s)^T == x @ W^T
    med = float(np.median(rms_np))
    s_np = np.clip((rms_np / med) ** 0.5, 0.25, 16.0).astype(np.float32)
    signs_t = ctx.get_signs(k)
    s_t = torch.from_numpy(s_np).to(device)
    x_t = torch.from_numpy(x_np).to(device)
    w_t = torch.from_numpy(w_np).to(device)

    y_ref = x_t @ w_t.T
    x_rot = ((x_t / s_t) * signs_t).view(m, k // 16, 16) @ ctx.h16
    w_rot = ((w_t * s_t) * signs_t).view(n, k // 16, 16) @ ctx.h16
    y_id = x_rot.reshape(m, k) @ w_rot.reshape(n, k).T
    id_max_err = float((y_ref - y_id).abs().max().item())
    id_rel_err = id_max_err / max(1.0, float(y_ref.abs().max().item()))
    if id_rel_err >= 1e-5 or id_max_err >= 5e-5:
        raise RuntimeError(
            f"W4A4 zero-quant identity round-trip FAILED: max_err={id_max_err:.3e}, rel_err={id_rel_err:.3e}"
        )

    # Test 2: PyTorch GPU W4A4 vs C11 euq_nvfp4_matmul_w4a4 across RTN, 4/6, EUQ-NVFP4+
    oracle_stats = {}
    for label, c_mode, b_codec, act_mode, hblk in [
        ("nvfp4_rtn_w4a4", EUQ_NVFP4_STOCK_RTN, EUQ_BATCH_NVFP4_RTN, "rtn", 0),
        ("nvfp4_46_w4a4", EUQ_NVFP4_FOUR_OVER_SIX, EUQ_BATCH_NVFP4_46, "46", 0),
        ("euq_nvfp4_plus_w4a4", EUQ_NVFP4_EUQ_PLUS, EUQ_BATCH_EUQ_NVFP4_PLUS, "euq_plus", 16),
    ]:
        w_rq, s_rq, res = euq.batch_quant_dequant(
            w_np, rms_np if c_mode == EUQ_NVFP4_EUQ_PLUS else None,
            b_codec, hadamard_blk=hblk, w4a4_mode=1, return_rotated=1, cd_iters=2, u_ridge=0.05,
        )
        nvo = EuqNvfp4Opts()
        euq.lib.euq_nvfp4_opts_default(c_mode, ctypes.byref(nvo))
        nvo.hadamard_blk = hblk
        nvo.w4a4_mode = 1
        nvo.alpha_override = res.chosen_alpha
        nvo.s_min = 0.25
        nvo.s_max = 16.0
        nvo.cd_iters = 2 if c_mode == EUQ_NVFP4_EUQ_PLUS else 0
        nvo.u_ridge = 0.05
        nvo.global_scale_override = 0.0
        mat = EuqNvfp4Matrix()
        rc = euq.lib.euq_nvfp4_quantize(
            w_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n, k,
            rms_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if c_mode == EUQ_NVFP4_EUQ_PLUS else None,
            ctypes.byref(nvo), ctypes.byref(mat),
        )
        assert rc == 0
        y_c = np.empty((m, n), dtype=np.float32)
        rc2 = euq.lib.euq_nvfp4_matmul_w4a4(
            ctypes.byref(mat),
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m, y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        euq.lib.euq_nvfp4_free(ctypes.byref(mat))
        assert rc2 == 0

        s_inv_t = (1.0 / torch.from_numpy(s_rq).to(device)) if c_mode == EUQ_NVFP4_EUQ_PLUS else None
        xq_gpu = ctx.quantize_act(x_t, act_mode, s_inv=s_inv_t, use_h16=(hblk == 16))
        y_gpu = (xq_gpu @ torch.from_numpy(w_rq).to(device).T).cpu().numpy()

        diff = np.abs(y_c - y_gpu)
        max_err = float(diff.max())
        cos = float(np.dot(y_c.ravel(), y_gpu.ravel()) / (np.linalg.norm(y_c) * np.linalg.norm(y_gpu) + 1e-12))
        sqnr = float(10.0 * np.log10((np.sum(y_c ** 2) + 1e-12) / (np.sum((y_c - y_gpu) ** 2) + 1e-12)))
        oracle_stats[label] = {"max_abs_err": round(max_err, 7), "cosine": round(cos, 8), "sqnr_db": round(sqnr, 2)}
        if max_err > 1e-4 or sqnr < 120.0:
            raise RuntimeError(f"W4A4 GPU-vs-C11 parity FAILED for {label}: cos={cos}, sqnr={sqnr:.2f}dB, max_err={max_err}")

    # Test 3: Zero exporter-vs-benchmark drift (euq_nvfp4_quantize hblk=0 vs EUQ_BATCH_EUQ_NVFP4_STOCK, u_ridge=0.05)
    w_bat, _, _ = euq.batch_quant_dequant(
        w_np, rms_np, EUQ_BATCH_EUQ_NVFP4_STOCK,
        hadamard_blk=0, w4a4_mode=0, return_rotated=0, cd_iters=0, u_ridge=0.05, alpha_override=0.0,
    )
    nvo3 = EuqNvfp4Opts()
    euq.lib.euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, ctypes.byref(nvo3))
    nvo3.hadamard_blk = 0
    nvo3.alpha_override = 0.0
    nvo3.cd_iters = 0
    nvo3.u_ridge = 0.05
    nvo3.global_scale_override = 0.0
    mat3 = EuqNvfp4Matrix()
    assert euq.lib.euq_nvfp4_quantize(
        w_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, k,
        rms_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(nvo3), ctypes.byref(mat3),
    ) == 0
    w_exp = np.empty((n, k), dtype=np.float32)
    assert euq.lib.euq_nvfp4_dequant(ctypes.byref(mat3), w_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0
    euq.lib.euq_nvfp4_free(ctypes.byref(mat3))
    exp_diffs = int(np.sum(w_bat != w_exp))
    if exp_diffs != 0:
        raise RuntimeError(f"Exporter-vs-benchmark drift detected: {exp_diffs}/{w_bat.size} diffs")

    # Test 4: Causal-static W4A4 future-token invariance + fail-closed rejection of dynamic fallback
    row0 = torch.ones((1, 16), device=device, dtype=torch.float32)
    row_future = torch.cat([row0, torch.full((1, 16), 1000.0, device=device, dtype=torch.float32)], dim=0)
    static_gs = 1.0 / (6.0 * 448.0)
    for mode_chk in ("rtn", "46", "euq_plus"):
        q_alone = ctx.quantize_act(row0, mode_chk, fixed_gs=static_gs, allow_dynamic_fallback=False)
        q_with_fut = ctx.quantize_act(row_future, mode_chk, fixed_gs=static_gs, allow_dynamic_fallback=False)[0:1]
        if not torch.equal(q_alone, q_with_fut):
            raise RuntimeError(f"Causal-static W4A4 future-token invariance FAILED for {mode_chk}")
    failed_closed = False
    try:
        ctx.quantize_act(row0, "rtn", fixed_gs=None, allow_dynamic_fallback=False)
    except RuntimeError:
        failed_closed = True
    if not failed_closed:
        raise RuntimeError("Static W4A4 did NOT fail closed when fixed_gs=None and allow_dynamic_fallback=False")

    return {
        "e4m3fn_midpoint_parity": f"{mid_matches}/126",
        "identity_zero_quant_max_abs_err": id_max_err,
        "identity_zero_quant_rel_err": id_rel_err,
        "w4a4_dynamic_oracle_vs_c11": oracle_stats,
        "w4a4_gpu_vs_c11_oracle": oracle_stats,
        "c11_scalar_vs_batch_diffs": exp_diffs,
        "exporter_vs_benchmark_diffs": exp_diffs,
        "causal_static_future_token_invariant": True,
    }


# ============================================================================
# Target Discovery (nn.Linear + Fused 3D MoE Experts, Language Model Only)
# ============================================================================

EXCLUDE_PATH_SUBSTRS = (
    "vision", "visual", "audio", "image", "multimodal", "merger",
    "embed", "lm_head", "norm", "per_layer", "router",
)


def empty_device_cache(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def is_quant_linear_name(name: str) -> bool:
    if ".layers." not in name:
        return False
    low = name.lower()
    for bad in EXCLUDE_PATH_SUBSTRS:
        if bad in low:
            return False
    leaf = name.rsplit(".", 1)[-1]
    # Exclude MoE routers (`mlp.gate`, `block_sparse_moe.gate`, `router`)
    if leaf in ("gate", "router"):
        return False
    return True


def is_quant_fused_experts_name(name: str, mod: nn.Module) -> bool:
    if ".layers." not in name:
        return False
    low = name.lower()
    for bad in EXCLUDE_PATH_SUBSTRS:
        if bad in low:
            return False
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    return (
        isinstance(gu, nn.Parameter) and gu.ndim == 3 and
        isinstance(dn, nn.Parameter) and dn.ndim == 3 and
        hasattr(mod, "act_fn") and hasattr(mod, "num_experts")
    )


def discover_quant_targets(model: nn.Module):
    """Returns (linear_targets, fused_expert_targets)."""
    linears = []
    fused_experts = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and is_quant_linear_name(name):
            linears.append((name, mod))
        elif is_quant_fused_experts_name(name, mod):
            fused_experts.append((name, mod))
    return linears, fused_experts


# ============================================================================
# Low-RAM Pristine BF16 Disk Backup (Zero Extra Host RAM)
# ============================================================================

class PristineWeightStore:
    """Streams pristine BF16 tensors to/from a temporary file so 7B models never
    blow host RAM while switching across 10 quantization methods."""

    def __init__(self, scratch_dir: str):
        os.makedirs(scratch_dir, exist_ok=True)
        self.path = os.path.join(scratch_dir, f"pristine_{os.getpid()}.bin")
        self.index: dict[str, tuple[int, tuple[int, ...], int]] = {}
        self._fp = open(self.path, "w+b")

    def save_tensor(self, key: str, tensor: torch.Tensor):
        t_cpu = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        raw = t_cpu.view(torch.uint16).numpy().tobytes()
        off = self._fp.tell()
        self._fp.write(raw)
        self.index[key] = (off, tuple(t_cpu.shape), len(raw))

    def finalize_writes(self):
        self._fp.flush()

    def load_f32(self, key: str) -> np.ndarray:
        off, shape, nbytes = self.index[key]
        self._fp.seek(off)
        buf = self._fp.read(nbytes)
        u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        t = torch.from_numpy(u16.copy()).view(torch.bfloat16).to(torch.float32)
        return t.numpy()

    def load_bf16_tensor(self, key: str, device: torch.device) -> torch.Tensor:
        off, shape, nbytes = self.index[key]
        self._fp.seek(off)
        buf = self._fp.read(nbytes)
        u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        return torch.from_numpy(u16.copy()).view(torch.bfloat16).to(device)

    def close(self):
        try:
            self._fp.close()
        finally:
            if os.path.exists(self.path):
                os.remove(self.path)


# ============================================================================
# Calibration `imatrix` Collector (Strictly WikiText-2 Train Only)
# ============================================================================

def collect_imatrix(
    model: nn.Module,
    tokenizer,
    txt_path: str,
    linears: list,
    fused_experts: list,
    device: torch.device,
    n_seqs: int = 64,
    seq_len: int = 512,
    prefix_ids: list[int] | None = None,
    source_label: str = "wikitext-2-raw-v1/train.txt",
    collect_amax: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict]:
    """Collects per-channel activation RMS sqrt(E[x_j^2]) and optional static
    per-layer max |x| (for causal static W4A4 scaling) on a single text split."""
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Encode only enough text for n_seqs * seq_len tokens (fast!)
    char_budget = max(n_seqs * seq_len * 8, 512_000)
    ids = tokenizer.encode(text[:char_budget], add_special_tokens=False)
    while len(ids) < n_seqs * seq_len and char_budget < len(text):
        char_budget = min(len(text), char_budget * 2)
        ids = tokenizer.encode(text[:char_budget], add_special_tokens=False)
    n_avail = min(n_seqs, len(ids) // seq_len)
    if n_avail < 4:
        raise RuntimeError(f"Insufficient calibration tokens in {txt_path}: got {len(ids)}")

    # Accumulate per-sequence in device float32 (zero mid-forward MPS/CUDA syncs!)
    # and flush once per sequence into CPU float64 for exact full-precision RMS.
    lin_ss_dev: dict[str, torch.Tensor] = {}
    lin_amax_dev: dict[str, torch.Tensor] = {}
    lin_ss: dict[str, torch.Tensor] = {}
    lin_amax: dict[str, float] = {}
    lin_cnt: dict[str, int] = {}
    hooks = []

    def make_lin_hook(name: str):
        def hook(_mod, inputs):
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            x2 = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
            ss = x2.square().sum(dim=0)
            if name not in lin_ss_dev:
                lin_ss_dev[name] = ss
            else:
                lin_ss_dev[name] += ss
            if collect_amax:
                am = x2.abs().max()
                if name not in lin_amax_dev:
                    lin_amax_dev[name] = am
                else:
                    lin_amax_dev[name] = torch.maximum(lin_amax_dev[name], am)
            lin_cnt[name] = lin_cnt.get(name, 0) + int(x2.shape[0])
        return hook

    for name, mod in linears:
        hooks.append(mod.register_forward_pre_hook(make_lin_hook(name)))

    # Fused MoE experts (e.g., OLMoE, Gemma-4): capture per-expert input & post-act RMS + amax!
    exp_gu_ss_dev: dict[str, torch.Tensor] = {}
    exp_dn_ss_dev: dict[str, torch.Tensor] = {}
    exp_gu_amax_dev: dict[str, torch.Tensor] = {}
    exp_dn_amax_dev: dict[str, torch.Tensor] = {}
    exp_gu_ss: dict[str, torch.Tensor] = {}
    exp_gu_amax: dict[str, np.ndarray] = {}
    exp_gu_cnt: dict[str, torch.Tensor] = {}
    exp_dn_ss: dict[str, torch.Tensor] = {}
    exp_dn_amax: dict[str, np.ndarray] = {}
    exp_dn_cnt: dict[str, torch.Tensor] = {}

    def make_exp_hook(name: str, mod: nn.Module):
        n_exp = int(mod.num_experts)
        k_gu = int(mod.gate_up_proj.shape[-1])
        k_dn = int(mod.down_proj.shape[-1])
        exp_gu_ss_dev[name] = torch.zeros((n_exp, k_gu), device=device, dtype=torch.float32)
        exp_dn_ss_dev[name] = torch.zeros((n_exp, k_dn), device=device, dtype=torch.float32)
        exp_gu_ss[name] = torch.zeros((n_exp, k_gu), dtype=torch.float64)
        exp_gu_cnt[name] = torch.zeros(n_exp, dtype=torch.int64)
        exp_dn_ss[name] = torch.zeros((n_exp, k_dn), dtype=torch.float64)
        exp_dn_cnt[name] = torch.zeros(n_exp, dtype=torch.int64)
        if collect_amax:
            exp_gu_amax_dev[name] = torch.zeros((n_exp,), device=device, dtype=torch.float32)
            exp_dn_amax_dev[name] = torch.zeros((n_exp,), device=device, dtype=torch.float32)
            exp_gu_amax[name] = np.zeros((n_exp,), dtype=np.float32)
            exp_dn_amax[name] = np.zeros((n_exp,), dtype=np.float32)

        def hook(m_self, inputs):
            hidden_states, top_k_index, _top_k_weights = inputs[0], inputs[1], inputs[2]
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=n_exp + 1).permute(2, 1, 0)
                counts_dev = expert_mask[:n_exp].sum(dim=(-1, -2))
                counts_cpu = counts_dev.cpu().to(torch.int64)
                exp_gu_cnt[name] += counts_cpu
                exp_dn_cnt[name] += counts_cpu
                hits = (counts_cpu > 0).nonzero(as_tuple=False).flatten().tolist()
                gu_acc = exp_gu_ss_dev[name]
                dn_acc = exp_dn_ss_dev[name]
                for e in hits:
                    _, tok_idx = torch.where(expert_mask[e])
                    xs = hidden_states[tok_idx]
                    xs_f = xs.to(torch.float32)
                    gu_acc[e] += xs_f.square().sum(dim=0)
                    g, u = F.linear(xs, m_self.gate_up_proj[e]).chunk(2, dim=-1)
                    act = (m_self.act_fn(g) * u).to(torch.float32)
                    dn_acc[e] += act.square().sum(dim=0)
                    if collect_amax:
                        exp_gu_amax_dev[name][e] = torch.maximum(exp_gu_amax_dev[name][e], xs_f.abs().max())
                        exp_dn_amax_dev[name][e] = torch.maximum(exp_dn_amax_dev[name][e], act.abs().max())
        return hook

    for name, mod in fused_experts:
        hooks.append(mod.register_forward_pre_hook(make_exp_hook(name, mod)))

    t0 = time.time()
    pref = list(prefix_ids) if prefix_ids else []
    model.eval()
    with torch.inference_mode():
        for i in range(n_avail):
            chunk = pref + ids[i * seq_len : (i + 1) * seq_len]
            inp = torch.tensor([chunk], dtype=torch.long, device=device)
            model(input_ids=inp, use_cache=False)
            for name, t_dev in lin_ss_dev.items():
                t_cpu = t_dev.detach().cpu().to(torch.float64).clone()
                if name not in lin_ss:
                    lin_ss[name] = t_cpu
                else:
                    lin_ss[name] += t_cpu
                t_dev.zero_()
            if collect_amax:
                for name, am_dev in lin_amax_dev.items():
                    v = float(am_dev.item())
                    if v > lin_amax.get(name, 0.0):
                        lin_amax[name] = v
                    am_dev.zero_()
            for name in exp_gu_ss_dev:
                exp_gu_ss[name] += exp_gu_ss_dev[name].cpu().to(torch.float64)
                exp_gu_ss_dev[name].zero_()
                exp_dn_ss[name] += exp_dn_ss_dev[name].cpu().to(torch.float64)
                exp_dn_ss_dev[name].zero_()
                if collect_amax:
                    exp_gu_amax[name] = np.maximum(exp_gu_amax[name], exp_gu_amax_dev[name].cpu().numpy())
                    exp_gu_amax_dev[name].zero_()
                    exp_dn_amax[name] = np.maximum(exp_dn_amax[name], exp_dn_amax_dev[name].cpu().numpy())
                    exp_dn_amax_dev[name].zero_()
            if (i + 1) == n_avail or ((i + 1) % 16 == 0):
                print(f"    [stats:{source_label}] {i + 1}/{n_avail} seqs ({time.time() - t0:.1f}s)", flush=True)

    for h in hooks:
        h.remove()
    lin_ss_dev.clear()
    lin_amax_dev.clear()
    exp_gu_ss_dev.clear()
    exp_dn_ss_dev.clear()
    exp_gu_amax_dev.clear()
    exp_dn_amax_dev.clear()

    rms_map: dict[str, np.ndarray] = {}
    amax_map: dict[str, float] = {}
    cvs = []
    max_ratios = []
    for name, _ in linears:
        if name in lin_ss and lin_cnt.get(name, 0) >= euq_graph.MIN_CALIB_OBS:
            rms = torch.sqrt((lin_ss[name] / float(lin_cnt[name])).clamp(min=0.0)).to(torch.float32).cpu().numpy()
            rms_map[name] = rms
            if collect_amax and name in lin_amax:
                amax_map[name] = float(lin_amax[name])
            u = rms.astype(np.float64) ** 2
            um = float(u.mean())
            if um > 1e-24:
                cvs.append(float(np.sqrt(max(0.0, float((u * u).mean()) - um * um)) / um))
                max_ratios.append(float(rms.max() / math.sqrt(um)))

    for name, mod in fused_experts:
        n_exp = int(mod.num_experts)
        gu_cnt_all = float(exp_gu_cnt[name].sum().item())
        dn_cnt_all = float(exp_dn_cnt[name].sum().item())
        gu_shared = torch.sqrt((exp_gu_ss[name].sum(dim=0) / max(1.0, gu_cnt_all)).clamp(min=0.0)).to(torch.float32).cpu().numpy()
        dn_shared = torch.sqrt((exp_dn_ss[name].sum(dim=0) / max(1.0, dn_cnt_all)).clamp(min=0.0)).to(torch.float32).cpu().numpy()
        gu_amax_shared = float(np.max(exp_gu_amax[name])) if (collect_amax and name in exp_gu_amax) else 0.0
        dn_amax_shared = float(np.max(exp_dn_amax[name])) if (collect_amax and name in exp_dn_amax) else 0.0
        for e in range(n_exp):
            cg = int(exp_gu_cnt[name][e].item())
            if cg >= euq_graph.MIN_FUSED_EXPERT_CALIB_OBS:
                rg = torch.sqrt((exp_gu_ss[name][e] / float(cg)).clamp(min=0.0)).to(torch.float32).cpu().numpy()
                ag = float(exp_gu_amax[name][e]) if collect_amax else 0.0
            else:
                rg = gu_shared
                ag = gu_amax_shared
            cd = int(exp_dn_cnt[name][e].item())
            if cd >= euq_graph.MIN_FUSED_EXPERT_CALIB_OBS:
                rd = torch.sqrt((exp_dn_ss[name][e] / float(cd)).clamp(min=0.0)).to(torch.float32).cpu().numpy()
                ad = float(exp_dn_amax[name][e]) if collect_amax else 0.0
            else:
                rd = dn_shared
                ad = dn_amax_shared
            rms_map[f"{name}.gate_up_proj.{e}"] = rg
            rms_map[f"{name}.down_proj.{e}"] = rd
            if collect_amax:
                amax_map[f"{name}.gate_up_proj.{e}"] = ag
                amax_map[f"{name}.down_proj.{e}"] = ad

    meta = {
        "source": source_label,
        "n_seqs": n_avail,
        "seq_len": seq_len,
        "prefix_len": len(pref),
        "corpus_tokens": n_avail * seq_len,
        "total_tokens": n_avail * seq_len,
        "total_forward_positions": n_avail * (seq_len + len(pref)),
        "n_recorded_tensors": len(rms_map),
        "n_recorded_amax": len(amax_map),
        "median_cv_d2": round(float(np.median(cvs)), 3) if cvs else 0.0,
        "max_cv_d2": round(float(np.max(cvs)), 3) if cvs else 0.0,
        "max_channel_over_rms": round(float(np.max(max_ratios)), 2) if max_ratios else 0.0,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return rms_map, amax_map, meta


# ============================================================================
# Model Quantization & Causal Static W4A4 Hook Application
# ============================================================================

def _accum_common_sqnr(
    w_orig_f32: np.ndarray,
    w_hat_f32: np.ndarray,
    rms_eval_1d: np.ndarray | None,
) -> tuple[float, float, float, float]:
    """Exact global energy-ratio signal/error sums on a common unweighted and
    common held-out validation.txt-weighted basis."""
    w64 = w_orig_f32.astype(np.float64)
    d64 = w64 - w_hat_f32.astype(np.float64)
    u_sig = float(np.sum(w64 * w64))
    u_err = float(np.sum(d64 * d64))
    if rms_eval_1d is not None:
        ev2 = rms_eval_1d.astype(np.float64) ** 2
        w_sig = float(np.sum((w64 * w64) * ev2[None, :]))
        w_err = float(np.sum((d64 * d64) * ev2[None, :]))
    else:
        w_sig, w_err = u_sig, u_err
    return u_sig, u_err, w_sig, w_err


class ModelQuantController:
    def __init__(
        self,
        model: nn.Module,
        linears: list,
        fused_experts: list,
        store: PristineWeightStore,
        euq: EuqLib,
        w4a4_ctx: GpuW4A4Context,
        device: torch.device,
        threads: int = 16,
        calib_train_chunks: list[list[int]] | None = None,
    ):
        self.model = model
        self.linears = linears
        self.fused_experts = fused_experts
        self.store = store
        self.euq = euq
        self.w4a4_ctx = w4a4_ctx
        self.device = device
        self.threads = threads
        self.calib_train_chunks = calib_train_chunks or []
        self.active_hooks = []
        self.orig_expert_forwards: dict[str, object] = {}
        self.folded_norms: list[tuple[nn.Module, torch.Tensor]] = []
        self._h16_np = euq.wht_matrix(16)
        self._signs_np_cache: dict[int, np.ndarray] = {}

    def _get_signs_np(self, k_pad: int) -> np.ndarray:
        s = self._signs_np_cache.get(k_pad)
        if s is None:
            s = self.euq.rht_signs(k_pad)
            self._signs_np_cache[k_pad] = s
        return s

    def _unrotate_h16_weight(self, w_rot: np.ndarray, s_out: np.ndarray, k_orig: int) -> np.ndarray:
        n, k_pad = w_rot.shape
        signs = self._get_signs_np(k_pad)
        w_un = (w_rot.reshape(n, k_pad // 16, 16) @ self._h16_np).reshape(n, k_pad)
        w_un = (w_un * signs[None, :]) / s_out[None, :]
        return w_un[:, :k_orig]

    def clear_hooks(self):
        for h in self.active_hooks:
            h.remove()
        self.active_hooks.clear()
        for name, mod in self.fused_experts:
            if name in self.orig_expert_forwards:
                mod.forward = self.orig_expert_forwards[name]
        self.orig_expert_forwards.clear()
        # Restore any graph-folded RMSNorm weights back to pristine BF16!
        for norm_mod, w_bak in reversed(self.folded_norms):
            euq_graph.restore_rmsnorm_weight(norm_mod, w_bak)
        self.folded_norms.clear()

    def _calibrate_rotated_w4a4_amax(
        self,
        lin_s_inv: dict[str, torch.Tensor],
        exp_s_inv: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, float]:
        """Captures strictly causal static `max |H_16(x * s_inv)|` on `train.txt`
        chunks (default 8 seqs) for `euq_nvfp4_plus_w4a4` — ZERO test/batch peeking."""
        if not self.calib_train_chunks:
            raise RuntimeError("Missing train.txt chunks for causal static W4A4 calibration")
        ctx = self.w4a4_ctx
        rot_amax_lin: dict[str, float] = {}
        rot_amax_exp_gu: dict[str, np.ndarray] = {}
        rot_amax_exp_dn: dict[str, np.ndarray] = {}
        tmp_hooks = []
        tmp_orig_fwds: dict[str, object] = {}

        def _rot_only(x: torch.Tensor, s_inv: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            orig_shape = x.shape
            k_in = orig_shape[-1]
            x2d = x.reshape(-1, k_in).to(torch.float32)
            k_pad = ((k_in + 15) // 16) * 16
            if k_pad != k_in:
                x2d = F.pad(x2d, (0, k_pad - k_in))
            x2d = x2d * s_inv
            signs = ctx.get_signs(k_pad)
            x2d = ((x2d * signs).view(-1, k_pad // 16, 16) @ ctx.h16).reshape(-1, k_pad)
            return x2d.reshape(*orig_shape[:-1], k_pad).to(orig_dtype)

        for name, mod in self.linears:
            s_inv = lin_s_inv[name]
            def make_h(_name=name, _s_inv=s_inv):
                def pre_hook(_m, inputs):
                    xr = _rot_only(inputs[0], _s_inv)
                    am = float(xr.to(torch.float32).abs().max().item()) if xr.numel() else 0.0
                    if am > rot_amax_lin.get(_name, 0.0):
                        rot_amax_lin[_name] = am
                    return (xr,) + inputs[1:]
                return pre_hook
            tmp_hooks.append(mod.register_forward_pre_hook(make_h()))

        for name, mod in self.fused_experts:
            n_exp = int(mod.num_experts)
            rot_amax_exp_gu[name] = np.zeros((n_exp,), dtype=np.float32)
            rot_amax_exp_dn[name] = np.zeros((n_exp,), dtype=np.float32)
            tmp_orig_fwds[name] = mod.forward
            s_gu, s_dn = exp_s_inv[name]

            def make_ef(m_ref=mod, _name=name, _sgu=s_gu, _sdn=s_dn):
                def calib_fwd(hidden_states, top_k_index, top_k_weights):
                    final_hs = torch.zeros_like(hidden_states)
                    with torch.no_grad():
                        mask = F.one_hot(top_k_index, num_classes=m_ref.num_experts + 1).permute(2, 1, 0)
                        hits = torch.greater(mask[:m_ref.num_experts].sum(dim=(-1, -2)), 0).nonzero()
                    for e_idx in hits:
                        e = int(e_idx[0].item())
                        if e >= m_ref.num_experts:
                            continue
                        top_k_pos, token_idx = torch.where(mask[e])
                        cur = hidden_states[token_idx]
                        cur_r = _rot_only(cur, _sgu[e])
                        am_g = float(cur_r.to(torch.float32).abs().max().item()) if cur_r.numel() else 0.0
                        if am_g > rot_amax_exp_gu[_name][e]:
                            rot_amax_exp_gu[_name][e] = am_g
                        gate, up = F.linear(cur_r, m_ref.gate_up_proj[e]).chunk(2, dim=-1)
                        act = m_ref.act_fn(gate) * up
                        act_r = _rot_only(act, _sdn[e])
                        am_d = float(act_r.to(torch.float32).abs().max().item()) if act_r.numel() else 0.0
                        if am_d > rot_amax_exp_dn[_name][e]:
                            rot_amax_exp_dn[_name][e] = am_d
                        out = F.linear(act_r, m_ref.down_proj[e])
                        out = out * top_k_weights[token_idx, top_k_pos, None]
                        final_hs.index_add_(0, token_idx, out.to(final_hs.dtype))
                    return final_hs
                return calib_fwd
            mod.forward = make_ef()

        self.model.eval()
        with torch.inference_mode():
            for chunk in self.calib_train_chunks:
                inp = torch.tensor([chunk], dtype=torch.long, device=self.device)
                self.model(input_ids=inp, use_cache=False)

        for h in tmp_hooks:
            h.remove()
        for name, mod in self.fused_experts:
            if name in tmp_orig_fwds:
                mod.forward = tmp_orig_fwds[name]

        out_amax = dict(rot_amax_lin)
        for name, mod in self.fused_experts:
            n_exp = int(mod.num_experts)
            gu_fb = float(np.max(rot_amax_exp_gu[name])) if rot_amax_exp_gu[name].size else 0.0
            dn_fb = float(np.max(rot_amax_exp_dn[name])) if rot_amax_exp_dn[name].size else 0.0
            for e in range(n_exp):
                vg = float(rot_amax_exp_gu[name][e])
                vd = float(rot_amax_exp_dn[name][e])
                out_amax[f"{name}.gate_up_proj.{e}"] = vg if vg > 1e-12 else gu_fb
                out_amax[f"{name}.down_proj.{e}"] = vd if vd > 1e-12 else dn_fb
        return out_amax

    def apply_method(
        self,
        method: str,
        rms_fit: dict[str, np.ndarray],
        amax_fit: dict[str, float],
        rms_eval: dict[str, np.ndarray],
    ) -> dict:
        self.clear_hooks()
        spec = METHOD_SPECS[method]
        t0 = time.time()

        if method == "bf16":
            with torch.no_grad():
                for name, mod in self.linears:
                    w = self.store.load_bf16_tensor(name, self.device)
                    if mod.weight.shape != w.shape:
                        mod.weight = nn.Parameter(w, requires_grad=False)
                    else:
                        mod.weight.data.copy_(w)
                for name, mod in self.fused_experts:
                    w_gu = self.store.load_bf16_tensor(f"{name}.gate_up_proj", self.device)
                    w_dn = self.store.load_bf16_tensor(f"{name}.down_proj", self.device)
                    if mod.gate_up_proj.shape == w_gu.shape:
                        mod.gate_up_proj.data.copy_(w_gu)
                    else:
                        mod.gate_up_proj = nn.Parameter(w_gu, requires_grad=False)
                    if mod.down_proj.shape == w_dn.shape:
                        mod.down_proj.data.copy_(w_dn)
                    else:
                        mod.down_proj = nn.Parameter(w_dn, requires_grad=False)
                    del w_gu, w_dn
            return {
                "quant_elapsed_s": round(time.time() - t0, 2),
                "n_quant_matrices": len(self.linears) + sum(int(m.num_experts) * 2 for _, m in self.fused_experts),
                "common_heldout_weighted_sqnr_db": 99.0,
                "common_unweighted_sqnr_db": 99.0,
                "weighted_output_sqnr_db": 99.0,
                "unweighted_weight_sqnr_db": 99.0,
                "calib_fit_weighted_sqnr_db": 99.0,
                "mean_alpha": 0.0,
                "effective_bpw_quant": 16.0,
            }

        codec = spec["codec"]
        moe_codec = spec.get("moe_codec", codec)
        is_w4a4 = spec["w4a4"]
        hblk = spec["hblk"]
        use_calib = spec["use_calib"]
        is_stock_fold = bool(spec.get("stock_graph_fold", False))
        act_mode = spec.get("w4a4_act_mode", "rtn")

        tot_params = 0
        tot_bits = 0.0
        fit_sqnr_num = 0.0
        u_sig_tot = 0.0
        u_err_tot = 0.0
        w_eval_sig_tot = 0.0
        w_eval_err_tot = 0.0
        alpha_sum = 0.0
        n_mats = 0
        n_folded_groups = 0
        n_shared_gs_groups = 0
        codec_hist: dict[int, int] = {}

        lin_s_inv: dict[str, torch.Tensor | None] = {}
        exp_s_inv: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}

        # 1. Quantize nn.Linear projections
        grouped_names: set[str] = set()
        if is_stock_fold:
            lin_by_name = dict(self.linears)
            groups = euq_graph.find_fusion_groups(self.model, set(lin_by_name.keys()))
            invariance_checked = False
            for grp in groups:
                w_by_m = {m: self.store.load_f32(m) for m in grp.member_names}
                grp_rms = rms_fit.get(grp.member_names[0])
                s_j, grp_alpha, shared_gs, w_scaled = euq_graph.compute_stock_group_plan(
                    w_by_m, grp_rms, grp, self.euq.batch_quant_dequant,
                    codec_euq_plus=EUQ_BATCH_EUQ_NVFP4_STOCK,
                    denom=3.5 * 448.0, allow_fold=True, u_ridge=0.05, n_threads=self.threads,
                )
                did_fold = False
                if grp.norm_mod is not None and grp.norm_mode is not None and grp_alpha > 0.0:
                    if not invariance_checked:
                        # Empirically verify exact pre-quant folding invariance on this model's RMSNorm!
                        m0 = grp.member_names[0]
                        k0 = w_by_m[m0].shape[1]
                        g_chk = torch.Generator(device="cpu").manual_seed(20261223)
                        x_chk = torch.randn((2, k0), generator=g_chk, dtype=torch.float32).to(
                            device=self.device, dtype=torch.bfloat16
                        )
                        w0_t = torch.from_numpy(w_by_m[m0]).to(device=self.device, dtype=torch.bfloat16)
                        ws0_t = torch.from_numpy(w_scaled[m0]).to(device=self.device, dtype=torch.bfloat16)
                        with torch.no_grad():
                            y_before = F.linear(grp.norm_mod(x_chk), w0_t).to(torch.float32)
                        w_bak = euq_graph.apply_rmsnorm_fold(grp.norm_mod, grp.norm_mode, s_j)
                        with torch.no_grad():
                            y_after = F.linear(grp.norm_mod(x_chk), ws0_t).to(torch.float32)
                        rel_inv = float((y_before - y_after).abs().max().item()) / max(1e-6, float(y_before.abs().max().item()))
                        if rel_inv > 5e-2:
                            euq_graph.restore_rmsnorm_weight(grp.norm_mod, w_bak)
                            raise RuntimeError(f"RMSNorm fold invariance FAILED on {grp.norm_name}: rel_err={rel_inv:.4e}")
                        invariance_checked = True
                    else:
                        w_bak = euq_graph.apply_rmsnorm_fold(grp.norm_mod, grp.norm_mode, s_j)
                    self.folded_norms.append((grp.norm_mod, w_bak))
                    n_folded_groups += 1
                    did_fold = True
                n_shared_gs_groups += 1

                for m in grp.member_names:
                    grouped_names.add(m)
                    mod = lin_by_name[m]
                    w_orig = w_by_m[m]
                    rms_m = rms_fit.get(m)
                    rms_eff = (rms_m / s_j).astype(np.float32) if (rms_m is not None) else None
                    w_out, _, res = self.euq.batch_quant_dequant(
                        w_scaled[m], rms_eff, EUQ_BATCH_EUQ_NVFP4_STOCK,
                        hadamard_blk=0, w4a4_mode=0, return_rotated=0,
                        cd_iters=0, u_ridge=0.05, n_threads=self.threads,
                        alpha_override=0.0, global_scale_override=shared_gs,
                    )
                    w_gpu = torch.from_numpy(w_out).to(device=self.device, dtype=torch.bfloat16)
                    with torch.no_grad():
                        if mod.weight.shape != w_gpu.shape:
                            mod.weight = nn.Parameter(w_gpu, requires_grad=False)
                        else:
                            mod.weight.data.copy_(w_gpu)
                    w_hat_eff = (w_out / s_j[None, :]) if did_fold else w_out
                    us, ue, ws, we = _accum_common_sqnr(w_orig, w_hat_eff, rms_eval.get(m))
                    u_sig_tot += us
                    u_err_tot += ue
                    w_eval_sig_tot += ws
                    w_eval_err_tot += we
                    np_mat = w_orig.size
                    tot_params += np_mat
                    tot_bits += np_mat * float(res.effective_bpw)
                    fit_sqnr_num += np_mat * float(res.weighted_sqnr_db)
                    alpha_sum += grp_alpha
                    n_mats += 1

        for name, mod in self.linears:
            if name in grouped_names:
                continue
            w_f32 = self.store.load_f32(name)
            rms = rms_fit.get(name) if use_calib else None
            alpha_ovr = 0.0 if is_stock_fold else -1.0
            cd_it = 0 if (is_stock_fold or not use_calib) else 2
            lin_codec = moe_codec if (moe_codec != codec and euq_graph.is_moe_expert_linear_name(name)) else codec
            w_out, s_out, res = self.euq.batch_quant_dequant(
                w_f32, rms, lin_codec,
                hadamard_blk=hblk,
                w4a4_mode=1 if is_w4a4 else 0,
                return_rotated=1 if is_w4a4 else 0,
                cd_iters=cd_it,
                u_ridge=0.05,
                n_threads=self.threads,
                alpha_override=alpha_ovr,
            )
            codec_hist[lin_codec] = codec_hist.get(lin_codec, 0) + 1
            w_gpu = torch.from_numpy(w_out).to(device=self.device, dtype=torch.bfloat16)
            with torch.no_grad():
                if mod.weight.shape != w_gpu.shape:
                    mod.weight = nn.Parameter(w_gpu, requires_grad=False)
                else:
                    mod.weight.data.copy_(w_gpu)

            if is_w4a4:
                lin_s_inv[name] = (
                    (1.0 / torch.from_numpy(s_out).to(device=self.device, dtype=torch.float32))
                    if codec == EUQ_BATCH_EUQ_NVFP4_PLUS else None
                )
                w_hat_eff = (
                    self._unrotate_h16_weight(w_out, s_out, w_f32.shape[1])
                    if hblk == 16 else w_out[:, : w_f32.shape[1]]
                )
            else:
                w_hat_eff = w_out

            us, ue, ws, we = _accum_common_sqnr(w_f32, w_hat_eff, rms_eval.get(name))
            u_sig_tot += us
            u_err_tot += ue
            w_eval_sig_tot += ws
            w_eval_err_tot += we

            np_mat = w_f32.size
            tot_params += np_mat
            tot_bits += np_mat * float(res.effective_bpw)
            fit_sqnr_num += np_mat * float(res.weighted_sqnr_db)
            alpha_sum += float(res.chosen_alpha)
            n_mats += 1

        # 2. Quantize fused 3D MoE experts in parallel across all E experts (OLMoE / Gemma-4)
        for name, mod in self.fused_experts:
            n_exp = int(mod.num_experts)
            alpha_ovr = 0.0 if is_stock_fold else -1.0
            cd_it = 0 if (is_stock_fold or not use_calib) else 2

            # gate_up_proj [E, N_gu, K_gu]
            w_gu_all = self.store.load_f32(f"{name}.gate_up_proj")
            e_n_gu, e_k_gu = w_gu_all.shape[1], w_gu_all.shape[2]
            rms_gu_3d = None
            if use_calib and f"{name}.gate_up_proj.0" in rms_fit:
                rms_gu_3d = np.stack([rms_fit[f"{name}.gate_up_proj.{e}"] for e in range(n_exp)], axis=0)
            gu_q, s_gu_all, res_gu = self.euq.batch_quant_dequant_3d(
                w_gu_all, rms_gu_3d, moe_codec,
                hadamard_blk=hblk, w4a4_mode=1 if is_w4a4 else 0,
                return_rotated=1 if is_w4a4 else 0,
                cd_iters=cd_it, u_ridge=0.05, n_threads=self.threads,
                alpha_override=alpha_ovr,
            )
            np_m = e_n_gu * e_k_gu
            for e in range(n_exp):
                if is_w4a4:
                    w_hat_e = (
                        self._unrotate_h16_weight(gu_q[e], s_gu_all[e], e_k_gu)
                        if hblk == 16 else gu_q[e, :, :e_k_gu]
                    )
                else:
                    w_hat_e = gu_q[e]
                us, ue, ws, we = _accum_common_sqnr(
                    w_gu_all[e], w_hat_e, rms_eval.get(f"{name}.gate_up_proj.{e}")
                )
                u_sig_tot += us
                u_err_tot += ue
                w_eval_sig_tot += ws
                w_eval_err_tot += we
                tot_params += np_m
                tot_bits += np_m * float(res_gu[e].effective_bpw)
                fit_sqnr_num += np_m * float(res_gu[e].weighted_sqnr_db)
                alpha_sum += float(res_gu[e].chosen_alpha)
                codec_hist[moe_codec] = codec_hist.get(moe_codec, 0) + 1
                n_mats += 1
            del w_gu_all, rms_gu_3d
            gu_t = torch.from_numpy(gu_q).to(device=self.device, dtype=torch.bfloat16)
            del gu_q
            with torch.no_grad():
                if mod.gate_up_proj.shape == gu_t.shape:
                    mod.gate_up_proj.data.copy_(gu_t)
                else:
                    mod.gate_up_proj = nn.Parameter(gu_t, requires_grad=False)
            del gu_t

            # down_proj [E, N_dn, K_dn]
            w_dn_all = self.store.load_f32(f"{name}.down_proj")
            e_n_dn, e_k_dn = w_dn_all.shape[1], w_dn_all.shape[2]
            rms_dn_3d = None
            if use_calib and f"{name}.down_proj.0" in rms_fit:
                rms_dn_3d = np.stack([rms_fit[f"{name}.down_proj.{e}"] for e in range(n_exp)], axis=0)
            dn_q, s_dn_all, res_dn = self.euq.batch_quant_dequant_3d(
                w_dn_all, rms_dn_3d, moe_codec,
                hadamard_blk=hblk, w4a4_mode=1 if is_w4a4 else 0,
                return_rotated=1 if is_w4a4 else 0,
                cd_iters=cd_it, u_ridge=0.05, n_threads=self.threads,
                alpha_override=alpha_ovr,
            )
            np_m2 = e_n_dn * e_k_dn
            for e in range(n_exp):
                if is_w4a4:
                    w_hat_e = (
                        self._unrotate_h16_weight(dn_q[e], s_dn_all[e], e_k_dn)
                        if hblk == 16 else dn_q[e, :, :e_k_dn]
                    )
                else:
                    w_hat_e = dn_q[e]
                us, ue, ws, we = _accum_common_sqnr(
                    w_dn_all[e], w_hat_e, rms_eval.get(f"{name}.down_proj.{e}")
                )
                u_sig_tot += us
                u_err_tot += ue
                w_eval_sig_tot += ws
                w_eval_err_tot += we
                tot_params += np_m2
                tot_bits += np_m2 * float(res_dn[e].effective_bpw)
                fit_sqnr_num += np_m2 * float(res_dn[e].weighted_sqnr_db)
                alpha_sum += float(res_dn[e].chosen_alpha)
                codec_hist[moe_codec] = codec_hist.get(moe_codec, 0) + 1
                n_mats += 1
            del w_dn_all, rms_dn_3d
            dn_t = torch.from_numpy(dn_q).to(device=self.device, dtype=torch.bfloat16)
            del dn_q
            with torch.no_grad():
                if mod.down_proj.shape == dn_t.shape:
                    mod.down_proj.data.copy_(dn_t)
                else:
                    mod.down_proj = nn.Parameter(dn_t, requires_grad=False)
            del dn_t
            empty_device_cache(self.device)

            if is_w4a4:
                s_inv_gu = (
                    (1.0 / torch.from_numpy(s_gu_all).to(device=self.device, dtype=torch.float32))
                    if codec == EUQ_BATCH_EUQ_NVFP4_PLUS else None
                )
                s_inv_dn = (
                    (1.0 / torch.from_numpy(s_dn_all).to(device=self.device, dtype=torch.float32))
                    if codec == EUQ_BATCH_EUQ_NVFP4_PLUS else None
                )
                exp_s_inv[name] = (s_inv_gu, s_inv_dn)

        # 3. Install strictly causal static-scale W4A4 hooks (calibrated ONLY on train.txt!)
        w4a4_scale_mode = None
        if is_w4a4:
            w4a4_scale_mode = "causal_static_train_calibrated"
            if act_mode == "euq_plus":
                act_amax_src = self._calibrate_rotated_w4a4_amax(
                    {k: v for k, v in lin_s_inv.items() if v is not None},
                    {k: v for k, v in exp_s_inv.items() if v[0] is not None},
                )
                act_denom = 3.5 * 448.0
            elif act_mode == "46":
                act_amax_src = amax_fit
                act_denom = 6.0 * 256.0
            else:
                act_amax_src = amax_fit
                act_denom = 6.0 * 448.0

            use_h16 = (hblk == 16)
            ctx = self.w4a4_ctx
            pos_vals = [float(v) for v in act_amax_src.values() if float(v) > 1e-30]
            if not pos_vals:
                raise RuntimeError(f"Causal static W4A4 calibration yielded zero positive activation maxima for {method}")
            med_amax = float(np.median(pos_vals))

            for name, mod in self.linears:
                am = float(act_amax_src.get(name, 0.0))
                if am <= 1e-30:
                    raise RuntimeError(
                        f"Missing/zero train.txt activation amax for linear '{name}' under static causal W4A4; "
                        "refusing non-causal batch-amax fallback."
                    )
                f_gs = am / act_denom
                s_inv = lin_s_inv.get(name)

                def make_w4a4_hook(_act_mode=act_mode, _s_inv=s_inv, _use_h16=use_h16, _f_gs=f_gs):
                    def pre_hook(_m, inputs):
                        xq = ctx.quantize_act(
                            inputs[0], _act_mode, s_inv=_s_inv, use_h16=_use_h16,
                            fixed_gs=_f_gs, allow_dynamic_fallback=False,
                        )
                        return (xq,) + inputs[1:]
                    return pre_hook

                self.active_hooks.append(mod.register_forward_pre_hook(make_w4a4_hook()))

            for name, mod in self.fused_experts:
                self.orig_expert_forwards[name] = mod.forward
                s_inv_gu, s_inv_dn = exp_s_inv[name]
                n_exp = int(mod.num_experts)
                gu_vals = [float(act_amax_src.get(f"{name}.gate_up_proj.{e}", 0.0)) for e in range(n_exp)]
                dn_vals = [float(act_amax_src.get(f"{name}.down_proj.{e}", 0.0)) for e in range(n_exp)]
                gu_layer_fb = max([v for v in gu_vals if v > 1e-30] or [med_amax])
                dn_layer_fb = max([v for v in dn_vals if v > 1e-30] or [med_amax])
                gs_gu_list = [(v if v > 1e-30 else gu_layer_fb) / act_denom for v in gu_vals]
                gs_dn_list = [(v if v > 1e-30 else dn_layer_fb) / act_denom for v in dn_vals]

                def make_exp_forward(
                    m_ref=mod, _act_mode=act_mode, _sgu=s_inv_gu, _sdn=s_inv_dn,
                    _h16=use_h16, _gsgu=gs_gu_list, _gsdn=gs_dn_list,
                ):
                    def w4a4_forward(hidden_states, top_k_index, top_k_weights):
                        final_hidden_states = torch.zeros_like(hidden_states)
                        with torch.no_grad():
                            expert_mask = F.one_hot(top_k_index, num_classes=m_ref.num_experts + 1).permute(2, 1, 0)
                            expert_hit = torch.greater(expert_mask[:m_ref.num_experts].sum(dim=(-1, -2)), 0).nonzero()
                        for expert_idx in expert_hit:
                            e = int(expert_idx[0].item())
                            if e >= m_ref.num_experts:
                                continue
                            top_k_pos, token_idx = torch.where(expert_mask[e])
                            cur = hidden_states[token_idx]
                            cur_q = ctx.quantize_act(
                                cur, _act_mode,
                                s_inv=(_sgu[e] if _sgu is not None else None),
                                use_h16=_h16, fixed_gs=_gsgu[e], allow_dynamic_fallback=False,
                            )
                            gate, up = F.linear(cur_q, m_ref.gate_up_proj[e]).chunk(2, dim=-1)
                            act = m_ref.act_fn(gate) * up
                            act_q = ctx.quantize_act(
                                act, _act_mode,
                                s_inv=(_sdn[e] if _sdn is not None else None),
                                use_h16=_h16, fixed_gs=_gsdn[e], allow_dynamic_fallback=False,
                            )
                            out = F.linear(act_q, m_ref.down_proj[e])
                            out = out * top_k_weights[token_idx, top_k_pos, None]
                            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
                        return final_hidden_states
                    return w4a4_forward

                mod.forward = make_exp_forward()

        common_unweighted_db = (
            10.0 * math.log10((u_sig_tot + 1e-30) / max(u_err_tot, 1e-30)) if u_err_tot > 1e-30 else 99.0
        )
        common_heldout_db = (
            10.0 * math.log10((w_eval_sig_tot + 1e-30) / max(w_eval_err_tot, 1e-30))
            if w_eval_err_tot > 1e-30 else 99.0
        )

        lm4_count = codec_hist.get(EUQ_BATCH_EUQ_IMIX_LM4, 0) + codec_hist.get(EUQ_BATCH_EUQ_LM4, 0)
        q3h_count = codec_hist.get(EUQ_BATCH_EUQ_IMIX_Q3H, 0)
        cfg_obj = getattr(self.model, "config", None)
        is_moe_model = (
            bool(self.fused_experts)
            or any(euq_graph.is_moe_expert_linear_name(n) for n, _ in self.linears)
            or int(getattr(cfg_obj, "num_experts", 0) or getattr(cfg_obj, "num_local_experts", 0) or 0) > 1
        )
        if method == "euq_12g_mix" and is_moe_model and q3h_count == 0:
            raise RuntimeError(
                "Benchmark euq_12g_mix assigned 0 matrices to EUQ-iMix-Q3H on a detected MoE model! "
                "Refusing silent all-LM4 benchmark pass."
            )

        return {
            "quant_elapsed_s": round(time.time() - t0, 2),
            "n_quant_matrices": n_mats,
            "common_heldout_weighted_sqnr_db": round(common_heldout_db, 3),
            "common_unweighted_sqnr_db": round(common_unweighted_db, 3),
            "weighted_output_sqnr_db": round(common_heldout_db, 3),
            "unweighted_weight_sqnr_db": round(common_unweighted_db, 3),
            "calib_fit_weighted_sqnr_db": round(fit_sqnr_num / max(1, tot_params), 3),
            "mean_alpha": round(alpha_sum / max(1, n_mats), 3),
            "effective_bpw_quant": round(tot_bits / max(1, tot_params), 4),
            "n_folded_rmsnorm_groups": n_folded_groups,
            "n_shared_global_scale_groups": n_shared_gs_groups,
            "codec_histogram": {
                "lm4_count": lm4_count,
                "q3h_count": q3h_count,
            },
            "w4a4_act_scale_mode": w4a4_scale_mode,
        }


# ============================================================================
# Evaluation: WikiText-2 Test PPL, Multi-Prompt KL/Top-1, Verbatim Prose Audit
# ============================================================================

PROSE_PROMPTS = [
    (
        "p1_expository_bandwidth",
        "Write a clear, well-structured paragraph explaining why memory bandwidth rather than floating-point compute limits single-user autoregressive LLM decoding on modern GPUs.",
    ),
    (
        "p2_narrative_midnight_flight",
        "Write a short, vivid scene about an engineer debugging a faint telemetry signal on a rainy midnight flight.",
    ),
    (
        "p3_historical_turing_1936",
        "Write a brief essay explaining why Alan Turing's 1936 paper 'On Computable Numbers' mattered for the birth of modern computing.",
    ),
    (
        "p4_math_bakery_word_problem",
        "A bakery bakes 160 loaves of bread in the morning. It sells 3/8 of them before noon, then bakes 44 more loaves in the afternoon, and sells 25% of all available loaves before closing. How many loaves are left at the end of the day? Show your steps clearly and state the final answer.",
    ),
    (
        "p5_code_merge_intervals",
        "Write a short, clean Python function merge_intervals(intervals) that merges overlapping [start, end] intervals, followed by a brief prose explanation of its time and space complexity.",
    ),
]


def format_prompt(tokenizer, user_prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": user_prompt}]
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"### Instruction:\n{user_prompt}\n\n### Response:\n"


def detect_repetition_loop(text: str) -> tuple[bool, int, str]:
    words = re.findall(r"\S+", text.lower())
    if len(words) < 16:
        return False, 0, ""
    c4 = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
    top_4_gram, max_4 = c4.most_common(1)[0] if c4 else ((), 0)
    c6 = Counter(tuple(words[i : i + 6]) for i in range(len(words) - 5))
    max_6 = c6.most_common(1)[0][1] if c6 else 0
    c12 = Counter(tuple(words[i : i + 12]) for i in range(len(words) - 11))
    max_12 = c12.most_common(1)[0][1] if c12 else 0
    is_loop = (max_4 >= 6) or (max_6 >= 4) or (max_12 >= 2)
    return is_loop, max_4, " ".join(top_4_gram)


def check_prompt_quality(pid: str, text: str, *, exec_generated_python: bool = False) -> tuple[bool, str]:
    low = text.lower()
    if pid == "p1_expository_bandwidth":
        has_bw = ("bandwidth" in low) or ("memory" in low)
        has_compute = any(w in low for w in ("compute", "flop", "arithmetic", "tensor"))
        has_weights = any(w in low for w in ("weight", "parameter", "token"))
        ok = has_bw and has_compute and has_weights and len(text.split()) >= 35
        return ok, f"bw={has_bw} compute={has_compute} weights={has_weights}"

    if pid == "p2_narrative_midnight_flight":
        has_setting = any(w in low for w in ("flight", "cabin", "rain", "window", "plane", "cockpit", "aircraft", "night", "midnight"))
        has_signal = any(w in low for w in ("signal", "telemetry", "screen", "waveform", "noise", "packet", "trace", "log", "frequency"))
        ok = has_setting and has_signal and len(text.split()) >= 40
        return ok, f"setting={has_setting} signal={has_signal}"

    if pid == "p3_historical_turing_1936":
        has_turing = "turing" in low
        has_machine = any(w in low for w in ("machine", "universal", "tape"))
        has_prob = any(w in low for w in ("computab", "entscheidungsproblem", "decision problem", "algorithm", "halting"))
        ok = has_turing and has_machine and has_prob and len(text.split()) >= 40
        return ok, f"turing={has_turing} machine={has_machine} computability={has_prob}"

    if pid == "p4_math_bakery_word_problem":
        nums = re.findall(r"\b\d+(?:\.\d+)?\b", text)
        tail_lines = "\n".join([ln for ln in text.splitlines() if ln.strip()][-3:]).lower()
        tail_nums = re.findall(r"\b\d+(?:\.\d+)?\b", tail_lines)
        final_is_108 = bool(tail_nums) and (tail_nums[-1] in ("108", "108.0"))
        phrase_108 = bool(re.search(r"(?:final answer|left|remaining|answer)\D{0,25}\b108(?:\.0)?\b", tail_lines))
        # Fail closed if the final reported number is explicitly different from 108
        ans_108 = final_is_108 or (phrase_108 and (not tail_nums or tail_nums[-1] in ("108", "108.0")))
        has_steps = (("60" in nums) or ("100" in nums)) and ("144" in nums) and ("36" in nums)
        ok = ans_108 and has_steps
        return ok, f"final_108={ans_108} steps={has_steps}"

    if pid == "p5_code_merge_intervals":
        has_def = "def merge_intervals" in text
        has_sort = "sort" in low
        # Handle plain text and LaTeX O(n log n) / O(n \log n) / O(N \log N)
        has_time = bool(re.search(r"n\s*\\?\s*log\s*\(?\s*n\s*\)?", low))
        code_str = euq_graph.extract_python_code(text, "merge_intervals")
        ast_ok = False
        if code_str:
            try:
                ast.parse(code_str)
                ast_ok = True
            except SyntaxError:
                ast_ok = False
        if exec_generated_python:
            unit_ok, unit_msg = euq_graph.run_merge_intervals_unit_tests(code_str) if ast_ok else (False, "ast_fail")
            ok = has_def and has_sort and ast_ok and unit_ok and has_time
            return ok, f"def={has_def} sort={has_sort} ast_ok={ast_ok} unit={unit_ok}({unit_msg}) O_nlogn={has_time}"
        ok = has_def and has_sort and ast_ok and has_time
        return ok, f"def={has_def} sort={has_sort} ast_ok={ast_ok} unit=skipped(enable --exec-generated-python in an isolated container/VM) O_nlogn={has_time}"

    return True, ""


def eval_wikitext2_ppl(
    model: nn.Module,
    test_ids: list[int],
    device: torch.device,
    seq_len: int = 512,
    stride: int = 512,
    batch_size: int = 4,
    max_chunks: int = 0,
    prefix_ids: list[int] | None = None,
    bf16_wt2_ref: dict | None = None,
    n_probe_chunks: int = 4,
) -> tuple[dict, dict | None]:
    """Evaluates standard WikiText-2 test perplexity, mean predictive entropy,
    and a matched 4-chunk Wikipedia KL/NLL/entropy probe directly against BF16."""
    n_total = len(test_ids)
    starts = list(range(0, max(0, n_total - seq_len + 1), stride))
    n_full_chunks = len(starts)
    if max_chunks > 0 and max_chunks < n_full_chunks:
        starts = starts[:max_chunks]
    n_chunks = len(starts)
    pref = list(prefix_ids) if prefix_ids else []
    pref_len = len(pref)
    total_nll = 0.0
    total_entropy = 0.0
    total_pred_tokens = 0

    probe_limit = min(n_probe_chunks, n_chunks)
    new_wt2_ref = {"chunks": []} if (bf16_wt2_ref is None and probe_limit > 0) else None
    probe_kl_vals: list[float] = []
    probe_top1_hits = 0
    probe_top1_total = 0
    probe_bf16_ent_sum = 0.0
    probe_q_ent_sum = 0.0
    probe_bf16_nll_sum = 0.0
    probe_q_nll_sum = 0.0

    t0 = time.time()
    model.eval()
    with torch.inference_mode():
        for b0 in range(0, n_chunks, batch_size):
            b_starts = starts[b0 : b0 + batch_size]
            batch = torch.tensor(
                [pref + test_ids[s : s + seq_len] for s in b_starts],
                dtype=torch.long,
                device=device,
            )
            out = model(input_ids=batch, use_cache=False)
            # Score strictly the WikiText-2 test tokens (never the optional framing prefix)
            logits = out.logits[:, pref_len:-1, :].to(torch.float32)
            targets = batch[:, pref_len + 1 :]
            if stride < seq_len and b0 > 0:
                keep = min(stride, seq_len - 1)
                logits = logits[:, -keep:, :]
                targets = targets[:, -keep:]

            lsm = F.log_softmax(logits, dim=-1)
            probs = lsm.exp()
            ent_tok = -(probs * lsm).sum(dim=-1)  # [B, T]
            nll_tok = -lsm.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, T]
            total_nll += float(nll_tok.sum().item())
            total_entropy += float(ent_tok.sum().item())
            total_pred_tokens += int(targets.numel())

            # Matched Wikipedia KL/NLL/Entropy probe on first `probe_limit` chunks
            for bi in range(len(b_starts)):
                c_idx = b0 + bi
                if c_idx >= probe_limit:
                    break
                c_lsm = lsm[bi]  # [T, V]
                c_ent = float(ent_tok[bi].sum().item())
                c_nll = float(nll_tok[bi].sum().item())
                c_ntok = int(c_lsm.shape[0])
                if bf16_wt2_ref is None and new_wt2_ref is not None:
                    # Store in float16 on CPU when vocab is huge (>150k) only if needed; fp32 is exact & <=2.2GB
                    new_wt2_ref["chunks"].append({
                        "lsm": c_lsm.cpu(),
                        "top1": c_lsm.argmax(dim=-1).cpu(),
                        "ent_sum": c_ent,
                        "nll_sum": c_nll,
                        "n_tok": c_ntok,
                    })
                    probe_kl_vals.extend([0.0] * c_ntok)
                    probe_top1_hits += c_ntok
                    probe_top1_total += c_ntok
                    probe_bf16_ent_sum += c_ent
                    probe_q_ent_sum += c_ent
                    probe_bf16_nll_sum += c_nll
                    probe_q_nll_sum += c_nll
                elif bf16_wt2_ref is not None and c_idx < len(bf16_wt2_ref["chunks"]):
                    ref_c = bf16_wt2_ref["chunks"][c_idx]
                    p_lsm = ref_c["lsm"].to(device=device, dtype=torch.float32)
                    p_probs = p_lsm.exp()
                    kl_tok = (p_probs * (p_lsm - c_lsm)).sum(dim=-1).clamp(min=0.0)
                    probe_kl_vals.extend(kl_tok.cpu().tolist())
                    q_top1 = c_lsm.argmax(dim=-1).cpu()
                    probe_top1_hits += int((q_top1 == ref_c["top1"]).sum().item())
                    probe_top1_total += c_ntok
                    probe_bf16_ent_sum += float(ref_c["ent_sum"])
                    probe_q_ent_sum += c_ent
                    probe_bf16_nll_sum += float(ref_c["nll_sum"])
                    probe_q_nll_sum += c_nll

            done_c = min(b0 + batch_size, n_chunks)
            if n_chunks >= 64 and (done_c == n_chunks or (done_c % 64) < batch_size):
                el = time.time() - t0
                print(
                    f"    [ppl] {done_c}/{n_chunks} chunks ({total_pred_tokens} toks, "
                    f"{el:.1f}s, {total_pred_tokens/max(1e-6, el):.0f} tok/s)",
                    flush=True,
                )

    avg_nll = total_nll / max(1, total_pred_tokens)
    mean_ent = total_entropy / max(1, total_pred_tokens)
    ppl = math.exp(min(avg_nll, 80.0))
    kl_arr = np.array(probe_kl_vals, dtype=np.float64)
    wt2_probe = {
        "n_chunks": probe_limit,
        "n_tokens": probe_top1_total,
        "mean_kl": round(float(kl_arr.mean()), 5) if kl_arr.size else 0.0,
        "p99_kl": round(float(np.percentile(kl_arr, 99)), 5) if kl_arr.size else 0.0,
        "top1_acc_pct": round(100.0 * probe_top1_hits / max(1, probe_top1_total), 2),
        "bf16_mean_entropy": round(probe_bf16_ent_sum / max(1, probe_top1_total), 4),
        "q_mean_entropy": round(probe_q_ent_sum / max(1, probe_top1_total), 4),
        "bf16_avg_nll": round(probe_bf16_nll_sum / max(1, probe_top1_total), 5),
        "q_avg_nll": round(probe_q_nll_sum / max(1, probe_top1_total), 5),
        "delta_nll": round((probe_q_nll_sum - probe_bf16_nll_sum) / max(1, probe_top1_total), 5),
    }
    return {
        "ppl": round(ppl, 4),
        "avg_nll": round(avg_nll, 6),
        "mean_entropy": round(mean_ent, 4),
        "n_eval_tokens": total_pred_tokens,
        "full_test_tokens": n_total,
        "n_chunks": n_chunks,
        "n_full_chunks": n_full_chunks,
        "seq_len": seq_len,
        "stride": stride,
        "prefix_len": pref_len,
        "wt2_probe": wt2_probe,
        "elapsed_s": round(time.time() - t0, 2),
    }, new_wt2_ref


def _collect_eos_ids(model: nn.Module, tokenizer) -> set[int]:
    eos_ids: set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if src is None:
            continue
        if isinstance(src, (list, tuple, set)):
            eos_ids.update(int(x) for x in src if x is not None)
        else:
            eos_ids.add(int(src))
    return eos_ids


def eval_prose_and_kl(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    max_new_tokens: int,
    bf16_ref: dict | None,
    *,
    exec_generated_python: bool = False,
) -> tuple[list[dict], dict, dict | None]:
    """Runs greedy prose generation on 5 prompts + exact teacher-forced KL vs BF16
    starting cleanly at the 1st generated token (`logits[prompt_len - 1]`)."""
    prose_entries = []
    new_ref = (
        {
            "trajectories": {}, "prompt_len": {}, "eval_pos": {},
            "ref_logprobs": {}, "ref_probs": {}, "ref_top1": {},
            "ref_logits_norm": {}, "ref_entropy": {}, "ref_top1_margin": {},
            "gen_ids": {},
        }
        if bf16_ref is None else None
    )
    eos_ids = _collect_eos_ids(model, tokenizer)

    kl_vals: list[float] = []
    bf16_ent_vals: list[float] = []
    q_ent_vals: list[float] = []
    bf16_margin_vals: list[float] = []
    top1_hits = 0
    top1_total = 0
    cos_vals: list[float] = []
    per_prompt_logits: dict[str, dict] = {}

    model.eval()
    for pid, user_prompt in PROSE_PROMPTS:
        formatted = format_prompt(tokenizer, user_prompt)
        enc = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)
        prompt_len = int(input_ids.shape[1])

        t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0,
            )
        gen_s = time.time() - t0
        gen_ids = gen[0, prompt_len:].tolist()
        finished_eos = (len(gen_ids) < max_new_tokens) or (bool(gen_ids) and int(gen_ids[-1]) in eos_ids)
        truncated = not finished_eos
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        fffd = text.count("\ufffd")
        ctrl = sum(1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
        is_loop, max_4, top_4 = detect_repetition_loop(text)
        task_ok, task_note = check_prompt_quality(pid, text, exec_generated_python=exec_generated_python)
        n_words = len(text.split())
        coherent = (fffd == 0) and (ctrl == 0) and (not is_loop) and (n_words >= 20)

        # Teacher-forced logit audit over BF16 trajectory starting at the 1st generated token
        # (`logits[prompt_len - 1 + t]` predicts `gen_ids[t]` for t in 0..eval_pos-1)
        if bf16_ref is None:
            eval_pos = max(1, min(32, len(gen_ids)))
            traj_ids = gen[0, : prompt_len + eval_pos].unsqueeze(0)
            with torch.inference_mode():
                logits = model(input_ids=traj_ids, use_cache=False).logits[
                    0, prompt_len - 1 : prompt_len - 1 + eval_pos, :
                ].to(torch.float32)
            lsm = F.log_softmax(logits, dim=-1)
            probs = lsm.exp()
            ent = -(probs * lsm).sum(dim=-1)
            top2 = logits.topk(2, dim=-1).values
            margin = top2[:, 0] - top2[:, 1]
            new_ref["trajectories"][pid] = traj_ids.cpu()
            new_ref["prompt_len"][pid] = prompt_len
            new_ref["eval_pos"][pid] = eval_pos
            new_ref["ref_logprobs"][pid] = lsm.cpu()
            new_ref["ref_probs"][pid] = probs.cpu()
            new_ref["ref_top1"][pid] = logits.argmax(dim=-1).cpu()
            new_ref["ref_logits_norm"][pid] = F.normalize(logits, dim=-1).cpu()
            new_ref["ref_entropy"][pid] = ent.cpu()
            new_ref["ref_top1_margin"][pid] = margin.cpu()
            new_ref["gen_ids"][pid] = list(gen_ids)

            p_kl = [0.0] * eval_pos
            p_t1 = [1] * eval_pos
            p_bent = ent.cpu().tolist()
            p_qent = p_bent
            p_marg = margin.cpu().tolist()
            top1_hits += eval_pos
            top1_total += eval_pos
            kl_vals.extend(p_kl)
            bf16_ent_vals.extend(p_bent)
            q_ent_vals.extend(p_qent)
            bf16_margin_vals.extend(p_marg)
            cos_vals.extend([1.0] * eval_pos)
            tok_match_pct = 100.0
        else:
            traj_ids = bf16_ref["trajectories"][pid].to(device)
            ref_plen = int(bf16_ref["prompt_len"][pid])
            eval_pos = int(bf16_ref["eval_pos"][pid])
            with torch.inference_mode():
                logits = model(input_ids=traj_ids, use_cache=False).logits[
                    0, ref_plen - 1 : ref_plen - 1 + eval_pos, :
                ].to(torch.float32)
            q_lsm = F.log_softmax(logits, dim=-1)
            q_probs = q_lsm.exp()
            q_ent = -(q_probs * q_lsm).sum(dim=-1)
            p_probs = bf16_ref["ref_probs"][pid].to(device)
            p_lsm = bf16_ref["ref_logprobs"][pid].to(device)
            kl_per_pos = (p_probs * (p_lsm - q_lsm)).sum(dim=-1).clamp(min=0.0)
            p_kl = kl_per_pos.cpu().tolist()
            pred_top1 = logits.argmax(dim=-1).cpu()
            ref_top1 = bf16_ref["ref_top1"][pid]
            p_t1 = (pred_top1 == ref_top1).to(torch.int32).tolist()
            p_bent = bf16_ref["ref_entropy"][pid].tolist()
            p_qent = q_ent.cpu().tolist()
            p_marg = bf16_ref["ref_top1_margin"][pid].tolist()

            kl_vals.extend(p_kl)
            bf16_ent_vals.extend(p_bent)
            q_ent_vals.extend(p_qent)
            bf16_margin_vals.extend(p_marg)
            top1_hits += sum(p_t1)
            top1_total += eval_pos
            q_norm = F.normalize(logits, dim=-1).cpu()
            cos_pos = (q_norm * bf16_ref["ref_logits_norm"][pid]).sum(dim=-1).tolist()
            cos_vals.extend(cos_pos)
            ref_gen_ids = bf16_ref["gen_ids"][pid]
            m_len = max(len(gen_ids), len(ref_gen_ids), 1)
            matches = sum(1 for a, b in zip(gen_ids, ref_gen_ids) if a == b)
            tok_match_pct = round(100.0 * matches / m_len, 2)

        per_prompt_logits[pid] = {
            "eval_pos": eval_pos,
            "mean_kl": round(float(np.mean(p_kl)), 5),
            "max_kl": round(float(np.max(p_kl)), 5),
            "top1_acc_pct": round(100.0 * sum(p_t1) / max(1, eval_pos), 2),
            "bf16_mean_entropy": round(float(np.mean(p_bent)), 4),
            "q_mean_entropy": round(float(np.mean(p_qent)), 4),
            "bf16_mean_top1_margin": round(float(np.mean(p_marg)), 4),
            "per_pos_kl": [round(float(x), 4) for x in p_kl],
            "per_pos_top1_match": p_t1,
            "per_pos_bf16_entropy": [round(float(x), 3) for x in p_bent],
            "per_pos_bf16_margin": [round(float(x), 3) for x in p_marg],
        }

        prose_entries.append({
            "prompt_id": pid,
            "user_prompt": user_prompt,
            "n_gen_tokens": len(gen_ids),
            "finished_eos": finished_eos,
            "truncated": truncated,
            "gen_tok_s": round(len(gen_ids) / max(1e-6, gen_s), 2),
            "coherent": coherent,
            "task_pass": task_ok,
            "task_note": task_note,
            "fffd_count": fffd,
            "ctrl_count": ctrl,
            "rep_loop": is_loop,
            "max_4gram": max_4,
            "top_4gram": top_4 if is_loop else "",
            "greedy_tok_match_pct": tok_match_pct,
            "text": text,
        })

    kl_arr = np.array(kl_vals, dtype=np.float64)
    logit_summary = {
        "n_positions": top1_total,
        "slice_starts_at_first_gen_token": True,
        "mean_kl": round(float(kl_arr.mean()), 5) if kl_arr.size else 0.0,
        "p99_kl": round(float(np.percentile(kl_arr, 99)), 5) if kl_arr.size else 0.0,
        "max_kl": round(float(kl_arr.max()), 5) if kl_arr.size else 0.0,
        "top1_acc_pct": round(100.0 * top1_hits / max(1, top1_total), 2),
        "top1_hits": top1_hits,
        "logit_cos": round(float(np.mean(cos_vals)), 6) if cos_vals else 1.0,
        "bf16_mean_entropy": round(float(np.mean(bf16_ent_vals)), 4) if bf16_ent_vals else 0.0,
        "q_mean_entropy": round(float(np.mean(q_ent_vals)), 4) if q_ent_vals else 0.0,
        "bf16_mean_top1_margin": round(float(np.mean(bf16_margin_vals)), 4) if bf16_margin_vals else 0.0,
        "per_prompt": per_prompt_logits,
    }
    return prose_entries, logit_summary, new_ref


# ============================================================================
# Auto-Build `libeuq_imix.so` Helper & Main Entry Point
# ============================================================================

def resolve_or_build_lib(lib_arg: str | None) -> str:
    if lib_arg and os.path.isfile(lib_arg):
        return lib_arg
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(tempfile.gettempdir()) / "euq-bf16-bench" / "lib"
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib_path = out_dir / f"libeuq_imix.{ext}"
    subprocess.run(
        ["make", "-C", str(repo_root), f"OUT={out_dir}", "lib-imix"],
        check=True,
    )
    return str(lib_path)


def choose_scratch_dir(user_scratch: str | None, need_bytes: int) -> str:
    if user_scratch:
        return user_scratch
    tmp_free = shutil.disk_usage(tempfile.gettempdir()).free
    if tmp_free > need_bytes + (2 << 30):
        return os.path.join(tempfile.gettempdir(), "euq-bf16-bench", "scratch")
    hf_home = os.environ.get("HF_HOME")
    if hf_home and os.path.isdir(hf_home):
        return os.path.join(hf_home, "_euq_bench_scratch")
    return os.path.join(tempfile.gettempdir(), "euq-bf16-bench", "scratch")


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
    tmp_dir = tempfile.mkdtemp(prefix="euq_sharded_idx_")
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


APPEND_PROVENANCE_KEYS = (
    "schema_version",
    "checkpoint_fingerprint",
    "bench_script_sha256",
    "euq_graph_sha256",
    "libeuq_imix_sha256",
    "train_txt_sha256",
    "validation_txt_sha256",
    "test_txt_sha256",
    "torch_version",
    "transformers_version",
    "calib_seqs",
    "calib_seq_len",
    "eval_sqnr_seqs",
    "max_new_tokens",
    "ppl_seq_len",
    "ppl_stride",
    "ppl_max_chunks",
    "ppl_prefix",
    "w4a4_act_scale_mode",
    "exec_generated_python",
    "imatrix_sha256",
)

IMATRIX_PROVENANCE_KEYS = (
    "checkpoint_fingerprint",
    "train_txt_sha256",
    "validation_txt_sha256",
    "calib_seqs",
    "calib_seq_len",
    "eval_sqnr_seqs",
    "ppl_prefix",
    "torch_version",
    "transformers_version",
    "exec_generated_python",
    "imatrix_sha256",
)


def verify_imatrix_provenance(meta_bundle: dict, expected_imat_prov: dict) -> None:
    """Fail-closed check binding cached calibration/eval `.npz` artifacts to the
    exact checkpoint weights, corpora, sequence counts, framing prefix, software
    versions, grading mode, and recomputed array payload digest (`imatrix_sha256`)."""
    saved_prov = meta_bundle.get("provenance")
    if not isinstance(saved_prov, dict):
        raise SystemExit(
            "Cached imatrix is missing required provenance binding (checkpoint_fingerprint, splits, calib recipe, imatrix_sha256). Re-collect!"
        )
    for k in IMATRIX_PROVENANCE_KEYS:
        if k not in saved_prov or saved_prov.get(k) != expected_imat_prov.get(k):
            raise SystemExit(
                f"Cached imatrix provenance mismatch on '{k}': saved={saved_prov.get(k)!r} vs current={expected_imat_prov.get(k)!r}"
            )


def verify_append_provenance(existing_payload: dict, label: str, archs: str, provenance: dict) -> None:
    """Fail-closed check binding `--append-to` to identical checkpoint weights,
    calibration settings/artifacts, evaluation parameters, grading mode, and software."""
    if existing_payload.get("model_label") != label or existing_payload.get("architecture") != archs:
        raise SystemExit(
            f"--append-to model mismatch: existing=({existing_payload.get('model_label')!r}, {existing_payload.get('architecture')!r}) "
            f"vs current=({label!r}, {archs!r})"
        )
    ex_order = existing_payload.get("methods_order")
    if not isinstance(ex_order, list) or not ex_order or ex_order[0] != "bf16":
        raise SystemExit(
            f"--append-to prior receipt must have 'bf16' at methods_order[0]; got {ex_order!r}"
        )
    ex_results = existing_payload.get("results")
    if not isinstance(ex_results, dict) or "bf16" not in ex_results:
        raise SystemExit("--append-to prior receipt is missing required 'bf16' baseline entry")
    ex_prov = existing_payload.get("provenance")
    if not isinstance(ex_prov, dict):
        raise SystemExit("--append-to prior receipt is missing provenance block")
    for chk_k in APPEND_PROVENANCE_KEYS:
        if chk_k not in ex_prov or ex_prov.get(chk_k) != provenance.get(chk_k):
            raise SystemExit(
                f"--append-to provenance mismatch on '{chk_k}': existing={ex_prov.get(chk_k)!r} vs current={provenance.get(chk_k)!r}"
            )


def main():
    ap = argparse.ArgumentParser(description="Multi-model raw-BF16 head-to-head benchmark for eureka-quant")
    ap.add_argument("--model", required=True, help="Local path or HuggingFace model ID (raw BF16)")
    ap.add_argument("--label", required=True, help="Human-readable model label for reports")
    ap.add_argument("--wikitext-dir", required=True, help="Directory with wikitext-2-raw-v1 train.txt, validation.txt & test.txt")
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    ap.add_argument("--lib", default=None, help="Path to compiled libeuq_imix.so (auto-built if omitted)")
    ap.add_argument("--scratch-dir", default=None, help="Temporary scratch dir for pristine BF16 weight cache")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS), help="Comma-separated methods to run")
    ap.add_argument("--calib-seqs", type=int, default=64, help="Calibration sequences from train.txt (default: 64)")
    ap.add_argument("--calib-seq-len", type=int, default=512, help="Calibration sequence length (default: 512)")
    ap.add_argument("--eval-sqnr-seqs", type=int, default=32, help="Disjoint validation.txt sequences for fair held-out weighted SQNR (default: 32)")
    ap.add_argument("--ppl-seq-len", type=int, default=512, help="WikiText-2 test chunk length (default: 512)")
    ap.add_argument("--ppl-stride", type=int, default=512, help="WikiText-2 test stride (default: 512)")
    ap.add_argument("--ppl-batch-size", type=int, default=2, help="WikiText-2 test batch size (default: 2)")
    ap.add_argument("--ppl-max-chunks", type=int, default=0, help="Max WikiText-2 test chunks (0 = full test split)")
    ap.add_argument("--ppl-prefix", default="", help="Optional framing prefix prepended to chunks (not scored; e.g. Gemma-4 chat header)")
    ap.add_argument("--max-new-tokens", type=int, default=512, help="Greedy prose generation length (default: 512)")
    ap.add_argument("--threads", type=int, default=16, help="OpenMP/pthread threads for libeuq_imix (default: 16)")
    ap.add_argument("--device", default="cuda:0", help="PyTorch device (default: cuda:0)")
    ap.add_argument("--skip-self-test", action="store_true", help="Skip startup W4A4 identity/oracle self-tests")
    ap.add_argument("--exec-generated-python", action="store_true",
                    help="Opt-in: execute generated merge_intervals code against 6 unit tests (run inside an isolated container/VM)")
    ap.add_argument("--append-to", default=None, help="Existing JSON receipt to merge new methods into (reuses BF16 PPL; fail-closed on provenance mismatch)")
    ap.add_argument("--save-imatrix", default=None, help="Optional .npz path to save calibrated train + held-out validation stats")
    ap.add_argument("--load-imatrix", default=None, help="Optional .npz path to load pre-calibrated train + held-out validation stats")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in METHOD_SPECS:
            raise SystemExit(f"Unknown method '{m}'. Valid: {list(METHOD_SPECS.keys())}")
    # Always place bf16 at index 0 so it is guaranteed to be the reference method
    methods = ["bf16"] + [m for m in methods if m != "bf16"]

    device = torch.device(args.device)
    lib_path = resolve_or_build_lib(args.lib)
    euq = EuqLib(lib_path)

    print(f"[bench] Model={args.label} | device={device} | lib={lib_path} | methods={len(methods)}", flush=True)
    self_test_res = None
    if not args.skip_self_test:
        self_test_res = run_w4a4_self_test(euq, device)
        print(
            f"[self-test PASS] e4m3_mid={self_test_res['e4m3fn_midpoint_parity']} | "
            f"id_err={self_test_res['identity_zero_quant_max_abs_err']:.2e} | "
            f"exp_diffs={self_test_res['exporter_vs_benchmark_diffs']} | "
            f"W4A4={self_test_res['w4a4_gpu_vs_c11_oracle']}",
            flush=True,
        )

    train_txt = os.path.join(args.wikitext_dir, "train.txt")
    val_txt = os.path.join(args.wikitext_dir, "validation.txt")
    test_txt = os.path.join(args.wikitext_dir, "test.txt")
    for split_p in (train_txt, val_txt, test_txt):
        if not os.path.isfile(split_p):
            raise SystemExit(f"Missing required WikiText-2 split file: {split_p}")

    provenance = {
        "schema_version": 2,
        "bench_script_sha256": euq_graph.sha256_file(__file__),
        "euq_graph_sha256": euq_graph.sha256_file(euq_graph.__file__),
        "libeuq_imix_sha256": euq_graph.sha256_file(lib_path),
        "train_txt_sha256": euq_graph.sha256_file(train_txt),
        "validation_txt_sha256": euq_graph.sha256_file(val_txt),
        "test_txt_sha256": euq_graph.sha256_file(test_txt),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "calib_seqs": int(args.calib_seqs),
        "calib_seq_len": int(args.calib_seq_len),
        "eval_sqnr_seqs": int(args.eval_sqnr_seqs),
        "max_new_tokens": int(args.max_new_tokens),
        "ppl_seq_len": int(args.ppl_seq_len),
        "ppl_stride": int(args.ppl_stride),
        "ppl_max_chunks": int(args.ppl_max_chunks),
        "ppl_prefix": args.ppl_prefix,
        "w4a4_act_scale_mode": "causal_static_train_calibrated",
        "exec_generated_python": bool(args.exec_generated_python),
    }

    t_load0 = time.time()
    load_path, tmp_idx_dir = resolve_model_dir_for_loading(args.model)
    cfg = AutoConfig.from_pretrained(load_path, local_files_only=os.path.exists(load_path))
    tokenizer = AutoTokenizer.from_pretrained(load_path, local_files_only=os.path.exists(load_path))
    archs = " ".join(getattr(cfg, "architectures", []) or [])
    is_vlm = ("ConditionalGeneration" in archs) and (AutoModelForImageTextToText is not None)
    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    use_dmap = {"": str(device)} if device.type == "mps" else None
    model = model_cls.from_pretrained(
        load_path,
        dtype=torch.bfloat16,
        device_map=use_dmap,
        low_cpu_mem_usage=True,
        local_files_only=os.path.exists(load_path),
    )
    if tmp_idx_dir:
        shutil.rmtree(tmp_idx_dir, ignore_errors=True)
    if use_dmap is None:
        model.to(device)
    model.eval()
    checkpoint_fingerprint = euq_graph.compute_checkpoint_fingerprint(cfg, model)
    provenance["checkpoint_fingerprint"] = checkpoint_fingerprint
    print(
        f"[bench] Loaded {model_cls.__name__} in {time.time() - t_load0:.1f}s "
        f"(checkpoint_fp={checkpoint_fingerprint[:16]})",
        flush=True,
    )

    linears, fused_experts = discover_quant_targets(model)
    total_model_params = sum(p.numel() for p in model.parameters())
    quant_params = sum(m.weight.numel() for _, m in linears) + sum(
        m.gate_up_proj.numel() + m.down_proj.numel() for _, m in fused_experts
    )
    exempt_params = total_model_params - quant_params
    quant_frac = quant_params / max(1, total_model_params)
    print(
        f"[bench] Total params={total_model_params/1e9:.3f}B | Quantized={quant_params/1e9:.3f}B "
        f"({100.0*quant_frac:.1f}%) across {len(linears)} nn.Linear + {len(fused_experts)} fused-MoE blocks",
        flush=True,
    )

    # Save pristine BF16 target weights to scratch disk so host RAM stays tiny
    scratch_dir = choose_scratch_dir(args.scratch_dir, quant_params * 2)
    store = PristineWeightStore(scratch_dir)
    try:
        t_sv = time.time()
        for name, mod in linears:
            store.save_tensor(name, mod.weight)
        for name, mod in fused_experts:
            store.save_tensor(f"{name}.gate_up_proj", mod.gate_up_proj)
            store.save_tensor(f"{name}.down_proj", mod.down_proj)
        store.finalize_writes()
        print(f"[bench] Cached pristine BF16 weights ({quant_params*2/(1<<30):.2f} GiB) in {time.time()-t_sv:.1f}s", flush=True)

        # Encode WikiText-2 test ONCE (identical token sequence across ALL methods!)
        with open(test_txt, "r", encoding="utf-8") as f:
            test_text = f.read()
        test_ids = tokenizer.encode(test_text, add_special_tokens=False)
        prefix_ids = tokenizer.encode(args.ppl_prefix, add_special_tokens=False) if args.ppl_prefix else []
        print(f"[bench] WikiText-2 test encoded: {len(test_ids)} tokens (prefix_len={len(prefix_ids)})", flush=True)

        # Prepare 8 small train.txt chunks for causal static rotated-W4A4 activation calibration
        with open(train_txt, "r", encoding="utf-8") as f:
            train_head = f.read(512_000)
        train_head_ids = tokenizer.encode(train_head, add_special_tokens=False)
        n_w4a4_chunks = min(8, len(train_head_ids) // args.calib_seq_len)
        calib_train_chunks = [
            prefix_ids + train_head_ids[i * args.calib_seq_len : (i + 1) * args.calib_seq_len]
            for i in range(n_w4a4_chunks)
        ]

        # Collect or load BOTH disjoint splits:
        #   - rms_fit + amax_fit: STRICTLY from wikitext-2-raw-v1/train.txt (calibration only)
        #   - rms_eval: STRICTLY from wikitext-2-raw-v1/validation.txt (fair common SQNR eval only!)
        expected_imat_base = {k: provenance[k] for k in IMATRIX_PROVENANCE_KEYS if k != "imatrix_sha256"}
        if args.load_imatrix and os.path.isfile(args.load_imatrix):
            npz = np.load(args.load_imatrix, allow_pickle=False)
            rms_fit = {k[len("fit_rms::"):]: npz[k].astype(np.float32) for k in npz.files if k.startswith("fit_rms::")}
            amax_fit = {k[len("fit_amax::"):]: float(npz[k].item()) for k in npz.files if k.startswith("fit_amax::")}
            rms_eval = {k[len("eval_rms::"):]: npz[k].astype(np.float32) for k in npz.files if k.startswith("eval_rms::")}
            if not rms_fit or not rms_eval or not amax_fit:
                raise SystemExit(
                    f"Cached imatrix {args.load_imatrix} is missing v2.1 disjoint fields (fit_rms/fit_amax/eval_rms). Re-collect!"
                )
            loaded_imat_sha = euq_graph.compute_imatrix_fingerprint(rms_fit, amax_fit, rms_eval)
            expected_imat_prov = dict(expected_imat_base, imatrix_sha256=loaded_imat_sha)
            meta_bundle = json.loads(str(npz["__meta_json__"].item())) if "__meta_json__" in npz.files else {}
            verify_imatrix_provenance(meta_bundle, expected_imat_prov)
            provenance["imatrix_sha256"] = loaded_imat_sha
            calib_meta = meta_bundle.get("fit", {"source": os.path.basename(args.load_imatrix)})
            eval_sqnr_meta = meta_bundle.get("eval", {"source": "wikitext-2-raw-v1/validation.txt"})
            print(
                f"[bench] Loaded cached v2.1 stats (provenance & payload SHA verified): fit={len(rms_fit)} amax={len(amax_fit)} eval={len(rms_eval)}",
                flush=True,
            )
        else:
            rms_fit, amax_fit, calib_meta = collect_imatrix(
                model, tokenizer, train_txt, linears, fused_experts, device,
                n_seqs=args.calib_seqs, seq_len=args.calib_seq_len, prefix_ids=prefix_ids,
                source_label="wikitext-2-raw-v1/train.txt", collect_amax=True,
            )
            print(f"[bench] Calibration fit stats (train.txt): {calib_meta}", flush=True)
            rms_eval, _, eval_sqnr_meta = collect_imatrix(
                model, tokenizer, val_txt, linears, fused_experts, device,
                n_seqs=args.eval_sqnr_seqs, seq_len=args.calib_seq_len, prefix_ids=prefix_ids,
                source_label="wikitext-2-raw-v1/validation.txt", collect_amax=False,
            )
            print(f"[bench] Disjoint held-out SQNR eval stats (validation.txt): {eval_sqnr_meta}", flush=True)
            imat_sha = euq_graph.compute_imatrix_fingerprint(rms_fit, amax_fit, rms_eval)
            provenance["imatrix_sha256"] = imat_sha
            if args.save_imatrix:
                os.makedirs(os.path.dirname(os.path.abspath(args.save_imatrix)), exist_ok=True)
                saved_imat_prov = dict(expected_imat_base, imatrix_sha256=imat_sha)
                payload_npz = {f"fit_rms::{k}": v for k, v in rms_fit.items()}
                payload_npz.update({f"fit_amax::{k}": np.array(v, dtype=np.float32) for k, v in amax_fit.items()})
                payload_npz.update({f"eval_rms::{k}": v for k, v in rms_eval.items()})
                payload_npz["__meta_json__"] = np.array(json.dumps({
                    "fit": calib_meta,
                    "eval": eval_sqnr_meta,
                    "provenance": saved_imat_prov,
                }))
                np.savez(args.save_imatrix, **payload_npz)
                print(f"[bench] Saved v2.1 disjoint stats -> {args.save_imatrix}", flush=True)

        w4a4_ctx = GpuW4A4Context(euq, device)
        controller = ModelQuantController(
            model, linears, fused_experts, store, euq, w4a4_ctx, device,
            threads=args.threads, calib_train_chunks=calib_train_chunks,
        )

        bf16_ref = None
        bf16_wt2_ref = None
        bf16_ppl = None
        results_by_method = {}
        existing_bf16_entry = None
        if args.append_to and os.path.isfile(args.append_to):
            with open(args.append_to, "r", encoding="utf-8") as f:
                existing_payload = json.load(f)
            verify_append_provenance(existing_payload, args.label, archs, provenance)
            results_by_method = dict(existing_payload.get("results", {}))
            if "bf16" in results_by_method:
                existing_bf16_entry = results_by_method["bf16"]
                bf16_ppl = float(existing_bf16_entry["wikitext2_test"]["ppl"])
            print(
                f"[bench] Append mode (provenance verified): loaded {len(results_by_method)} prior methods "
                f"(BF16 PPL={bf16_ppl})",
                flush=True,
            )

        # Bandwidth / size accounting helper (exempt params stay BF16 = 16 bpw)
        bf16_quant_bytes = quant_params * 2.0
        bf16_exempt_bytes = exempt_params * 2.0
        bf16_total_bytes = bf16_quant_bytes + bf16_exempt_bytes
        nvfp4_quant_bytes = quant_params * (4.50 / 8.0)
        nvfp4_total_bytes = nvfp4_quant_bytes + bf16_exempt_bytes

        for method in methods:
            if method == "bf16" and existing_bf16_entry is not None:
                print(f"\n--- Building BF16 logit + 4-chunk WT2 probe reference (reusing cached BF16 PPL={bf16_ppl:.4f}) ---", flush=True)
                _, new_wt2_ref = eval_wikitext2_ppl(
                    model, test_ids, device,
                    seq_len=args.ppl_seq_len, stride=args.ppl_stride,
                    batch_size=args.ppl_batch_size, max_chunks=4,
                    prefix_ids=prefix_ids, bf16_wt2_ref=None, n_probe_chunks=4,
                )
                bf16_wt2_ref = new_wt2_ref
                _, _, new_ref = eval_prose_and_kl(
                    model, tokenizer, device, max_new_tokens=args.max_new_tokens, bf16_ref=None,
                    exec_generated_python=args.exec_generated_python,
                )
                bf16_ref = new_ref
                continue
            print(f"\n--- Running [{args.label}] method={method} ({METHOD_SPECS[method]['display']}) ---", flush=True)
            q_stats = controller.apply_method(method, rms_fit, amax_fit, rms_eval)
            empty_device_cache(device)

            ppl_res, new_wt2_ref = eval_wikitext2_ppl(
                model, test_ids, device,
                seq_len=args.ppl_seq_len, stride=args.ppl_stride,
                batch_size=args.ppl_batch_size, max_chunks=args.ppl_max_chunks,
                prefix_ids=prefix_ids, bf16_wt2_ref=bf16_wt2_ref, n_probe_chunks=4,
            )
            prose_list, logit_res, new_ref = eval_prose_and_kl(
                model, tokenizer, device, max_new_tokens=args.max_new_tokens, bf16_ref=bf16_ref,
                exec_generated_python=args.exec_generated_python,
            )
            if bf16_ref is None:
                bf16_ref = new_ref
                bf16_wt2_ref = new_wt2_ref
                bf16_ppl = ppl_res["ppl"]

            eff_bpw_q = float(q_stats["effective_bpw_quant"])
            q_bytes = quant_params * (eff_bpw_q / 8.0)
            tot_bytes = q_bytes + bf16_exempt_bytes
            eff_bpw_all = (tot_bytes * 8.0) / max(1, total_model_params)

            n_coh = sum(1 for p in prose_list if p["coherent"])
            n_task = sum(1 for p in prose_list if p["task_pass"])
            n_eos = sum(1 for p in prose_list if p["finished_eos"])
            n_trunc = sum(1 for p in prose_list if p["truncated"])
            n_fffd = sum(p["fffd_count"] for p in prose_list)
            n_ctrl = sum(p["ctrl_count"] for p in prose_list)
            n_loops = sum(1 for p in prose_list if p["rep_loop"])
            avg_match = round(float(np.mean([p["greedy_tok_match_pct"] for p in prose_list])), 2)

            entry = {
                "method": method,
                "display": METHOD_SPECS[method]["display"],
                "w4a4": METHOD_SPECS[method]["w4a4"],
                "quant_stats": q_stats,
                "memory": {
                    "quant_bpw": round(eff_bpw_q, 4),
                    "total_model_bpw": round(eff_bpw_all, 4),
                    "quant_gib": round(q_bytes / (1 << 30), 4),
                    "total_model_gib": round(tot_bytes / (1 << 30), 4),
                    "compression_vs_bf16_quant": round(bf16_quant_bytes / max(1.0, q_bytes), 3),
                    "compression_vs_bf16_total": round(bf16_total_bytes / max(1.0, tot_bytes), 3),
                    "bw_speedup_vs_bf16_quant": round(bf16_quant_bytes / max(1.0, q_bytes), 3),
                    "bw_speedup_vs_nvfp4_quant": round(nvfp4_quant_bytes / max(1.0, q_bytes), 3),
                    "bw_speedup_vs_nvfp4_total": round(nvfp4_total_bytes / max(1.0, tot_bytes), 3),
                },
                "wikitext2_test": {
                    **ppl_res,
                    "delta_ppl_vs_bf16": round(ppl_res["ppl"] - bf16_ppl, 4),
                    "rel_ppl_pct_vs_bf16": round(100.0 * (ppl_res["ppl"] - bf16_ppl) / max(1e-9, bf16_ppl), 2),
                },
                "logits_vs_bf16": logit_res,
                "prose_summary": {
                    "coherent_count": n_coh,
                    "task_pass_count": n_task,
                    "finished_eos_count": n_eos,
                    "truncated_count": n_trunc,
                    "total_prompts": len(prose_list),
                    "total_fffd": n_fffd,
                    "total_ctrl": n_ctrl,
                    "total_rep_loops": n_loops,
                    "avg_greedy_tok_match_pct": avg_match,
                },
                "prose": prose_list,
            }
            results_by_method[method] = entry
            print(
                f"  [{method:20s}] PPL={ppl_res['ppl']:.4f} (dPPL={entry['wikitext2_test']['delta_ppl_vs_bf16']:+.4f}, H={ppl_res['mean_entropy']:.3f}) | "
                f"KL={logit_res['mean_kl']:.5f} (wt2KL={ppl_res['wt2_probe']['mean_kl']:.5f}) Top1={logit_res['top1_acc_pct']:.2f}% | "
                f"valSQNR={q_stats['common_heldout_weighted_sqnr_db']:.2f}dB uSQNR={q_stats['common_unweighted_sqnr_db']:.2f}dB | "
                f"bpw={eff_bpw_q:.2f} | prose={n_coh}/5 coh {n_task}/5 task eos={n_eos}/5 | "
                f"q={q_stats['quant_elapsed_s']:.1f}s ppl={ppl_res['elapsed_s']:.1f}s",
                flush=True,
            )

            # Incremental atomic checkpoint after each method
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            partial = {
                "model_label": args.label,
                "architecture": archs,
                "model_type": getattr(cfg, "model_type", ""),
                "total_params": int(total_model_params),
                "quantized_params": int(quant_params),
                "exempt_params": int(exempt_params),
                "quantized_param_fraction": round(quant_frac, 4),
                "n_linear_modules": len(linears),
                "n_fused_moe_blocks": len(fused_experts),
                "bf16_total_gib": round(bf16_total_bytes / (1 << 30), 4),
                "bf16_quant_gib": round(bf16_quant_bytes / (1 << 30), 4),
                "ppl_prefix": args.ppl_prefix,
                "provenance": provenance,
                "self_test": self_test_res,
                "calibration": calib_meta,
                "eval_sqnr_split": eval_sqnr_meta,
                "methods_order": list(results_by_method.keys()),
                "results": results_by_method,
            }
            tmp_out = args.out + ".tmp"
            with open(tmp_out, "w", encoding="utf-8") as f:
                json.dump(partial, f, indent=2)
            os.replace(tmp_out, args.out)

        controller.clear_hooks()
        print(f"\n[DONE] Saved full benchmark receipt -> {args.out}", flush=True)
    finally:
        store.close()
        gc.collect()
        empty_device_cache(device)


if __name__ == "__main__":
    main()
