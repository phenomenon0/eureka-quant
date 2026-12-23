#!/usr/bin/env python3
"""Multi-Model Raw-BF16 Benchmark Harness for `eureka-quant` (EUQ v2).

Evaluates compiled C11 `eureka-quant` codecs (`libeuq_imix.so`) head-to-head
against raw BF16, Stock RTN NVFP4 (4.50 bpw), and Published NVFP4 4/6 (4.50 bpw)
across both W4A16/W4A8 decode and true Blackwell W4A4 activation-quantized
execution on HuggingFace raw-BF16 checkpoints.

Metrics collected per method (strictly disjoint calibration vs. evaluation):
  - Calibration: diagonal `imatrix` E[x_j^2] collected ONLY on `wikitext-2-raw-v1` train.
  - Held-out WikiText-2 test PPL (non-overlapping fixed-length blocks, full test split).
  - Multi-prompt Logit KL(BF16 || quant), p99 KL, Top-1 agreement, and logit cosine
    across 5 diverse prompts (teacher-forced over prompt + BF16 greedy trajectory).
  - Exact quantized parameter count/fraction, effective bpw, GiB, compression ratio,
    exact memory-bandwidth speedup factors vs. BF16 and vs. NVFP4 (4.50 bpw), and
    parameter-weighted output SQNR (dB).
  - Real verbatim greedy prose generation (temp=0, 192 new tokens) on 5 diverse
    prompts with automated coherence + task checks (U+FFFD, control chars, n-gram
    repetition loops, exact arithmetic, Python ast.parse()).
  - Built-in startup self-tests verifying:
      (1) Zero-quant W4A4 identity round-trip (s + 1/s + signs + H_16) < 1e-5.
      (2) PyTorch GPU W4A4 forward hook matches C11 `euq_nvfp4_matmul_w4a4` oracle.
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
        if cd_iters >= 0:
            opts.cd_iters = int(cd_iters)
        opts.u_ridge = float(u_ridge)
        opts.n_threads = int(n_threads)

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
        if cd_iters >= 0:
            opts.cd_iters = int(cd_iters)
        opts.u_ridge = float(u_ridge)
        opts.n_threads = int(n_threads)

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
        "display": "NVFP4-4/6 (W4A16)",
        "codec": EUQ_BATCH_NVFP4_46,
        "bpw": 4.50,
        "w4a4": False,
        "hblk": 0,
        "use_calib": False,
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
        """Exact nearest monotone UE4M3FN index in [0..126] matching `euq_f32_to_e4m3fn_u`."""
        v = val.clamp(min=0.0, max=448.0)
        hi = torch.searchsorted(self.e4m3_lut, v).clamp(max=126)
        lo = (hi - 1).clamp(min=0)
        v_lo = self.e4m3_lut[lo]
        v_hi = self.e4m3_lut[hi]
        # C11 binary search picks lower on exact tie (hi - v < v - lo)
        pick_hi = (v_hi - v) < (v - v_lo)
        return torch.where(pick_hi, hi, lo)

    def quantize_act(
        self,
        x: torch.Tensor,
        act_mode: str,
        s_inv: torch.Tensor | None = None,
        use_h16: bool = False,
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

        x_amax = float(x2d.abs().max().item()) if x2d.numel() > 0 else 0.0
        if x_amax <= 1e-30:
            return x2d.reshape(*orig_shape[:-1], k_pad).to(orig_dtype)

        if act_mode == "rtn":
            gs = x_amax / (6.0 * 448.0)
            xb = x2d.view(-1, 16)
            bmax = xb.abs().amax(dim=-1)
            idx = self.f32_to_e4m3_idx(bmax / (6.0 * gs))
            sc = (self.e4m3_lut[idx] * gs).unsqueeze(-1)
            inv = torch.where(sc > 0.0, 1.0 / sc.clamp(min=1e-38), torch.zeros_like(sc))
            xq = self.quant_fp4_e2m1(xb * inv) * sc
            return xq.reshape(*orig_shape[:-1], k_pad).to(orig_dtype)

        if act_mode == "46":
            gs = x_amax / (4.0 * 448.0)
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
        # Batched across candidates (16x fewer CUDA kernel launches on M=1 decode; bit-exact!)
        gs = x_amax / (3.5 * 448.0)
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
    """Verify (1) zero-quant identity round-trip < 1e-5, and (2) GPU W4A4 vs C11 oracle."""
    rng = np.random.default_rng(20261222)
    m, n, k = 16, 48, 128
    w_np = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    x_np = rng.standard_normal((m, k)).astype(np.float32)
    x_np[:, [3, 41, 97]] *= 80.0
    rms_np = np.sqrt(np.mean(x_np ** 2, axis=0)).astype(np.float32)

    ctx = GpuW4A4Context(euq, device)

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
    if id_max_err >= 1e-5:
        raise RuntimeError(f"W4A4 zero-quant identity round-trip FAILED: max_err={id_max_err:.3e} >= 1e-5")

    # Test 2: PyTorch GPU W4A4 vs C11 euq_nvfp4_matmul_w4a4 across RTN, 4/6, EUQ-NVFP4+
    oracle_stats = {}
    for label, c_mode, b_codec, act_mode, hblk in [
        ("nvfp4_rtn_w4a4", EUQ_NVFP4_STOCK_RTN, EUQ_BATCH_NVFP4_RTN, "rtn", 0),
        ("nvfp4_46_w4a4", EUQ_NVFP4_FOUR_OVER_SIX, EUQ_BATCH_NVFP4_46, "46", 0),
        ("euq_nvfp4_plus_w4a4", EUQ_NVFP4_EUQ_PLUS, EUQ_BATCH_EUQ_NVFP4_PLUS, "euq_plus", 16),
    ]:
        # Quantize via batch API (return_rotated=1) and compare GPU hook vs C11 oracle
        w_rq, s_rq, res = euq.batch_quant_dequant(
            w_np, rms_np if c_mode == EUQ_NVFP4_EUQ_PLUS else None,
            b_codec, hadamard_blk=hblk, w4a4_mode=1, return_rotated=1, cd_iters=2, u_ridge=0.0,
        )
        # Build matching C11 EuqNvfp4Matrix with exact same alpha & opts
        nvo = EuqNvfp4Opts()
        euq.lib.euq_nvfp4_opts_default(c_mode, ctypes.byref(nvo))
        nvo.hadamard_blk = hblk
        nvo.w4a4_mode = 1
        nvo.alpha_override = res.chosen_alpha
        nvo.s_min = 0.25
        nvo.s_max = 16.0
        nvo.cd_iters = 2 if c_mode == EUQ_NVFP4_EUQ_PLUS else 0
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
        if cos < 0.9999 or sqnr < 45.0:
            raise RuntimeError(f"W4A4 GPU-vs-C11 parity FAILED for {label}: cos={cos}, sqnr={sqnr:.2f}dB, max_err={max_err}")

    return {"identity_zero_quant_max_abs_err": id_max_err, "w4a4_gpu_vs_c11_oracle": oracle_stats}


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
    train_txt_path: str,
    linears: list,
    fused_experts: list,
    device: torch.device,
    n_seqs: int = 64,
    seq_len: int = 512,
    prefix_ids: list[int] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Collects per-channel activation RMS sqrt(E[x_j^2]) on WikiText-2 train."""
    with open(train_txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Encode only enough text for n_seqs * seq_len tokens (fast!)
    char_budget = max(n_seqs * seq_len * 8, 512_000)
    ids = tokenizer.encode(text[:char_budget], add_special_tokens=False)
    while len(ids) < n_seqs * seq_len and char_budget < len(text):
        char_budget = min(len(text), char_budget * 2)
        ids = tokenizer.encode(text[:char_budget], add_special_tokens=False)
    n_avail = min(n_seqs, len(ids) // seq_len)
    if n_avail < 8:
        raise RuntimeError(f"Insufficient calibration tokens in {train_txt_path}: got {len(ids)}")

    # Accumulate per-sequence in device float32 (zero mid-forward MPS/CUDA syncs!)
    # and flush once per sequence into CPU float64 for exact full-precision RMS.
    lin_ss_dev: dict[str, torch.Tensor] = {}
    lin_ss: dict[str, torch.Tensor] = {}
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
            lin_cnt[name] = lin_cnt.get(name, 0) + int(x2.shape[0])
        return hook

    for name, mod in linears:
        hooks.append(mod.register_forward_pre_hook(make_lin_hook(name)))

    # Fused MoE experts (e.g., OLMoE, Gemma-4): capture per-expert input & post-act RMS!
    exp_gu_ss_dev: dict[str, torch.Tensor] = {}
    exp_dn_ss_dev: dict[str, torch.Tensor] = {}
    exp_gu_ss: dict[str, torch.Tensor] = {}
    exp_gu_cnt: dict[str, torch.Tensor] = {}
    exp_dn_ss: dict[str, torch.Tensor] = {}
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
                    gu_acc[e] += xs.to(torch.float32).square().sum(dim=0)
                    g, u = F.linear(xs, m_self.gate_up_proj[e]).chunk(2, dim=-1)
                    act = (m_self.act_fn(g) * u).to(torch.float32)
                    dn_acc[e] += act.square().sum(dim=0)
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
            # Flush per-sequence device float32 accumulators into CPU float64
            for name, t_dev in lin_ss_dev.items():
                t_cpu = t_dev.cpu().to(torch.float64)
                if name not in lin_ss:
                    lin_ss[name] = t_cpu
                else:
                    lin_ss[name] += t_cpu
                t_dev.zero_()
            for name in exp_gu_ss_dev:
                exp_gu_ss[name] += exp_gu_ss_dev[name].cpu().to(torch.float64)
                exp_gu_ss_dev[name].zero_()
                exp_dn_ss[name] += exp_dn_ss_dev[name].cpu().to(torch.float64)
                exp_dn_ss_dev[name].zero_()
            if (i + 1) == n_avail or ((i + 1) % 16 == 0):
                print(f"    [calib] {i + 1}/{n_avail} seqs ({time.time() - t0:.1f}s)", flush=True)

    for h in hooks:
        h.remove()
    lin_ss_dev.clear()
    exp_gu_ss_dev.clear()
    exp_dn_ss_dev.clear()

    rms_map: dict[str, np.ndarray] = {}
    cvs = []
    max_ratios = []
    for name, _ in linears:
        if name in lin_ss and lin_cnt.get(name, 0) >= 16:
            rms = torch.sqrt((lin_ss[name] / float(lin_cnt[name])).clamp(min=0.0)).to(torch.float32).cpu().numpy()
            rms_map[name] = rms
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
        for e in range(n_exp):
            cg = int(exp_gu_cnt[name][e].item())
            if cg >= 32:
                rg = torch.sqrt((exp_gu_ss[name][e] / float(cg)).clamp(min=0.0)).to(torch.float32).cpu().numpy()
            else:
                rg = gu_shared
            cd = int(exp_dn_cnt[name][e].item())
            if cd >= 32:
                rd = torch.sqrt((exp_dn_ss[name][e] / float(cd)).clamp(min=0.0)).to(torch.float32).cpu().numpy()
            else:
                rd = dn_shared
            rms_map[f"{name}.gate_up_proj.{e}"] = rg
            rms_map[f"{name}.down_proj.{e}"] = rd

    meta = {
        "source": "wikitext-2-raw-v1/train.txt",
        "n_seqs": n_avail,
        "seq_len": seq_len,
        "total_tokens": n_avail * seq_len,
        "n_recorded_tensors": len(rms_map),
        "median_cv_d2": round(float(np.median(cvs)), 3) if cvs else 0.0,
        "max_cv_d2": round(float(np.max(cvs)), 3) if cvs else 0.0,
        "max_channel_over_rms": round(float(np.max(max_ratios)), 2) if max_ratios else 0.0,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return rms_map, meta


# ============================================================================
# Model Quantization & W4A4 Hook Application
# ============================================================================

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
    ):
        self.model = model
        self.linears = linears
        self.fused_experts = fused_experts
        self.store = store
        self.euq = euq
        self.w4a4_ctx = w4a4_ctx
        self.device = device
        self.threads = threads
        self.active_hooks = []
        self.orig_expert_forwards: dict[str, object] = {}

    def clear_hooks(self):
        for h in self.active_hooks:
            h.remove()
        self.active_hooks.clear()
        for name, mod in self.fused_experts:
            if name in self.orig_expert_forwards:
                mod.forward = self.orig_expert_forwards[name]
        self.orig_expert_forwards.clear()

    def apply_method(self, method: str, rms_map: dict[str, np.ndarray]) -> dict:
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
                "weighted_output_sqnr_db": 99.0,
                "unweighted_weight_sqnr_db": 99.0,
                "mean_alpha": 0.0,
                "effective_bpw_quant": 16.0,
            }

        codec = spec["codec"]
        moe_codec = spec.get("moe_codec", codec)
        is_w4a4 = spec["w4a4"]
        hblk = spec["hblk"]
        use_calib = spec["use_calib"]
        act_mode = spec.get("w4a4_act_mode", "rtn")

        tot_params = 0
        tot_bits = 0.0
        w_sqnr_num = 0.0
        u_sqnr_num = 0.0
        alpha_sum = 0.0
        n_mats = 0

        # 1. Quantize nn.Linear projections
        for name, mod in self.linears:
            w_f32 = self.store.load_f32(name)
            rms = rms_map.get(name) if use_calib else None
            w_out, s_out, res = self.euq.batch_quant_dequant(
                w_f32, rms, codec,
                hadamard_blk=hblk,
                w4a4_mode=1 if is_w4a4 else 0,
                return_rotated=1 if is_w4a4 else 0,
                cd_iters=2 if use_calib else 0,
                u_ridge=0.05,
                n_threads=self.threads,
            )
            w_gpu = torch.from_numpy(w_out).to(device=self.device, dtype=torch.bfloat16)
            with torch.no_grad():
                if mod.weight.shape != w_gpu.shape:
                    mod.weight = nn.Parameter(w_gpu, requires_grad=False)
                else:
                    mod.weight.data.copy_(w_gpu)

            if is_w4a4:
                s_inv = (
                    (1.0 / torch.from_numpy(s_out).to(device=self.device, dtype=torch.float32))
                    if codec == EUQ_BATCH_EUQ_NVFP4_PLUS else None
                )
                use_h16 = (hblk == 16)
                ctx = self.w4a4_ctx

                def make_w4a4_hook(_act_mode=act_mode, _s_inv=s_inv, _use_h16=use_h16):
                    def pre_hook(_m, inputs):
                        xq = ctx.quantize_act(inputs[0], _act_mode, s_inv=_s_inv, use_h16=_use_h16)
                        return (xq,) + inputs[1:]
                    return pre_hook

                self.active_hooks.append(mod.register_forward_pre_hook(make_w4a4_hook()))

            np_mat = w_f32.size
            tot_params += np_mat
            tot_bits += np_mat * float(res.effective_bpw)
            w_sqnr_num += np_mat * float(res.weighted_sqnr_db)
            u_sqnr_num += np_mat * float(res.unweighted_sqnr_db)
            alpha_sum += float(res.chosen_alpha)
            n_mats += 1

        # 2. Quantize fused 3D MoE experts in parallel across all E experts (OLMoE / Gemma-4)
        for name, mod in self.fused_experts:
            n_exp = int(mod.num_experts)

            # gate_up_proj [E, N_gu, K_gu]
            w_gu_all = self.store.load_f32(f"{name}.gate_up_proj")
            e_n_gu, e_k_gu = w_gu_all.shape[1], w_gu_all.shape[2]
            rms_gu_3d = None
            if use_calib and f"{name}.gate_up_proj.0" in rms_map:
                rms_gu_3d = np.stack([rms_map[f"{name}.gate_up_proj.{e}"] for e in range(n_exp)], axis=0)
            gu_q, s_gu_all, res_gu = self.euq.batch_quant_dequant_3d(
                w_gu_all, rms_gu_3d, moe_codec,
                hadamard_blk=hblk, w4a4_mode=1 if is_w4a4 else 0,
                return_rotated=1 if is_w4a4 else 0,
                cd_iters=2 if use_calib else 0, u_ridge=0.05, n_threads=self.threads,
            )
            del w_gu_all, rms_gu_3d
            np_m = e_n_gu * e_k_gu
            for e in range(n_exp):
                tot_params += np_m
                tot_bits += np_m * float(res_gu[e].effective_bpw)
                w_sqnr_num += np_m * float(res_gu[e].weighted_sqnr_db)
                u_sqnr_num += np_m * float(res_gu[e].unweighted_sqnr_db)
                alpha_sum += float(res_gu[e].chosen_alpha)
                n_mats += 1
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
            if use_calib and f"{name}.down_proj.0" in rms_map:
                rms_dn_3d = np.stack([rms_map[f"{name}.down_proj.{e}"] for e in range(n_exp)], axis=0)
            dn_q, s_dn_all, res_dn = self.euq.batch_quant_dequant_3d(
                w_dn_all, rms_dn_3d, moe_codec,
                hadamard_blk=hblk, w4a4_mode=1 if is_w4a4 else 0,
                return_rotated=1 if is_w4a4 else 0,
                cd_iters=2 if use_calib else 0, u_ridge=0.05, n_threads=self.threads,
            )
            del w_dn_all, rms_dn_3d
            np_m2 = e_n_dn * e_k_dn
            for e in range(n_exp):
                tot_params += np_m2
                tot_bits += np_m2 * float(res_dn[e].effective_bpw)
                w_sqnr_num += np_m2 * float(res_dn[e].weighted_sqnr_db)
                u_sqnr_num += np_m2 * float(res_dn[e].unweighted_sqnr_db)
                alpha_sum += float(res_dn[e].chosen_alpha)
                n_mats += 1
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
                self.orig_expert_forwards[name] = mod.forward
                s_inv_gu = (
                    (1.0 / torch.from_numpy(s_gu_all).to(device=self.device, dtype=torch.float32))
                    if codec == EUQ_BATCH_EUQ_NVFP4_PLUS else None
                )
                s_inv_dn = (
                    (1.0 / torch.from_numpy(s_dn_all).to(device=self.device, dtype=torch.float32))
                    if codec == EUQ_BATCH_EUQ_NVFP4_PLUS else None
                )
                use_h16 = (hblk == 16)
                ctx = self.w4a4_ctx

                def make_exp_forward(m_ref=mod, _act_mode=act_mode, _sgu=s_inv_gu, _sdn=s_inv_dn, _h16=use_h16):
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
                            cur_q = ctx.quantize_act(cur, _act_mode, s_inv=(_sgu[e] if _sgu is not None else None), use_h16=_h16)
                            gate, up = F.linear(cur_q, m_ref.gate_up_proj[e]).chunk(2, dim=-1)
                            act = m_ref.act_fn(gate) * up
                            act_q = ctx.quantize_act(act, _act_mode, s_inv=(_sdn[e] if _sdn is not None else None), use_h16=_h16)
                            out = F.linear(act_q, m_ref.down_proj[e])
                            out = out * top_k_weights[token_idx, top_k_pos, None]
                            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
                        return final_hidden_states
                    return w4a4_forward

                mod.forward = make_exp_forward()

        return {
            "quant_elapsed_s": round(time.time() - t0, 2),
            "n_quant_matrices": n_mats,
            "weighted_output_sqnr_db": round(w_sqnr_num / max(1, tot_params), 3),
            "unweighted_weight_sqnr_db": round(u_sqnr_num / max(1, tot_params), 3),
            "mean_alpha": round(alpha_sum / max(1, n_mats), 3),
            "effective_bpw_quant": round(tot_bits / max(1, tot_params), 4),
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


def check_prompt_quality(pid: str, text: str) -> tuple[bool, str]:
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
        has_108 = "108" in nums
        has_steps = (("60" in nums) or ("100" in nums)) and ("144" in nums) and ("36" in nums)
        ok = has_108 and has_steps
        return ok, f"ans_108={has_108} steps={has_steps}"

    if pid == "p5_code_merge_intervals":
        has_def = "def merge_intervals" in text
        has_sort = "sort" in low
        has_time = any(w in low for w in ("n log n", "nlogn", "n\\log n", "n log(n)"))
        code_ok = False
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
        if m:
            try:
                ast.parse(m.group(1))
                code_ok = True
            except SyntaxError:
                code_ok = False
        elif has_def:
            lines = text.splitlines()
            st = next((i for i, ln in enumerate(lines) if "def merge_intervals" in ln), None)
            if st is not None:
                blk = [lines[st]]
                for ln in lines[st + 1 :]:
                    if ln.strip() == "" or ln.startswith((" ", "\t")):
                        blk.append(ln)
                    else:
                        break
                try:
                    ast.parse("\n".join(blk))
                    code_ok = True
                except SyntaxError:
                    code_ok = False
        ok = has_def and has_sort and code_ok and has_time
        return ok, f"def={has_def} sort={has_sort} ast_ok={code_ok} O_nlogn={has_time}"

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
) -> dict:
    """Evaluates standard WikiText-2 test perplexity over fixed-length chunks."""
    n_total = len(test_ids)
    starts = list(range(0, max(0, n_total - seq_len + 1), stride))
    n_full_chunks = len(starts)
    if max_chunks > 0 and max_chunks < n_full_chunks:
        starts = starts[:max_chunks]
    n_chunks = len(starts)
    pref = list(prefix_ids) if prefix_ids else []
    pref_len = len(pref)
    total_nll = 0.0
    total_pred_tokens = 0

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
            # When stride < seq_len, score only the newly exposed tail `stride` tokens
            if stride < seq_len and b0 > 0:
                keep = min(stride, seq_len - 1)
                logits = logits[:, -keep:, :]
                targets = targets[:, -keep:]
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_pred_tokens += int(targets.numel())
            done_c = min(b0 + batch_size, n_chunks)
            if n_chunks >= 64 and (done_c == n_chunks or (done_c % 64) < batch_size):
                el = time.time() - t0
                print(
                    f"    [ppl] {done_c}/{n_chunks} chunks ({total_pred_tokens} toks, "
                    f"{el:.1f}s, {total_pred_tokens/max(1e-6, el):.0f} tok/s)",
                    flush=True,
                )

    avg_nll = total_nll / max(1, total_pred_tokens)
    ppl = math.exp(min(avg_nll, 80.0))
    return {
        "ppl": round(ppl, 4),
        "avg_nll": round(avg_nll, 6),
        "n_eval_tokens": total_pred_tokens,
        "full_test_tokens": n_total,
        "n_chunks": n_chunks,
        "n_full_chunks": n_full_chunks,
        "seq_len": seq_len,
        "stride": stride,
        "prefix_len": pref_len,
        "elapsed_s": round(time.time() - t0, 2),
    }


def eval_prose_and_kl(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    max_new_tokens: int,
    bf16_ref: dict | None,
) -> tuple[list[dict], dict, dict | None]:
    """Runs greedy prose generation on 5 prompts + teacher-forced KL vs BF16."""
    prose_entries = []
    new_ref = {"trajectories": {}, "ref_logprobs": {}, "ref_probs": {}, "ref_top1": {}, "ref_logits_norm": {}} if bf16_ref is None else None

    if new_ref is not None:
        new_ref["gen_ids"] = {}

    kl_vals = []
    top1_hits = 0
    top1_total = 0
    cos_vals = []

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
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        fffd = text.count("\ufffd")
        ctrl = sum(1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
        is_loop, max_4, top_4 = detect_repetition_loop(text)
        task_ok, task_note = check_prompt_quality(pid, text)
        n_words = len(text.split())
        coherent = (fffd == 0) and (ctrl == 0) and (not is_loop) and (n_words >= 20)

        # Teacher-forced logit audit over prompt + BF16 trajectory (32 positions per prompt -> 160 total)
        if bf16_ref is None:
            traj_ids = gen[0, : prompt_len + min(32, len(gen_ids))].unsqueeze(0)
            eval_pos = min(32, traj_ids.shape[1] - 1)
            with torch.inference_mode():
                logits = model(input_ids=traj_ids, use_cache=False).logits[0, -eval_pos:, :].to(torch.float32)
            lsm = F.log_softmax(logits, dim=-1)
            probs = lsm.exp()
            new_ref["trajectories"][pid] = traj_ids.cpu()
            new_ref["ref_logprobs"][pid] = lsm.cpu()
            new_ref["ref_probs"][pid] = probs.cpu()
            new_ref["ref_top1"][pid] = logits.argmax(dim=-1).cpu()
            new_ref["ref_logits_norm"][pid] = F.normalize(logits, dim=-1).cpu()
            new_ref["gen_ids"][pid] = list(gen_ids)
            top1_hits += eval_pos
            top1_total += eval_pos
            kl_vals.extend([0.0] * eval_pos)
            cos_vals.extend([1.0] * eval_pos)
            tok_match_pct = 100.0
            ref_gen_ids = gen_ids
        else:
            traj_ids = bf16_ref["trajectories"][pid].to(device)
            eval_pos = int(bf16_ref["ref_top1"][pid].shape[0])
            with torch.inference_mode():
                logits = model(input_ids=traj_ids, use_cache=False).logits[0, -eval_pos:, :].to(torch.float32)
            q_lsm = F.log_softmax(logits, dim=-1)
            p_probs = bf16_ref["ref_probs"][pid].to(device)
            p_lsm = bf16_ref["ref_logprobs"][pid].to(device)
            kl_per_pos = (p_probs * (p_lsm - q_lsm)).sum(dim=-1).clamp(min=0.0)
            kl_vals.extend(kl_per_pos.cpu().tolist())
            pred_top1 = logits.argmax(dim=-1).cpu()
            ref_top1 = bf16_ref["ref_top1"][pid]
            top1_hits += int((pred_top1 == ref_top1).sum().item())
            top1_total += eval_pos
            q_norm = F.normalize(logits, dim=-1).cpu()
            cos_pos = (q_norm * bf16_ref["ref_logits_norm"][pid]).sum(dim=-1).tolist()
            cos_vals.extend(cos_pos)
            ref_gen_ids = bf16_ref["gen_ids"][pid]
            m_len = max(len(gen_ids), len(ref_gen_ids), 1)
            matches = sum(1 for a, b in zip(gen_ids, ref_gen_ids) if a == b)
            tok_match_pct = round(100.0 * matches / m_len, 2)

        prose_entries.append({
            "prompt_id": pid,
            "user_prompt": user_prompt,
            "n_gen_tokens": len(gen_ids),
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
        "mean_kl": round(float(kl_arr.mean()), 5) if kl_arr.size else 0.0,
        "p99_kl": round(float(np.percentile(kl_arr, 99)), 5) if kl_arr.size else 0.0,
        "top1_acc_pct": round(100.0 * top1_hits / max(1, top1_total), 2),
        "top1_hits": top1_hits,
        "logit_cos": round(float(np.mean(cos_vals)), 6) if cos_vals else 1.0,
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


def main():
    ap = argparse.ArgumentParser(description="Multi-model raw-BF16 head-to-head benchmark for eureka-quant")
    ap.add_argument("--model", required=True, help="Local path or HuggingFace model ID (raw BF16)")
    ap.add_argument("--label", required=True, help="Human-readable model label for reports")
    ap.add_argument("--wikitext-dir", required=True, help="Directory with wikitext-2-raw-v1 train.txt & test.txt")
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    ap.add_argument("--lib", default=None, help="Path to compiled libeuq_imix.so (auto-built if omitted)")
    ap.add_argument("--scratch-dir", default=None, help="Temporary scratch dir for pristine BF16 weight cache")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS), help="Comma-separated methods to run")
    ap.add_argument("--calib-seqs", type=int, default=64, help="Calibration sequences from train.txt (default: 64)")
    ap.add_argument("--calib-seq-len", type=int, default=512, help="Calibration sequence length (default: 512)")
    ap.add_argument("--ppl-seq-len", type=int, default=512, help="WikiText-2 test chunk length (default: 512)")
    ap.add_argument("--ppl-stride", type=int, default=512, help="WikiText-2 test stride (default: 512)")
    ap.add_argument("--ppl-batch-size", type=int, default=2, help="WikiText-2 test batch size (default: 2)")
    ap.add_argument("--ppl-max-chunks", type=int, default=0, help="Max WikiText-2 test chunks (0 = full test split)")
    ap.add_argument("--ppl-prefix", default="", help="Optional framing prefix prepended to chunks (not scored; e.g. Gemma-4 chat header)")
    ap.add_argument("--max-new-tokens", type=int, default=192, help="Greedy prose generation length (default: 192)")
    ap.add_argument("--threads", type=int, default=16, help="OpenMP/pthread threads for libeuq_imix (default: 16)")
    ap.add_argument("--device", default="cuda:0", help="PyTorch device (default: cuda:0)")
    ap.add_argument("--skip-self-test", action="store_true", help="Skip startup W4A4 identity/oracle self-tests")
    ap.add_argument("--append-to", default=None, help="Existing JSON receipt to merge new methods into (reuses BF16 PPL)")
    ap.add_argument("--save-imatrix", default=None, help="Optional .npz path to save calibrated imatrix")
    ap.add_argument("--load-imatrix", default=None, help="Optional .npz path to load pre-calibrated imatrix")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in METHOD_SPECS:
            raise SystemExit(f"Unknown method '{m}'. Valid: {list(METHOD_SPECS.keys())}")
    if "bf16" not in methods:
        methods = ["bf16"] + methods

    device = torch.device(args.device)
    lib_path = resolve_or_build_lib(args.lib)
    euq = EuqLib(lib_path)

    print(f"[bench] Model={args.label} | device={device} | lib={lib_path} | methods={len(methods)}", flush=True)
    self_test_res = None
    if not args.skip_self_test:
        self_test_res = run_w4a4_self_test(euq, device)
        print(
            f"[self-test PASS] identity_max_err={self_test_res['identity_zero_quant_max_abs_err']:.2e} | "
            f"W4A4 GPU-vs-C11={self_test_res['w4a4_gpu_vs_c11_oracle']}",
            flush=True,
        )

    train_txt = os.path.join(args.wikitext_dir, "train.txt")
    test_txt = os.path.join(args.wikitext_dir, "test.txt")
    if not os.path.isfile(train_txt) or not os.path.isfile(test_txt):
        raise SystemExit(f"Missing train.txt or test.txt in {args.wikitext_dir}")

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
    print(f"[bench] Loaded {model_cls.__name__} in {time.time() - t_load0:.1f}s", flush=True)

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

        # Collect or load disjoint calibration imatrix on WikiText-2 train
        if args.load_imatrix and os.path.isfile(args.load_imatrix):
            npz = np.load(args.load_imatrix, allow_pickle=False)
            rms_map = {k: npz[k].astype(np.float32) for k in npz.files if k != "__meta_json__"}
            calib_meta = json.loads(str(npz["__meta_json__"].item())) if "__meta_json__" in npz.files else {
                "source": os.path.basename(args.load_imatrix), "n_recorded_tensors": len(rms_map)
            }
            print(f"[bench] Loaded cached imatrix ({len(rms_map)} tensors) from {args.load_imatrix}", flush=True)
        else:
            rms_map, calib_meta = collect_imatrix(
                model, tokenizer, train_txt, linears, fused_experts, device,
                n_seqs=args.calib_seqs, seq_len=args.calib_seq_len, prefix_ids=prefix_ids,
            )
            print(f"[bench] Calibration imatrix done: {calib_meta}", flush=True)
            if args.save_imatrix:
                os.makedirs(os.path.dirname(os.path.abspath(args.save_imatrix)), exist_ok=True)
                np.savez(args.save_imatrix, **rms_map, __meta_json__=np.array(json.dumps(calib_meta)))
                print(f"[bench] Saved calibration imatrix -> {args.save_imatrix}", flush=True)

        w4a4_ctx = GpuW4A4Context(euq, device)
        controller = ModelQuantController(
            model, linears, fused_experts, store, euq, w4a4_ctx, device, threads=args.threads
        )

        bf16_ref = None
        bf16_ppl = None
        results_by_method = {}
        existing_bf16_entry = None
        if args.append_to and os.path.isfile(args.append_to):
            with open(args.append_to, "r", encoding="utf-8") as f:
                existing_payload = json.load(f)
            results_by_method = dict(existing_payload.get("results", {}))
            if "bf16" in results_by_method:
                existing_bf16_entry = results_by_method["bf16"]
                bf16_ppl = float(existing_bf16_entry["wikitext2_test"]["ppl"])
            if "calibration" in existing_payload and not args.load_imatrix:
                calib_meta = existing_payload["calibration"]
            print(
                f"[bench] Append mode: loaded {len(results_by_method)} prior methods from {args.append_to} "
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
                print(f"\n--- Building BF16 logit reference (reusing cached BF16 PPL={bf16_ppl:.4f}) ---", flush=True)
                _, _, new_ref = eval_prose_and_kl(
                    model, tokenizer, device, max_new_tokens=args.max_new_tokens, bf16_ref=None
                )
                bf16_ref = new_ref
                continue
            print(f"\n--- Running [{args.label}] method={method} ({METHOD_SPECS[method]['display']}) ---", flush=True)
            q_stats = controller.apply_method(method, rms_map)
            empty_device_cache(device)

            ppl_res = eval_wikitext2_ppl(
                model, test_ids, device,
                seq_len=args.ppl_seq_len, stride=args.ppl_stride,
                batch_size=args.ppl_batch_size, max_chunks=args.ppl_max_chunks,
                prefix_ids=prefix_ids,
            )
            prose_list, logit_res, new_ref = eval_prose_and_kl(
                model, tokenizer, device, max_new_tokens=args.max_new_tokens, bf16_ref=bf16_ref
            )
            if bf16_ref is None:
                bf16_ref = new_ref
                bf16_ppl = ppl_res["ppl"]

            eff_bpw_q = float(q_stats["effective_bpw_quant"])
            q_bytes = quant_params * (eff_bpw_q / 8.0)
            tot_bytes = q_bytes + bf16_exempt_bytes
            eff_bpw_all = (tot_bytes * 8.0) / max(1, total_model_params)

            n_coh = sum(1 for p in prose_list if p["coherent"])
            n_task = sum(1 for p in prose_list if p["task_pass"])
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
                f"  [{method:20s}] PPL={ppl_res['ppl']:.4f} (dPPL={entry['wikitext2_test']['delta_ppl_vs_bf16']:+.4f}) | "
                f"KL={logit_res['mean_kl']:.5f} Top1={logit_res['top1_acc_pct']:.2f}% | "
                f"wSQNR={q_stats['weighted_output_sqnr_db']:.2f}dB alpha={q_stats['mean_alpha']:.2f} | "
                f"bpw={eff_bpw_q:.2f} ({entry['memory']['total_model_gib']:.2f}GiB) | "
                f"prose={n_coh}/5 coh, {n_task}/5 task, loops={n_loops} | "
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
                "self_test": self_test_res,
                "calibration": calib_meta,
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
