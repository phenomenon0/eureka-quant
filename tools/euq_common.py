#!/usr/bin/env python3
"""Shared C11 `libeuq_imix` ctypes bindings, cross-platform library/model
resolvers, and unified activation calibration (`collect_imatrix`) shared by
`tools/euq_convert.py` and `tools/bench_bf16_models.py`.

Single source of truth for the C11 FFI ABI (`include/euq_imix.h` +
`include/euq_llm.h`) and calibration statistics so exporter and benchmark
cannot drift.
"""

from __future__ import annotations

import ctypes
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import euq_graph


# ============================================================================
# C11 Constants (1:1 with include/euq_cartridge.h, euq_llm.h, euq_imix.h)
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

EUQ_FMT_Q3H = 21
EUQ_FMT_NF4_PRMT = 22
EUQ_CB_LM4 = 2
EUQ_CB_LM3 = 5
EUQ_TFLAG_HADAMARD = 1 << 0
EUQ_TFLAG_WARP_SWIZZLE = 1 << 1
EUQ_TFLAG_SPLIT_PLANE = 1 << 9
EUQ_LLM_RHT_SEED = 0x51A7F00D


# ============================================================================
# C11 Struct Layouts (verified by tests/test_euq_python_audit.py against C11)
# ============================================================================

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


# ============================================================================
# Unified C11 `libeuq_imix` Wrapper
# ============================================================================

class EuqLib:
    """Single ctypes binding for `libeuq_imix.{so,dylib,dll}` used by both
    `tools/euq_convert.py` and `tools/bench_bf16_models.py`."""

    def __init__(self, lib_path: str):
        self.path = lib_path
        lib = ctypes.CDLL(lib_path)
        self.lib = lib

        lib.euq_imix_set_num_threads.argtypes = [ctypes.c_int]
        lib.euq_imix_set_num_threads.restype = None

        lib.euq_imix_get_num_threads.argtypes = []
        lib.euq_imix_get_num_threads.restype = ctypes.c_int

        lib.euq_e4m3fn_u_to_f32.argtypes = [ctypes.c_uint8]
        lib.euq_e4m3fn_u_to_f32.restype = ctypes.c_float

        lib.euq_f32_to_e4m3fn_u.argtypes = [ctypes.c_float]
        lib.euq_f32_to_e4m3fn_u.restype = ctypes.c_uint8

        lib.euq_imix_fill_rht_signs.argtypes = [
            ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
        ]
        lib.euq_imix_fill_rht_signs.restype = ctypes.c_int

        lib.euq_imix_fill_wht_matrix.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
        ]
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

        lib.euq_imix_batch_quant_dequant_3d.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(EuqBatchOpts),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(EuqBatchResult),
        ]
        lib.euq_imix_batch_quant_dequant_3d.restype = ctypes.c_int

        lib.euq_nvfp4_opts_default.argtypes = [ctypes.c_int, ctypes.POINTER(EuqNvfp4Opts)]
        lib.euq_nvfp4_opts_default.restype = None

        lib.euq_nvfp4_quantize.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(EuqNvfp4Opts),
            ctypes.POINTER(EuqNvfp4Matrix),
        ]
        lib.euq_nvfp4_quantize.restype = ctypes.c_int

        lib.euq_nvfp4_dequant.argtypes = [
            ctypes.POINTER(EuqNvfp4Matrix), ctypes.POINTER(ctypes.c_float),
        ]
        lib.euq_nvfp4_dequant.restype = ctypes.c_int

        lib.euq_nvfp4_matmul_w4a4.argtypes = [
            ctypes.POINTER(EuqNvfp4Matrix), ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
        ]
        lib.euq_nvfp4_matmul_w4a4.restype = ctypes.c_int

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
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p,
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

        self.e4m3_lut = np.array(
            [float(lib.euq_e4m3fn_u_to_f32(b)) for b in range(127)], dtype=np.float32
        )

    def set_num_threads(self, n_threads: int) -> None:
        self.lib.euq_imix_set_num_threads(ctypes.c_int(int(n_threads)))

    def get_num_threads(self) -> int:
        return int(self.lib.euq_imix_get_num_threads())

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
        n_threads: int | None = None,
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
        prev_nt = self.get_num_threads() if n_threads is not None else None
        if n_threads is not None:
            self.set_num_threads(int(n_threads))
        try:
            rc = self.lib.euq_nvfp4_quantize(
                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint64(n),
                ctypes.c_uint64(k_pad),
                rms_ptr,
                ctypes.byref(opts),
                ctypes.byref(mat),
            )
        finally:
            if prev_nt is not None:
                self.set_num_threads(prev_nt)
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
        n_threads: int | None = None,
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
        prev_nt = self.get_num_threads() if n_threads is not None else None
        if n_threads is not None:
            self.set_num_threads(int(n_threads))
        try:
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
        finally:
            if prev_nt is not None:
                self.set_num_threads(prev_nt)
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
# Shared Platform, Model-Dir, and Memory Helpers
# ============================================================================

def shared_lib_ext() -> str:
    if sys.platform == "win32":
        return "dll"
    if sys.platform == "darwin":
        return "dylib"
    return "so"


def resolve_or_build_lib(lib_arg: str | None, out_subdir: str = "euq-lib") -> str:
    """Returns `lib_arg` if it exists, else builds `libeuq_imix.{so,dylib,dll}`
    into a scratch directory outside the repo."""
    if lib_arg and os.path.isfile(lib_arg):
        return lib_arg
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(tempfile.gettempdir()) / out_subdir
    lib_path = out_dir / f"libeuq_imix.{shared_lib_ext()}"
    subprocess.run(
        ["make", "-C", str(repo_root), f"OUT={out_dir}", "lib-imix"],
        check=True,
    )
    return str(lib_path)


def resolve_model_dir_for_loading(model_arg: str) -> tuple[str, str | None]:
    """If a local directory has sharded `model-00001-of-*.safetensors` without an
    index JSON, creates a zero-copy symlink directory in temp storage with a
    synthesized `model.safetensors.index.json`."""
    if not os.path.isdir(model_arg):
        return model_arg, None
    if (
        os.path.isfile(os.path.join(model_arg, "model.safetensors"))
        or os.path.isfile(os.path.join(model_arg, "model.safetensors.index.json"))
        or os.path.isfile(os.path.join(model_arg, "pytorch_model.bin"))
    ):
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


def available_host_ram_gib() -> float:
    """Returns currently available host RAM in GiB (Linux /proc/meminfo, macOS/POSIX fallback)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    try:
        import psutil  # type: ignore
        return float(psutil.virtual_memory().available) / float(1 << 30)
    except Exception:
        pass
    try:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / float(1 << 30)
    except Exception:
        return 16.0


def empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def normalize_moe_routing_args(
    arg1: torch.Tensor, arg2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalizes `(top_k_index, top_k_weights)` across Transformers 4.x/5.x MoE
    variants where some architectures pass `(top_k_weights, top_k_index)` in
    reversed order or pass int32 indices to `F.one_hot`."""
    if arg1.is_floating_point() and not arg2.is_floating_point():
        top_k_index, top_k_weights = arg2, arg1
    else:
        top_k_index, top_k_weights = arg1, arg2
    return top_k_index.long(), top_k_weights


# ============================================================================
# Unified Activation Calibration (`imatrix`) Collector
# ============================================================================

def collect_imatrix(
    model: nn.Module,
    tokenizer,
    txt_path: str,
    linears: list,
    fused_experts: list,
    device: torch.device,
    *,
    n_seqs: int = 64,
    seq_len: int = 512,
    prefix_ids: list[int] | None = None,
    source_label: str | None = None,
    collect_amax: bool = True,
    collect_camax: bool = False,
    min_seqs: int = 1,
    log_progress: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, np.ndarray], dict]:
    """Collects per-channel RMS `sqrt(E[x_j^2])`, optional scalar layer amax
    `max |x|`, and optional per-channel `max_t |x_{t,j}|` (for exact folded
    W4A4 `input_global_scale` without a second forward pass).

    Always removes registered forward pre-hooks in a `finally` block and copies
    CPU numpy arrays before zeroing device buffers (preventing zero-copy aliasing).
    """
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    char_budget = max(n_seqs * seq_len * 8, 512_000)
    ids = tokenizer.encode(text[:char_budget], add_special_tokens=False)
    while len(ids) < n_seqs * seq_len and char_budget < len(text):
        char_budget = min(len(text), char_budget * 2)
        ids = tokenizer.encode(text[:char_budget], add_special_tokens=False)
    n_avail = min(n_seqs, len(ids) // seq_len)
    if n_avail < min_seqs:
        raise RuntimeError(
            f"Insufficient calibration tokens in {txt_path}: got {len(ids)}, need >= {min_seqs * seq_len}"
        )

    need_scalar_amax = bool(collect_amax)
    need_chan_amax = bool(collect_camax)

    lin_ss_dev: dict[str, torch.Tensor] = {}
    lin_amax_dev: dict[str, torch.Tensor] = {}
    lin_camax_dev: dict[str, torch.Tensor] = {}
    lin_ss: dict[str, torch.Tensor] = {}
    lin_amax: dict[str, float] = {}
    lin_camax: dict[str, np.ndarray] = {}
    lin_cnt: dict[str, int] = {}
    hooks = []

    def make_lin_hook(name: str):
        def hook(_mod, inputs):
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            x2 = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
            ss = x2.square().sum(dim=0)
            lin_ss_dev[name] = ss if name not in lin_ss_dev else (lin_ss_dev[name] + ss)
            if need_chan_amax:
                cm = x2.abs().amax(dim=0)
                lin_camax_dev[name] = cm if name not in lin_camax_dev else torch.maximum(lin_camax_dev[name], cm)
            elif need_scalar_amax:
                am = x2.abs().max()
                lin_amax_dev[name] = am if name not in lin_amax_dev else torch.maximum(lin_amax_dev[name], am)
            lin_cnt[name] = lin_cnt.get(name, 0) + int(x2.shape[0])
        return hook

    exp_gu_ss_dev: dict[str, torch.Tensor] = {}
    exp_dn_ss_dev: dict[str, torch.Tensor] = {}
    exp_gu_amax_dev: dict[str, torch.Tensor] = {}
    exp_dn_amax_dev: dict[str, torch.Tensor] = {}
    exp_gu_camax_dev: dict[str, torch.Tensor] = {}
    exp_dn_camax_dev: dict[str, torch.Tensor] = {}
    exp_gu_ss: dict[str, torch.Tensor] = {}
    exp_dn_ss: dict[str, torch.Tensor] = {}
    exp_gu_amax: dict[str, np.ndarray] = {}
    exp_dn_amax: dict[str, np.ndarray] = {}
    exp_gu_camax: dict[str, np.ndarray] = {}
    exp_dn_camax: dict[str, np.ndarray] = {}
    exp_cnt: dict[str, torch.Tensor] = {}

    def _iter_hf_hooks(hook):
        if hook is None:
            return
        sub = getattr(hook, "hooks", None)
        if sub is not None:
            for h in sub:
                yield from _iter_hf_hooks(h)
        else:
            yield hook

    def _resolve_offloaded_param(mod_name: str, mod_obj: nn.Module, param_name: str) -> torch.Tensor:
        t = getattr(mod_obj, param_name)
        if t.device.type != "meta":
            return t
        parts = mod_name.split(".") if mod_name else []
        for depth in range(len(parts), -1, -1):
            prefix = ".".join(parts[:depth])
            rel = ".".join(parts[depth:] + [param_name]) if depth < len(parts) else param_name
            try:
                anc = model if not prefix else model.get_submodule(prefix)
            except Exception:
                continue
            for h in _iter_hf_hooks(getattr(anc, "_hf_hook", None)):
                wm = getattr(h, "weights_map", None)
                if wm is not None and rel in wm:
                    val = wm[rel]
                    if isinstance(val, torch.Tensor) and val.device.type != "meta":
                        return val
        raise RuntimeError(
            f"Parameter '{mod_name}.{param_name}' is on meta device and could not be "
            f"resolved from Accelerate weights_map during calibration."
        )

    def make_exp_hook(name: str, mod: nn.Module):
        n_exp = int(mod.num_experts)
        k_gu = int(mod.gate_up_proj.shape[-1])
        k_dn = int(mod.down_proj.shape[-1])
        exp_gu_ss[name] = torch.zeros((n_exp, k_gu), dtype=torch.float64)
        exp_dn_ss[name] = torch.zeros((n_exp, k_dn), dtype=torch.float64)
        exp_cnt[name] = torch.zeros(n_exp, dtype=torch.int64)
        if need_chan_amax:
            exp_gu_camax[name] = np.zeros((n_exp, k_gu), dtype=np.float32)
            exp_dn_camax[name] = np.zeros((n_exp, k_dn), dtype=np.float32)
        if need_scalar_amax:
            exp_gu_amax[name] = np.zeros((n_exp,), dtype=np.float32)
            exp_dn_amax[name] = np.zeros((n_exp,), dtype=np.float32)

        def hook(m_self, inputs):
            hidden_states = inputs[0]
            if len(inputs) >= 3:
                top_k_index, _ = normalize_moe_routing_args(inputs[1], inputs[2])
            else:
                top_k_index = inputs[1].long()
            dev_e = hidden_states.device
            if name not in exp_gu_ss_dev:
                exp_gu_ss_dev[name] = torch.zeros((n_exp, k_gu), device=dev_e, dtype=torch.float32)
                exp_dn_ss_dev[name] = torch.zeros((n_exp, k_dn), device=dev_e, dtype=torch.float32)
                if need_chan_amax:
                    exp_gu_camax_dev[name] = torch.zeros((n_exp, k_gu), device=dev_e, dtype=torch.float32)
                    exp_dn_camax_dev[name] = torch.zeros((n_exp, k_dn), device=dev_e, dtype=torch.float32)
                elif need_scalar_amax:
                    exp_gu_amax_dev[name] = torch.zeros((n_exp,), device=dev_e, dtype=torch.float32)
                    exp_dn_amax_dev[name] = torch.zeros((n_exp,), device=dev_e, dtype=torch.float32)
            with torch.no_grad():
                mask = F.one_hot(top_k_index, num_classes=n_exp + 1).permute(2, 1, 0)
                cnt = mask[:n_exp].sum(dim=(-1, -2)).cpu().to(torch.int64)
                exp_cnt[name] += cnt
                hits = (cnt > 0).nonzero(as_tuple=False).flatten().tolist()
                gu_w = _resolve_offloaded_param(name, m_self, "gate_up_proj")
                for e in hits:
                    _, tok_idx = torch.where(mask[e])
                    xs = hidden_states[tok_idx]
                    xs_f = xs.to(torch.float32)
                    exp_gu_ss_dev[name][e] += xs_f.square().sum(dim=0)
                    w_e = gu_w[e]
                    if w_e.device != xs.device or w_e.dtype != xs.dtype:
                        w_e = w_e.to(device=xs.device, dtype=xs.dtype)
                    g, u = F.linear(xs, w_e).chunk(2, dim=-1)
                    act = (m_self.act_fn(g) * u).to(torch.float32)
                    exp_dn_ss_dev[name][e] += act.square().sum(dim=0)
                    if need_chan_amax:
                        exp_gu_camax_dev[name][e] = torch.maximum(exp_gu_camax_dev[name][e], xs_f.abs().amax(dim=0))
                        exp_dn_camax_dev[name][e] = torch.maximum(exp_dn_camax_dev[name][e], act.abs().amax(dim=0))
                    elif need_scalar_amax:
                        exp_gu_amax_dev[name][e] = torch.maximum(exp_gu_amax_dev[name][e], xs_f.abs().max())
                        exp_dn_amax_dev[name][e] = torch.maximum(exp_dn_amax_dev[name][e], act.abs().max())
        return hook

    t0 = time.time()
    pref = list(prefix_ids) if prefix_ids else []
    src_label = source_label or os.path.basename(txt_path)
    try:
        for name, mod in linears:
            hooks.append(mod.register_forward_pre_hook(make_lin_hook(name)))
        for name, mod in fused_experts:
            hooks.append(mod.register_forward_pre_hook(make_exp_hook(name, mod)))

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
                if need_chan_amax:
                    for name, cm_dev in lin_camax_dev.items():
                        # .copy() prevents CPU zero-copy aliasing when cm_dev.zero_() runs!
                        cm_np = cm_dev.detach().cpu().numpy().copy()
                        lin_camax[name] = cm_np if name not in lin_camax else np.maximum(lin_camax[name], cm_np)
                        if need_scalar_amax:
                            v = float(np.max(cm_np)) if cm_np.size else 0.0
                            if v > lin_amax.get(name, 0.0):
                                lin_amax[name] = v
                        cm_dev.zero_()
                elif need_scalar_amax:
                    for name, am_dev in lin_amax_dev.items():
                        v = float(am_dev.item())
                        if v > lin_amax.get(name, 0.0):
                            lin_amax[name] = v
                        am_dev.zero_()

                for name in exp_gu_ss_dev:
                    exp_gu_ss[name] += exp_gu_ss_dev[name].detach().cpu().to(torch.float64)
                    exp_gu_ss_dev[name].zero_()
                    exp_dn_ss[name] += exp_dn_ss_dev[name].detach().cpu().to(torch.float64)
                    exp_dn_ss_dev[name].zero_()
                    if need_chan_amax:
                        gu_np = exp_gu_camax_dev[name].detach().cpu().numpy().copy()
                        dn_np = exp_dn_camax_dev[name].detach().cpu().numpy().copy()
                        exp_gu_camax[name] = np.maximum(exp_gu_camax[name], gu_np)
                        exp_dn_camax[name] = np.maximum(exp_dn_camax[name], dn_np)
                        if need_scalar_amax:
                            exp_gu_amax[name] = np.maximum(exp_gu_amax[name], gu_np.max(axis=-1))
                            exp_dn_amax[name] = np.maximum(exp_dn_amax[name], dn_np.max(axis=-1))
                        exp_gu_camax_dev[name].zero_()
                        exp_dn_camax_dev[name].zero_()
                    elif need_scalar_amax:
                        exp_gu_amax[name] = np.maximum(exp_gu_amax[name], exp_gu_amax_dev[name].detach().cpu().numpy().copy())
                        exp_dn_amax[name] = np.maximum(exp_dn_amax[name], exp_dn_amax_dev[name].detach().cpu().numpy().copy())
                        exp_gu_amax_dev[name].zero_()
                        exp_dn_amax_dev[name].zero_()

                if log_progress and ((i + 1) == n_avail or ((i + 1) % 16 == 0)):
                    print(f"    [stats:{src_label}] {i + 1}/{n_avail} seqs ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
        lin_ss_dev.clear()
        lin_amax_dev.clear()
        lin_camax_dev.clear()
        exp_gu_ss_dev.clear()
        exp_dn_ss_dev.clear()
        exp_gu_amax_dev.clear()
        exp_dn_amax_dev.clear()
        exp_gu_camax_dev.clear()
        exp_dn_camax_dev.clear()

    rms_map: dict[str, np.ndarray] = {}
    amax_map: dict[str, float] = {}
    camax_map: dict[str, np.ndarray] = {}
    cvs = []
    max_ratios = []

    for name, _ in linears:
        if name in lin_ss and lin_cnt.get(name, 0) >= euq_graph.MIN_CALIB_OBS:
            rms = torch.sqrt((lin_ss[name] / float(lin_cnt[name])).clamp(min=0.0)).to(torch.float32).numpy()
            rms_map[name] = rms
            if need_scalar_amax and name in lin_amax:
                amax_map[name] = float(lin_amax[name])
            if need_chan_amax and name in lin_camax:
                camax_map[name] = lin_camax[name].astype(np.float32)
            u = rms.astype(np.float64) ** 2
            um = float(u.mean())
            if um > 1e-24:
                cvs.append(float(np.sqrt(max(0.0, float((u * u).mean()) - um * um)) / um))
                max_ratios.append(float(rms.max() / math.sqrt(um)))

    for name, mod in fused_experts:
        n_exp = int(mod.num_experts)
        tot = max(1.0, float(exp_cnt[name].sum().item()))
        gu_sh = torch.sqrt((exp_gu_ss[name].sum(dim=0) / tot).clamp(min=0.0)).to(torch.float32).numpy()
        dn_sh = torch.sqrt((exp_dn_ss[name].sum(dim=0) / tot).clamp(min=0.0)).to(torch.float32).numpy()
        gu_am_sh = float(np.max(exp_gu_amax[name])) if (need_scalar_amax and name in exp_gu_amax) else 0.0
        dn_am_sh = float(np.max(exp_dn_amax[name])) if (need_scalar_amax and name in exp_dn_amax) else 0.0
        gu_cam_sh = np.max(exp_gu_camax[name], axis=0).astype(np.float32) if (need_chan_amax and name in exp_gu_camax) else None
        dn_cam_sh = np.max(exp_dn_camax[name], axis=0).astype(np.float32) if (need_chan_amax and name in exp_dn_camax) else None
        for e in range(n_exp):
            c = int(exp_cnt[name][e].item())
            if c >= euq_graph.MIN_FUSED_EXPERT_CALIB_OBS:
                rms_map[f"{name}.gate_up_proj.{e}"] = torch.sqrt((exp_gu_ss[name][e] / float(c)).clamp(min=0.0)).to(torch.float32).numpy()
                rms_map[f"{name}.down_proj.{e}"] = torch.sqrt((exp_dn_ss[name][e] / float(c)).clamp(min=0.0)).to(torch.float32).numpy()
                if need_scalar_amax:
                    amax_map[f"{name}.gate_up_proj.{e}"] = float(exp_gu_amax[name][e])
                    amax_map[f"{name}.down_proj.{e}"] = float(exp_dn_amax[name][e])
                if need_chan_amax:
                    camax_map[f"{name}.gate_up_proj.{e}"] = exp_gu_camax[name][e].astype(np.float32)
                    camax_map[f"{name}.down_proj.{e}"] = exp_dn_camax[name][e].astype(np.float32)
            else:
                rms_map[f"{name}.gate_up_proj.{e}"] = gu_sh
                rms_map[f"{name}.down_proj.{e}"] = dn_sh
                if need_scalar_amax:
                    amax_map[f"{name}.gate_up_proj.{e}"] = gu_am_sh
                    amax_map[f"{name}.down_proj.{e}"] = dn_am_sh
                if need_chan_amax and gu_cam_sh is not None and dn_cam_sh is not None:
                    camax_map[f"{name}.gate_up_proj.{e}"] = gu_cam_sh
                    camax_map[f"{name}.down_proj.{e}"] = dn_cam_sh

    meta = {
        "source": src_label,
        "n_seqs": n_avail,
        "seq_len": seq_len,
        "prefix_len": len(pref),
        "corpus_tokens": n_avail * seq_len,
        "total_tokens": n_avail * seq_len,
        "total_forward_positions": n_avail * (seq_len + len(pref)),
        "n_recorded_tensors": len(rms_map),
        "n_recorded_amax": len(amax_map) if need_scalar_amax else len(camax_map),
        "median_cv_d2": round(float(np.median(cvs)), 3) if cvs else 0.0,
        "max_cv_d2": round(float(np.max(cvs)), 3) if cvs else 0.0,
        "max_channel_over_rms": round(float(np.max(max_ratios)), 2) if max_ratios else 0.0,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return rms_map, amax_map, camax_map, meta
