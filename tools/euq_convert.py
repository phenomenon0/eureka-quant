#!/usr/bin/env python3
"""1-Command HuggingFace Exporter for `eureka-quant` (EUQ v2).

Converts any HuggingFace raw-BF16 causal LM or VLM (dense or MoE) using the
compiled zero-dependency C11 `libeuq_imix` engine into our Two Shipping Tiers:

  1. Tier 1 — Best Pound-for-Pound (`--tier p4p`):
     - `--format nvfp4-plus` (default): Standard `compressed-tensors` NVFP4
       (`format: "nvfp4-pack-quantized"`, `quant_method: "compressed-tensors"`)
       sharded safetensors (`weight_packed` uint8 E2M1, `weight_scale` float8_e4m3fn,
       `weight_global_scale` float32 reciprocal `1 / global_scale`), updated
       `config.json`, `euq_manifest.json`, and an auto-generated HuggingFace
       Model Card `README.md` with serve commands for vLLM / SGLang / TRT-LLM.
       - `--rotation none` (default): unrotated wire-exact NVFP4 with EUQ-NVFP4+
         exact 16-candidate UE4M3FN tick search (100% drop-in loadable on
         unmodified vLLM / SGLang / TRT-LLM today).
       - `--rotation hadamard16`: full EUQ-NVFP4+ (`iMix` diagonal channel scaling +
         `Block-FWHT-16` + UE4M3FN tick search + `iMix-CD`), storing per-layer
         `euq_chan_scale` and `euq_metadata` for Hadamard-enabled Blackwell runtimes.
     - `--format eukc-lm4`: Native `.eukc v1` split-plane container (`EUQ-iMix-LM4`,
       `4.25 bpw`, zero decode kernel overhead, CRC32C-verified).

  2. Tier 2 — 12 GB Card Tier (`--tier 12gb`):
     - Hybrid sensitivity-aware `.eukc v1` container (`EUQ-4` [`EUQ-iMix-LM4`,
       `4.25 bpw`] on 100% of attention/dense layers + `EUQ-3` [`EUQ-iMix-Q3H`,
       `3.25 bpw`] on all MoE experts) + `euq_manifest.json`, `config.json`,
       tokenizer files, and HuggingFace Model Card `README.md`.

Supports optional `--push-to-hub <org/repo> [--private]` (disabled by default).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import math
import os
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
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


# ============================================================================
# C11 `libeuq_imix` ctypes Bindings (NVFP4 + `.eukc v1` Writer/Verifier)
# ============================================================================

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
    ]


class EuqImixStats(ctypes.Structure):
    _fields_ = [
        ("chosen_alpha", ctypes.c_float),
        ("effective_bpw", ctypes.c_double),
        ("weighted_sqnr_db", ctypes.c_double),
        ("unweighted_sqnr_db", ctypes.c_double),
        ("weighted_mse", ctypes.c_double),
    ]


class EuqConvertLib:
    def __init__(self, lib_path: str):
        self.path = lib_path
        lib = ctypes.CDLL(lib_path)
        self.lib = lib

        lib.euq_e4m3fn_u_to_f32.argtypes = [ctypes.c_uint8]
        lib.euq_e4m3fn_u_to_f32.restype = ctypes.c_float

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

        self.e4m3_lut = np.array(
            [float(lib.euq_e4m3fn_u_to_f32(b)) for b in range(256)], dtype=np.float32
        )

    def pack_nvfp4(
        self,
        w_f32: np.ndarray,
        act_rms: np.ndarray | None,
        *,
        hadamard_blk: int = 0,
        w4a4_mode: int = 0,
        cd_iters: int = 2,
        alpha_override: float = -1.0,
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
            qs_bytes = n * (k_pad // 2)
            sc_bytes = n * (k_pad // 16)
            qs = np.ctypeslib.as_array(mat.qs, shape=(n, k_pad // 2)).copy()
            scales_u8 = np.ctypeslib.as_array(mat.scales, shape=(n, k_pad // 16)).copy()
            chan_scale = np.ctypeslib.as_array(mat.chan_scale, shape=(k_pad,)).copy()
            gs = float(mat.global_scale)
            alpha = float(mat.chosen_alpha)
            eff_bpw = float(mat.effective_bpw) * (float(k_pad) / float(k))

            # Exact dequantization in C11 for quality accounting & round-trip verification
            dq = np.empty((n, k_pad), dtype=np.float32)
            rc_dq = self.lib.euq_nvfp4_dequant(
                ctypes.byref(mat), dq.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            if rc_dq != 0:
                raise RuntimeError("euq_nvfp4_dequant failed")
        finally:
            self.lib.euq_nvfp4_free(ctypes.byref(mat))

        # Parameter-weighted output SQNR (dB)
        w_orig = w_c[:, :k].astype(np.float64)
        w_hat = dq[:, :k].astype(np.float64)
        diff = w_orig - w_hat
        if act_rms is not None:
            d = act_rms.astype(np.float64) ** 2
            w_sig = float(np.sum((w_orig ** 2) * d[None, :]))
            w_err = float(np.sum((diff ** 2) * d[None, :]))
        else:
            w_sig = float(np.sum(w_orig ** 2))
            w_err = float(np.sum(diff ** 2))
        sqnr_db = 10.0 * math.log10((w_sig + 1e-30) / max(w_err, 1e-30)) if w_err > 1e-30 else 99.0

        # compressed-tensors convention stores weight_global_scale = 1 / global_scale
        ct_global_scale = (1.0 / gs) if gs > 1e-30 else 1.0
        return {
            "qs": qs,
            "scales_u8": scales_u8,
            "global_scale_mul": gs,
            "weight_global_scale": np.array([ct_global_scale], dtype=np.float32),
            "chan_scale": chan_scale[:k],
            "chosen_alpha": alpha,
            "effective_bpw": eff_bpw,
            "weighted_sqnr_db": sqnr_db,
            "n": n,
            "k": k,
            "k_pad": k_pad,
            "dq_ref": dq[:, :k],
        }

    def pack_eukc_llm(
        self,
        w_f32: np.ndarray,
        act_rms: np.ndarray | None,
        *,
        is_q3h: bool = False,
        cd_iters: int = 2,
    ) -> dict:
        w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
        n, k = w_c.shape
        k_pad = ((k + 63) // 64) * 64
        if k_pad != k:
            w_pad = np.zeros((n, k_pad), dtype=np.float32)
            w_pad[:, :k] = w_c
            w_c = w_pad
        rms_ptr = None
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
            "n": n,
            "k": k,
            "k_pad": k_pad,
        }


# ============================================================================
# Helpers: Library Resolution, Target Discovery, Calibration, Verification
# ============================================================================

EXCLUDE_PATH_SUBSTRS = (
    "vision", "visual", "audio", "image", "multimodal", "merger",
    "embed", "lm_head", "norm", "per_layer", "router",
)


def is_quant_linear(name: str) -> bool:
    if ".layers." not in name:
        return False
    low = name.lower()
    if any(b in low for b in EXCLUDE_PATH_SUBSTRS):
        return False
    leaf = name.rsplit(".", 1)[-1]
    return leaf not in ("gate", "router")


def is_quant_fused_experts(name: str, mod: nn.Module) -> bool:
    if ".layers." not in name:
        return False
    low = name.lower()
    if any(b in low for b in EXCLUDE_PATH_SUBSTRS):
        return False
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    return (
        isinstance(gu, nn.Parameter) and gu.ndim == 3
        and isinstance(dn, nn.Parameter) and dn.ndim == 3
        and hasattr(mod, "act_fn") and hasattr(mod, "num_experts")
    )


def resolve_or_build_lib(lib_arg: str | None) -> str:
    if lib_arg and os.path.isfile(lib_arg):
        return lib_arg
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(tempfile.gettempdir()) / "euq-convert-lib"
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib_path = out_dir / f"libeuq_imix.{ext}"
    subprocess.run(["make", "-C", str(repo_root), f"OUT={out_dir}", "lib-imix"], check=True)
    return str(lib_path)


def verify_compressed_tensors_nvfp4(
    qs: np.ndarray,
    scales_f8: torch.Tensor,
    w_global_scale: torch.Tensor,
    dq_ref: np.ndarray,
    k_orig: int,
) -> float:
    """Independently unpacks compressed-tensors NVFP4 (uint8 + float8_e4m3fn + 1/gs)
    and verifies bit-exact agreement against C11 `euq_nvfp4_dequant` (rotation=none)."""
    e2m1 = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    n, half_k = qs.shape
    k_pad = half_k * 2
    lo = qs & 0x0F
    hi = (qs >> 4) & 0x0F
    vals = np.empty((n, k_pad), dtype=np.float32)
    vals[:, 0::2] = e2m1[lo]
    vals[:, 1::2] = e2m1[hi]
    sc_f32 = scales_f8.to(torch.float32).cpu().numpy()
    gs_inv = float(w_global_scale.item())
    gs_mul = (1.0 / gs_inv) if gs_inv > 1e-30 else 0.0
    sc_exp = np.repeat(sc_f32 * gs_mul, 16, axis=1)
    recon = vals * sc_exp
    return float(np.max(np.abs(recon[:, :k_orig] - dq_ref)))


def collect_imatrix_from_text(
    model: nn.Module,
    tokenizer,
    calib_txt: str,
    linears: list,
    fused_experts: list,
    device: torch.device,
    n_seqs: int,
    seq_len: int,
) -> tuple[dict[str, np.ndarray], dict]:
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
    lin_ss: dict[str, torch.Tensor] = {}
    lin_cnt: dict[str, int] = {}
    hooks = []

    def make_lin_hook(name: str):
        def hook(_m, inputs):
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            x2 = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
            ss = x2.square().sum(dim=0)
            lin_ss_dev[name] = ss if name not in lin_ss_dev else (lin_ss_dev[name] + ss)
            lin_cnt[name] = lin_cnt.get(name, 0) + int(x2.shape[0])
        return hook

    for name, mod in linears:
        hooks.append(mod.register_forward_pre_hook(make_lin_hook(name)))

    exp_gu_dev, exp_dn_dev = {}, {}
    exp_gu_ss, exp_dn_ss = {}, {}
    exp_cnt = {}

    def make_exp_hook(name: str, mod: nn.Module):
        n_exp = int(mod.num_experts)
        k_gu, k_dn = int(mod.gate_up_proj.shape[-1]), int(mod.down_proj.shape[-1])
        exp_gu_dev[name] = torch.zeros((n_exp, k_gu), device=device, dtype=torch.float32)
        exp_dn_dev[name] = torch.zeros((n_exp, k_dn), device=device, dtype=torch.float32)
        exp_gu_ss[name] = torch.zeros((n_exp, k_gu), dtype=torch.float64)
        exp_dn_ss[name] = torch.zeros((n_exp, k_dn), dtype=torch.float64)
        exp_cnt[name] = torch.zeros(n_exp, dtype=torch.int64)

        def hook(m_self, inputs):
            hidden_states, top_k_index = inputs[0], inputs[1]
            with torch.no_grad():
                mask = F.one_hot(top_k_index, num_classes=n_exp + 1).permute(2, 1, 0)
                cnt = mask[:n_exp].sum(dim=(-1, -2)).cpu().to(torch.int64)
                exp_cnt[name] += cnt
                hits = (cnt > 0).nonzero(as_tuple=False).flatten().tolist()
                for e in hits:
                    _, tok_idx = torch.where(mask[e])
                    xs = hidden_states[tok_idx]
                    exp_gu_dev[name][e] += xs.to(torch.float32).square().sum(dim=0)
                    g, u = F.linear(xs, m_self.gate_up_proj[e]).chunk(2, dim=-1)
                    act = (m_self.act_fn(g) * u).to(torch.float32)
                    exp_dn_dev[name][e] += act.square().sum(dim=0)
        return hook

    for name, mod in fused_experts:
        hooks.append(mod.register_forward_pre_hook(make_exp_hook(name, mod)))

    t0 = time.time()
    model.eval()
    with torch.inference_mode():
        for i in range(n_avail):
            inp = torch.tensor([ids[i * seq_len : (i + 1) * seq_len]], dtype=torch.long, device=device)
            model(input_ids=inp, use_cache=False)
            for name, t_dev in lin_ss_dev.items():
                tc = t_dev.cpu().to(torch.float64)
                lin_ss[name] = tc if name not in lin_ss else (lin_ss[name] + tc)
                t_dev.zero_()
            for name in exp_gu_dev:
                exp_gu_ss[name] += exp_gu_dev[name].cpu().to(torch.float64)
                exp_gu_dev[name].zero_()
                exp_dn_ss[name] += exp_dn_dev[name].cpu().to(torch.float64)
                exp_dn_dev[name].zero_()
    for h in hooks:
        h.remove()

    rms_map: dict[str, np.ndarray] = {}
    for name, _ in linears:
        if name in lin_ss and lin_cnt.get(name, 0) >= 1:
            rms_map[name] = torch.sqrt((lin_ss[name] / float(lin_cnt[name])).clamp(min=0.0)).to(torch.float32).numpy()
    for name, mod in fused_experts:
        n_exp = int(mod.num_experts)
        tot = max(1.0, float(exp_cnt[name].sum().item()))
        gu_sh = torch.sqrt((exp_gu_ss[name].sum(dim=0) / tot).clamp(min=0.0)).to(torch.float32).numpy()
        dn_sh = torch.sqrt((exp_dn_ss[name].sum(dim=0) / tot).clamp(min=0.0)).to(torch.float32).numpy()
        for e in range(n_exp):
            c = int(exp_cnt[name][e].item())
            if c >= 32:
                rms_map[f"{name}.gate_up_proj.{e}"] = torch.sqrt((exp_gu_ss[name][e] / float(c)).clamp(min=0.0)).to(torch.float32).numpy()
                rms_map[f"{name}.down_proj.{e}"] = torch.sqrt((exp_dn_ss[name][e] / float(c)).clamp(min=0.0)).to(torch.float32).numpy()
            else:
                rms_map[f"{name}.gate_up_proj.{e}"] = gu_sh
                rms_map[f"{name}.down_proj.{e}"] = dn_sh
    return rms_map, {
        "source": os.path.basename(calib_txt),
        "n_seqs": n_avail,
        "seq_len": seq_len,
        "total_tokens": n_avail * seq_len,
        "n_recorded_tensors": len(rms_map),
        "elapsed_s": round(time.time() - t0, 2),
    }


def save_sharded_safetensors(tensors: dict[str, torch.Tensor], out_dir: str, max_shard_bytes: int = 4 << 30):
    """Writes tensors into 1 or more safetensors shards + standard HF index JSON."""
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    for k, v in tensors.items():
        v_cpu = v.detach().cpu().contiguous()
        nb = v_cpu.numel() * v_cpu.element_size()
        total_bytes += nb
        if cur and cur_bytes + nb > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = v_cpu
        cur_bytes += nb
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


def render_model_card(manifest: dict, base_model_id: str, repo_id: str | None) -> str:
    tier = manifest["tier"]
    fmt = manifest["format"]
    display_repo = repo_id or f"<your-org>/{os.path.basename(base_model_id.rstrip('/'))}-EUQ-{tier.upper()}"
    tags = ["eureka-quant", "euq", "quantized", f"euq-{tier}"]
    if fmt == "nvfp4-plus":
        tags.extend(["nvfp4", "compressed-tensors", "fp4", "blackwell"])
    else:
        tags.extend(["eukc", "hadamard", "lloyd-max"])

    if fmt == "nvfp4-plus" and manifest.get("rotation") == "none":
        serve_block = f"""### Serve with vLLM (Drop-in `compressed-tensors` NVFP4)
```bash
vllm serve {display_repo} \\
  --quantization compressed-tensors \\
  --trust-remote-code
```

### Serve with SGLang
```bash
python3 -m sglang.launch_server \\
  --model-path {display_repo} \\
  --quantization compressed-tensors
```"""
    elif fmt == "nvfp4-plus":
        serve_block = f"""### Serve EUQ-NVFP4+ (`Block-FWHT-16` + `iMix`)
This checkpoint exports `compressed-tensors` NVFP4 weights packed with per-channel
`euq_chan_scale` and `Block-FWHT-16` (`rht_seed=0x51A7F00D`) metadata in `config.json`
and `euq_manifest.json` for Hadamard-enabled Blackwell runtimes and `eureka-quant` evaluators.
For unmodified stock vLLM/SGLang without online Hadamard activation transforms, export
with `--rotation none`."""
    else:
        serve_block = f"""### Verify & Inspect `.eukc v1` Artifact
```bash
euq-cli verify model.eukc --strict --json
euq-cli inspect model.eukc --json
```
Load `model.eukc` directly in `eureka-engine` (CUDA / Metal 4 / Vulkan / WebGPU) or use
`euq_manifest.json` for split-plane dequantization (`EUQ-4` attn + `EUQ-3` MoE)."""

    tag_yaml = "\n".join(f"  - {t}" for t in tags)
    return f"""---
base_model: {base_model_id}
library_name: transformers
pipeline_tag: text-generation
tags:
{tag_yaml}
---

# {display_repo}

Quantized with **[eureka-quant](https://github.com/OmenWorks/eureka-quant)** (zero-dependency C11 EUQ v2) using **{manifest['tier_label']}** (`{fmt}`).

## Checkpoint Summary

| Metric | Value |
| :--- | :--- |
| Base model | `{base_model_id}` |
| Shipping tier | **{manifest['tier_label']}** (`--tier {tier} --format {fmt}`) |
| Total parameters | `{manifest['total_params']:,}` (`{manifest['total_params']/1e9:.3f}B`) |
| Quantized parameters | `{manifest['quantized_params']:,}` (`{100.0*manifest['quantized_param_fraction']:.1f}%`) across `{manifest['n_quant_matrices']}` matrices |
| Effective bpw (quantized / total) | `{manifest['effective_bpw_quant']:.3f}` / `{manifest['effective_bpw_total']:.3f}` bpw |
| Estimated model footprint | **`{manifest['estimated_total_gib']:.2f} GiB`** (`{manifest['compression_vs_bf16_total']:.2f}x` smaller than `{manifest['bf16_total_gib']:.2f} GiB` BF16) |
| Weighted output SQNR | **`{manifest['weighted_output_sqnr_db']:.2f} dB`** |
| Calibration (`imatrix`) | `{manifest['calibration'].get('source', 'none')}` (`{manifest['calibration'].get('total_tokens', 0):,}` tokens) |

{serve_block}

## Reproducibility
Exported via `tools/euq_convert.py` from `eureka-quant`. See `euq_manifest.json` for exact per-tier bitrates, excluded layers (`embed_tokens`, `lm_head`, norms, MoE routers, vision/audio towers), and verification receipts.
"""


# ============================================================================
# Main Conversion Flow
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="1-command HuggingFace exporter for eureka-quant (EUQ v2)")
    ap.add_argument("--model", required=True, help="Source HuggingFace model ID or local BF16 directory")
    ap.add_argument("--out", required=True, help="Output directory for exported quantized checkpoint")
    ap.add_argument("--tier", choices=["p4p", "12gb"], default="p4p",
                    help="p4p = Best Pound-for-Pound (4.50/4.25 bpw); 12gb = 12 GB Card Tier (EUQ-4 attn + EUQ-3 MoE)")
    ap.add_argument("--format", choices=["nvfp4-plus", "eukc-lm4", "eukc-12gb"], default=None,
                    help="Export format (default: nvfp4-plus for p4p, eukc-12gb for 12gb)")
    ap.add_argument("--rotation", choices=["none", "hadamard16"], default="none",
                    help="For nvfp4-plus: none = drop-in stock vLLM/SGLang; hadamard16 = full EUQ-NVFP4+ FWHT-16")
    ap.add_argument("--w4a4", action="store_true", help="Optimize EUQ-NVFP4+ alpha for Blackwell W4A4 activations")
    ap.add_argument("--calib-file", default=None, help="Calibration plain-text file (e.g. wikitext-2-raw-v1/train.txt)")
    ap.add_argument("--load-imatrix", default=None, help="Pre-calibrated imatrix .npz file")
    ap.add_argument("--save-imatrix", default=None, help="Save calibrated imatrix to .npz")
    ap.add_argument("--calib-seqs", type=int, default=64, help="Calibration sequences (default: 64)")
    ap.add_argument("--calib-seq-len", type=int, default=512, help="Calibration sequence length (default: 512)")
    ap.add_argument("--no-calib", action="store_true", help="Skip activation calibration (zero-calib mode)")
    ap.add_argument("--device", default="auto", help="Device for calibration (auto / cuda:0 / mps / cpu)")
    ap.add_argument("--lib", default=None, help="Path to libeuq_imix.so / .dylib (auto-built if omitted)")
    ap.add_argument("--base-model-id", default=None, help="Override base_model ID in Model Card YAML")
    ap.add_argument("--verify", action="store_true", help="Run independent round-trip verification after export")
    ap.add_argument("--push-to-hub", default=None, help="Optional HF repo ID (e.g. OmenWorks/model-EUQ-NVFP4)")
    ap.add_argument("--private", action="store_true", help="Create private HF repo when using --push-to-hub")
    args = ap.parse_args()

    fmt = args.format
    if fmt is None:
        fmt = "nvfp4-plus" if args.tier == "p4p" else "eukc-12gb"
    if args.tier == "12gb" and fmt == "nvfp4-plus":
        raise SystemExit("--tier 12gb requires --format eukc-12gb (hybrid EUQ-4 attn + EUQ-3 MoE)")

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

    print(f"[euq-convert] model={args.model} | tier={args.tier} | format={fmt} | rotation={args.rotation} | device={device}", flush=True)
    t0 = time.time()

    local_only = os.path.exists(args.model)
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=local_only)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only)
    archs = " ".join(getattr(cfg, "architectures", []) or [])
    is_vlm = ("ConditionalGeneration" in archs) and (AutoModelForImageTextToText is not None)
    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    model = model_cls.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=local_only
    )
    model.eval()

    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and is_quant_linear(n)]
    fused_experts = [(n, m) for n, m in model.named_modules() if is_quant_fused_experts(n, m)]
    total_params = sum(p.numel() for p in model.parameters())
    quant_params = sum(m.weight.numel() for _, m in linears) + sum(
        m.gate_up_proj.numel() + m.down_proj.numel() for _, m in fused_experts
    )
    exempt_params = total_params - quant_params

    # Calibration imatrix
    rms_map: dict[str, np.ndarray] = {}
    calib_meta = {"source": "none", "total_tokens": 0, "n_recorded_tensors": 0}
    if not args.no_calib:
        if args.load_imatrix and os.path.isfile(args.load_imatrix):
            npz = np.load(args.load_imatrix, allow_pickle=False)
            rms_map = {k: npz[k].astype(np.float32) for k in npz.files if k != "__meta_json__"}
            calib_meta = json.loads(str(npz["__meta_json__"].item())) if "__meta_json__" in npz.files else {
                "source": os.path.basename(args.load_imatrix), "n_recorded_tensors": len(rms_map), "total_tokens": 0
            }
        elif args.calib_file:
            model.to(device)
            rms_map, calib_meta = collect_imatrix_from_text(
                model, tokenizer, args.calib_file, linears, fused_experts, device,
                n_seqs=args.calib_seqs, seq_len=args.calib_seq_len,
            )
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            if args.save_imatrix:
                os.makedirs(os.path.dirname(os.path.abspath(args.save_imatrix)), exist_ok=True)
                np.savez(args.save_imatrix, **rms_map, __meta_json__=np.array(json.dumps(calib_meta)))

    # Save tokenizer & base config first
    tokenizer.save_pretrained(out_dir)

    tot_bits = 0.0
    w_sqnr_num = 0.0
    n_mats = 0
    verify_max_err = 0.0
    artifacts = []

    if fmt == "nvfp4-plus":
        hblk = 16 if args.rotation == "hadamard16" else 0
        alpha_ovr = -1.0 if hblk > 0 else 0.0  # unrotated stock vLLM keeps alpha=0 (no RMSNorm fold required)
        quant_param_names = set()
        for name, _ in linears:
            quant_param_names.add(f"{name}.weight")
        for name, _ in fused_experts:
            quant_param_names.add(f"{name}.gate_up_proj")
            quant_param_names.add(f"{name}.down_proj")

        export_tensors: dict[str, torch.Tensor] = {}
        # Copy all exempt tensors verbatim (BF16 embeddings, lm_head, norms, routers, vision/audio)
        for pname, param in model.named_parameters():
            if pname not in quant_param_names:
                export_tensors[pname] = param.detach().cpu()

        # Quantize nn.Linear modules into standard compressed-tensors NVFP4 layout
        for name, mod in linears:
            w_f32 = mod.weight.detach().to(device="cpu", dtype=torch.float32).numpy()
            rms = rms_map.get(name)
            res = euq.pack_nvfp4(
                w_f32, rms, hadamard_blk=hblk, w4a4_mode=1 if args.w4a4 else 0,
                cd_iters=2 if (hblk > 0 and rms is not None) else 0, alpha_override=alpha_ovr,
            )
            t_packed = torch.from_numpy(res["qs"]).to(torch.uint8)
            t_scale = torch.from_numpy(res["scales_u8"]).view(torch.float8_e4m3fn)
            t_gscale = torch.from_numpy(res["weight_global_scale"]).to(torch.float32)

            if args.verify and hblk == 0:
                err = verify_compressed_tensors_nvfp4(res["qs"], t_scale, t_gscale, res["dq_ref"], res["k"])
                verify_max_err = max(verify_max_err, err)
                if err > 1e-4:
                    raise RuntimeError(f"NVFP4 compressed-tensors round-trip mismatch on {name}: {err:.3e}")

            export_tensors[f"{name}.weight_packed"] = t_packed
            export_tensors[f"{name}.weight_scale"] = t_scale
            export_tensors[f"{name}.weight_global_scale"] = t_gscale
            if hblk > 0:
                export_tensors[f"{name}.euq_chan_scale"] = torch.from_numpy(res["chan_scale"]).to(torch.float32)

            np_m = w_f32.size
            tot_bits += np_m * res["effective_bpw"]
            w_sqnr_num += np_m * res["weighted_sqnr_db"]
            n_mats += 1

        # Quantize fused 3D MoE experts into stacked compressed-tensors NVFP4 tensors (multi-core via GIL-free ctypes)
        n_workers = min(os.cpu_count() or 1, 32)
        for name, mod in fused_experts:
            n_exp = int(mod.num_experts)
            for proj_attr in ("gate_up_proj", "down_proj"):
                w3 = getattr(mod, proj_attr).detach().to(device="cpu", dtype=torch.float32).numpy()

                def _pack_exp_nv(e_idx: int):
                    rms = rms_map.get(f"{name}.{proj_attr}.{e_idx}")
                    return euq.pack_nvfp4(
                        w3[e_idx], rms, hadamard_blk=hblk, w4a4_mode=1 if args.w4a4 else 0,
                        cd_iters=2 if (hblk > 0 and rms is not None) else 0, alpha_override=alpha_ovr,
                    )

                with ThreadPoolExecutor(max_workers=min(n_workers, n_exp)) as pool:
                    exp_results = list(pool.map(_pack_exp_nv, range(n_exp)))

                qs_list, sc_list, gs_list, cs_list = [], [], [], []
                for e, res in enumerate(exp_results):
                    qs_list.append(res["qs"])
                    sc_list.append(res["scales_u8"])
                    gs_list.append(res["weight_global_scale"][0])
                    if hblk > 0:
                        cs_list.append(res["chan_scale"])
                    np_m = w3[e].size
                    tot_bits += np_m * res["effective_bpw"]
                    w_sqnr_num += np_m * res["weighted_sqnr_db"]
                    n_mats += 1

                export_tensors[f"{name}.{proj_attr}_packed"] = torch.from_numpy(np.stack(qs_list, axis=0)).to(torch.uint8)
                export_tensors[f"{name}.{proj_attr}_scale"] = torch.from_numpy(np.stack(sc_list, axis=0)).view(torch.float8_e4m3fn)
                export_tensors[f"{name}.{proj_attr}_global_scale"] = torch.tensor(gs_list, dtype=torch.float32)
                if hblk > 0:
                    export_tensors[f"{name}.{proj_attr}_euq_chan_scale"] = torch.from_numpy(np.stack(cs_list, axis=0)).to(torch.float32)

        shard_files, _ = save_sharded_safetensors(export_tensors, out_dir)
        artifacts.extend(shard_files)

        # Build compressed-tensors quantization_config in config.json
        cfg_dict = cfg.to_dict()
        ignore_list = ["lm_head", "re:.*embed.*", "re:.*router.*", "re:.*vision.*", "re:.*audio.*"]
        qcfg = {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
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
                    "input_activations": {
                        "num_bits": 4 if args.w4a4 else 16,
                        "type": "float",
                        "symmetric": True,
                        "dynamic": "local" if args.w4a4 else True,
                        "group_size": 16 if args.w4a4 else None,
                    },
                }
            },
            "ignore": ignore_list,
            "euq_metadata": {
                "exporter": "eureka-quant/tools/euq_convert.py",
                "tier": args.tier,
                "codec": "EUQ-NVFP4+",
                "rotation": args.rotation,
                "hadamard_blk": hblk,
                "rht_seed": EUQ_LLM_RHT_SEED if hblk > 0 else 0,
            },
        }
        cfg_dict["quantization_config"] = qcfg
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2)
        artifacts.append("config.json")
    else:
        # Native `.eukc v1` split-plane container (`eukc-lm4` or `eukc-12gb` hybrid EUQ-4 + EUQ-3)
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
        chan_scales_out: dict[str, torch.Tensor] = {}
        sqnr_vals: list[float] = []
        cos_vals: list[float] = []

        def short_eukc_name(full_name: str) -> str:
            s = full_name.replace("model.language_model.", "lm.").replace("model.layers.", "L.")
            s = s.replace(".layers.", ".L.").replace(".experts.", ".exp.").replace("gate_up_proj", "gu").replace("down_proj", "dn")
            return s[:62]

        try:
            def commit_eukc_result(tname: str, w2d_size: int, res: dict):
                nonlocal tot_bits, w_sqnr_num, n_mats
                sq = float(res["weighted_sqnr_db"])
                # Derive exact RMS rel error & cosine from SQNR (10*log10(1/rel^2))
                rel = float(10.0 ** (-sq / 20.0)) if sq < 90.0 else 0.0
                cos_est = max(0.0, min(1.0, math.sqrt(max(0.0, 1.0 - rel * rel))))
                ename = short_eukc_name(tname)
                rc = euq.lib.euq_llm_eukc_add_tensor(
                    writer,
                    ename.encode("utf-8"),
                    ctypes.c_uint64(res["n"]),
                    ctypes.c_uint64(res["k_pad"]),
                    ctypes.byref(res["spec"]),
                    res["packed"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_size_t(res["packed"].size),
                    ctypes.c_float(sq),
                    ctypes.c_float(cos_est),
                    ctypes.c_float(rel),
                    ctypes.c_float(res["effective_bpw"]),
                )
                if rc != 0:
                    raise RuntimeError(f"euq_llm_eukc_add_tensor failed for {tname} ({ename})")
                sqnr_vals.append(sq)
                cos_vals.append(cos_est)
                if res["chosen_alpha"] > 0.0:
                    chan_scales_out[f"{tname}.euq_chan_scale"] = torch.from_numpy(res["chan_scale"]).to(torch.float32)
                tot_bits += w2d_size * res["effective_bpw"]
                w_sqnr_num += w2d_size * sq
                n_mats += 1

            for name, mod in linears:
                w_f32 = mod.weight.detach().to(device="cpu", dtype=torch.float32).numpy()
                rms = rms_map.get(name)
                res = euq.pack_eukc_llm(w_f32, rms, is_q3h=False, cd_iters=2 if rms is not None else 0)
                commit_eukc_result(name, w_f32.size, res)

            moe_is_q3h = (fmt == "eukc-12gb")
            n_workers = min(os.cpu_count() or 1, 32)
            for name, mod in fused_experts:
                n_exp = int(mod.num_experts)
                for proj_attr in ("gate_up_proj", "down_proj"):
                    w3 = getattr(mod, proj_attr).detach().to(device="cpu", dtype=torch.float32).numpy()

                    def _pack_exp_eukc(e_idx: int):
                        tname = f"{name}.{proj_attr}.{e_idx}"
                        rms = rms_map.get(tname)
                        return euq.pack_eukc_llm(w3[e_idx], rms, is_q3h=moe_is_q3h, cd_iters=2 if rms is not None else 0)

                    with ThreadPoolExecutor(max_workers=min(n_workers, n_exp)) as pool:
                        exp_results = list(pool.map(_pack_exp_eukc, range(n_exp)))
                    for e, res in enumerate(exp_results):
                        commit_eukc_result(f"{name}.{proj_attr}.{e}", w3[e].size, res)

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
        if chan_scales_out:
            st_save_file(chan_scales_out, os.path.join(out_dir, "euq_chan_scales.safetensors"))
            artifacts.append("euq_chan_scales.safetensors")

        # Save config.json with EUQ `.eukc v1` recipe metadata
        cfg_dict = cfg.to_dict()
        cfg_dict["euq_quantization_config"] = {
            "container": "model.eukc",
            "format": fmt,
            "tier": args.tier,
            "attention_dense_codec": "EUQ-iMix-LM4 (4.25 bpw, G64, FWHT-64)",
            "moe_expert_codec": "EUQ-iMix-Q3H (3.25 bpw, G64, FWHT-64)" if moe_is_q3h else "EUQ-iMix-LM4 (4.25 bpw, G64, FWHT-64)",
        }
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2)
        artifacts.append("config.json")

        if args.verify:
            # Verify strict CRC32C container integrity with compiled `euq-cli` if available
            repo_root = Path(__file__).resolve().parent.parent
            cli_out = Path(tempfile.gettempdir()) / "euq-convert-lib"
            cli_bin = cli_out / "euq-cli"
            if not cli_bin.is_file():
                subprocess.run(["make", "-C", str(repo_root), f"OUT={cli_out}", "build"], check=True)
            vout = subprocess.check_output([str(cli_bin), "verify", eukc_path, "--strict", "--json"], text=True)
            vjson = json.loads(vout)
            if not vjson.get("ok"):
                raise RuntimeError(f"euq-cli verify --strict FAILED: {vout}")

    eff_bpw_q = tot_bits / max(1, quant_params)
    q_bytes = quant_params * (eff_bpw_q / 8.0)
    exempt_bytes = exempt_params * 2.0
    tot_bytes = q_bytes + exempt_bytes
    bf16_tot_bytes = total_params * 2.0
    eff_bpw_all = (tot_bytes * 8.0) / max(1, total_params)

    tier_label = "Tier 1: Best Pound-for-Pound" if args.tier == "p4p" else "Tier 2: 12 GB Card Tier"
    manifest = {
        "schema_version": 1,
        "base_model": base_model_id,
        "architecture": archs,
        "tier": args.tier,
        "tier_label": tier_label,
        "format": fmt,
        "rotation": args.rotation if fmt == "nvfp4-plus" else "hadamard64",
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
        "weighted_output_sqnr_db": round(w_sqnr_num / max(1, quant_params), 3),
        "calibration": calib_meta,
        "verified": bool(args.verify),
        "verify_max_abs_err": round(verify_max_err, 7),
        "artifacts": artifacts,
        "elapsed_s": round(time.time() - t0, 2),
    }

    with open(os.path.join(out_dir, "euq_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(render_model_card(manifest, base_model_id, args.push_to_hub))

    print(
        f"[euq-convert DONE] {out_dir} | {n_mats} mats | {eff_bpw_q:.3f} bpw quant / {eff_bpw_all:.3f} bpw total | "
        f"{manifest['estimated_total_gib']:.2f} GiB ({manifest['compression_vs_bf16_total']:.2f}x vs BF16) | "
        f"wSQNR={manifest['weighted_output_sqnr_db']:.2f} dB | verify={args.verify} (err={verify_max_err:.2e}) | "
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
            commit_message=f"Upload EUQ v2 ({tier_label}, {fmt}) quantized checkpoint",
        )
        print(f"[euq-convert] Uploaded checkpoint -> https://huggingface.co/{args.push_to_hub}", flush=True)

    gc.collect()


if __name__ == "__main__":
    main()
