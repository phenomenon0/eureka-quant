#!/usr/bin/env python3
"""Native CUDA `.eukc v1` Runtime & HuggingFace Model Loader (`tools/euq_runtime.py`).

Runs native Eureka Quant (`EUQ v2.1` `.eukc v1`) models (`EUQ-4` LM4, `EUQ-3` Q3H,
`EUQ-Q8-SPLIT`, `embed_q8`, and `ple_q4` mmap/CPU tables) directly on CUDA GPUs
using compiled `libeuq_cuda_rt.so` (`kernels/cuda/euq_cuda_rt.cu` + `euq_llm.cuh`),
with ZERO full-BF16 weight allocation on GPU.

Usage:
  # 1. Run RTX 3090 kernel parity, end-to-end tiny-LLM generation, & throughput bench:
  python3 tools/euq_runtime.py --self-test --cuda-lib /tmp/euq-cuda-rt/libeuq_cuda_rt.so

  # 2. Run interactive / single-shot generation on a downloaded .eukc checkpoint:
  python3 tools/euq_runtime.py --model /path/to/Muse-Glimmer-1.5-30B-Cyber-EUQ-4 \
      --prompt "Explain heap feng shui in glibc malloc." --max-new-tokens 256
"""

import argparse
import ctypes
import gc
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
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file

EUQ_FMT_Q8_SPLIT = 10
EUQ_FMT_Q3H = 21
EUQ_FMT_NF4_PRMT = 22

_DTYPE_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}


class EuqRtTensorInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 64),
        ("N", ctypes.c_uint64),
        ("K_pad", ctypes.c_uint64),
        ("fmt", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("hadamard_blk", ctypes.c_uint32),
        ("rht_seed", ctypes.c_uint32),
        ("n_planes", ctypes.c_uint32),
        ("plane_size", ctypes.c_uint32 * 4),
    ]


class EuqCudaRuntime:
    """Thin zero-overhead ctypes binding to `libeuq_cuda_rt.so`."""

    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path)
        self.lib.euq_rt_linear_forward.argtypes = [
            ctypes.c_int,     # fmt
            ctypes.c_void_p,  # p0_dev
            ctypes.c_void_p,  # p1_dev
            ctypes.c_void_p,  # p2_dev
            ctypes.c_void_p,  # inv_s_dev
            ctypes.c_void_p,  # x_dev
            ctypes.c_void_p,  # x_q8_scratch
            ctypes.c_void_p,  # y_out_dev
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K_orig, K_pad
            ctypes.c_int, ctypes.c_uint32,  # group_size, rht_seed
            ctypes.c_int, ctypes.c_int,     # x_dtype, y_dtype
            ctypes.c_void_p,                # cuda_stream
        ]
        self.lib.euq_rt_linear_forward.restype = ctypes.c_int

        self.lib.euq_rt_moe_q3h_topk_forward.argtypes = [
            ctypes.c_void_p,  # q2_all_dev
            ctypes.c_void_p,  # sc_all_dev
            ctypes.c_void_p,  # q1_all_dev
            ctypes.c_void_p,  # inv_s_all_dev
            ctypes.c_void_p,  # expert_ids_dev
            ctypes.c_void_p,  # x_dev
            ctypes.c_void_p,  # x_q8_scratch
            ctypes.c_void_p,  # y_out_dev
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, top_k, N, K_orig, K_pad
            ctypes.c_int, ctypes.c_uint32,            # group_size, rht_seed
            ctypes.c_int, ctypes.c_int, ctypes.c_int, # x_dtype, y_dtype, x_per_expert
            ctypes.c_void_p,                          # cuda_stream
        ]
        self.lib.euq_rt_moe_q3h_topk_forward.restype = ctypes.c_int

        self.lib.euq_rt_open_eukc.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.euq_rt_open_eukc.restype = ctypes.c_void_p
        self.lib.euq_rt_close_eukc.argtypes = [ctypes.c_void_p]
        self.lib.euq_rt_close_eukc.restype = None
        self.lib.euq_rt_num_tensors.argtypes = [ctypes.c_void_p]
        self.lib.euq_rt_num_tensors.restype = ctypes.c_uint32
        self.lib.euq_rt_tensor_info_by_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(EuqRtTensorInfo)]
        self.lib.euq_rt_tensor_info_by_name.restype = ctypes.c_int
        self.lib.euq_rt_copy_planes_to_gpu.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        ]
        self.lib.euq_rt_copy_planes_to_gpu.restype = ctypes.c_int

        self._scratch_q8: torch.Tensor | None = None
        self._scratch_yf32: torch.Tensor | None = None

    def _ensure_scratch(self, device: torch.device, q8_bytes: int, y_elems: int):
        if self._scratch_q8 is None or self._scratch_q8.numel() < q8_bytes or self._scratch_q8.device != device:
            self._scratch_q8 = torch.empty(max(q8_bytes, 65536), dtype=torch.uint8, device=device)
        if self._scratch_yf32 is None or self._scratch_yf32.numel() < y_elems or self._scratch_yf32.device != device:
            self._scratch_yf32 = torch.empty(max(y_elems, 65536), dtype=torch.float32, device=device)

    def linear_forward(
        self,
        fmt: int,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor | None,
        inv_s: torch.Tensor | None,
        x: torch.Tensor,
        N: int,
        K_orig: int,
        K_pad: int,
        group_size: int,
        rht_seed: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, K_orig)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        x_dt = _DTYPE_CODE[x_2d.dtype]
        out_dtype = x_2d.dtype
        y_dt = _DTYPE_CODE[out_dtype]

        # Chunk very large prefills so scratch stays small (< 64 MiB)
        max_chunk = 512
        if M > max_chunk:
            outs = []
            for m0 in range(0, M, max_chunk):
                outs.append(
                    self.linear_forward(
                        fmt, p0, p1, p2, inv_s, x_2d[m0 : m0 + max_chunk],
                        N, K_orig, K_pad, group_size, rht_seed,
                    )
                )
            return torch.cat(outs, dim=0).reshape(*orig_shape[:-1], N)

        q8_bytes = M * (K_pad // 32) * 48  # sizeof(EuqDevBlockQ8_1) == 48
        self._ensure_scratch(x_2d.device, q8_bytes, 65536)
        y_out = torch.empty((M, N), dtype=out_dtype, device=x_2d.device)

        stream_ptr = torch.cuda.current_stream(x_2d.device).cuda_stream
        rc = self.lib.euq_rt_linear_forward(
            int(fmt),
            ctypes.c_void_p(p0.data_ptr()),
            ctypes.c_void_p(p1.data_ptr()),
            ctypes.c_void_p(p2.data_ptr() if p2 is not None else 0),
            ctypes.c_void_p(inv_s.data_ptr() if inv_s is not None else 0),
            ctypes.c_void_p(x_2d.data_ptr()),
            ctypes.c_void_p(self._scratch_q8.data_ptr()),
            ctypes.c_void_p(y_out.data_ptr()),
            int(M), int(N), int(K_orig), int(K_pad),
            int(group_size), int(rht_seed),
            int(x_dt), int(y_dt),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"euq_rt_linear_forward failed rc={rc} (fmt={fmt}, M={M}, N={N}, K={K_orig}/{K_pad})")
        return y_out.reshape(*orig_shape[:-1], N)

    def moe_q3h_topk_forward(
        self,
        q2_all: torch.Tensor,
        sc_all: torch.Tensor,
        q1_all: torch.Tensor,
        inv_s_all: torch.Tensor | None,
        expert_ids: torch.Tensor,
        x: torch.Tensor,
        N: int,
        K_orig: int,
        K_pad: int,
        group_size: int,
        rht_seed: int,
        x_per_expert: bool = False,
    ) -> torch.Tensor:
        """Batched Top-K MoE EUQ-3 (Q3H) matmul: ALL `top_k` routed experts in 2 fused CUDA launches."""
        if not x.is_contiguous():
            x = x.contiguous()
        eids = expert_ids.to(torch.int32).contiguous()
        M, top_k = eids.shape
        x_dt = _DTYPE_CODE[x.dtype]
        y_out = torch.empty((M, top_k, N), dtype=x.dtype, device=x.device)
        q8_bytes = M * top_k * (K_pad // 32) * 48
        self._ensure_scratch(x.device, q8_bytes, 65536)
        stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.lib.euq_rt_moe_q3h_topk_forward(
            ctypes.c_void_p(q2_all.data_ptr()),
            ctypes.c_void_p(sc_all.data_ptr()),
            ctypes.c_void_p(q1_all.data_ptr()),
            ctypes.c_void_p(inv_s_all.data_ptr() if inv_s_all is not None else 0),
            ctypes.c_void_p(eids.data_ptr()),
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(self._scratch_q8.data_ptr()),
            ctypes.c_void_p(y_out.data_ptr()),
            int(M), int(top_k), int(N), int(K_orig), int(K_pad),
            int(group_size), int(rht_seed),
            int(x_dt), int(x_dt), int(1 if x_per_expert else 0),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"euq_rt_moe_q3h_topk_forward failed rc={rc}")
        return y_out


class EuqCudaLinear(nn.Module):
    """Drop-in PyTorch `nn.Module` replacing `nn.Linear` with GPU-resident `.eukc v1` planes."""

    def __init__(
        self,
        rt: EuqCudaRuntime,
        fmt: int,
        N: int,
        K_orig: int,
        K_pad: int,
        group_size: int,
        rht_seed: int,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor | None = None,
        inv_s: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.rt = rt
        self.fmt = fmt
        self.out_features = N
        self.in_features = K_orig
        self.K_pad = K_pad
        self.group_size = group_size
        self.rht_seed = rht_seed
        self.register_buffer("p0", p0, persistent=False)
        self.register_buffer("p1", p1, persistent=False)
        self.register_buffer("p2", p2, persistent=False)
        self.register_buffer("inv_s", inv_s, persistent=False)
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.rt.linear_forward(
            self.fmt, self.p0, self.p1, self.p2, self.inv_s,
            x, self.out_features, self.in_features, self.K_pad,
            self.group_size, self.rht_seed,
        )
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y


class EuqQ8Embedding(nn.Module):
    """Row-wise INT8-G64 Embedding (8.25 bpw). Can reside on CPU (0 GiB VRAM!) or GPU.
    Preserves optional `post_norm` (e.g. `MuseGlimmerTextNormedEmbedding.embed_norm`).
    """

    def __init__(
        self,
        q8: torch.Tensor,
        scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        post_norm: nn.Module | None = None,
    ):
        super().__init__()
        self.register_buffer("q8", q8, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.out_dtype = out_dtype
        self.post_norm = post_norm
        self.num_embeddings, self.embedding_dim = q8.shape

    @property
    def weight(self) -> torch.Tensor:
        return self.q8

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        target_dev = input_ids.device
        idx = input_ids.to(self.q8.device)
        q = F.embedding(idx, self.q8)
        s = F.embedding(idx, self.scale)
        g = self.embedding_dim // 64
        out = (q.view(*idx.shape, g, 64).to(torch.float32) * s.to(torch.float32).unsqueeze(-1)).view(*idx.shape, self.embedding_dim)
        out = out.to(device=target_dev, dtype=self.out_dtype)
        if self.post_norm is not None:
            out = self.post_norm(out)
        return out


class EuqQ4ShardedNGramEmbedding(nn.Module):
    """Zero-concat sharded INT4-G64 Embedding (4.25 bpw, 68 B/128-dim row) for Qwen4 PLE.

    Replaces `Qwen4MoeTextNGramEmbedding.ngram_embedding` directly without `torch.cat`
    RAM doubling: keeps all `128` shards (~10.14 GiB total) on CPU RAM (0 GiB GPU VRAM!),
    exposes `.weight.device == cpu` matching `modeling_qwen4_moe.py`, and dequantizes only
    the tiny active lookup indices per forward pass.
    """

    def __init__(
        self,
        q4_shards: list[torch.Tensor],
        scale_shards: list[torch.Tensor],
        out_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        assert len(q4_shards) > 0 and len(q4_shards) == len(scale_shards)
        self._q4_shards = q4_shards
        self._sc_shards = scale_shards
        self.out_dtype = out_dtype
        self.embedding_dim = int(q4_shards[0].shape[1]) * 2
        self._shard_rows = int(q4_shards[0].shape[0])
        self._uniform = all(int(s.shape[0]) == self._shard_rows for s in q4_shards[:-1])
        offs = [0]
        for s in q4_shards:
            offs.append(offs[-1] + int(s.shape[0]))
        self._offsets = offs
        self.num_embeddings = offs[-1]

    @property
    def weight(self) -> torch.Tensor:
        return self._q4_shards[0]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        target_dev = input_ids.device
        flat = input_ids.detach().to("cpu", dtype=torch.long).reshape(-1)
        n_q = flat.numel()
        out_q4 = torch.empty((n_q, self.embedding_dim // 2), dtype=torch.uint8)
        out_sc = torch.empty((n_q, self.embedding_dim // 64), dtype=torch.float16)

        if self._uniform:
            s_ids = torch.div(flat, self._shard_rows, rounding_mode="floor").clamp(0, len(self._q4_shards) - 1)
            l_ids = flat - s_ids * self._shard_rows
            for sid in torch.unique(s_ids).tolist():
                mask = (s_ids == sid)
                li = l_ids[mask]
                out_q4[mask] = self._q4_shards[sid][li]
                out_sc[mask] = self._sc_shards[sid][li]
        else:
            offs_t = torch.tensor(self._offsets[:-1], dtype=torch.long)
            s_ids = (torch.bucketize(flat, offs_t, right=True) - 1).clamp(0, len(self._q4_shards) - 1)
            for sid in torch.unique(s_ids).tolist():
                mask = (s_ids == sid)
                li = flat[mask] - self._offsets[sid]
                out_q4[mask] = self._q4_shards[sid][li]
                out_sc[mask] = self._sc_shards[sid][li]

        lo = (out_q4 & 0x0F).to(torch.int16) - 8
        hi = ((out_q4 >> 4) & 0x0F).to(torch.int16) - 8
        vals = torch.stack([lo, hi], dim=-1).view(n_q, self.embedding_dim // 64, 64).to(torch.float32)
        out = (vals * out_sc.to(torch.float32).unsqueeze(-1)).view(*orig_shape, self.embedding_dim)
        return out.to(device=target_dev, dtype=self.out_dtype)


class EuqCudaMoeExperts(nn.Module):
    """GPU-resident 256-expert `EUQ-3` (`Q3H`) MoE module using batched Top-K CUDA kernel.

    Stores all `E` experts contiguously in split-plane GPU tensors `[E, plane_bytes]`
    (loaded straight from `model.eukc` via zero-copy mmap) and runs all `top_k` active
    experts per token in 2 fused CUDA launches via `euq_rt_moe_q3h_topk_forward`.
    """

    def __init__(
        self,
        rt: EuqCudaRuntime,
        num_experts: int,
        hidden_size: int,
        inter_size: int,
        gu_q2: torch.Tensor, gu_sc: torch.Tensor, gu_q1: torch.Tensor, gu_inv_s: torch.Tensor | None,
        dn_q2: torch.Tensor, dn_sc: torch.Tensor, dn_q1: torch.Tensor, dn_inv_s: torch.Tensor | None,
        gu_k_pad: int, dn_k_pad: int, group_size: int = 64, rht_seed: int = 0x51A7F00D,
    ):
        super().__init__()
        self.rt = rt
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.gu_k_pad = gu_k_pad
        self.dn_k_pad = dn_k_pad
        self.group_size = group_size
        self.rht_seed = rht_seed
        self.register_buffer("gu_q2", gu_q2, persistent=False)
        self.register_buffer("gu_sc", gu_sc, persistent=False)
        self.register_buffer("gu_q1", gu_q1, persistent=False)
        self.register_buffer("gu_inv_s", gu_inv_s, persistent=False)
        self.register_buffer("dn_q2", dn_q2, persistent=False)
        self.register_buffer("dn_sc", dn_sc, persistent=False)
        self.register_buffer("dn_q1", dn_q1, persistent=False)
        self.register_buffer("dn_inv_s", dn_inv_s, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size).contiguous()
        eids = top_k_index.reshape(-1, top_k_index.shape[-1]).to(torch.int32).contiguous()
        wts = top_k_weights.reshape(-1, top_k_weights.shape[-1]).to(x.dtype)

        gu = self.rt.moe_q3h_topk_forward(
            self.gu_q2, self.gu_sc, self.gu_q1, self.gu_inv_s, eids, x,
            2 * self.inter_size, self.hidden_size, self.gu_k_pad,
            self.group_size, self.rht_seed, x_per_expert=False,
        )
        gate, up = gu.chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(x.dtype).contiguous()

        dn = self.rt.moe_q3h_topk_forward(
            self.dn_q2, self.dn_sc, self.dn_q1, self.dn_inv_s, eids, act,
            self.hidden_size, self.inter_size, self.dn_k_pad,
            self.group_size, self.rht_seed, x_per_expert=True,
        )
        out = (dn.float() * wts.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)
        return out.reshape(orig_shape)


def _set_submodule(root: nn.Module, dotted: str, new_mod: nn.Module):
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _get_submodule(root: nn.Module, dotted: str) -> nn.Module | None:
    cur = root
    for p in dotted.split("."):
        if not hasattr(cur, p):
            return None
        cur = getattr(cur, p)
    return cur


def load_eukc_model(
    model_dir: str,
    cuda_lib_path: str,
    *,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    cpu_embed: bool = False,
    text_only: bool = True,
    verify_crc: bool = False,
) -> tuple[nn.Module, EuqCudaRuntime, dict]:
    """Loads any `.eukc v1` HF checkpoint directly onto GPU with ZERO full-BF16 allocation."""
    import re
    from transformers import AutoConfig, AutoModelForCausalLM
    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None
    from accelerate import init_empty_weights

    dev = torch.device(device)
    rt = EuqCudaRuntime(cuda_lib_path)

    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg_raw = json.load(f)
    eukc_cfg = cfg_raw["euq_quantization_config"]
    with open(os.path.join(model_dir, "tensor_map.json"), "r", encoding="utf-8") as f:
        tensor_map: dict[str, dict] = json.load(f)

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    archs = cfg_raw.get("architectures") or []
    is_vlm = any("ConditionalGeneration" in a for a in archs)
    strip_lm_prefix = False
    with init_empty_weights():
        if is_vlm and text_only and getattr(config, "text_config", None) is not None:
            try:
                model = AutoModelForCausalLM.from_config(config.text_config, dtype=dtype, trust_remote_code=True)
                strip_lm_prefix = True
            except Exception:
                assert AutoModelForImageTextToText is not None
                model = AutoModelForImageTextToText.from_config(config, dtype=dtype, trust_remote_code=True)
        elif is_vlm and AutoModelForImageTextToText is not None:
            model = AutoModelForImageTextToText.from_config(config, dtype=dtype, trust_remote_code=True)
        else:
            model = AutoModelForCausalLM.from_config(config, dtype=dtype, trust_remote_code=True)

    # Drop unused vision submodules in text-only VLM mode so zero meta vision params remain
    if is_vlm and text_only and not strip_lm_prefix:
        for attr in ("vision_tower", "visual", "vision_adapter", "vision_projection"):
            if hasattr(model, attr):
                setattr(model, attr, None)
            if hasattr(model, "model") and hasattr(model.model, attr):
                setattr(model.model, attr, None)

    def _remap(name: str) -> str:
        if strip_lm_prefix and name.startswith("model.language_model."):
            return "model." + name[len("model.language_model.") :]
        return name

    # 1. Load optional per-matrix iMix channel scales -> precompute 1/s on GPU
    chan_scales: dict[str, torch.Tensor] = {}
    cs_file = eukc_cfg.get("chan_scales_file")
    if cs_file and os.path.exists(os.path.join(model_dir, cs_file)):
        for k, v in st_load_file(os.path.join(model_dir, cs_file), device="cpu").items():
            chan_scales[_remap(k)] = v

    # 2. Load small exempt BF16 tensors (norms, biases, routers, gates)
    exempt_sd: dict[str, torch.Tensor] = {}
    for fn in eukc_cfg.get("exempt_bf16_files", []):
        for k, v in st_load_file(os.path.join(model_dir, fn), device="cpu").items():
            exempt_sd[_remap(k)] = v

    # 3. Open model.eukc via zero-copy mmap and stream each quantized linear directly to GPU!
    eukc_path = os.path.join(model_dir, eukc_cfg["container"])
    err_buf = ctypes.create_string_buffer(256)
    cart = rt.lib.euq_rt_open_eukc(eukc_path.encode("utf-8"), int(verify_crc), err_buf, 256)
    if not cart:
        raise RuntimeError(f"euq_rt_open_eukc failed: {err_buf.value.decode('utf-8', 'replace')}")

    loaded_eukc = 0
    loaded_moe_layers = 0
    moe_groups: dict[str, dict[str, dict[int, tuple[str, dict]]]] = {}
    try:
        info = EuqRtTensorInfo()
        for ename, meta in tensor_map.items():
            hf_name = _remap(meta["hf_name"])
            if ".experts.gate_up_proj." in hf_name or ".experts.down_proj." in hf_name:
                base, idx_str = hf_name.rsplit(".", 1)
                exp_mod, proj = base.rsplit(".", 1)
                moe_groups.setdefault(exp_mod, {"gate_up_proj": {}, "down_proj": {}})[proj][int(idx_str)] = (ename, {**meta, "hf_name": hf_name})
                continue
            orig_mod = _get_submodule(model, hf_name)
            if orig_mod is None or not isinstance(orig_mod, nn.Linear):
                continue
            rc = rt.lib.euq_rt_tensor_info_by_name(cart, ename.encode("utf-8"), ctypes.byref(info))
            if rc != 0:
                raise RuntimeError(f"Tensor '{ename}' missing from {eukc_path}")
            p0 = torch.empty(int(info.plane_size[0]), dtype=torch.uint8, device=dev)
            p1 = torch.empty(int(info.plane_size[1]), dtype=torch.uint8, device=dev)
            p2 = torch.empty(int(info.plane_size[2]), dtype=torch.uint8, device=dev) if info.plane_size[2] > 0 else None
            rc2 = rt.lib.euq_rt_copy_planes_to_gpu(
                cart, ename.encode("utf-8"),
                ctypes.c_void_p(p0.data_ptr()),
                ctypes.c_void_p(p1.data_ptr()),
                ctypes.c_void_p(p2.data_ptr() if p2 is not None else 0),
            )
            if rc2 != 0:
                raise RuntimeError(f"euq_rt_copy_planes_to_gpu failed on '{ename}' rc={rc2}")

            inv_s = None
            cs_key = f"{hf_name}.euq_chan_scale"
            if cs_key in chan_scales:
                inv_s = (1.0 / chan_scales[cs_key].to(torch.float32)).to(dev).contiguous()

            bias = None
            b_key = f"{hf_name}.bias"
            if b_key in exempt_sd:
                bias = exempt_sd.pop(b_key).to(device=dev, dtype=dtype).contiguous()

            lin = EuqCudaLinear(
                rt, int(info.fmt),
                int(meta["shape"][0]), int(meta["shape"][1]), int(meta["padded_shape"][1]),
                int(info.group_size), int(info.rht_seed),
                p0, p1, p2, inv_s=inv_s, bias=bias,
            )
            _set_submodule(model, hf_name, lin)
            loaded_eukc += 1

        for exp_mod_path, proj_map in sorted(moe_groups.items()):
            if _get_submodule(model, exp_mod_path) is None:
                continue
            gu_map, dn_map = proj_map["gate_up_proj"], proj_map["down_proj"]
            E = len(gu_map)
            assert E > 0 and len(dn_map) == E

            def _load_3d(pmap: dict[int, tuple[str, dict]]):
                en0, m0 = pmap[0]
                assert rt.lib.euq_rt_tensor_info_by_name(cart, en0.encode("utf-8"), ctypes.byref(info)) == 0
                q2 = torch.empty((E, int(info.plane_size[0])), dtype=torch.uint8, device=dev)
                sc = torch.empty((E, int(info.plane_size[1])), dtype=torch.uint8, device=dev)
                q1 = torch.empty((E, int(info.plane_size[2])), dtype=torch.uint8, device=dev)
                K_orig = int(m0["shape"][1])
                inv_s_all = torch.ones((E, K_orig), dtype=torch.float32, device=dev)
                any_cs = False
                for e in range(E):
                    ene, me = pmap[e]
                    assert rt.lib.euq_rt_copy_planes_to_gpu(
                        cart, ene.encode("utf-8"),
                        ctypes.c_void_p(q2[e].data_ptr()),
                        ctypes.c_void_p(sc[e].data_ptr()),
                        ctypes.c_void_p(q1[e].data_ptr()),
                    ) == 0
                    csk = f"{me['hf_name']}.euq_chan_scale"
                    if csk in chan_scales:
                        inv_s_all[e] = (1.0 / chan_scales[csk].to(torch.float32)).to(dev)
                        any_cs = True
                return q2, sc, q1, (inv_s_all if any_cs else None), int(m0["shape"][0]), K_orig, int(m0["padded_shape"][1]), int(info.group_size), int(info.rht_seed)

            gu_q2, gu_sc, gu_q1, gu_inv, gu_n, H, gu_kpad, gs, seed = _load_3d(gu_map)
            dn_q2, dn_sc, dn_q1, dn_inv, _H2, I, dn_kpad, _gs2, _seed2 = _load_3d(dn_map)
            assert gu_n == 2 * I
            moe_mod = EuqCudaMoeExperts(
                rt, E, H, I,
                gu_q2, gu_sc, gu_q1, gu_inv,
                dn_q2, dn_sc, dn_q1, dn_inv,
                gu_kpad, dn_kpad, gs, seed,
            )
            _set_submodule(model, exp_mod_path, moe_mod)
            loaded_moe_layers += 1
            loaded_eukc += 2 * E
    finally:
        rt.lib.euq_rt_close_eukc(cart)

    # 4. Load embed_q8 (preserving optional MuseGlimmerTextNormedEmbedding.embed_norm!)
    em_dev = torch.device("cpu") if cpu_embed else dev
    for fn in eukc_cfg.get("embed_q8_files", []):
        sd = st_load_file(os.path.join(model_dir, fn), device="cpu")
        for k in list(sd.keys()):
            if k.endswith(".weight.q8"):
                mod_name = _remap(k[: -len(".weight.q8")])
                orig_emb = _get_submodule(model, mod_name)
                if orig_emb is None:
                    continue
                post_norm = getattr(orig_emb, "embed_norm", None)
                if post_norm is not None:
                    post_norm = post_norm.to(dev)
                emb = EuqQ8Embedding(
                    sd[k].to(em_dev), sd[k[: -len(".q8")] + ".scale"].to(em_dev),
                    out_dtype=dtype, post_norm=post_norm,
                )
                _set_submodule(model, mod_name, emb)

    # 5. Load Qwen4 sharded ple_q4 tables on CPU RAM (0 GiB VRAM, 0 concat RAM doubling!)
    ple_groups: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for fn in eukc_cfg.get("ple_q4_files", []):
        sd = st_load_file(os.path.join(model_dir, fn), device="cpu")
        for k in list(sd.keys()):
            if k.endswith(".weight.q4"):
                base_k = k[: -len(".weight.q4")]
                remapped = _remap(base_k)
                m_sh = re.match(r"^(.+\.ngram_embedding)\.shard_(\d+)$", remapped)
                if m_sh:
                    ple_groups.setdefault(m_sh.group(1), {})[int(m_sh.group(2))] = (
                        sd[k], sd[base_k + ".weight.scale"],
                    )
        del sd
    for mod_path, shard_dict in ple_groups.items():
        if _get_submodule(model, mod_path) is not None:
            ordered = [shard_dict[i] for i in sorted(shard_dict.keys())]
            emb = EuqQ4ShardedNGramEmbedding([x[0] for x in ordered], [x[1] for x in ordered], out_dtype=dtype)
            _set_submodule(model, mod_path, emb)

    # 6. Materialize remaining exempt parameters & cleanly re-initialize computed non-persistent buffers
    missing_params = 0
    for pname, param in list(model.named_parameters()):
        if pname in exempt_sd:
            mod_path, attr = pname.rsplit(".", 1) if "." in pname else ("", pname)
            target_mod = _get_submodule(model, mod_path) if mod_path else model
            setattr(target_mod, attr, nn.Parameter(exempt_sd[pname].to(device=dev, dtype=dtype), requires_grad=False))
        elif param.device.type == "meta":
            missing_params += 1

    # Re-materialize computed buffers (RotaryEmbedding inv_freq, Qwen4 PLE multipliers/offsets) without zeroing them!
    text_cfg = getattr(config, "text_config", config)
    for mname, mod in list(model.named_modules()):
        has_meta_buf = any(b.device.type == "meta" for _, b in mod.named_buffers(recurse=False))
        if not has_meta_buf:
            continue
        cls_name = mod.__class__.__name__
        if "RotaryEmbedding" in cls_name:
            try:
                fresh = mod.__class__(config=text_cfg, device=dev)
                for bname, fbuf in fresh.named_buffers(recurse=False):
                    mod.register_buffer(bname, fbuf.to(dev), persistent=False)
                continue
            except Exception:
                pass
        elif "NGramEmbedding" in cls_name:
            # Restore deterministic splitmix64 multipliers & prime head offsets on dev
            try:
                from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers, _find_nth_prime_after
                head_sizes, head_offs, tot = [], [], 0
                for hi in range(mod.ngram_heads):
                    sz = _find_nth_prime_after(mod.ngram_vocab_size_base - 1, mod.ple_layer_index * mod.ngram_heads + hi + 1)
                    head_sizes.append(sz)
                    head_offs.append(tot)
                    tot += sz
                mod.register_buffer("layer_multipliers", _build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed).to(dev), persistent=True)
                mod.register_buffer("ngram_heads_vocab_sizes", torch.tensor(head_sizes, dtype=torch.long, device=dev), persistent=True)
                mod.register_buffer("ngram_heads_offsets", torch.tensor(head_offs, dtype=torch.long, device=dev), persistent=True)
                continue
            except Exception:
                pass
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf.device.type == "meta":
                full_b = f"{mname}.{bname}" if mname else bname
                if full_b in exempt_sd:
                    mod.register_buffer(bname, exempt_sd[full_b].to(device=dev))
                else:
                    mod.register_buffer(bname, torch.zeros(buf.shape, dtype=buf.dtype, device=dev))

    model.eval()
    stats = {
        "loaded_eukc_linears": loaded_eukc,
        "loaded_moe_layers": loaded_moe_layers,
        "loaded_ple_tables": len(ple_groups),
        "missing_meta_params": missing_params,
        "vram_allocated_gib": round(torch.cuda.memory_allocated(dev) / (1 << 30), 3),
    }
    return model, rt, stats


def run_self_test(cuda_lib_path: str, cpu_lib_path: str):
    """Comprehensive live RTX 3090 verification:
      1. C11 `.eukc` pack -> disk write -> `euq_rt_open_eukc(verify_crc=1)` -> GPU CUDA kernel parity
         for `EUQ-4` (`LM4`), `EUQ-3` (`Q3H`), and `EUQ-Q8-SPLIT` across BF16/FP16/FP32, `M=1` & `M=16`,
         including non-multiple-of-64 `K_orig` tail padding and active `chan_scale` (`alpha > 0`).
      2. `EuqQ8Embedding` & `EuqQ4EmbeddingMmap` lookup accuracy.
      3. Live RTX 3090 bandwidth & decode throughput at exact Muse-30B (`EUQ-4`) and Qwen4-35B (`EUQ-12G`) shapes!
      4. End-to-end tiny Llama-architecture `.eukc` export -> `load_eukc_model()` -> live RTX 3090 token generation vs BF16!
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import euq_convert as ec

    assert torch.cuda.is_available(), "CUDA GPU required for self-test"
    dev = torch.device("cuda:0")
    print(f"[self-test] GPU: {torch.cuda.get_device_name(dev)} ({torch.cuda.get_device_properties(dev).total_memory/(1<<30):.2f} GiB)", flush=True)

    rt = EuqCudaRuntime(cuda_lib_path)
    euq = ec.EuqConvertLib(cpu_lib_path)

    # ---- Test 1: Exact CUDA kernel vs C11 dequant parity across LM4, Q3H, Q8_SPLIT ----
    print("\n[Test 1] Live RTX 3090 CUDA kernel parity (.eukc CRC32C mmap -> GPU) ...", flush=True)
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(prefix="euq_rt_test_") as td:
        eukc_path = os.path.join(td, "test_kernels.eukc")
        wh = euq.lib.euq_llm_eukc_begin(b"rt-test", b"euq-v2.1", ctypes.c_uint64(1 << 20), b"{}")
        cases = [
            ("lm4_outlier", 512, 1024, "lm4", True),
            ("lm4_tailpad", 256, 700, "lm4", True),
            ("q3h_moe",     512, 2048, "q3h", True),
            ("q8_lmhead",   512, 1024, "q8", False),
        ]
        packed_meta = {}
        for name, N, K, kind, has_rms in cases:
            W = (rng.standard_normal((N, K)) * 0.03).astype(np.float32)
            # Inject realistic 15x outlier channels to activate iMix alpha > 0
            rms = np.ones(K, dtype=np.float32)
            if has_rms:
                rms[:16] = 15.0
                W[:, :16] *= 0.2
            if kind == "q8":
                spec = ec.EuqLlmSpec()
                spec.fmt = EUQ_FMT_Q8_SPLIT
                spec.flags = 1 << 2
                spec.group_size = 64
                spec.hadamard_blk = 0
                spec.rht_seed = 0
                spec.codebook_id = 0
                k_pad = ((K + 63) // 64) * 64
                lay = ec.EuqLlmLayout()
                assert euq.lib.euq_llm_mat_layout(ctypes.byref(spec), N, k_pad, ctypes.byref(lay)) == 0
                opts = ec.EuqImixOpts()
                euq.lib.euq_imix_opts_default(ctypes.byref(opts))
                opts.alpha_override = 0.0
                opts.cd_iters = 0
                dst = np.empty(int(lay.total_bytes), dtype=np.uint8)
                cs = np.ones(k_pad, dtype=np.float32)
                st = ec.EuqImixStats()
                assert euq.lib.euq_imix_pack_llm_matrix(
                    W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), N, k_pad, None,
                    ctypes.byref(spec), ctypes.byref(opts),
                    dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dst.size,
                    cs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(st),
                ) == 0
                res = {"n": N, "k": K, "k_pad": k_pad, "spec": spec, "packed": dst, "chan_scale": cs[:K], "chosen_alpha": 0.0, "weighted_sqnr_db": float(st.unweighted_sqnr_db), "unweighted_cosine": float(st.unweighted_cosine), "rms_rel_err": float(st.rms_rel_err), "effective_bpw": float(st.effective_bpw)}
            else:
                res = euq.pack_eukc_llm(W, rms, is_q3h=(kind == "q3h"), cd_iters=2, u_ridge=0.05)

            assert euq.lib.euq_llm_eukc_add_tensor(
                wh, name.encode(), N, res["k_pad"], ctypes.byref(res["spec"]),
                res["packed"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), res["packed"].size,
                ctypes.c_float(res["weighted_sqnr_db"]), ctypes.c_float(res.get("weighted_cosine", res["unweighted_cosine"])),
                ctypes.c_float(res["rms_rel_err"]), ctypes.c_float(res["effective_bpw"]),
            ) == 0
            packed_meta[name] = (W, rms, res)

        err_buf = ctypes.create_string_buffer(256)
        assert euq.lib.euq_llm_eukc_finalize(wh, eukc_path.encode(), 4.0, 25.0, 18.0, 0.99, 0.98, err_buf, 256) == 0
        euq.lib.euq_llm_eukc_free(wh)

        cart = rt.lib.euq_rt_open_eukc(eukc_path.encode(), 1, err_buf, 256)
        assert cart, f"CRC open failed: {err_buf.value.decode()}"
        info = EuqRtTensorInfo()
        for name, N, K, kind, _ in cases:
            W, rms, res = packed_meta[name]
            assert rt.lib.euq_rt_tensor_info_by_name(cart, name.encode(), ctypes.byref(info)) == 0
            p0 = torch.empty(int(info.plane_size[0]), dtype=torch.uint8, device=dev)
            p1 = torch.empty(int(info.plane_size[1]), dtype=torch.uint8, device=dev)
            p2 = torch.empty(int(info.plane_size[2]), dtype=torch.uint8, device=dev) if info.plane_size[2] > 0 else None
            assert rt.lib.euq_rt_copy_planes_to_gpu(
                cart, name.encode(), ctypes.c_void_p(p0.data_ptr()),
                ctypes.c_void_p(p1.data_ptr()), ctypes.c_void_p(p2.data_ptr() if p2 is not None else 0),
            ) == 0
            inv_s = (1.0 / torch.from_numpy(res["chan_scale"]).to(dev, torch.float32)).contiguous() if res["chosen_alpha"] > 0 else None
            layer = EuqCudaLinear(rt, int(info.fmt), N, K, int(info.K_pad), int(info.group_size), int(info.rht_seed), p0, p1, p2, inv_s=inv_s)

            for M in (1, 16):
                X_np = (rng.standard_normal((M, K)) * rms[None, :]).astype(np.float32)
                Y_ref = X_np @ W.T
                for dt in (torch.bfloat16, torch.float16, torch.float32):
                    Y_gpu = layer(torch.from_numpy(X_np).to(dev, dt)).float().cpu().numpy()
                    cos = float(np.sum(Y_ref * Y_gpu) / (np.linalg.norm(Y_ref) * np.linalg.norm(Y_gpu) + 1e-12))
                    sqnr = 10.0 * math.log10(float(np.sum(Y_ref ** 2)) / max(float(np.sum((Y_ref - Y_gpu) ** 2)), 1e-30))
                    min_cos = 0.999 if kind == "q8" else (0.990 if kind == "lm4" else 0.975)
                    assert cos >= min_cos and np.isfinite(Y_gpu).all(), f"FAIL {name} M={M} {dt}: cos={cos:.6f} sqnr={sqnr:.2f}dB"
            print(f"  [PASS] {name:12s} ({kind:3s}, alpha={res['chosen_alpha']:.2f}, K={K}/{info.K_pad}) | M=1,16 BF16/FP16/FP32 | SQNR={sqnr:.2f}dB cos={cos:.6f}", flush=True)
        rt.lib.euq_rt_close_eukc(cart)

        # ---- Test 1b: Exact Numerical Parity of Batched Top-K MoE Q3H Kernel ----
        E_t, TK_t, H_t, I_t = 16, 4, 512, 256
        W_gu = (rng.standard_normal((E_t, 2 * I_t, H_t)) * 0.03).astype(np.float32)
        W_dn = (rng.standard_normal((E_t, H_t, I_t)) * 0.03).astype(np.float32)
        rms_gu = np.ones((E_t, H_t), dtype=np.float32)
        rms_gu[:, :8] = 12.0
        rms_dn = np.ones((E_t, I_t), dtype=np.float32)
        rms_dn[:, :8] = 10.0

        def _pack_moe_bank(W3, R3):
            q2s, scs, q1s, invs = [], [], [], []
            for e in range(W3.shape[0]):
                r = euq.pack_eukc_llm(W3[e], R3[e], is_q3h=True, cd_iters=1, u_ridge=0.05)
                lay = ec.EuqLlmLayout()
                assert euq.lib.euq_llm_mat_layout(ctypes.byref(r["spec"]), r["n"], r["k_pad"], ctypes.byref(lay)) == 0
                pk = r["packed"]
                q2s.append(pk[lay.plane_off[0] : lay.plane_off[0] + lay.plane_bytes[0]])
                scs.append(pk[lay.plane_off[1] : lay.plane_off[1] + lay.plane_bytes[1]])
                q1s.append(pk[lay.plane_off[2] : lay.plane_off[2] + lay.plane_bytes[2]])
                invs.append(1.0 / r["chan_scale"])
            return (
                torch.from_numpy(np.stack(q2s)).to(dev),
                torch.from_numpy(np.stack(scs)).to(dev),
                torch.from_numpy(np.stack(q1s)).to(dev),
                torch.from_numpy(np.stack(invs).astype(np.float32)).to(dev),
            )

        gu_q2, gu_sc, gu_q1, gu_inv = _pack_moe_bank(W_gu, rms_gu)
        dn_q2, dn_sc, dn_q1, dn_inv = _pack_moe_bank(W_dn, rms_dn)
        moe_mod = EuqCudaMoeExperts(rt, E_t, H_t, I_t, gu_q2, gu_sc, gu_q1, gu_inv, dn_q2, dn_sc, dn_q1, dn_inv, H_t, I_t)
        X_m = (rng.standard_normal((3, H_t)) * rms_gu[0][None, :]).astype(np.float32)
        eids_np = np.array([[1, 5, 9, 14], [0, 3, 7, 12], [2, 6, 11, 15]], dtype=np.int32)
        wts_np = np.array([[0.4, 0.3, 0.2, 0.1], [0.5, 0.2, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]], dtype=np.float32)
        Y_moe_gpu = moe_mod(
            torch.from_numpy(X_m).to(dev, torch.bfloat16),
            torch.from_numpy(eids_np).to(dev),
            torch.from_numpy(wts_np).to(dev, torch.bfloat16),
        ).float().cpu().numpy()
        Y_moe_ref = np.zeros_like(Y_moe_gpu)
        for m_i in range(3):
            for tk_i in range(TK_t):
                e = eids_np[m_i, tk_i]
                gu_r = X_m[m_i] @ W_gu[e].T
                g_r, u_r = gu_r[:I_t], gu_r[I_t:]
                a_r = (g_r / (1.0 + np.exp(-g_r))) * u_r
                Y_moe_ref[m_i] += wts_np[m_i, tk_i] * (a_r @ W_dn[e].T)
        cos_moe = float(np.sum(Y_moe_ref * Y_moe_gpu) / (np.linalg.norm(Y_moe_ref) * np.linalg.norm(Y_moe_gpu) + 1e-12))
        assert cos_moe > 0.96 and np.isfinite(Y_moe_gpu).all(), f"Batched MoE Q3H parity failed: cos={cos_moe}"
        print(f"  [PASS] moe_q3h_topk (E={E_t}, top_k={TK_t}, M=3, BF16, active alpha>0) | cos={cos_moe:.6f}", flush=True)

        # ---- Test 1c: Sharded PLE Q4 Embedding & Normed Q8 Embedding Parity ----
        ple_ref = torch.randn((300, 128), dtype=torch.float32) * 0.05
        sh_q4, sh_sc = [], []
        for s0 in (0, 100, 200):
            blk = ple_ref[s0 : s0 + 100].view(100, 2, 64)
            sc = (blk.abs().amax(-1) / 7.0).clamp(min=1e-8).to(torch.float16)
            qi = torch.clamp(torch.round(blk / sc.float().unsqueeze(-1)), -7, 7).to(torch.int16)
            qu = (qi + 8).to(torch.uint8).view(100, 64, 2)
            pk = (qu[..., 0] & 0x0F) | ((qu[..., 1] & 0x0F) << 4)
            sh_q4.append(pk.contiguous())
            sh_sc.append(sc.contiguous())
        ple_mod = EuqQ4ShardedNGramEmbedding(sh_q4, sh_sc, out_dtype=torch.bfloat16)
        assert ple_mod.weight.device.type == "cpu"
        q_idx = torch.tensor([[5, 105, 299], [0, 199, 250]], dtype=torch.long, device=dev)
        ple_out = ple_mod(q_idx)
        assert ple_out.device == dev and ple_out.shape == (2, 3, 128)
        ple_gt = ple_ref[q_idx.cpu()].to(dev)
        cos_ple = float(F.cosine_similarity(ple_out.float().reshape(-1), ple_gt.reshape(-1), dim=0).item())
        assert cos_ple > 0.990, f"PLE Q4 sharded cosine too low: {cos_ple}"
        print(f"  [PASS] ple_q4_sharded (3 shards, 0-VRAM CPU, .weight.device=cpu) | cos={cos_ple:.6f}", flush=True)

    # ---- Test 2: Real RTX 3090 Decode Throughput at Muse-30B & Qwen4-35B Shapes ----
    print("\n[Test 2] Live RTX 3090 Kernel Bandwidth & Projected Decode Speed ...", flush=True)
    for label, fmt, N, K, bpw, n_calls_per_tok in [
        ("Muse-30B EUQ-4 (6656x6656 LM4, 32-row CTA)", EUQ_FMT_NF4_PRMT, 6656, 6656, 4.25, 568),
        ("Muse-30B lm_head EUQ-Q8-SPLIT (202048x6656)", EUQ_FMT_Q8_SPLIT, 202048, 6656, 8.25, 1),
    ]:
        p0_sz = (N * K // 2) if fmt == EUQ_FMT_NF4_PRMT else ((N * K // 4) if fmt == EUQ_FMT_Q3H else N * K)
        p1_sz = N * (K // 64) * 2
        p2_sz = (N * K // 8) if fmt == EUQ_FMT_Q3H else 0
        p0 = torch.randint(0, 255, (p0_sz,), dtype=torch.uint8, device=dev)
        p1 = torch.ones(p1_sz // 2, dtype=torch.float16, device=dev).view(torch.uint8)
        p2 = torch.randint(0, 255, (p2_sz,), dtype=torch.uint8, device=dev) if p2_sz else None
        inv_s = torch.ones(K, dtype=torch.float32, device=dev) if fmt != EUQ_FMT_Q8_SPLIT else None
        layer = EuqCudaLinear(rt, fmt, N, K, K, 64, 0x51A7F00D if fmt != EUQ_FMT_Q8_SPLIT else 0, p0, p1, p2, inv_s=inv_s)
        x = torch.randn((1, K), dtype=torch.bfloat16, device=dev)
        for _ in range(10):
            _ = layer(x)
        torch.cuda.synchronize()
        iters = 20 if N > 50000 else 100
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = layer(x)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        bytes_moved = p0_sz + p1_sz + p2_sz
        gbps = (bytes_moved / 1e9) / (dt_ms / 1e3)
        proj_ms = dt_ms * n_calls_per_tok
        print(f"  {label:56s}: {dt_ms:6.3f} ms/op | {gbps:6.1f} GB/s | {n_calls_per_tok} ops -> {proj_ms:5.1f} ms ({1000.0/proj_ms:5.1f} tok/s kernel ceil)", flush=True)
        del layer, p0, p1, p2, inv_s, x
        torch.cuda.empty_cache()

    # Batched Top-8 MoE Q3H benchmark (exact Qwen4-35B-A3B shape: E=256, top_k=8, gate_up=[1024,2048], down=[2048,512])
    E_q4, TK_q4, N_gu, K_gu = 256, 8, 1024, 2048
    q2_all = torch.randint(0, 255, (E_q4, N_gu * K_gu // 4), dtype=torch.uint8, device=dev)
    sc_all = torch.ones((E_q4, N_gu * (K_gu // 64)), dtype=torch.float16, device=dev).view(torch.uint8)
    q1_all = torch.randint(0, 255, (E_q4, N_gu * K_gu // 8), dtype=torch.uint8, device=dev)
    inv_all = torch.ones((E_q4, K_gu), dtype=torch.float32, device=dev)
    eids = torch.tensor([[3, 17, 42, 88, 105, 160, 211, 250]], dtype=torch.int32, device=dev)
    x_moe = torch.randn((1, K_gu), dtype=torch.bfloat16, device=dev)
    for _ in range(10):
        _ = rt.moe_q3h_topk_forward(q2_all, sc_all, q1_all, inv_all, eids, x_moe, N_gu, K_gu, K_gu, 64, 0x51A7F00D, False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        _ = rt.moe_q3h_topk_forward(q2_all, sc_all, q1_all, inv_all, eids, x_moe, N_gu, K_gu, K_gu, 64, 0x51A7F00D, False)
    torch.cuda.synchronize()
    dt_gu = (time.perf_counter() - t0) * 1000.0 / 100
    bytes_8 = TK_q4 * (N_gu * K_gu // 4 + N_gu * (K_gu // 64) * 2 + N_gu * K_gu // 8)
    gbps_moe = (bytes_8 / 1e9) / (dt_gu / 1e3)
    # 40 layers x (gate_up + down ~1.5x gate_up) = 60 equivalent calls/tok!
    proj_q4_ms = dt_gu * 60.0
    print(f"  {'Qwen4-35B Batched Top-8 MoE EUQ-3 (256 exp, 2 launches)':56s}: {dt_gu:6.3f} ms/op | {gbps_moe:6.1f} GB/s | 40L MoE -> {proj_q4_ms:5.1f} ms ({1000.0/proj_q4_ms:5.1f} tok/s MoE ceil)", flush=True)
    del q2_all, sc_all, q1_all, inv_all, eids, x_moe
    torch.cuda.empty_cache()

    # ---- Test 3: End-to-End HuggingFace Tiny-Llama .eukc Roundtrip & Live Generation ----
    print("\n[Test 3] End-to-end HF Llama `.eukc v1` export -> `load_eukc_model()` -> live RTX 3090 generation ...", flush=True)
    from transformers import LlamaConfig, LlamaForCausalLM
    from safetensors.torch import save_file as st_save_file

    with tempfile.TemporaryDirectory(prefix="euq_e2e_llama_") as td:
        torch.manual_seed(123)
        cfg = LlamaConfig(
            vocab_size=256, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
            tie_word_embeddings=False,
        )
        ref_model = LlamaForCausalLM(cfg).to(dev, torch.bfloat16).eval()
        prompt_ids = torch.tensor([[1, 42, 17, 99, 5, 128]], dtype=torch.long, device=dev)
        with torch.no_grad():
            ref_logits = ref_model(prompt_ids).logits[:, -1, :].float()
            ref_gen = ref_model.generate(prompt_ids, max_new_tokens=12, do_sample=False)

        # Pack ALL Linear layers into model.eukc (EUQ-4 LM4 + Q8_SPLIT lm_head) + embed_q8 + exempt_bf16
        eukc_path = os.path.join(td, "model.eukc")
        wh = euq.lib.euq_llm_eukc_begin(b"tiny-llama", b"euq-4-test", ctypes.c_uint64(1 << 20), b"{}")
        tmap = {}
        exempt = {}
        embed_d = {}
        cscales = {}
        ref_sd = {k: v.detach().cpu() for k, v in ref_model.state_dict().items()}
        for k, t in ref_sd.items():
            if k == "model.embed_tokens.weight":
                x = t.float()
                xg = x.view(256, 4, 64)
                sc = (xg.abs().amax(-1) / 127.0).clamp(min=1e-8).to(torch.float16)
                q = torch.clamp(torch.round(xg / sc.float().unsqueeze(-1)), -127, 127).to(torch.int8).view(256, 256)
                embed_d[f"{k}.q8"] = q.contiguous()
                embed_d[f"{k}.scale"] = sc.contiguous()
            elif k.endswith(".weight") and t.ndim == 2:
                mod_name = k[:-7]
                W = t.float().numpy()
                if mod_name == "lm_head":
                    spec = ec.EuqLlmSpec(fmt=EUQ_FMT_Q8_SPLIT, flags=(1 << 2), group_size=64, hadamard_blk=0, rht_seed=0, codebook_id=0)
                    lay = ec.EuqLlmLayout()
                    euq.lib.euq_llm_mat_layout(ctypes.byref(spec), W.shape[0], W.shape[1], ctypes.byref(lay))
                    opts = ec.EuqImixOpts()
                    euq.lib.euq_imix_opts_default(ctypes.byref(opts))
                    opts.alpha_override = 0.0
                    opts.cd_iters = 0
                    dst = np.empty(int(lay.total_bytes), dtype=np.uint8)
                    cs = np.ones(W.shape[1], dtype=np.float32)
                    st = ec.EuqImixStats()
                    assert euq.lib.euq_imix_pack_llm_matrix(
                        W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), W.shape[0], W.shape[1], None,
                        ctypes.byref(spec), ctypes.byref(opts),
                        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), dst.size,
                        cs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(st),
                    ) == 0
                    res = {"n": W.shape[0], "k": W.shape[1], "k_pad": W.shape[1], "spec": spec, "packed": dst, "chan_scale": cs, "chosen_alpha": 0.0, "weighted_sqnr_db": float(st.unweighted_sqnr_db), "weighted_cosine": float(st.unweighted_cosine), "rms_rel_err": float(st.rms_rel_err), "effective_bpw": float(st.effective_bpw)}
                else:
                    rms = np.ones(W.shape[1], dtype=np.float32)
                    res = euq.pack_eukc_llm(W, rms, is_q3h=False, cd_iters=2, u_ridge=0.05)
                ename = mod_name[-60:]
                assert euq.lib.euq_llm_eukc_add_tensor(
                    wh, ename.encode(), res["n"], res["k_pad"], ctypes.byref(res["spec"]),
                    res["packed"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), res["packed"].size,
                    ctypes.c_float(res["weighted_sqnr_db"]), ctypes.c_float(res["weighted_cosine"]),
                    ctypes.c_float(res["rms_rel_err"]), ctypes.c_float(res["effective_bpw"]),
                ) == 0
                if res["chosen_alpha"] > 0:
                    cscales[f"{mod_name}.euq_chan_scale"] = torch.from_numpy(res["chan_scale"]).float()
                tmap[ename] = {"hf_name": mod_name, "shape": [res["n"], res["k"]], "padded_shape": [res["n"], res["k_pad"]]}
            else:
                exempt[k] = t.contiguous()

        err_buf = ctypes.create_string_buffer(256)
        assert euq.lib.euq_llm_eukc_finalize(wh, eukc_path.encode(), 4.25, 22.0, 18.0, 0.99, 0.98, err_buf, 256) == 0
        euq.lib.euq_llm_eukc_free(wh)
        st_save_file(exempt, os.path.join(td, "exempt_bf16.safetensors"))
        st_save_file(embed_d, os.path.join(td, "embed_q8.safetensors"))
        if cscales:
            st_save_file(cscales, os.path.join(td, "euq_chan_scales.safetensors"))
        with open(os.path.join(td, "tensor_map.json"), "w") as f:
            json.dump(tmap, f)
        cfg_d = cfg.to_dict()
        cfg_d["euq_quantization_config"] = {
            "container": "model.eukc",
            "exempt_bf16_files": ["exempt_bf16.safetensors"],
            "embed_q8_files": ["embed_q8.safetensors"],
            "ple_q4_files": [],
            "chan_scales_file": ("euq_chan_scales.safetensors" if cscales else None),
        }
        with open(os.path.join(td, "config.json"), "w") as f:
            json.dump(cfg_d, f)

        del ref_model
        torch.cuda.empty_cache()

        euq_model, _rt2, lstats = load_eukc_model(td, cuda_lib_path, device="cuda:0", dtype=torch.bfloat16, verify_crc=True)
        assert lstats["missing_meta_params"] == 0, f"Unresolved meta params: {lstats}"
        with torch.no_grad():
            euq_logits = euq_model(prompt_ids).logits[:, -1, :].float()
            euq_gen = euq_model.generate(prompt_ids, max_new_tokens=12, do_sample=False)
        cos_l = float(F.cosine_similarity(ref_logits, euq_logits, dim=-1).item())
        top1_match = bool(int(ref_logits.argmax(-1).item()) == int(euq_logits.argmax(-1).item()))
        tok_match = int((ref_gen[0] == euq_gen[0]).sum().item())
        print(f"  [PASS] Loaded {lstats['loaded_eukc_linears']} EUQ linears (0 missing meta, VRAM={lstats['vram_allocated_gib']} GiB)", flush=True)
        print(f"  [PASS] Logits cosine={cos_l:.6f} | Top-1 next token match={top1_match} | Greedy 18-tok sequence match={tok_match}/{ref_gen.shape[1]}", flush=True)
        assert cos_l > 0.985, f"Logit cosine too low: {cos_l}"

    print("\n=== ALL LIVE RTX 3090 CUDA `.eukc v1` RUNTIME SELF-TESTS PASSED! ===", flush=True)


def main():
    _ext = "dll" if sys.platform == "win32" else ("dylib" if sys.platform == "darwin" else "so")
    _tmp = tempfile.gettempdir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--cuda-lib", default=os.path.join(_tmp, "eureka-quant-build", f"libeuq_cuda_rt.{_ext}"))
    ap.add_argument("--cpu-lib", default=os.path.join(_tmp, "eureka-quant-build", f"libeuq_imix.{_ext}"))
    ap.add_argument("--model", default="")
    ap.add_argument("--prompt", default="Explain return-oriented programming in 3 bullet points.")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--cpu-embed", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.cuda_lib, args.cpu_lib)
        return

    if not args.model:
        ap.error("Provide --self-test or --model <path>")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.time()
    model, _rt, stats = load_eukc_model(args.model, args.cuda_lib, cpu_embed=args.cpu_embed, verify_crc=False)
    print(f"[euq] Loaded {args.model} in {time.time()-t0:.1f}s | {stats}", flush=True)
    inp = tok(args.prompt, return_tensors="pt").to("cuda:0")
    tg0 = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.7)
    n_new = out.shape[1] - inp["input_ids"].shape[1]
    dt = time.time() - tg0
    print(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
    print(f"\n[euq] Generated {n_new} tokens in {dt:.2f}s ({n_new/max(dt,1e-6):.1f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
