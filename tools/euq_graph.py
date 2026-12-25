#!/usr/bin/env python3
"""Shared graph-aware RMSNorm folding, fusion-group global-scale planning,
and isolated code-execution test utilities for `bench_bf16_models.py` and
`euq_convert.py` (guarantees zero benchmark-vs-exporter recipe drift).
"""

from dataclasses import dataclass
import hashlib
import json
import re
import secrets
import subprocess
import sys
import tempfile
import textwrap

import numpy as np
import torch
import torch.nn as nn


MIN_CALIB_OBS = 1
MIN_FUSED_EXPERT_CALIB_OBS = 32

EXCLUDE_PATH_SUBSTRS = (
    "vision", "visual", "audio", "image", "multimodal", "merger",
    "embed", "lm_head", "norm", "per_layer", ".ple.", "router",
    "hyper_connection",
)

EXCLUDE_LEAF_NAMES = (
    "gate", "router", "shared_expert_gate", "in_proj_a", "in_proj_b",
)

_MOE_EXPERT_LINEAR_RE = re.compile(
    r"(?:\.experts\.\d+\.(?:gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3)|"
    r"\.block_sparse_moe\.experts\.\d+\.[A-Za-z0-9_]+)$"
)


def is_quant_linear(name: str) -> bool:
    """Single authoritative linear-layer quantization eligibility filter shared
    by `bench_bf16_models.py`, `euq_convert.py`, and `compressed-tensors` export."""
    if ".layers." not in name:
        return False
    low = name.lower()
    if low.startswith("mtp.") or ".mtp." in low:
        return False
    if any(b in low for b in EXCLUDE_PATH_SUBSTRS):
        return False
    leaf = name.rsplit(".", 1)[-1]
    return leaf not in EXCLUDE_LEAF_NAMES


def is_quant_fused_experts(name: str, mod: nn.Module) -> bool:
    """Single authoritative fused 3D MoE expert-block eligibility filter."""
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


def discover_quant_targets(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Linear]], list[tuple[str, nn.Module]]]:
    """Discovers `(linear_targets, fused_expert_targets)` using the unified
    eligibility rules so benchmark and exporter never diverge."""
    linears: list[tuple[str, nn.Linear]] = []
    fused_experts: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and is_quant_linear(name):
            linears.append((name, mod))
        elif is_quant_fused_experts(name, mod):
            fused_experts.append((name, mod))
    return linears, fused_experts


def _matches_ct_ignore_entry(name: str, entry: str) -> bool:
    """Matches `compressed_tensors.utils.match._match_name` semantics 1:1:
    `re:` patterns use case-sensitive `re.match`; literals require exact equality."""
    if entry.startswith("re:"):
        return re.match(entry[3:], name) is not None
    return name == entry


def build_compressed_tensors_ignore_list(
    excluded_linear_names: list[str] | None = None,
    included_linear_names: list[str] | None = None,
) -> list[str]:
    """Canonical `compressed-tensors` `ignore` list synchronized 1:1 with
    `EXCLUDE_PATH_SUBSTRS`, `mtp` paths, and `EXCLUDE_LEAF_NAMES`.

    When `excluded_linear_names` is provided, any non-quantized `nn.Linear` not
    already matched by the canonical regexes is appended explicitly so the
    serialized `config.json` never disagrees with `discover_quant_targets()`.
    When `included_linear_names` is provided, fails closed if any quantized
    linear accidentally matches an ignore pattern.
    """
    ignore_list = [
        "lm_head",
        "re:.*embed.*",
        "re:.*norm.*",
        "re:.*router.*",
        "re:.*\\.mlp\\.gate$",
        "re:.*\\.block_sparse_moe\\.gate$",
        "re:.*vision.*",
        "re:.*visual.*",
        "re:.*audio.*",
        "re:.*image.*",
        "re:.*multimodal.*",
        "re:.*merger.*",
        "re:.*per_layer.*",
        "re:.*\\.ple\\..*",
        "re:.*hyper_connection.*",
        "re:^mtp\\..*",
        "re:.*\\.mtp\\..*",
        "re:.*shared_expert_gate$",
        "re:.*in_proj_[ab]$",
    ]
    if excluded_linear_names:
        for name in sorted(excluded_linear_names):
            if not any(_matches_ct_ignore_entry(name, pat) for pat in ignore_list):
                ignore_list.append(name)
    if included_linear_names:
        for name in included_linear_names:
            for pat in ignore_list:
                if _matches_ct_ignore_entry(name, pat):
                    raise RuntimeError(
                        f"Quantized linear '{name}' unexpectedly matches compressed-tensors ignore entry '{pat}'"
                    )
    return ignore_list


def is_moe_expert_linear_name(name: str) -> bool:
    """Returns True if an unfused `nn.Linear` module belongs to a routed MoE expert
    (e.g. OLMoE/Mixtral/Qwen-MoE under Transformers 4.x `ModuleList` layouts)."""
    return bool(_MOE_EXPERT_LINEAR_RE.search(name))


def compute_checkpoint_fingerprint(cfg, model: nn.Module) -> str:
    """Deterministic SHA-256 fingerprint binding model config AND every parameter's
    name, shape, dtype, and raw tensor bytes (streamed 1 tensor at a time so
    peak host RAM stays bounded even on 26B+ models)."""
    h = hashlib.sha256()
    cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
    h.update(b"CFG\0")
    h.update(json.dumps(cfg_dict, sort_keys=True, default=str).encode("utf-8"))
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        t_cpu = param.detach().to(device="cpu").contiguous()
        header = f"|PARAM|{name}|{tuple(t_cpu.shape)}|{t_cpu.dtype}|".encode("utf-8")
        h.update(header)
        raw_u8 = t_cpu.view(torch.uint8).numpy()
        h.update(memoryview(raw_u8).cast("B"))
        del t_cpu, raw_u8
    return h.hexdigest()


def compute_imatrix_fingerprint(
    rms_fit: dict[str, np.ndarray],
    amax_fit: dict[str, float],
    rms_eval: dict[str, np.ndarray],
) -> str:
    """Deterministic SHA-256 over all calibration & held-out SQNR imatrix arrays."""
    h = hashlib.sha256()
    for tag, mapping in (("fit_rms", rms_fit), ("eval_rms", rms_eval)):
        h.update(f"|SECTION|{tag}|".encode("utf-8"))
        for k in sorted(mapping.keys()):
            arr = np.ascontiguousarray(mapping[k], dtype=np.float32)
            h.update(f"{k}|{arr.shape}|{arr.dtype}|".encode("utf-8"))
            h.update(memoryview(arr).cast("B"))
    h.update(b"|SECTION|fit_amax|")
    for k in sorted(amax_fit.keys()):
        arr = np.array([float(amax_fit[k])], dtype=np.float32)
        h.update(f"{k}|".encode("utf-8"))
        h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


@dataclass
class FusionGroup:
    name: str
    kind: str  # "qkv" or "mlp_gu"
    member_names: list[str]
    norm_name: str | None
    norm_mod: nn.Module | None
    norm_mode: str | None  # "mult", "unit_offset", or None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_rmsnorm_mode(norm_mod: nn.Module) -> str | None:
    """Empirically verifies whether `norm_mod` applies `norm(x) * weight` ('mult')
    or `norm(x) * (1 + weight)` ('unit_offset'). Returns None (fail-closed) otherwise."""
    w = getattr(norm_mod, "weight", None)
    if not isinstance(w, nn.Parameter) or w.ndim != 1 or w.numel() == 0:
        return None
    if hasattr(norm_mod, "bias") and getattr(norm_mod, "bias") is not None:
        return None
    if hasattr(norm_mod, "with_scale") and not getattr(norm_mod, "with_scale"):
        return None

    dev = w.device
    orig_dtype = w.dtype
    w_backup = w.detach().clone()
    try:
        with torch.no_grad():
            g = torch.Generator(device="cpu").manual_seed(20261223)
            x = torch.randn((2, w.numel()), generator=g, dtype=torch.float32).to(device=dev, dtype=orig_dtype)
            y0 = norm_mod(x).to(torch.float32)
            denom = float(y0.abs().max().item())
            if denom <= 1e-12 or not torch.isfinite(y0).all():
                return None

            # Test 1: pure multiplicative `norm(x) * weight`
            w.data.copy_((w_backup.to(torch.float32) * 0.5).to(orig_dtype))
            y_mult = norm_mod(x).to(torch.float32)
            err_mult = float((y_mult - 0.5 * y0).abs().max().item()) / denom
            if err_mult < 2e-2:
                return "mult"

            # Test 2: unit-offset `norm(x) * (1 + weight)` (e.g. Gemma-2/3, Qwen3.5)
            w.data.copy_(((1.0 + w_backup.to(torch.float32)) * 0.5 - 1.0).to(orig_dtype))
            y_off = norm_mod(x).to(torch.float32)
            err_off = float((y_off - 0.5 * y0).abs().max().item()) / denom
            if err_off < 2e-2:
                return "unit_offset"
    except Exception:
        return None
    finally:
        with torch.no_grad():
            w.data.copy_(w_backup)
    return None


def apply_rmsnorm_fold(norm_mod: nn.Module, norm_mode: str, s_np: np.ndarray) -> torch.Tensor:
    """Folds `1 / s_np` into `norm_mod.weight` in place and returns the original weight clone."""
    w = norm_mod.weight
    w_backup = w.detach().clone()
    s_t = torch.from_numpy(s_np.astype(np.float32)).to(device=w.device, dtype=torch.float32)
    wf = w_backup.to(torch.float32)
    if norm_mode == "mult":
        w_new = wf / s_t
    elif norm_mode == "unit_offset":
        w_new = (1.0 + wf) / s_t - 1.0
    else:
        raise ValueError(f"Unsupported norm_mode: {norm_mode}")
    with torch.no_grad():
        w.data.copy_(w_new.to(w.dtype))
    return w_backup


def restore_rmsnorm_weight(norm_mod: nn.Module, w_backup: torch.Tensor) -> None:
    with torch.no_grad():
        norm_mod.weight.data.copy_(w_backup.to(device=norm_mod.weight.device, dtype=norm_mod.weight.dtype))


def find_fusion_groups(model: nn.Module, linear_names: set[str]) -> list[FusionGroup]:
    """Discovers vLLM-fused QKV and Gate+Up projection groups and their exclusive
    preceding RMSNorm (when graph-safe folding is mathematically exact)."""
    groups: list[FusionGroup] = []
    layer_re = re.compile(r"(?:^|\.)layers\.\d+$")

    for path, layer in model.named_modules():
        if not layer_re.search(path):
            continue
        low = path.lower()
        if any(b in low for b in ("vision", "visual", "audio", "multimodal")):
            continue

        # 1. Attention QKV fusion group (`q_proj`, `k_proj`, `v_proj`)
        attn = getattr(layer, "self_attn", None)
        if attn is not None and not hasattr(layer, "linear_attn"):
            qkv_members = [
                f"{path}.self_attn.{p}"
                for p in ("q_proj", "k_proj", "v_proj")
                if f"{path}.self_attn.{p}" in linear_names
            ]
            if len(qkv_members) >= 2:
                k_set = {getattr(attn, m.rsplit(".", 1)[-1]).in_features for m in qkv_members}
                if len(k_set) == 1:
                    k_dim = next(iter(k_set))
                    # Ensure no extra unexpected nn.Linear inside self_attn consumes input_layernorm
                    other_attn_lins = [
                        n for n, m in attn.named_modules()
                        if isinstance(m, nn.Linear)
                        and n not in ("q_proj", "k_proj", "v_proj", "o_proj")
                        and m.in_features == k_dim
                    ]
                    in_norm = getattr(layer, "input_layernorm", None)
                    norm_name, norm_mod, norm_mode = None, None, None
                    if (
                        not other_attn_lins
                        and in_norm is not None
                        and getattr(in_norm, "weight", None) is not None
                        and in_norm.weight.numel() == k_dim
                    ):
                        nm = detect_rmsnorm_mode(in_norm)
                        if nm is not None:
                            norm_name = f"{path}.input_layernorm"
                            norm_mod = in_norm
                            norm_mode = nm
                    groups.append(FusionGroup(
                        name=f"{path}.self_attn.qkv",
                        kind="qkv",
                        member_names=qkv_members,
                        norm_name=norm_name,
                        norm_mod=norm_mod,
                        norm_mode=norm_mode,
                    ))

        # 2. Dense MLP Gate+Up fusion group (`gate_proj`, `up_proj`)
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            gu_members = [
                f"{path}.mlp.{p}"
                for p in ("gate_proj", "up_proj")
                if f"{path}.mlp.{p}" in linear_names
            ]
            if len(gu_members) == 2:
                k_set = {getattr(mlp, m.rsplit(".", 1)[-1]).in_features for m in gu_members}
                if len(k_set) == 1:
                    k_dim = next(iter(k_set))
                    # Identify exclusive pre-MLP RMSNorm:
                    # - Gemma-4: `pre_feedforward_layernorm` feeds ONLY dense `mlp` (MoE uses `pre_feedforward_layernorm_2`)
                    # - Llama/Mistral/Qwen3.5: `post_attention_layernorm` feeds ONLY `mlp` when no MoE shares it
                    cand_attr = None
                    if hasattr(layer, "pre_feedforward_layernorm"):
                        cand_attr = "pre_feedforward_layernorm"
                    elif (
                        hasattr(layer, "post_attention_layernorm")
                        and not hasattr(layer, "block_sparse_moe")
                        and not hasattr(layer, "experts")
                        and not hasattr(mlp, "experts")
                        and not hasattr(mlp, "gate")
                    ):
                        cand_attr = "post_attention_layernorm"

                    norm_name, norm_mod, norm_mode = None, None, None
                    if cand_attr is not None:
                        cand_norm = getattr(layer, cand_attr)
                        if (
                            getattr(cand_norm, "weight", None) is not None
                            and cand_norm.weight.numel() == k_dim
                        ):
                            nm = detect_rmsnorm_mode(cand_norm)
                            if nm is not None:
                                norm_name = f"{path}.{cand_attr}"
                                norm_mod = cand_norm
                                norm_mode = nm
                    groups.append(FusionGroup(
                        name=f"{path}.mlp.gate_up",
                        kind="mlp_gu",
                        member_names=gu_members,
                        norm_name=norm_name,
                        norm_mod=norm_mod,
                        norm_mode=norm_mode,
                    ))

        # 3. Unfused MoE expert Gate+Up (or w1+w3) fusion groups (e.g. OLMoE/Mixtral/Qwen-MoE
        #    when loaded as individual nn.Linear modules): share ONE weight_global_scale per expert
        #    so vLLM's w13 fusion check passes with 0 warnings (norm_mod=None: never fold shared norm).
        for exp_attr in ("mlp", "block_sparse_moe"):
            blk = getattr(layer, exp_attr, None)
            exps = getattr(blk, "experts", None) if blk is not None else None
            if exps is None or not isinstance(exps, (nn.ModuleList, nn.Sequential)):
                continue
            for e_idx, exp_mod in enumerate(exps):
                for p1, p2 in (("gate_proj", "up_proj"), ("w1", "w3")):
                    n1 = f"{path}.{exp_attr}.experts.{e_idx}.{p1}"
                    n2 = f"{path}.{exp_attr}.experts.{e_idx}.{p2}"
                    if n1 in linear_names and n2 in linear_names:
                        m1 = getattr(exp_mod, p1, None)
                        m2 = getattr(exp_mod, p2, None)
                        if isinstance(m1, nn.Linear) and isinstance(m2, nn.Linear) and m1.in_features == m2.in_features:
                            groups.append(FusionGroup(
                                name=f"{path}.{exp_attr}.experts.{e_idx}.gate_up",
                                kind="mlp_gu",
                                member_names=[n1, n2],
                                norm_name=None,
                                norm_mod=None,
                                norm_mode=None,
                            ))

    return groups


def compute_stock_group_plan(
    w_by_member: dict[str, np.ndarray],
    rms_fit: np.ndarray | None,
    group: FusionGroup,
    euq_batch_fn,
    *,
    codec_euq_plus: int,
    denom: float = 3.5 * 448.0,
    allow_fold: bool = True,
    u_ridge: float = 0.05,
    n_threads: int = 16,
) -> tuple[np.ndarray, float, float, dict[str, np.ndarray]]:
    """Computes ONE graph-safe shared channel scale `s_j` (when an exclusive RMSNorm
    is verified) and ONE shared fusion-group `global_scale` for all members of `group`.

    Used identically by BOTH `bench_bf16_models.py:euq_nvfp4_stock` and
    `tools/euq_convert.py --format nvfp4-stock` so there is ZERO recipe drift!
    """
    first_w = w_by_member[group.member_names[0]]
    k = first_w.shape[1]
    s_j = np.ones(k, dtype=np.float32)
    chosen_alpha = 0.0

    if allow_fold and group.norm_mod is not None and group.norm_mode is not None and rms_fit is not None:
        # Sample up to 32 balanced rows across all members of the fusion group
        per_m = max(4, 32 // len(group.member_names))
        rows = []
        for m in group.member_names:
            wm = w_by_member[m]
            stride = max(1, wm.shape[0] // per_m)
            rows.append(wm[::stride][:per_m])
        w_samp = np.ascontiguousarray(np.vstack(rows), dtype=np.float32)
        _, s_out, res = euq_batch_fn(
            w_samp, rms_fit, codec_euq_plus,
            hadamard_blk=0, w4a4_mode=0, return_rotated=0,
            cd_iters=0, u_ridge=u_ridge, n_threads=n_threads,
            alpha_override=-1.0,
        )
        if np.all(np.isfinite(s_out)) and np.all(s_out > 0.0):
            s_j = s_out.astype(np.float32)
            chosen_alpha = float(res.chosen_alpha)

    w_scaled: dict[str, np.ndarray] = {}
    amax_group = 0.0
    for m in group.member_names:
        ws = np.ascontiguousarray(w_by_member[m] * s_j[None, :], dtype=np.float32)
        w_scaled[m] = ws
        am = float(np.max(np.abs(ws))) if ws.size else 0.0
        if am > amax_group:
            amax_group = am

    shared_gs = (amax_group / denom) if amax_group > 1e-30 else 0.0
    return s_j, chosen_alpha, shared_gs, w_scaled


def extract_python_code(text: str, func_name: str = "merge_intervals") -> str | None:
    """Extracts the Python function block from a model response."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    for blk in blocks:
        if f"def {func_name}" in blk:
            return blk
    if f"def {func_name}" in text:
        lines = text.splitlines()
        st = next((i for i, ln in enumerate(lines) if f"def {func_name}" in ln), None)
        if st is not None:
            blk = [lines[st]]
            for ln in lines[st + 1 :]:
                if ln.strip() == "" or ln.startswith((" ", "\t")):
                    blk.append(ln)
                else:
                    break
            return "\n".join(blk)
    return None


def run_merge_intervals_unit_tests(code_str: str | None) -> tuple[bool, str]:
    """Executes generated `merge_intervals` code in a hardened, credential-scrubbed
    Python subprocess inside a disposable working directory with resource limits and
    a per-run cryptographic nonce JSON proof verifying all 6/6 test cases ran and passed.

    NOTE: This is interpreter- and rlimit-hardened, NOT a full OS/container sandbox.
    Callers MUST keep generated-code execution opt-in and run inside a container/VM
    when evaluating untrusted checkpoints.
    """
    if not code_str or "def merge_intervals" not in code_str:
        return False, "no_def"
    nonce = secrets.token_hex(16)
    payload = json.dumps({"code": code_str, "nonce": nonce})
    harness = textwrap.dedent(
        """
        import json, sys
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
            if sys.platform.startswith("linux"):
                resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
        except Exception:
            pass
        req = json.loads(sys.stdin.read())
        code = req["code"]
        nonce = req["nonce"]
        ns = {}
        exec(compile(code, "<gen>", "exec"), ns)
        fn = ns.get("merge_intervals")
        assert callable(fn), "merge_intervals not callable"
        cases = [
            ([], []),
            ([[5, 7]], [[5, 7]]),
            ([[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 6], [8, 10], [15, 18]]),
            ([[1, 4], [4, 5]], [[1, 5]]),
            ([[6, 8], [1, 9], [2, 4], [4, 7]], [[1, 9]]),
            ([[1, 2], [5, 6], [3, 4]], [[1, 2], [3, 4], [5, 6]]),
        ]
        passed = 0
        for idx, (inp, exp) in enumerate(cases):
            got = fn([list(x) for x in inp])
            got_norm = [list(x) for x in got]
            if got_norm != exp:
                print(json.dumps({"nonce": nonce, "ok": False, "passed": passed, "total": len(cases),
                                  "err": f"case {idx}: got={got_norm} exp={exp}"}))
                sys.exit(2)
            passed += 1
        print(json.dumps({"nonce": nonce, "ok": True, "passed": passed, "total": len(cases)}))
        """
    )
    try:
        with tempfile.TemporaryDirectory(prefix="euq_code_eval_") as tmp_dir:
            scrubbed_env = {
                "PATH": "/usr/bin:/bin",
                "HOME": tmp_dir,
                "TMPDIR": tmp_dir,
                "PYTHONNOUSERSITE": "1",
            }
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                input=payload,
                text=True,
                capture_output=True,
                timeout=3,
                cwd=tmp_dir,
                env=scrubbed_env,
            )
        if proc.returncode != 0:
            lines = (proc.stdout or proc.stderr).strip().splitlines()
            return False, (lines[-1] if lines else f"rc={proc.returncode}")
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return False, "missing_nonce_proof"
        try:
            res = json.loads(lines[-1])
        except json.JSONDecodeError:
            return False, "invalid_nonce_json"
        if (
            isinstance(res, dict)
            and res.get("nonce") == nonce
            and res.get("ok") is True
            and res.get("passed") == 6
            and res.get("total") == 6
        ):
            return True, "PASS 6/6"
        return False, f"nonce_proof_mismatch:{res}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, f"err:{exc}"
