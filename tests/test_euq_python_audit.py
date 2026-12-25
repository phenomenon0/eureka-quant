#!/usr/bin/env python3
"""Standalone CPU-only regression and negative-control test suite for EUQ v2.1
(Astra audit controls P0.1–P0.12).

Zero GPU hardware required. Uses synthetic in-memory HuggingFace checkpoints
inside a temporary directory and auto-builds `libeuq_imix` + `euq-cli` into a
scratch build folder when `--lib` / `--cli` are not provided.

Usage:
    python3 tests/test_euq_python_audit.py [--lib /path/to/libeuq_imix.so] [--cli /path/to/euq-cli]
"""

import argparse
import ast
import copy
import ctypes
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import euq_graph
import euq_common
import euq_convert
import bench_bf16_models as bench


def resolve_or_build_artifacts(lib_arg: str | None, cli_arg: str | None, tmp: Path) -> tuple[Path, Path]:
    ext = "." + euq_common.shared_lib_ext()
    lib_path = Path(lib_arg) if lib_arg else None
    cli_path = Path(cli_arg) if cli_arg else None

    if lib_path and lib_path.is_file() and cli_path and cli_path.is_file():
        return lib_path, cli_path

    build_dir = tmp / "euq_c11_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["make", "-C", str(REPO), f"OUT={build_dir}", "build", "lib-imix"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return (
        lib_path if (lib_path and lib_path.is_file()) else (build_dir / f"libeuq_imix{ext}"),
        cli_path if (cli_path and cli_path.is_file()) else (build_dir / "euq-cli"),
    )


def make_tiny_tokenizer(out_dir: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    words = [
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "alpha", "beta", "gamma", "delta", "matrix", "vector", "scale", "norm",
        "prefix", "test", "hello", "world", "quantum", "register", "expert", "router",
    ]
    for i, w in enumerate(words, start=3):
        vocab[w] = i
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tok.save_pretrained(str(out_dir))
    return tok


def make_tiny_mistral(out_dir: Path, seed: int = 1234):
    from transformers import MistralConfig, MistralForCausalLM

    torch.manual_seed(seed)
    cfg = MistralConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        eos_token_id=2,
        bos_token_id=1,
    )
    model = MistralForCausalLM(cfg).to(torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.05)
    model.save_pretrained(str(out_dir))
    make_tiny_tokenizer(out_dir)
    return cfg


def make_tiny_olmoe(out_dir: Path, seed: int = 5678, sparse_router: bool = True):
    from transformers import OlmoeConfig, OlmoeForCausalLM

    torch.manual_seed(seed)
    cfg = OlmoeConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=1 if sparse_router else 2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        eos_token_id=2,
        bos_token_id=1,
    )
    model = OlmoeForCausalLM(cfg).to(torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.05)
        if sparse_router:
            # Skew router weights so some experts receive 1..15 tokens (tests MIN_CALIB_OBS=1 parity!)
            for name, mod in model.named_modules():
                if name.endswith(".mlp.gate") and isinstance(mod, nn.Linear):
                    mod.weight.normal_(0.0, 0.2)
                    mod.weight[0] *= 2.0
                    mod.weight[3] *= 0.25
    model.save_pretrained(str(out_dir))
    make_tiny_tokenizer(out_dir)
    return cfg


def make_controller(tmp: Path, tag: str, model: nn.Module, euq_b: bench.EuqLib):
    linears, fused = bench.discover_quant_targets(model)
    store = bench.PristineWeightStore(str(tmp / f"store_{tag}"))
    for name, mod in linears:
        store.save_tensor(name, mod.weight)
    for name, mod in fused:
        store.save_tensor(f"{name}.gate_up_proj", mod.gate_up_proj)
        store.save_tensor(f"{name}.down_proj", mod.down_proj)
    store.finalize_writes()
    ctx = bench.GpuW4A4Context(euq_b, torch.device("cpu"))
    ctrl = bench.ModelQuantController(
        model, linears, fused, store, euq_b, ctx, torch.device("cpu"), threads=4
    )
    return ctrl, linears, fused, store


def make_no_ct_env(tmp: Path) -> dict[str, str]:
    """Creates a subprocess environment where importing `compressed_tensors`
    raises ImportError cleanly without disturbing `transformers` startup
    `importlib.util.find_spec()` checks."""
    shim_dir = tmp / "no_ct_shim"
    pkg_dir = shim_dir / "compressed_tensors"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text(
        "raise ImportError('blocked by audit negative-control shim')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{shim_dir}{os.pathsep}{prev}" if prev else str(shim_dir)
    return env


def test_p02_cpu_aliasing_and_w4a4_guards(tmp: Path, mistral_dir: Path, calib_txt: Path, lib_path: Path):
    print("[P0.2] CPU calibration zero-copy aliasing & --w4a4 guards...")

    class DeterministicModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)
            self.table = torch.tensor(
                [[9.0, 2.0, 0.5, 4.0], [1.0, 3.0, 8.0, 0.25]], dtype=torch.float32
            )

        def forward(self, input_ids, use_cache=False):
            return self.proj(self.table[input_ids.clamp(0, 1)])

    class DummyTok:
        def encode(self, text, add_special_tokens=False):
            return [int(t) for t in text.strip().split()]

    t1 = tmp / "alias_1seq.txt"
    t1.write_text("0 0 0 0\n")
    m = DeterministicModel()
    rms1, camax1, _ = euq_convert.collect_imatrix_from_text(
        m, DummyTok(), str(t1), [("proj", m.proj)], [], torch.device("cpu"), n_seqs=1, seq_len=4
    )
    np.testing.assert_allclose(camax1["proj"], [9.0, 2.0, 0.5, 4.0], atol=1e-6)
    np.testing.assert_allclose(rms1["proj"], [9.0, 2.0, 0.5, 4.0], atol=1e-5)

    t2 = tmp / "alias_2seq.txt"
    t2.write_text("0 0 0 0 1 1 1 1\n")
    _, camax2, _ = euq_convert.collect_imatrix_from_text(
        m, DummyTok(), str(t2), [("proj", m.proj)], [], torch.device("cpu"), n_seqs=2, seq_len=4
    )
    np.testing.assert_allclose(camax2["proj"], [9.0, 3.0, 8.0, 4.0], atol=1e-6)

    # Rotated nvfp4-plus --w4a4 MUST fail closed
    p_rot = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(mistral_dir), "--out", str(tmp / "out_bad_rot"),
            "--format", "nvfp4-plus", "--rotation", "hadamard16", "--w4a4",
            "--calib-file", str(calib_txt), "--calib-seqs", "2", "--calib-seq-len", "8",
            "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert p_rot.returncode != 0, "Expected --w4a4 --format nvfp4-plus --rotation hadamard16 to fail"

    # Silent downgrade --format nvfp4-plus (without --rotation hadamard16) MUST fail closed
    p_down = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(mistral_dir), "--out", str(tmp / "out_bad_down"),
            "--format", "nvfp4-plus", "--no-calib",
            "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert p_down.returncode != 0, "Expected --format nvfp4-plus without --rotation hadamard16 to fail"

    # Zero camax under --w4a4 MUST fail closed
    zero_npz = tmp / "zero_camax.npz"
    np.savez(
        zero_npz,
        **{
            "fit_rms::model.layers.0.self_attn.q_proj": np.ones(64, dtype=np.float32),
            "fit_camax::model.layers.0.self_attn.q_proj": np.zeros(64, dtype=np.float32),
            "__meta_json__": np.array(json.dumps({"source": "zero_test", "total_tokens": 16})),
        },
    )
    p_zero = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(mistral_dir), "--out", str(tmp / "out_bad_zero"),
            "--format", "nvfp4-stock", "--w4a4", "--load-imatrix", str(zero_npz),
            "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert p_zero.returncode != 0 and "amax" in (p_zero.stderr + p_zero.stdout).lower()
    print("  PASS [P0.2]")


def test_p04_p05_p06_parity_and_hf_roundtrip(tmp: Path, olmoe_dir: Path, calib_txt: Path, lib_path: Path):
    print("[P0.4/P0.5/P0.6] Padded 48x17 H16, 126/126 FP8 midpoints, anchor tick 111, & real HF Olmoe round-trip...")
    euq_c = euq_convert.EuqConvertLib(str(lib_path))
    euq_b = bench.EuqLib(str(lib_path))
    has_ct = importlib.util.find_spec("compressed_tensors") is not None

    # 1. Seed-20261222 padded 48x17 H16 exact parity (0/816 diffs!)
    rng = np.random.default_rng(20261222)
    w_pad = rng.standard_normal((48, 17)).astype(np.float32) * 0.25
    rms_pad = np.exp(rng.standard_normal(17) * 0.7).astype(np.float32)
    pk = euq_c.pack_nvfp4(
        w_pad, rms_pad, hadamard_blk=16, w4a4_mode=0, cd_iters=2, alpha_override=-1.0,
        u_ridge=0.05, global_scale_override=0.0, keep_dq_ref=True,
    )
    bdq, _, _ = euq_b.batch_quant_dequant(
        w_pad, rms_pad, bench.EUQ_BATCH_EUQ_NVFP4_PLUS,
        hadamard_blk=16, w4a4_mode=0, return_rotated=0, cd_iters=2, u_ridge=0.05, n_threads=4,
    )
    diffs_pad = int(np.sum(pk["dq_ref"] != bdq))
    assert diffs_pad == 0, f"48x17 padded H16 mismatch: {diffs_pad}/816"

    # 2. P0.6: 126/126 E4M3FN RN-even midpoints + seed-20261222 anchor-collision tick 111
    st = bench.run_w4a4_self_test(euq_b, torch.device("cpu"))
    assert st["e4m3fn_midpoint_parity"] == "126/126", st
    assert st["exporter_vs_benchmark_diffs"] == 0, st

    # Anchor-collision fixture: [532, ±240x8, ±180x7] with gs=1.0 selects tick 111
    w_anchor = np.zeros((1, 16), dtype=np.float32)
    w_anchor[0, 0] = 532.0
    for i in range(1, 9):
        w_anchor[0, i] = 240.0 if (i & 1) else -240.0
    for i in range(9, 16):
        w_anchor[0, i] = 180.0 if (i & 1) else -180.0
    pk_a = euq_c.pack_nvfp4(
        w_anchor, None, hadamard_blk=0, w4a4_mode=0, cd_iters=0,
        alpha_override=0.0, u_ridge=0.05, global_scale_override=1.0, keep_dq_ref=False,
    )
    assert int(pk_a["scales_u8"][0, 0]) == 111, f"Expected anchor tick 111, got {int(pk_a['scales_u8'][0, 0])}"

    # 3. P0.5: Direct Four-Over-Six A/1536 global scale verification
    w_46 = np.zeros((1, 16), dtype=np.float32)
    w_46[0, 0] = 532.0
    nvo46 = bench.EuqNvfp4Opts()
    euq_b.lib.euq_nvfp4_opts_default(bench.EUQ_NVFP4_FOUR_OVER_SIX, ctypes.byref(nvo46))
    mat46 = bench.EuqNvfp4Matrix()
    assert euq_b.lib.euq_nvfp4_quantize(
        w_46.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, 16, None,
        ctypes.byref(nvo46), ctypes.byref(mat46),
    ) == 0
    gs46 = float(mat46.global_scale)
    euq_b.lib.euq_nvfp4_free(ctypes.byref(mat46))
    assert abs(gs46 - (532.0 / 1536.0)) < 1e-6, f"Expected 532/1536={532/1536}, got {gs46}"

    # 4. Real serialized HF OlmoeForCausalLM round-trip differential with INDEPENDENT calibration!
    #    Verifies MIN_CALIB_OBS=1 unification across sparse unfused experts, RMSNorm fold,
    #    shared fusion-group scales, and safetensors disk reload -> EXACT 0 diffs (stock)!
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_nv_stock = tmp / "out_olmoe_stock"
    cmd_stock = [
        sys.executable, str(REPO / "tools/euq_convert.py"),
        "--model", str(olmoe_dir), "--out", str(out_nv_stock),
        "--format", "nvfp4-stock",
        "--calib-file", str(calib_txt), "--calib-seqs", "4", "--calib-seq-len", "16",
        "--calib-prefix", "prefix test ",
        "--verify", "--device", "cpu", "--lib", str(lib_path),
    ]
    if not has_ct:
        cmd_stock.append("--allow-unvalidated-schema")
    p_st = subprocess.run(cmd_stock, capture_output=True, text=True)
    assert p_st.returncode == 0, f"euq_convert stock failed:\n{p_st.stdout}\n{p_st.stderr}"

    man_st = json.loads((out_nv_stock / "euq_manifest.json").read_text())
    expected_status = "PASS" if has_ct else "INCOMPLETE_NO_SCHEMA_VALIDATOR"
    assert man_st["verification"]["status"] == expected_status, man_st["verification"]
    assert man_st["provenance"]["euq_common_sha256"] == euq_graph.sha256_file(euq_common.__file__)
    assert man_st["calibration"]["prefix_len"] > 0
    assert man_st["calibration"]["corpus_tokens"] == 4 * 16
    assert man_st["calibration"]["total_forward_positions"] == 4 * (16 + man_st["calibration"]["prefix_len"])

    # Independently collect calibration in bench_bf16_models.py (NOT loading exporter's imatrix!)
    m_bench = AutoModelForCausalLM.from_pretrained(str(olmoe_dir), dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(olmoe_dir))
    prefix_ids = tok.encode("prefix test ", add_special_tokens=False)
    ctrl, linears_b, fused_b, store_b = make_controller(tmp, "olmoe_p04_stock", m_bench, euq_b)
    rms_bench, _, _ = bench.collect_imatrix(
        m_bench, tok, str(calib_txt), linears_b, fused_b, torch.device("cpu"),
        n_seqs=4, seq_len=16, prefix_ids=prefix_ids, source_label="calib.txt", collect_amax=False,
    )
    ctrl.apply_method("euq_nvfp4_stock", rms_bench, {}, rms_bench)

    disk_tensors = {}
    with safe_open(str(out_nv_stock / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            disk_tensors[k] = f.get_tensor(k)

    # Check every exempt/folded norm parameter
    for pname, param in m_bench.named_parameters():
        if "norm" in pname:
            diff = float((param.detach().cpu().float() - disk_tensors[pname].float()).abs().max().item())
            assert diff == 0.0, f"Folded/exempt norm mismatch on {pname}: {diff}"

    # Check every quantized linear (including sparse unfused MoE experts!) -> EXACT 0 diffs!
    total_elems = 0
    total_diffs = 0
    for name, mod in linears_b:
        w_bench_bf16 = mod.weight.detach().cpu().to(torch.float32).numpy()
        rec_f32 = euq_convert.dequant_nvfp4_from_disk_tensors(
            euq_c,
            disk_tensors[f"{name}.weight_packed"],
            disk_tensors[f"{name}.weight_scale"],
            disk_tensors[f"{name}.weight_global_scale"],
            int(mod.weight.shape[1]),
            hblk=0,
        )
        rec_bf16 = torch.from_numpy(rec_f32).to(torch.bfloat16).to(torch.float32).numpy()
        total_elems += w_bench_bf16.size
        total_diffs += int(np.sum(w_bench_bf16 != rec_bf16))

    # Also check fused 3D MoE experts if Transformers 5.x fused layout is active
    for name, mod in fused_b:
        n_exp = int(mod.num_experts)
        for e in range(n_exp):
            gu_b = mod.gate_up_proj[e].detach().cpu().to(torch.float32).numpy()
            half_n = gu_b.shape[0] // 2
            g_name = f"{name}.{e}.gate_proj"
            u_name = f"{name}.{e}.up_proj"
            d_name = f"{name}.{e}.down_proj"
            rec_g = euq_convert.dequant_nvfp4_from_disk_tensors(
                euq_c, disk_tensors[f"{g_name}.weight_packed"], disk_tensors[f"{g_name}.weight_scale"],
                disk_tensors[f"{g_name}.weight_global_scale"], int(gu_b.shape[1]), hblk=0,
            )
            rec_u = euq_convert.dequant_nvfp4_from_disk_tensors(
                euq_c, disk_tensors[f"{u_name}.weight_packed"], disk_tensors[f"{u_name}.weight_scale"],
                disk_tensors[f"{u_name}.weight_global_scale"], int(gu_b.shape[1]), hblk=0,
            )
            rec_gu = np.concatenate([rec_g, rec_u], axis=0)
            rec_gu_bf16 = torch.from_numpy(rec_gu).to(torch.bfloat16).to(torch.float32).numpy()
            total_elems += gu_b.size
            total_diffs += int(np.sum(gu_b != rec_gu_bf16))

            dn_b = mod.down_proj[e].detach().cpu().to(torch.float32).numpy()
            rec_dn = euq_convert.dequant_nvfp4_from_disk_tensors(
                euq_c, disk_tensors[f"{d_name}.weight_packed"], disk_tensors[f"{d_name}.weight_scale"],
                disk_tensors[f"{d_name}.weight_global_scale"], int(dn_b.shape[1]), hblk=0,
            )
            rec_dn_bf16 = torch.from_numpy(rec_dn).to(torch.bfloat16).to(torch.float32).numpy()
            total_elems += dn_b.size
            total_diffs += int(np.sum(dn_b != rec_dn_bf16))
    store_b.close()
    assert total_diffs == 0, f"Olmoe stock round-trip mismatch: {total_diffs}/{total_elems} diffs"

    # 5. Rotated H16 HF checkpoint differential (declared FP32/BF16 unrotation tolerance <= 1e-3)
    out_nv_h16 = tmp / "out_olmoe_h16"
    cmd_h16 = [
        sys.executable, str(REPO / "tools/euq_convert.py"),
        "--model", str(olmoe_dir), "--out", str(out_nv_h16),
        "--format", "nvfp4-plus", "--rotation", "hadamard16",
        "--calib-file", str(calib_txt), "--calib-seqs", "4", "--calib-seq-len", "16",
        "--calib-prefix", "prefix test ",
        "--verify", "--device", "cpu", "--lib", str(lib_path),
    ]
    if not has_ct:
        cmd_h16.append("--allow-unvalidated-schema")
    p_h16 = subprocess.run(cmd_h16, capture_output=True, text=True)
    assert p_h16.returncode == 0, f"euq_convert h16 failed:\n{p_h16.stdout}\n{p_h16.stderr}"

    m_bench2 = AutoModelForCausalLM.from_pretrained(str(olmoe_dir), dtype=torch.bfloat16)
    ctrl2, linears_b2, _, store_b2 = make_controller(tmp, "olmoe_p04_h16", m_bench2, euq_b)
    ctrl2.apply_method("euq_nvfp4_plus", rms_bench, {}, rms_bench)
    disk_h16 = {}
    with safe_open(str(out_nv_h16 / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            disk_h16[k] = f.get_tensor(k)
    max_h16_diff = 0.0
    for name, mod in linears_b2:
        w_bench_bf16 = mod.weight.detach().cpu().to(torch.float32).numpy()
        rec_f32 = euq_convert.dequant_nvfp4_from_disk_tensors(
            euq_c,
            disk_h16[f"{name}.weight_packed"],
            disk_h16[f"{name}.weight_scale"],
            disk_h16[f"{name}.weight_global_scale"],
            int(mod.weight.shape[1]),
            hblk=16,
            t_chan_scale=disk_h16[f"{name}.euq_chan_scale"],
        )
        rec_bf16 = torch.from_numpy(rec_f32).to(torch.bfloat16).to(torch.float32).numpy()
        max_h16_diff = max(max_h16_diff, float(np.max(np.abs(w_bench_bf16 - rec_bf16))))
    store_b2.close()
    assert max_h16_diff <= 1e-3, f"Rotated H16 round-trip exceeded tolerance 1e-3: {max_h16_diff:.3e}"
    print(f"  PASS [P0.4/P0.5/P0.6] 48x17=0/816 | Olmoe stock=0/{total_elems} | H16 max_diff={max_h16_diff:.2e} | 126/126 | tick=111")
    return out_nv_stock


def test_p07_causal_static_w4a4(tmp: Path, mistral_dir: Path, lib_path: Path):
    print("[P0.7] Causal-static W4A4 future-token invariance (1e6 row) & fail-closed missing-amax...")
    euq_b = bench.EuqLib(str(lib_path))
    ctx = bench.GpuW4A4Context(euq_b, torch.device("cpu"))

    row0 = torch.ones((1, 16), dtype=torch.float32)
    row_big = torch.cat([row0, torch.full((1, 16), 1e6, dtype=torch.float32)], dim=0)
    static_gs = 1.0 / (6.0 * 448.0)
    for mode in ("rtn", "46", "euq_plus"):
        q_a = ctx.quantize_act(row0, mode, fixed_gs=static_gs, allow_dynamic_fallback=False)
        q_b = ctx.quantize_act(row_big, mode, fixed_gs=static_gs, allow_dynamic_fallback=False)[0:1]
        assert torch.equal(q_a, q_b), f"Future-token leakage detected in static {mode}"

    # Verify invalid/missing static scales fail closed
    for bad_gs in (None, 0.0, -1.0, float("nan")):
        failed = False
        try:
            ctx.quantize_act(row0, "rtn", fixed_gs=bad_gs, allow_dynamic_fallback=False)
        except RuntimeError:
            failed = True
        assert failed, f"Expected static quantize_act(fixed_gs={bad_gs}) to fail closed"

    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(mistral_dir), dtype=torch.bfloat16)
    ctrl, _, _, store = make_controller(tmp, "mistral_p07", m, euq_b)
    try:
        failed_partial = False
        try:
            ctrl.apply_method("nvfp4_rtn_w4a4", {}, {"model.layers.0.self_attn.q_proj": 1.5}, {})
        except RuntimeError as e:
            failed_partial = "amax" in str(e).lower()
        assert failed_partial, "Expected missing linear amax under static W4A4 to fail closed"
    finally:
        store.close()
    print("  PASS [P0.7]")


def test_p08_verify_negative_controls(
    tmp: Path, mistral_dir: Path, calib_txt: Path, valid_nv_dir: Path, lib_path: Path, cli_path: Path
):
    print("[P0.8] Metadata-bound SHA-256, config consistency, schema fail-closed, skipped=null, & .eukc controls...")
    has_ct = importlib.util.find_spec("compressed_tensors") is not None

    # 1. tensor_meta_sha256 catches shape, dtype, and name tampering with identical bytes
    raw = torch.arange(256, dtype=torch.bfloat16)
    t_16x16 = raw.reshape(16, 16)
    t_8x32 = raw.reshape(8, 32)
    t_i16 = t_16x16.view(torch.int16)
    h_base = euq_convert.tensor_meta_sha256("norm.weight", t_16x16)
    h_shape = euq_convert.tensor_meta_sha256("norm.weight", t_8x32)
    h_dtype = euq_convert.tensor_meta_sha256("norm.weight", t_i16)
    h_name = euq_convert.tensor_meta_sha256("other.weight", t_16x16)
    assert len({h_base, h_shape, h_dtype, h_name}) == 4, "tensor_meta_sha256 collision across shape/dtype/name!"

    # 2. Config consistency negative controls (W4A16 tensors + W4A4 config, empty config_groups, etc.)
    disk_cfg = json.loads((valid_nv_dir / "config.json").read_text())
    good_qcfg = copy.deepcopy(disk_cfg["quantization_config"])
    v_mats = int(json.loads((valid_nv_dir / "euq_manifest.json").read_text())["n_quant_matrices"])

    # Valid W4A16 passes
    ok_schema = euq_convert.validate_serialized_nvfp4_config(
        disk_cfg, good_qcfg, expected_w4a4=False, verified_tensors=v_mats,
        input_global_scale_count=0, allow_unvalidated_schema=(not has_ct),
    )
    assert ok_schema == has_ct

    # Negative: W4A16 tensors paired with W4A4 config (even if passed as both disk & expected!)
    w4a4_cfg = copy.deepcopy(disk_cfg)
    w4a4_cfg["quantization_config"]["config_groups"]["group_0"]["input_activations"] = {
        "num_bits": 4, "type": "float", "symmetric": True,
        "dynamic": "local", "strategy": "tensor_group", "group_size": 16,
    }
    for exp_q, exp_flag in ((good_qcfg, False), (w4a4_cfg["quantization_config"], True)):
        rejected = False
        try:
            euq_convert.validate_serialized_nvfp4_config(
                w4a4_cfg, exp_q, expected_w4a4=exp_flag, verified_tensors=v_mats,
                input_global_scale_count=0, allow_unvalidated_schema=True,
            )
        except RuntimeError:
            rejected = True
        assert rejected, "W4A16 tensors paired with W4A4 config MUST fail closed!"

    # Negative: W4A16 config with unexpected input_global_scale tensors
    rejected_extra_in = False
    try:
        euq_convert.validate_serialized_nvfp4_config(
            disk_cfg, good_qcfg, expected_w4a4=False, verified_tensors=v_mats,
            input_global_scale_count=v_mats, allow_unvalidated_schema=True,
        )
    except RuntimeError:
        rejected_extra_in = True
    assert rejected_extra_in, "W4A16 config with stray input_global_scale tensors MUST fail closed!"

    # Negative: empty config_groups: {} (even if passed as both disk & expected!)
    empty_grp_cfg = copy.deepcopy(disk_cfg)
    empty_grp_cfg["quantization_config"]["config_groups"] = {}
    for exp_q in (good_qcfg, empty_grp_cfg["quantization_config"]):
        rejected_empty = False
        try:
            euq_convert.validate_serialized_nvfp4_config(
                empty_grp_cfg, exp_q, expected_w4a4=False, verified_tensors=v_mats,
                input_global_scale_count=0, allow_unvalidated_schema=True,
            )
        except RuntimeError:
            rejected_empty = True
        assert rejected_empty, "Empty config_groups: {} MUST fail closed!"

    # 3. 0 discovered quant targets MUST fail closed
    from transformers import MistralConfig, MistralForCausalLM
    zero_dir = tmp / "zero_target_model"
    cfg0 = MistralConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=0, num_attention_heads=2, num_key_value_heads=2,
        tie_word_embeddings=False, eos_token_id=2, bos_token_id=1,
    )
    MistralForCausalLM(cfg0).to(torch.bfloat16).save_pretrained(str(zero_dir))
    make_tiny_tokenizer(zero_dir)
    p0 = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(zero_dir), "--out", str(tmp / "out_zero"),
            "--format", "nvfp4-stock", "--no-calib", "--verify",
            "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert p0.returncode != 0 and "no quantizable" in (p0.stderr + p0.stdout).lower()

    # 4. Missing schema validator fails closed; --allow-unvalidated-schema records INCOMPLETE (never PASS)
    no_ct_env = make_no_ct_env(tmp)
    p_noct = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(mistral_dir), "--out", str(tmp / "out_noct_fail"),
            "--format", "nvfp4-stock", "--no-calib", "--verify",
            "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True, env=no_ct_env,
    )
    assert p_noct.returncode != 0, "Expected --verify without compressed_tensors to fail closed!"

    out_allow = tmp / "out_noct_allow"
    p_allow = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(mistral_dir), "--out", str(out_allow),
            "--format", "nvfp4-stock", "--no-calib", "--verify", "--allow-unvalidated-schema",
            "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True, env=no_ct_env,
    )
    assert p_allow.returncode == 0, p_allow.stderr
    m_allow = json.loads((out_allow / "euq_manifest.json").read_text())
    assert m_allow["verification"]["status"] == "INCOMPLETE_NO_SCHEMA_VALIDATOR"
    assert m_allow["verification"]["compressed_tensors_schema_validated"] is False

    # 5. Skipped verification MUST report max_abs_err=None (never 0.0!) on BOTH NVFP4 and .eukc
    out_skip_nv = tmp / "out_skip_nv"
    p_sk1 = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(mistral_dir), "--out", str(out_skip_nv),
            "--format", "nvfp4-stock", "--no-calib", "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert p_sk1.returncode == 0, p_sk1.stderr
    ms1 = json.loads((out_skip_nv / "euq_manifest.json").read_text())
    assert ms1["verification"]["status"] == "SKIPPED" and ms1["verification"]["max_abs_err"] is None
    card_txt = (out_skip_nv / "README.md").read_text()
    assert "OlmoeForCausalLM" in card_txt and "verification skipped" in card_txt

    out_skip_ek = tmp / "out_skip_ek"
    p_sk2 = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(mistral_dir), "--out", str(out_skip_ek),
            "--format", "eukc-lm4", "--no-calib", "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert p_sk2.returncode == 0, p_sk2.stderr
    ms2 = json.loads((out_skip_ek / "euq_manifest.json").read_text())
    assert ms2["verification"]["status"] == "SKIPPED" and ms2["verification"]["max_abs_err"] is None
    ek_card_skip = (out_skip_ek / "README.md").read_text()
    assert "CRC32C-verified" not in ek_card_skip and "verification skipped" in ek_card_skip

    # 6. .eukc verified archive: EUQ_VERDICT_UNVERIFIED, max_abs_err=None, --strict refuses, tamper fails
    out_eukc = tmp / "out_mistral_eukc"
    pe = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(mistral_dir), "--out", str(out_eukc),
            "--format", "eukc-lm4",
            "--calib-file", str(calib_txt), "--calib-seqs", "2", "--calib-seq-len", "12",
            "--verify", "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert pe.returncode == 0, pe.stderr
    me = json.loads((out_eukc / "euq_manifest.json").read_text())
    assert me["verification"]["status"] == "PASS"
    assert me["verification"]["max_abs_err"] is None
    assert me["verification"]["eukc_cli_verify"]["verdict"] == "UNVERIFIED"

    eukc_file = out_eukc / "model.eukc"
    assert subprocess.run([str(cli_path), "verify", str(eukc_file), "--json"], capture_output=True).returncode == 0
    assert subprocess.run([str(cli_path), "verify", str(eukc_file), "--strict"], capture_output=True).returncode != 0
    tampered = tmp / "tampered.eukc"
    blob = bytearray(eukc_file.read_bytes())
    blob[-17] ^= 0xFF
    tampered.write_bytes(bytes(blob))
    assert subprocess.run([str(cli_path), "verify", str(tampered), "--json"], capture_output=True).returncode != 0
    print("  PASS [P0.8]")


def test_p010_provenance_ordering_and_colab(tmp: Path, mistral_dir: Path):
    print("[P0.10] Append-mode & imatrix provenance binding, bf16 ordering, & Colab notebook...")
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(mistral_dir))
    m1 = AutoModelForCausalLM.from_pretrained(str(mistral_dir), dtype=torch.bfloat16)
    m2 = AutoModelForCausalLM.from_pretrained(str(mistral_dir), dtype=torch.bfloat16)
    fp1 = euq_graph.compute_checkpoint_fingerprint(cfg, m1)
    fp2 = euq_graph.compute_checkpoint_fingerprint(cfg, m2)
    assert fp1 == fp2, "Checkpoint fingerprint not deterministic on identical weights!"

    # Mutate 1 weight element under the SAME model label & architecture -> fingerprint MUST change!
    with torch.no_grad():
        m2.model.layers[0].self_attn.q_proj.weight[0, 0] += 0.25
    fp_mut = euq_graph.compute_checkpoint_fingerprint(cfg, m2)
    assert fp_mut != fp1, "Checkpoint fingerprint FAILED to detect weight swap under same label!"

    # Build a valid base provenance dict matching APPEND_PROVENANCE_KEYS
    base_prov = {k: f"val_{k}" for k in bench.APPEND_PROVENANCE_KEYS}
    base_prov["schema_version"] = 2
    base_prov["checkpoint_fingerprint"] = fp1
    base_prov["calib_seqs"] = 4
    base_prov["calib_seq_len"] = 32
    base_prov["eval_sqnr_seqs"] = 4
    base_prov["exec_generated_python"] = False
    base_prov["torch_version"] = torch.__version__

    base_payload = {
        "model_label": "Tiny-Mistral",
        "architecture": "MistralForCausalLM",
        "methods_order": ["bf16", "nvfp4_rtn"],
        "provenance": copy.deepcopy(base_prov),
        "results": {"bf16": {"wikitext2_test": {"ppl": 10.0}}},
    }
    # Exact match passes
    bench.verify_append_provenance(base_payload, "Tiny-Mistral", "MistralForCausalLM", base_prov)

    # Every single mutation MUST fail closed!
    mutations = [
        ("model_label", lambda p, pr: (p.__setitem__("model_label", "Other"), None)),
        ("calib_seqs", lambda p, pr: (None, pr.__setitem__("calib_seqs", 8))),
        ("exec_generated_python", lambda p, pr: (None, pr.__setitem__("exec_generated_python", True))),
        ("checkpoint_fingerprint", lambda p, pr: (None, pr.__setitem__("checkpoint_fingerprint", fp_mut))),
        ("torch_version", lambda p, pr: (None, pr.__setitem__("torch_version", "9.9.9+fake"))),
        ("imatrix_sha256", lambda p, pr: (None, pr.__setitem__("imatrix_sha256", "0" * 64))),
        ("bf16_ordering", lambda p, pr: (p.__setitem__("methods_order", ["nvfp4_rtn", "bf16"]), None)),
    ]
    for tag, mutator in mutations:
        p_copy = copy.deepcopy(base_payload)
        pr_copy = copy.deepcopy(base_prov)
        mutator(p_copy, pr_copy)
        rejected = False
        try:
            bench.verify_append_provenance(p_copy, "Tiny-Mistral", "MistralForCausalLM", pr_copy)
        except SystemExit:
            rejected = True
        assert rejected, f"--append-to FAILED to reject mismatch on {tag}!"

    # Standalone cached .npz imatrix provenance & payload-integrity binding
    rms_fit_s = {"model.layers.0.self_attn.q_proj": np.ones(64, dtype=np.float32)}
    amax_fit_s = {"model.layers.0.self_attn.q_proj": 1.25}
    rms_eval_s = {"model.layers.0.self_attn.q_proj": np.full(64, 0.5, dtype=np.float32)}
    imat_sha_orig = euq_graph.compute_imatrix_fingerprint(rms_fit_s, amax_fit_s, rms_eval_s)
    imat_prov = {k: base_prov[k] for k in bench.IMATRIX_PROVENANCE_KEYS if k != "imatrix_sha256"}
    imat_prov["imatrix_sha256"] = imat_sha_orig

    # Save genuine .npz cache to disk and reload cleanly
    cache_npz = tmp / "standalone_imatrix_cache.npz"
    np.savez(
        cache_npz,
        **{
            "fit_rms::model.layers.0.self_attn.q_proj": rms_fit_s["model.layers.0.self_attn.q_proj"],
            "fit_amax::model.layers.0.self_attn.q_proj": np.array(amax_fit_s["model.layers.0.self_attn.q_proj"], dtype=np.float32),
            "eval_rms::model.layers.0.self_attn.q_proj": rms_eval_s["model.layers.0.self_attn.q_proj"],
            "__meta_json__": np.array(json.dumps({"fit": {}, "eval": {}, "provenance": imat_prov})),
        },
    )
    loaded = np.load(cache_npz, allow_pickle=False)
    l_fit = {k[len("fit_rms::"):]: loaded[k].astype(np.float32) for k in loaded.files if k.startswith("fit_rms::")}
    l_amax = {k[len("fit_amax::"):]: float(loaded[k].item()) for k in loaded.files if k.startswith("fit_amax::")}
    l_eval = {k[len("eval_rms::"):]: loaded[k].astype(np.float32) for k in loaded.files if k.startswith("eval_rms::")}
    l_meta = json.loads(str(loaded["__meta_json__"].item()))
    l_sha = euq_graph.compute_imatrix_fingerprint(l_fit, l_amax, l_eval)
    bench.verify_imatrix_provenance(l_meta, dict(imat_prov, imatrix_sha256=l_sha))

    # Negative control (a): double eval_rms::... without changing metadata -> MUST FAIL CLOSED!
    tampered_eval = {"model.layers.0.self_attn.q_proj": l_eval["model.layers.0.self_attn.q_proj"] * 2.0}
    tampered_sha = euq_graph.compute_imatrix_fingerprint(l_fit, l_amax, tampered_eval)
    assert tampered_sha != imat_sha_orig
    rej_tamper = False
    try:
        bench.verify_imatrix_provenance(l_meta, dict(imat_prov, imatrix_sha256=tampered_sha))
    except SystemExit:
        rej_tamper = True
    assert rej_tamper, "Standalone .npz cache FAILED to reject doubled eval_rms::... payload tampering!"

    # Negative controls (b, c, d) + checkpoint/calib/prefix mutations -> ALL MUST FAIL CLOSED!
    for bad_k, bad_v in (
        ("checkpoint_fingerprint", fp_mut),
        ("calib_seqs", 99),
        ("ppl_prefix", "diff"),
        ("torch_version", "9.9.9+mutated"),
        ("transformers_version", "99.0.0"),
        ("exec_generated_python", True),
    ):
        bad_exp = copy.deepcopy(imat_prov)
        bad_exp[bad_k] = bad_v
        rej = False
        try:
            bench.verify_imatrix_provenance(l_meta, bad_exp)
        except SystemExit:
            rej = True
        assert rej, f"Standalone cached imatrix provenance FAILED to reject {bad_k}!"

    # Colab notebook JSON, AST, and content assertions
    nb = json.loads((REPO / "notebooks/euq_convert_colab.ipynb").read_text())
    all_text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "Tested Dependency Ranges" in all_text and "Pinned Dependencies" not in all_text
    assert '"fetch", "--tags", "origin"' in all_text and '"checkout", "--detach", REPO_REF' in all_text
    assert 'MODEL_ID = "allenai/OLMoE-1B-7B-0924"' in all_text
    assert "available_host_ram_gib" in all_text
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            cleaned = "\n".join(
                ln for ln in "".join(cell["source"]).splitlines()
                if not ln.lstrip().startswith(("!", "%"))
            )
            ast.parse(cleaned, filename=f"colab_cell_{idx}.py")
    print("  PASS [P0.10]")


def test_new_p011_opt_in_and_nonce_hardening():
    print("[NEW-P0.11] Opt-in generated-Python execution & cryptographic nonce sandbox...")
    valid_code = """Here is the O(n log n) solution:
```python
def merge_intervals(intervals):
    intervals.sort()
    out = []
    for s, e in intervals:
        if not out or s > out[-1][1]:
            out.append([s, e])
        else:
            out[-1][1] = max(out[-1][1], e)
    return out
```
"""
    ok_skip, msg_skip = bench.check_prompt_quality("p5_code_merge_intervals", valid_code)
    assert ok_skip is True and "skipped" in msg_skip.lower(), (ok_skip, msg_skip)

    ok_exec, msg_exec = bench.check_prompt_quality(
        "p5_code_merge_intervals", valid_code, exec_generated_python=True
    )
    assert ok_exec is True and "6/6" in msg_exec, (ok_exec, msg_exec)

    # Spoofed sys.exit(0) printing fake PASS 6/6 MUST fail (and NOT via SyntaxError)
    spoof_1 = 'import sys\nprint("PASS 6/6")\nsys.exit(0)\ndef merge_intervals(intervals): return []\n'
    ok_s1, msg_s1 = euq_graph.run_merge_intervals_unit_tests(spoof_1)
    assert ok_s1 is False and "syntax" not in msg_s1.lower(), (ok_s1, msg_s1)

    # Spoofed JSON with wrong nonce MUST fail
    spoof_2 = (
        'import json, sys\n'
        'print(json.dumps({"nonce": "deadbeef", "ok": True, "passed": 6, "total": 6}))\n'
        'sys.exit(0)\ndef merge_intervals(intervals): return []\n'
    )
    ok_s2, msg_s2 = euq_graph.run_merge_intervals_unit_tests(spoof_2)
    assert ok_s2 is False and "syntax" not in msg_s2.lower(), (ok_s2, msg_s2)

    # Scrubbed environment check
    os.environ["EUQ_AUDIT_ENV_CANARY"] = "must_not_leak"
    try:
        probe = (
            'import os\n'
            'def merge_intervals(intervals):\n'
            '    if "EUQ_AUDIT_ENV_CANARY" in os.environ: raise RuntimeError("LEAK")\n'
            '    intervals.sort()\n'
            '    out = []\n'
            '    for s, e in intervals:\n'
            '        if not out or s > out[-1][1]: out.append([s, e])\n'
            '        else: out[-1][1] = max(out[-1][1], e)\n'
            '    return out\n'
        )
        ok_env, msg_env = euq_graph.run_merge_intervals_unit_tests(probe)
        assert ok_env is True, msg_env
    finally:
        os.environ.pop("EUQ_AUDIT_ENV_CANARY", None)
    print("  PASS [NEW-P0.11]")


def test_new_p012_moe_tier12_and_fail_closed(tmp: Path, olmoe_dir: Path, calib_txt: Path, lib_path: Path):
    print("[NEW-P0.12] MoE Q3H routing, contradictory --tier 12gb --format eukc-lm4 rejection, & bench fail-closed...")
    euq_b = bench.EuqLib(str(lib_path))

    # 1. Contradictory CLI: --tier 12gb --format eukc-lm4 MUST fail closed BEFORE model load!
    p_contra = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(olmoe_dir), "--out", str(tmp / "out_contra"),
            "--tier", "12gb", "--format", "eukc-lm4", "--no-calib",
            "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert p_contra.returncode != 0 and "eukc-12gb" in (p_contra.stderr + p_contra.stdout), p_contra.stderr

    # 2. Valid --tier 12gb --format eukc-12gb on OlmoeForCausalLM routes experts -> Q3H
    out_12g = tmp / "out_olmoe_12g"
    p_ok = subprocess.run(
        [
            sys.executable, str(REPO / "tools/euq_convert.py"),
            "--model", str(olmoe_dir), "--out", str(out_12g),
            "--tier", "12gb", "--format", "eukc-12gb",
            "--calib-file", str(calib_txt), "--calib-seqs", "2", "--calib-seq-len", "12",
            "--verify", "--device", "cpu", "--lib", str(lib_path),
        ],
        capture_output=True, text=True,
    )
    assert p_ok.returncode == 0, f"eukc-12gb failed:\n{p_ok.stdout}\n{p_ok.stderr}"
    man = json.loads((out_12g / "euq_manifest.json").read_text())
    hist = man["codec_histogram"]
    assert hist["q3h_count"] > 0 and hist["lm4_count"] == 8, hist

    # 3. Synthetic unfused ModuleList MoE check (always exercises unfused path on both Transformers 4.x and 5.x!)
    class UnfusedExpert(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(64, 64, bias=False)
            self.up_proj = nn.Linear(64, 64, bias=False)
            self.down_proj = nn.Linear(64, 64, bias=False)

    class UnfusedLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(64, 4, bias=False)
            self.mlp.experts = nn.ModuleList([UnfusedExpert() for _ in range(4)])

    class UnfusedMoEModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {"num_experts": 4})()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([UnfusedLayer()])

    um = UnfusedMoEModel().to(torch.bfloat16)
    ctrl_u, _, _, store_u = make_controller(tmp, "unfused_p012", um, euq_b)
    try:
        res_u = ctrl_u.apply_method("euq_12g_mix", {}, {}, {})
        assert res_u["codec_histogram"] == {"lm4_count": 1, "q3h_count": 12}, res_u["codec_histogram"]
    finally:
        store_u.close()

    # 4. Benchmark euq_12g_mix fail-closed guard when MoE model has 0 recognized Q3H expert matrices!
    class UnrecognizedMoEModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {"num_experts": 8})()
            self.model = nn.Module()
            lay = nn.Module()
            lay.self_attn = nn.Module()
            lay.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            self.model.layers = nn.ModuleList([lay])

    bad_m = UnrecognizedMoEModel().to(torch.bfloat16)
    ctrl_bad, _, _, store_bad = make_controller(tmp, "bad_moe_p012", bad_m, euq_b)
    try:
        failed_zero_q3h = False
        try:
            ctrl_bad.apply_method("euq_12g_mix", {}, {}, {})
        except RuntimeError as e:
            failed_zero_q3h = "q3h" in str(e).lower()
        assert failed_zero_q3h, "Expected bench euq_12g_mix to fail closed when MoE model yields q3h_count == 0!"
    finally:
        store_bad.close()
    print(f"  PASS [NEW-P0.12] Olmoe hist={hist} | Unfused ModuleList hist=12 Q3H + 1 LM4 | fail-closed verified")


def test_via_negativa_p1_regressions(tmp: Path, lib_path: Path):
    print("[VN-P1] ctypes C11 ABI size/offset parity, Accelerate single-arg cleanup, unified target discovery, storage views, lazy fp, & URL...")
    from safetensors.torch import load_file as st_load_file
    from safetensors.torch import save_file as st_save_file

    # 1. Compile-checked C11 sizeof + field offsetof parity across all 8 ctypes.Structure classes
    structs = [
        ("EuqNvfp4Opts", euq_common.EuqNvfp4Opts),
        ("EuqNvfp4Matrix", euq_common.EuqNvfp4Matrix),
        ("EuqBatchOpts", euq_common.EuqBatchOpts),
        ("EuqBatchResult", euq_common.EuqBatchResult),
        ("EuqLlmSpec", euq_common.EuqLlmSpec),
        ("EuqLlmLayout", euq_common.EuqLlmLayout),
        ("EuqImixOpts", euq_common.EuqImixOpts),
        ("EuqImixStats", euq_common.EuqImixStats),
    ]
    c_lines = [
        "#include <stddef.h>",
        "#include <stdio.h>",
        '#include "euq_imix.h"',
        "int main(void) {",
    ]
    for sname, cls in structs:
        c_lines.append(f'  printf("SIZE {sname} %zu\\n", sizeof({sname}));')
        for fname, _ in cls._fields_:
            c_lines.append(f'  printf("OFF {sname} {fname} %zu\\n", offsetof({sname}, {fname}));')
    c_lines.append("  return 0;")
    c_lines.append("}")
    probe_c = tmp / "abi_probe.c"
    probe_bin = tmp / "abi_probe"
    probe_c.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
    cc = os.environ.get("CC", "cc")
    subprocess.run(
        [cc, "-std=c11", f"-I{REPO / 'include'}", str(probe_c), "-o", str(probe_bin)],
        check=True,
    )
    out = subprocess.check_output([str(probe_bin)], text=True)
    cls_map = dict(structs)
    checked_fields = 0
    for ln in out.strip().splitlines():
        parts = ln.split()
        if parts[0] == "SIZE":
            _, sname, sz_s = parts
            got_sz = ctypes.sizeof(cls_map[sname])
            assert got_sz == int(sz_s), f"ABI sizeof mismatch on {sname}: py={got_sz} vs C={sz_s}"
        elif parts[0] == "OFF":
            _, sname, fname, off_s = parts
            got_off = getattr(cls_map[sname], fname).offset
            assert got_off == int(off_s), f"ABI offsetof mismatch on {sname}.{fname}: py={got_off} vs C={off_s}"
            checked_fields += 1
    assert checked_fields >= 50, checked_fields
    assert ctypes.sizeof(euq_common.EuqNvfp4Opts) == 48, ctypes.sizeof(euq_common.EuqNvfp4Opts)
    assert ctypes.sizeof(euq_common.EuqImixOpts) == 24, ctypes.sizeof(euq_common.EuqImixOpts)
    assert ctypes.sizeof(euq_common.EuqBatchOpts) == 48, ctypes.sizeof(euq_common.EuqBatchOpts)

    # 1b. Mixed-version guarded canary test: 0 bytes written past frozen 48B/24B structs
    euq_c = euq_common.EuqLib(str(lib_path))
    rng = np.random.default_rng(20261225)
    w_can = np.ascontiguousarray(rng.standard_normal((16, 64)).astype(np.float32) * 0.2)
    rms_can = np.ascontiguousarray(np.exp(rng.standard_normal(64) * 0.5).astype(np.float32))

    nv_buf = (ctypes.c_uint8 * (48 + 32))(*([0xA5] * (48 + 32)))
    nv_ptr = ctypes.cast(nv_buf, ctypes.POINTER(euq_common.EuqNvfp4Opts))
    euq_c.lib.euq_nvfp4_opts_default(euq_common.EUQ_NVFP4_EUQ_PLUS, nv_ptr)
    assert bytes(nv_buf[48:]) == b"\xA5" * 32, "euq_nvfp4_opts_default overwrote past 48B!"
    nv_ptr.contents.hadamard_blk = 16
    nv_ptr.contents.cd_iters = 1
    nv_mat = euq_common.EuqNvfp4Matrix()
    assert euq_c.lib.euq_nvfp4_quantize(
        w_can.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 64,
        rms_can.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nv_ptr, ctypes.byref(nv_mat),
    ) == 0
    euq_c.lib.euq_nvfp4_free(ctypes.byref(nv_mat))
    assert bytes(nv_buf[48:]) == b"\xA5" * 32, "euq_nvfp4_quantize overwrote past 48B!"

    im_buf = (ctypes.c_uint8 * (24 + 32))(*([0x5A] * (24 + 32)))
    im_ptr = ctypes.cast(im_buf, ctypes.POINTER(euq_common.EuqImixOpts))
    euq_c.lib.euq_imix_opts_default(im_ptr)
    assert bytes(im_buf[24:]) == b"\x5A" * 32, "euq_imix_opts_default overwrote past 24B!"
    im_ptr.contents.cd_iters = 1
    sp = euq_common.EuqLlmSpec(
        euq_common.EUQ_FMT_NF4_PRMT,
        euq_common.EUQ_TFLAG_HADAMARD | euq_common.EUQ_TFLAG_WARP_SWIZZLE | euq_common.EUQ_TFLAG_SPLIT_PLANE,
        64, 64, euq_common.EUQ_LLM_RHT_SEED, euq_common.EUQ_CB_LM4,
    )
    lay = euq_common.EuqLlmLayout()
    assert euq_c.lib.euq_llm_mat_layout(ctypes.byref(sp), 16, 64, ctypes.byref(lay)) == 0
    dst_can = np.empty(int(lay.total_bytes), dtype=np.uint8)
    assert euq_c.lib.euq_imix_pack_llm_matrix(
        w_can.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 16, 64,
        rms_can.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(sp), im_ptr,
        dst_can.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_size_t(dst_can.size),
        None, None,
    ) == 0
    assert bytes(im_buf[24:]) == b"\x5A" * 32, "euq_imix_pack_llm_matrix overwrote past 24B!"

    # 2. Accelerate hybrid dispatch cleanup: single-arg remove_hook_from_submodules(model) + try/finally
    import types

    hook_calls = []

    def strict_remove_hooks(module):
        # Intentionally accepts ONLY 1 positional argument (rejects recurse=True!)
        hook_calls.append(module)

    def fake_infer_auto_device_map(model, max_memory=None, no_split_module_classes=None):
        assert isinstance(max_memory, dict) and "cpu" in max_memory
        assert not str(max_memory["cpu"]).startswith("512"), f"Hardcoded 512GiB leaked: {max_memory}"
        return {"": "cpu"}

    def fake_dispatch_model(model, device_map=None):
        model.hf_device_map = dict(device_map or {})
        return model

    fake_acc = types.ModuleType("accelerate")
    fake_acc.dispatch_model = fake_dispatch_model
    fake_acc.infer_auto_device_map = fake_infer_auto_device_map
    fake_acc_hooks = types.ModuleType("accelerate.hooks")
    fake_acc_hooks.remove_hook_from_submodules = strict_remove_hooks

    class TinyHybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(4, 4, bias=False)

        def to(self, *args, **kwargs):
            return self

    orig_acc = sys.modules.get("accelerate")
    orig_acc_h = sys.modules.get("accelerate.hooks")
    orig_mem_info = torch.cuda.mem_get_info
    orig_collect = euq_convert.collect_imatrix_from_text
    try:
        sys.modules["accelerate"] = fake_acc
        sys.modules["accelerate.hooks"] = fake_acc_hooks
        torch.cuda.mem_get_info = lambda _dev=None: (1 << 28, 1 << 29)  # 256 MiB free -> forces hybrid dispatch

        # (a) Normal completion cleans hooks with 1 arg and removes hf_device_map
        euq_convert.collect_imatrix_from_text = lambda *a, **kw: ({}, {}, {"ok": True})
        hm = TinyHybridModel()
        euq_convert.run_calibration_with_optional_hybrid_dispatch(
            hm, None, "dummy.txt", [], [], torch.device("cuda:0"),
            n_seqs=1, seq_len=4, prefix_ids=[], total_params=1 << 29,
        )
        assert len(hook_calls) == 1 and hook_calls[0] is hm
        assert not hasattr(hm, "hf_device_map")

        # (b) Exception inside calibration STILL cleans hooks in finally!
        def boom(*_a, **_kw):
            raise RuntimeError("injected calibration failure")

        euq_convert.collect_imatrix_from_text = boom
        hm2 = TinyHybridModel()
        raised = False
        try:
            euq_convert.run_calibration_with_optional_hybrid_dispatch(
                hm2, None, "dummy.txt", [], [], torch.device("cuda:0"),
                n_seqs=1, seq_len=4, prefix_ids=[], total_params=1 << 29,
            )
        except RuntimeError as exc:
            raised = "injected calibration failure" in str(exc)
        assert raised, "Expected injected calibration error to propagate"
        assert len(hook_calls) == 2 and hook_calls[1] is hm2
        assert not hasattr(hm2, "hf_device_map")
    finally:
        torch.cuda.mem_get_info = orig_mem_info
        euq_convert.collect_imatrix_from_text = orig_collect
        if orig_acc is None:
            sys.modules.pop("accelerate", None)
        else:
            sys.modules["accelerate"] = orig_acc
        if orig_acc_h is None:
            sys.modules.pop("accelerate.hooks", None)
        else:
            sys.modules["accelerate.hooks"] = orig_acc_h

    # 2b. Real Accelerate CPU-offload fused-expert calibration parity (when accelerate is installed)
    if importlib.util.find_spec("accelerate") is not None:
        from accelerate.hooks import attach_align_device_hook_on_blocks, remove_hook_from_submodules

        class _OffloadFusedExperts(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_experts = 2
                self.gate_up_proj = nn.Parameter(torch.randn(2, 16, 8) * 0.1)
                self.down_proj = nn.Parameter(torch.randn(2, 8, 8) * 0.1)
                self.act_fn = nn.SiLU()

            def forward(self, hidden_states, top_k_index, top_k_weights):
                out = torch.zeros_like(hidden_states)
                for e in range(self.num_experts):
                    mask = (top_k_index == e).any(dim=-1)
                    if mask.any():
                        xs = hidden_states[mask]
                        g, u = torch.nn.functional.linear(xs, self.gate_up_proj[e]).chunk(2, dim=-1)
                        out[mask] = torch.nn.functional.linear(self.act_fn(g) * u, self.down_proj[e])
                return out

        class _OffloadToyMoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(32, 8)
                self.model = nn.Module()
                lay = nn.Module()
                lay.mlp = nn.Module()
                lay.mlp.experts = _OffloadFusedExperts()
                self.model.layers = nn.ModuleList([lay])

            def get_input_embeddings(self):
                return self.embed

            def forward(self, input_ids, use_cache=False):
                h = self.embed(input_ids).view(-1, 8)
                idx = (input_ids.view(-1, 1) % 2).long()
                wts = torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device)
                return self.model.layers[0].mlp.experts(h, idx, wts)

        class _OffloadTok:
            def encode(self, text, add_special_tokens=False):
                return [int(x) for x in text.strip().split()]

        torch.manual_seed(20261225)
        m_ref = _OffloadToyMoE()
        m_off = copy.deepcopy(m_ref)
        off_txt = tmp / "offload_calib.txt"
        off_txt.write_text("1 2 3 4 5 6 7 8\n", encoding="utf-8")
        lin_r, exp_r = euq_graph.discover_quant_targets(m_ref)
        rms_r, _, camax_r, _ = euq_common.collect_imatrix(
            m_ref, _OffloadTok(), str(off_txt), lin_r, exp_r, torch.device("cpu"),
            n_seqs=1, seq_len=8, collect_camax=True, collect_amax=False,
        )
        attach_align_device_hook_on_blocks(
            m_off,
            execution_device={"embed": "cpu", "model.layers.0": "cpu"},
            offload={"embed": False, "model.layers.0": True},
            offload_buffers=False,
        )
        assert m_off.model.layers[0].mlp.experts.gate_up_proj.device.type == "meta"
        try:
            lin_o, exp_o = euq_graph.discover_quant_targets(m_off)
            rms_o, _, camax_o, _ = euq_common.collect_imatrix(
                m_off, _OffloadTok(), str(off_txt), lin_o, exp_o, torch.device("cpu"),
                n_seqs=1, seq_len=8, collect_camax=True, collect_amax=False,
            )
        finally:
            remove_hook_from_submodules(m_off)
        assert set(rms_o.keys()) == set(rms_r.keys()) and len(rms_o) == 4
        for k in rms_r:
            np.testing.assert_allclose(rms_o[k], rms_r[k], atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(camax_o[k], camax_r[k], atol=1e-6, rtol=1e-6)
        assert m_off.model.layers[0].mlp.experts.gate_up_proj.device.type == "cpu"

    # 3. Unified target discovery & compressed-tensors ignore regex parity across all modern arch paths
    class MultiArchMock(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(16, 16, bias=False)
            self.custom_head = nn.Linear(16, 16, bias=False)
            self.embed_proj = nn.Linear(16, 16, bias=False)
            self.mtp = nn.Module()
            self.mtp.layers = nn.ModuleList([nn.Module()])
            self.mtp.layers[0].mlp = nn.Module()
            self.mtp.layers[0].mlp.up_proj = nn.Linear(16, 16, bias=False)
            self.vision_tower = nn.Module()
            self.vision_tower.layers = nn.ModuleList([nn.Module()])
            self.vision_tower.layers[0].proj = nn.Linear(16, 16, bias=False)
            self.merger = nn.Module()
            self.merger.proj = nn.Linear(16, 16, bias=False)
            self.model = nn.Module()
            lay = nn.Module()
            lay.self_attn = nn.Module()
            lay.self_attn.q_proj = nn.Linear(16, 16, bias=False)
            lay.self_attn.in_proj_a = nn.Linear(16, 16, bias=False)
            lay.self_attn.in_proj_b = nn.Linear(16, 16, bias=False)
            lay.mlp = nn.Module()
            lay.mlp.gate_proj = nn.Linear(16, 16, bias=False)
            lay.mlp.gate = nn.Linear(16, 4, bias=False)
            lay.mlp.shared_expert_gate = nn.Linear(16, 1, bias=False)
            lay.ple = nn.Module()
            lay.ple.proj = nn.Linear(16, 16, bias=False)
            lay.per_layer_proj = nn.Linear(16, 16, bias=False)
            lay.hyper_connection = nn.Module()
            lay.hyper_connection.proj = nn.Linear(16, 16, bias=False)
            lay.mtp = nn.Module()
            lay.mtp.head = nn.Linear(16, 16, bias=False)
            lay.Vision = nn.Module()
            lay.Vision.proj = nn.Linear(16, 16, bias=False)
            self.model.lm_head = nn.Linear(16, 16, bias=False)
            self.model.layers = nn.ModuleList([lay])

    mock_m = MultiArchMock()
    g_lin, g_exp = euq_graph.discover_quant_targets(mock_m)
    b_lin, b_exp = bench.discover_quant_targets(mock_m)
    c_lin, c_exp = euq_convert.discover_quant_targets(mock_m)
    g_names = [n for n, _ in g_lin]
    assert g_names == [n for n, _ in b_lin] == [n for n, _ in c_lin], g_names
    assert g_names == ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.gate_proj"], g_names
    assert len(g_exp) == len(b_exp) == len(c_exp) == 0

    all_lin_names = [n for n, m in mock_m.named_modules() if isinstance(m, nn.Linear)]
    excl_names = [n for n in all_lin_names if n not in set(g_names)]
    ign = euq_graph.build_compressed_tensors_ignore_list(
        excluded_linear_names=excl_names, included_linear_names=g_names
    )
    assert "custom_head" in ign, "Non-layer linear outside canonical regexes must be explicitly ignored"
    assert "model.lm_head" in ign, "Nested model.lm_head must be explicitly listed (exact-name semantics)"
    assert "model.layers.0.Vision.proj" in ign, "Mixed-case Vision.proj must be explicitly listed (case-sensitive regex)"
    assert not euq_graph._matches_ct_ignore_entry("model.lm_head", "lm_head")
    assert not euq_graph._matches_ct_ignore_entry("model.layers.1.Vision.proj", "re:.*vision.*")
    for n in excl_names:
        assert any(euq_graph._matches_ct_ignore_entry(n, p) for p in ign), f"Missed excluded linear: {n}"
    for n in g_names:
        assert not any(euq_graph._matches_ct_ignore_entry(n, p) for p in ign), f"Wrongly ignored: {n}"
    if importlib.util.find_spec("compressed_tensors") is not None:
        from compressed_tensors.quantization import QuantizationConfig as CtQuantConfig
        from compressed_tensors.utils.match import _match_name as ct_match_name
        for n in excl_names:
            assert any(ct_match_name(n, p) for p in ign), f"compressed_tensors missed excluded linear: {n}"
        for n in g_names:
            assert not any(ct_match_name(n, p) for p in ign), f"compressed_tensors wrongly ignored: {n}"
        CtQuantConfig.model_validate({
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 4, "type": "float", "symmetric": True, "dynamic": False, "strategy": "tensor_group", "group_size": 16},
                    "input_activations": None,
                }
            },
            "ignore": ign,
        })

    # Fail-closed if an included linear accidentally collides with an ignore pattern
    collided = False
    try:
        euq_graph.build_compressed_tensors_ignore_list(included_linear_names=["model.layers.0.mlp.gate"])
    except RuntimeError:
        collided = True
    assert collided, "build_compressed_tensors_ignore_list must fail closed on ignore/include collision"

    # 4. Non-zero offset storage-view safety (_dedup_exempt_tensor)
    base_buf = torch.arange(16, dtype=torch.bfloat16)
    view_a = base_buf[:8]
    view_b = base_buf[8:]  # Different data_ptr(), SAME untyped_storage().data_ptr()!
    assert view_a.data_ptr() != view_b.data_ptr()
    seen_ptrs: set[int] = set()
    sd_views = {
        "a": euq_convert._dedup_exempt_tensor(view_a, seen_ptrs),
        "b": euq_convert._dedup_exempt_tensor(view_b, seen_ptrs),
    }
    st_view_path = tmp / "views_safe.safetensors"
    st_save_file(sd_views, str(st_view_path))
    reloaded_views = st_load_file(str(st_view_path), device="cpu")
    assert torch.equal(reloaded_views["a"], view_a) and torch.equal(reloaded_views["b"], view_b)

    # 5. Lazy checkpoint_fingerprint helper + fail-closed None rejection
    assert bench.should_compute_checkpoint_fingerprint(None, None, None) is False
    assert bench.should_compute_checkpoint_fingerprint("a.json", None, None) is True
    assert bench.should_compute_checkpoint_fingerprint(None, "i.npz", None) is True
    assert bench.should_compute_checkpoint_fingerprint(None, None, "i.npz") is True
    bad_prov = {k: "x" for k in bench.APPEND_PROVENANCE_KEYS}
    bad_prov["checkpoint_fingerprint"] = None
    bad_payload = {"model_label": "M", "architecture": "A", "methods_order": ["bf16"], "provenance": bad_prov, "results": {"bf16": {}}}
    rej_none = False
    try:
        bench.verify_append_provenance(bad_payload, "M", "A", bad_prov)
    except SystemExit:
        rej_none = True
    assert rej_none, "verify_append_provenance must reject None checkpoint_fingerprint"

    # 6. Swapped MoE routing args + serial vs OpenMP bit-exact packing via euq_common.EuqLib
    idx_i32 = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
    wts_bf16 = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.bfloat16)
    i1, w1 = euq_common.normalize_moe_routing_args(idx_i32, wts_bf16)
    i2, w2 = euq_common.normalize_moe_routing_args(wts_bf16, idx_i32)
    assert i1.dtype == torch.int64 and i2.dtype == torch.int64
    assert torch.equal(i1, i2) and torch.equal(w1, w2)

    w_omp = rng.standard_normal((128, 64)).astype(np.float32) * 0.2
    rms_omp = np.exp(rng.standard_normal(64) * 0.5).astype(np.float32)
    euq_c.set_num_threads(3)
    assert euq_c.get_num_threads() == 3
    euq_c.set_num_threads(0)
    assert euq_c.get_num_threads() == 0
    nv_s = euq_c.pack_nvfp4(w_omp, rms_omp, hadamard_blk=16, cd_iters=1, n_threads=1)
    nv_p = euq_c.pack_nvfp4(w_omp, rms_omp, hadamard_blk=16, cd_iters=1, n_threads=4)
    assert euq_c.get_num_threads() == 0
    assert np.array_equal(nv_s["qs"], nv_p["qs"]) and np.array_equal(nv_s["scales_u8"], nv_p["scales_u8"])
    ek_s = euq_c.pack_eukc_llm(w_omp, rms_omp, is_q3h=True, cd_iters=1, n_threads=1)
    ek_p = euq_c.pack_eukc_llm(w_omp, rms_omp, is_q3h=True, cd_iters=1, n_threads=4)
    assert euq_c.get_num_threads() == 0
    assert np.array_equal(ek_s["packed"], ek_p["packed"])

    # 7. GitHub repo URL regression (phenomenon0/eureka-quant)
    nb_txt = (REPO / "notebooks/euq_convert_colab.ipynb").read_text(encoding="utf-8")
    conv_txt = (REPO / "tools/euq_convert.py").read_text(encoding="utf-8")
    assert "https://github.com/phenomenon0/eureka-quant.git" in nb_txt
    assert "OmenWorks/eureka-quant" not in nb_txt
    assert "OmenWorks/eureka-quant" not in conv_txt
    print(f"  PASS [VN-P1] 8/8 structs ({checked_fields} fields ABI-exact) | Accelerate 1-arg | unified targets | storage-views | OMP bit-exact | URL clean")


def main():
    ap = argparse.ArgumentParser(description="EUQ v2.1 Python audit regression & negative-control suite")
    ap.add_argument("--lib", default=os.environ.get("EUQ_LIB_PATH"), help="Path to libeuq_imix.so/.dylib")
    ap.add_argument("--cli", default=os.environ.get("EUQ_CLI_PATH"), help="Path to euq-cli binary")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="euq_python_audit_") as td:
        tmp = Path(td)
        lib_path, cli_path = resolve_or_build_artifacts(args.lib, args.cli, tmp)
        mistral_dir = tmp / "tiny_mistral"
        olmoe_dir = tmp / "tiny_olmoe"
        make_tiny_mistral(mistral_dir)
        make_tiny_olmoe(olmoe_dir, sparse_router=True)
        calib_txt = tmp / "calib.txt"
        calib_txt.write_text(
            ("the quick brown fox jumps over lazy dog alpha beta gamma delta matrix vector scale norm " * 24) + "\n",
            encoding="utf-8",
        )

        test_p02_cpu_aliasing_and_w4a4_guards(tmp, mistral_dir, calib_txt, lib_path)
        valid_nv = test_p04_p05_p06_parity_and_hf_roundtrip(tmp, olmoe_dir, calib_txt, lib_path)
        test_p07_causal_static_w4a4(tmp, mistral_dir, lib_path)
        test_p08_verify_negative_controls(tmp, mistral_dir, calib_txt, valid_nv, lib_path, cli_path)
        test_p010_provenance_ordering_and_colab(tmp, mistral_dir)
        test_new_p011_opt_in_and_nonce_hardening()
        test_new_p012_moe_tier12_and_fail_closed(tmp, olmoe_dir, calib_txt, lib_path)
        test_via_negativa_p1_regressions(tmp, lib_path)

    print("\n=== ALL EUQ v2.1 PYTHON AUDIT CONTROLS (P0.1-P0.12 + VN-P1) PASSED ===")


if __name__ == "__main__":
    main()
