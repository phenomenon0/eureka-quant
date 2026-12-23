#!/usr/bin/env python3
"""Compile kernels/vulkan/euq_vk.comp (.eukc EUQ-H4 / EUQ-MM4 / EUQ-SVD4 Vulkan 1.3 SPIR-V 1.6)
into kernels/vulkan/euq_vk_spv.h using libshaderc_shared.so.1 (byte-identical reproducible).
Standalone zero-external-dependency builder.
"""
import ctypes
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
SHADER_PATH = os.path.join(HERE, "euq_vk.comp")
OUT_PATH = os.path.join(HERE, "euq_vk_spv.h")

SHADERC_TARGET_ENV_VULKAN = 0
SHADERC_ENV_VULKAN_1_3 = (1 << 22) | (3 << 12)
SHADERC_SPIRV_1_6 = 0x00010600
SHADERC_OPT_PERFORMANCE = 2
SHADERC_COMPUTE_SHADER = 2

SPECS = [
    ("h4_fwht_quant", 0),
    ("h4_gemv",       1),
    ("mm4_prep",      2),
    ("mm4_gemm",      3),
    ("svd4_prep",     4),
    ("svd4_gemm",     5),
]


def load_shaderc():
    for name in (
        "libshaderc_shared.so.1",
        "libshaderc_shared.so",
        "/usr/lib64/libshaderc_shared.so.1",
        "/usr/lib/x86_64-linux-gnu/libshaderc_shared.so.1",
        "libshaderc_shared.1.dylib",
        "/opt/homebrew/lib/libshaderc_shared.1.dylib",
    ):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("libshaderc_shared not found")

    lib.shaderc_compiler_initialize.restype = ctypes.c_void_p
    lib.shaderc_compiler_release.argtypes = [ctypes.c_void_p]
    lib.shaderc_compile_options_initialize.restype = ctypes.c_void_p
    lib.shaderc_compile_options_release.argtypes = [ctypes.c_void_p]
    lib.shaderc_compile_options_set_target_env.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
    ]
    lib.shaderc_compile_options_set_target_spirv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    lib.shaderc_compile_options_set_optimization_level.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.shaderc_compile_options_add_macro_definition.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.shaderc_compile_into_spv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.shaderc_compile_into_spv.restype = ctypes.c_void_p
    lib.shaderc_result_release.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_compilation_status.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_compilation_status.restype = ctypes.c_int
    lib.shaderc_result_get_length.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_length.restype = ctypes.c_size_t
    lib.shaderc_result_get_bytes.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_bytes.restype = ctypes.c_void_p
    lib.shaderc_result_get_error_message.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_error_message.restype = ctypes.c_char_p
    return lib


def compile_glsl(lib, compiler, src_bytes, filename, env_ver, spv_ver, defines=None):
    opts = lib.shaderc_compile_options_initialize()
    lib.shaderc_compile_options_set_target_env(opts, SHADERC_TARGET_ENV_VULKAN, env_ver)
    lib.shaderc_compile_options_set_target_spirv(opts, spv_ver)
    lib.shaderc_compile_options_set_optimization_level(opts, SHADERC_OPT_PERFORMANCE)
    if defines:
        for k, v in defines.items():
            kb = k.encode()
            vb = str(v).encode()
            lib.shaderc_compile_options_add_macro_definition(opts, kb, len(kb), vb, len(vb))
    res = lib.shaderc_compile_into_spv(
        compiler, src_bytes, len(src_bytes), SHADERC_COMPUTE_SHADER, filename.encode(), b"main", opts
    )
    status = lib.shaderc_result_get_compilation_status(res)
    if status != 0:
        err = lib.shaderc_result_get_error_message(res).decode("utf-8", errors="replace")
        lib.shaderc_result_release(res)
        lib.shaderc_compile_options_release(opts)
        raise RuntimeError(f"GLSL compile failed ({filename}, status={status}):\n{err}")
    nbytes = lib.shaderc_result_get_length(res)
    ptr = lib.shaderc_result_get_bytes(res)
    raw = ctypes.string_at(ptr, nbytes)
    lib.shaderc_result_release(res)
    lib.shaderc_compile_options_release(opts)
    return struct.unpack(f"<{nbytes // 4}I", raw)


def format_c_array(name, words):
    lines = [f"static const uint32_t {name}[{len(words)}] = {{"]
    for i in range(0, len(words), 32):
        chunk = ",".join(f"0x{w:x}u" for w in words[i : i + 32])
        lines.append(f"  {chunk},")
    lines.append("};")
    return "\n".join(lines)


def main():
    with open(SHADER_PATH, "rb") as f:
        src = f.read()
    lib = load_shaderc()
    comp = lib.shaderc_compiler_initialize()
    try:
        parts = [
            "// Auto-generated `.eukc` v1 Vulkan 1.3 SPIR-V 1.6 header via kernels/vulkan/euq_vk_build.py",
            "#pragma once",
            "#include <stdint.h>",
            "",
        ]
        total = 0
        for name, op in SPECS:
            words = compile_glsl(
                lib, comp, src, f"euq_vk_{name}.comp",
                SHADERC_ENV_VULKAN_1_3,
                SHADERC_SPIRV_1_6,
                {"EUQ_OP": str(op)},
            )
            parts.append(format_c_array(f"euq_vk_spv_{name}", words))
            parts.append("")
            total += len(words) * 4
            print(f"  [euq-vk] euq_vk_spv_{name:16s}: {len(words) * 4:6d} bytes ({len(words)} words)")
        with open(OUT_PATH, "w") as f:
            f.write("\n".join(parts))
        print(f"Wrote {OUT_PATH} ({total} total SPIR-V bytes across {len(SPECS)} kernels)")
    finally:
        lib.shaderc_compiler_release(comp)


if __name__ == "__main__":
    main()
