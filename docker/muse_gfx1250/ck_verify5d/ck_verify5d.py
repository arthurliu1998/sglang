# SPDX-License-Identifier: Apache-2.0
"""CK Tile gfx1250 split-KV decode as an sglang JIT op, for TARGET_VERIFY: d64 K / V in the vectorized_5d pool
(page 64), fp8 e4m3 with per-tensor descales (bf16 Q quantized per row by the kernel, dynq) or bf16 (no scales);
bf16 Q / O (bs * sq, hq, 64). See README.md.

Paths, overridable through the environment (defaults: ck/ and ck_gen_20261217/ next to this file):
  CK_VERIFY5D_CK_ROOT           projects/composablekernel of the CK tree
  CK_VERIFY5D_CK_BUILD_INCLUDE  include/ of the CK build (its generated ck/ headers)
  CK_VERIFY5D_GEN_DIR           the sources gen_ck_verify5d_20261217.sh writes
"""

from __future__ import annotations

import math
import os
import pathlib
import struct

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_HERE = pathlib.Path(__file__).resolve().parent
_CK_ROOT = _HERE / "ck"

HEAD_DIM = 64
PAGE = 64
MAX_SEQLEN_Q = 16  # query tokens the decode tile merges (its bm0)
MAX_SPLITS = 128
MAX_CLUSTER_WORKGROUPS = 16  # ck_tile::kMaxClusterWorkgroups: split_counters per (batch, q head)

# The CK build's compile line of the dynq mask decode instance (compile_commands.json), less the warning
# flags (-W*, -Werror; the tvm-ffi and sglang headers are not -Weverything clean), the includes (passed as
# include paths) and what load_jit sets itself (--offload-arch, -fPIC, -c / -o).
_CK_CFLAGS = [
    "-DCK_CMAKE_GPU_TARGET_IDS=0x1250",
    "-DCK_ENABLE_BF16",
    "-DCK_ENABLE_BF8",
    "-DCK_ENABLE_FP16",
    "-DCK_ENABLE_FP32",
    "-DCK_ENABLE_FP64",
    "-DCK_ENABLE_FP8",
    "-DCK_ENABLE_INT8",
    "-DCK_ENABLE_JSON_DUMP",
    "-DCK_GFX1250_SUPPORT",
    "-DCK_GFX12_SUPPORT",
    "-DCK_TILE_USE_OCP_FP8",
    "-DCK_TILE_USE_WMMA=1",
    "-DCK_TIME_KERNEL=1",
    "-DCK_USE_GFX1250",
    "-DCK_USE_NATIVE_MX_SUPPORT",
    "-DCK_USE_OCP_FP8",
    "-DCK_USE_WMMA",
    "-DCK_USE_WMMA_FP8",
    "-DCK_USE_XDL",
    "-DCK_USE_XDL_FP8",
    "-DUSE_NEW_UNIFIED_FRAMEWORK=0",
    "-DUSE_PROF_API=1",
    "-D__HIP_PLATFORM_AMD__=1",
    "-D__HIP_PLATFORM_HCC__=1",
    "-D__HIP_ROCclr__=1",
    "-DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=5",
    "-O3",
    "-DNDEBUG",
    "-std=gnu++20",
    "-fbracket-depth=1024",
    "-fno-offload-uniform-block",
    "-mllvm",
    "--lsr-drop-solution=1",
    "-mllvm",
    "-enable-post-misched=0",
    "-mllvm",
    "-amdgpu-early-inline-all=true",
    "-mllvm",
    "-amdgpu-function-calls=false",
    "-DCK_TILE_FMHA_FWD_FAST_EXP2=1",
    "-fgpu-flush-denormals-to-zero",
    "-mllvm",
    "-amdgpu-kernarg-preload-count=15",
]

# gen_ck_verify5d_20261217.sh's output; one translation unit each
_DECODE = (
    "fmha_fwd_splitkv_d64_{0}_batch_b16x64x64x64x64x64_r1x4x1_r1x4x1_w16x16x{1}_w16x16x{1}_"
    "qr_tdm_decode_pagedkv_vr_pssk_nlogits_nbias_{2}_lse_nsquant_pagedkv_nsink_{3}vectorized_gfx125.cpp"
)
_COMBINE = "fmha_fwd_splitkv_combine_d64_{}_batch_b32_unused_ps_{}_nsquant_gfx125.cpp"
_GEN_SOURCES = ("fmha_fwd_splitkv_api.cpp",) + tuple(
    src
    for dtype, warp_k, qscale in (("fp8bf16", 64, "dynq_"), ("bf16", 32, ""))
    for src in (
        _DECODE.format(dtype, warp_k, "mask", qscale),
        _DECODE.format(dtype, warp_k, "nmask", qscale),
        _COMBINE.format(dtype, "lse"),
        _COMBINE.format(dtype, "nlse"),
    )
)

_module = None


def _ck_paths():
    ck_root = pathlib.Path(os.environ.get("CK_VERIFY5D_CK_ROOT", _CK_ROOT))
    build_include = pathlib.Path(
        os.environ.get("CK_VERIFY5D_CK_BUILD_INCLUDE", ck_root / "include")
    )
    gen_dir = pathlib.Path(os.environ.get("CK_VERIFY5D_GEN_DIR", _HERE / "ck_gen_20261217"))
    includes = [
        ck_root / "library" / "include",
        ck_root / "include",
        build_include,
        ck_root / "example" / "ck_tile",
        ck_root / "example" / "ck_tile" / "01_fmha",
    ]
    return [str(p) for p in includes], gen_dir


@cache_once
def load_ext():
    global _module
    includes, gen_dir = _ck_paths()
    missing = [s for s in _GEN_SOURCES if not (gen_dir / s).is_file()]
    if missing:
        raise FileNotFoundError(f"{gen_dir} lacks {missing}; run gen_ck_verify5d_20261217.sh")
    module = load_jit(
        "ck_verify5d",
        "d64_fp8bf16_bf16_vec5d_page64_gfx1250",
        cuda_files=[str(_HERE / "ck_verify5d_gfx1250.cu")],
        cuda_wrappers=[
            ("ck_verify5d", "ck_verify5d"),
            ("ck_verify5d_bf16", "ck_verify5d_bf16"),
            ("ck_verify5d_max_cluster_size", "ck_verify5d_max_cluster_size"),
        ],
        extra_include_paths=includes,
        extra_cuda_cflags=_CK_CFLAGS,
        cuda_units=[[f'CK_VERIFY5D_SOURCE="{gen_dir / s}"'] for s in _GEN_SOURCES],
    )
    _module = module
    return module


def ck_verify5d(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqlens_k: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    out: torch.Tensor,
    lse_acc: torch.Tensor,
    o_acc: torch.Tensor,
    split_counters: torch.Tensor,
    scale: float,
    window_left: int,
    causal: bool,
    max_seqlen_k: int,
    num_splits: int,
) -> None:
    """Writes out. K / V fp8 e4m3 take their per-tensor descales k_descale / v_descale (float32, 1 element);
    bf16 K / V take None for both. causal: bottom-right causal, with a window of window_left keys before the
    diagonal (sliding_window_size - 1; -1 = none); causal=False takes no mask and window_left -1. max_seqlen_k
    bounds seqlens_k on the host (the kernel reads seqlens_k). lse_acc / o_acc / split_counters: workspace()."""
    module = _module
    if module is None:
        load_ext()
        module = _module
    if k_cache.dtype == torch.bfloat16:
        if k_descale is not None or v_descale is not None:
            raise ValueError("bf16 K / V take no descales")
        kernel, descales = module.ck_verify5d_bf16, ()
    else:
        kernel, descales = module.ck_verify5d, (k_descale, v_descale)
    kernel(
        q,
        k_cache,
        v_cache,
        block_table,
        seqlens_k,
        *descales,
        out,
        lse_acc,
        o_acc,
        split_counters,
        float(scale),
        int(window_left),
        bool(causal),
        int(max_seqlen_k),
        int(num_splits),
    )


def workspace(bs: int, sq: int, num_splits: int, device, nhead_q: int = 16):
    """(lse_acc, o_acc, split_counters) for up to num_splits splits; the counters start at zero and every
    launch leaves them zero."""
    lse_acc = torch.empty((bs, nhead_q, num_splits, sq), dtype=torch.float32, device=device)
    o_acc = torch.empty((bs, nhead_q, num_splits, sq, HEAD_DIM), dtype=torch.float32, device=device)
    split_counters = torch.zeros(
        (bs * nhead_q * MAX_CLUSTER_WORKGROUPS,), dtype=torch.int32, device=device
    )
    return lse_acc, o_acc, split_counters


def device_limits(device=None):
    """(num_cus, warp_size, is_gfx125, max_cluster) of a device, for num_splits_for."""
    props = torch.cuda.get_device_properties(device)
    is_gfx125 = props.gcnArchName.startswith("gfx125")
    with torch.cuda.device(device):
        max_cluster = int(load_ext().ck_verify5d_max_cluster_size())
    return props.multi_processor_count, props.warp_size, is_gfx125, max_cluster


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def _cdiv(a: int, b: int) -> int:
    # ck_tile::integer_divide_ceil, (a + b - 1) / b in C++ (truncating)
    return _tdiv(a + b - 1, b)


def _tdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _num_splits_heuristic(batch_nhead_mblocks, num_sms, max_splits, fill_threshold):
    # fmha_fwd_runner.hpp num_splits_heuristic, in its float32 arithmetic
    if batch_nhead_mblocks >= _f32(_f32(fill_threshold) * num_sms):
        return 1
    max_splits = min(max_splits, num_sms)
    efficiency = []
    for num_splits in range(1, max_splits + 1):
        n_waves = _f32(batch_nhead_mblocks * num_splits / num_sms)
        efficiency.append(_f32(n_waves / math.ceil(n_waves)))
    max_efficiency = max(efficiency, default=0.0)
    for num_splits in range(1, max_splits + 1):
        if efficiency[num_splits - 1] >= 0.85 * max_efficiency:
            return num_splits
    return 1


def _override_num_splits(
    batch, nhead, max_seqlen_q, max_seqlen_k, hdim_q, hdim_v, num_cus, warp_size, is_gfx125
):
    # fmha_fwd_runner.hpp override_num_splits_if_necessary, num_splits < 1 and no dropout
    num_m_blocks = _cdiv(max_seqlen_q, 64)
    num_blocks_per_sm = 4 if warp_size == 32 else 2
    max_splits, fill_threshold = 128, 0.8
    if is_gfx125:
        if hdim_q % 8 != 0 or hdim_v % 8 != 0:
            return 1
        num_kv_tiles = _cdiv(max_seqlen_k, 64)
        max_splits = max(1, min(128, num_kv_tiles // 8))
        fill_threshold = 0.5
    return _num_splits_heuristic(
        batch * nhead * num_m_blocks, num_cus * num_blocks_per_sm, max_splits, fill_threshold
    )


def _seqlen_k_in_mask(window_left, seqlen_q, seqlen_k):
    # the key range of mask "b:window_left,0" (no sink) on whole 64-key tiles, rows 0 to seqlen_q - 1
    # (SimplifiedGenericAttentionMask<true>::GetSinkTileRangeAlongX, YTile 1, XTile 64)
    left = seqlen_k - 1 if window_left < 0 else window_left
    right = 0
    x = 1 + right + seqlen_k - seqlen_q
    y = 1 + left + seqlen_q - seqlen_k
    start = (max(-y + 1, 0) // 64) * 64
    end = _tdiv(min(seqlen_q - 1 + x, seqlen_k) + 63, 64) * 64
    return max(end - start, 0)


def num_splits_for(
    batch: int,
    nhead_q: int,
    nhead_k: int,
    seqlen_q: int,
    hdim: int,
    max_seqlen_k: int,
    window_left: int = -1,
    causal: bool = True,
    num_cus: int | None = None,
    warp_size: int | None = None,
    is_gfx125: bool | None = None,
    max_cluster: int | None = None,
) -> int:
    """fmha_fwd_runner.hpp's num_splits (-num_splits=0) for this op: batch mode, vectorized K / V, fp8bf16 dynq
    or bf16 d64 (the same rule: bf16 takes fp8's), no bias / sink / dropout, d = d_v = hdim, mask
    "b:window_left,0" when causal else none. Unlike the runner, 2 to 16 query tokens on fewer than 256 CUs scale
    the workgroup counts of ranges of 72 key tiles or fewer by num_cus / 256. Device numbers left None come from
    device_limits() of the current device."""
    if None in (num_cus, warp_size, is_gfx125, max_cluster):
        d_cus, d_warp, d_gfx125, d_cluster = device_limits()
        num_cus = d_cus if num_cus is None else num_cus
        warp_size = d_warp if warp_size is None else warp_size
        is_gfx125 = d_gfx125 if is_gfx125 is None else is_gfx125
        max_cluster = d_cluster if max_cluster is None else max_cluster

    tdm = is_gfx125
    merges_heads = tdm if causal else True
    merged_decode = merges_heads and seqlen_q == 1
    merged_queries = (
        merges_heads
        and nhead_k < nhead_q
        and tdm
        and hdim in (64, 128)
        and 1 < seqlen_q <= MAX_SEQLEN_Q
    )
    nhead_merged, seqlen_q_merged = nhead_q, seqlen_q
    if (merged_decode or merged_queries) and nhead_k < nhead_q:
        nhead_merged = nhead_k
        seqlen_q_merged = seqlen_q * (nhead_q // nhead_k)
    seqlen_k_in_mask = (
        _seqlen_k_in_mask(window_left, seqlen_q, max_seqlen_k) if causal and tdm else max_seqlen_k
    )
    num_splits = _override_num_splits(
        batch, nhead_merged, seqlen_q_merged, seqlen_k_in_mask, hdim, hdim, num_cus, warp_size, is_gfx125
    )

    if tdm and hdim in (64, 128) and (merged_decode or merged_queries) and 1 < max_cluster:
        workgroup_scale = 2 if hdim == 64 and merged_decode else 1
        max_workgroup = 512 * workgroup_scale
        long_workgroup = 256 * workgroup_scale
        long_tiles, wide_tiles_end, wide_from_long_tiles = 8, 72, 28
        grouped_tiles, max_clusters, per_tile_tiles = 512, 8, 4
        num_kv_tiles = _cdiv(seqlen_k_in_mask, 64)
        num_heads = batch * nhead_merged * _cdiv(seqlen_q_merged, 16)
        if merged_queries and num_kv_tiles <= wide_tiles_end and num_cus < 256:
            # the workgroup counts are for 256 CUs; on fewer, a short range takes proportionally fewer
            max_workgroup = max_workgroup * num_cus // 256
            long_workgroup = long_workgroup * num_cus // 256

        def power_of_two(limit):
            n = 1
            while 2 * n <= limit:
                n *= 2
            return n

        def power_of_two_ceil(n):
            p = 1
            while p < n:
                p *= 2
            return p

        long_splits = power_of_two(min(max_cluster, long_workgroup // num_heads))
        wide_splits = power_of_two(min(max_cluster, max_workgroup // num_heads))
        per_tile_splits = (
            min(
                power_of_two(min(max_cluster, max(1, long_workgroup // num_heads))),
                power_of_two_ceil(num_kv_tiles),
            )
            if per_tile_tiles <= num_kv_tiles
            else 1
        )
        clusters = power_of_two(
            min(
                max_clusters,
                long_workgroup // (num_heads * max_cluster),
                num_kv_tiles // (long_tiles * max_cluster),
            )
        )
        if 1 < clusters and grouped_tiles <= num_kv_tiles:
            num_splits = clusters * max_cluster
        elif (
            wide_from_long_tiles * long_splits <= num_kv_tiles
            and num_kv_tiles <= wide_tiles_end * wide_splits
        ):
            num_splits = wide_splits
        elif num_kv_tiles <= long_splits:
            num_splits = per_tile_splits
        elif num_kv_tiles <= 2 * long_splits:
            num_splits = max(1, long_splits // 2)
        elif merged_queries and wide_tiles_end * wide_splits < num_kv_tiles:
            num_splits = wide_splits
        else:
            num_splits = long_splits
        if merged_queries and num_splits == 2 and wide_from_long_tiles <= num_kv_tiles:
            if long_workgroup <= num_heads and num_kv_tiles <= wide_tiles_end:
                num_splits = 1
            else:
                num_splits = 4 if 4 <= max_cluster else 2

    if MAX_SPLITS < num_splits:
        raise ValueError(f"num_splits {num_splits} > {MAX_SPLITS}")
    return num_splits


__all__ = ["ck_verify5d", "device_limits", "load_ext", "num_splits_for", "workspace"]
