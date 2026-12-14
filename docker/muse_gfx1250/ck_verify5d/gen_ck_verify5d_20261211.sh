#!/usr/bin/env bash
# Generates the CK sources ck_verify5d.py compiles: the gfx1250 d64 fp8bf16 dynq vectorized (5D page64)
# split-KV decode instances (mask, nmask), the two combine instances their api names (lse, nlse), and
# a fmha_fwd_splitkv_api.cpp that dispatches among these only. The instance sources are the same
# generate.py output as the CK build's (F_idx is always 0); only the api is smaller.
#
#   gen_ck_verify5d_20261211.sh [output dir]   (default: ck_gen_20261211 next to this script)
#   CK_VERIFY5D_CK_ROOT (required): projects/composablekernel of rocm-libraries develop a5d9c79efe93 with
#   ck_v7_on_a5d9c79efe93.patch applied
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
ck_root=${CK_VERIFY5D_CK_ROOT:?set CK_VERIFY5D_CK_ROOT to projects/composablekernel of the CK tree}
out=${1:-$here/ck_gen_20261211}

combine='fmha_fwd_splitkv_combine_d64_fp8bf16_batch_b32_unused_ps_*lse_nsquant'
decode='fmha_fwd_splitkv_d64_fp8bf16_batch_b16x64x64x64x64x64_r1x4x1_r1x4x1_w16x16x64_w16x16x64_qr_tdm_decode_pagedkv_vr_pssk_nlogits_nbias_*mask_lse_nsquant_pagedkv_nsink_dynq_vectorized'

mkdir -p "$out"
# no __pycache__ in the CK tree
PYTHONDONTWRITEBYTECODE=1 python3 "$ck_root/example/ck_tile/01_fmha/generate.py" \
    --targets gfx1250 --api fwd_splitkv --optdim 64 --receipt 0 \
    --filter "$combine@$decode" --output_dir "$out"
ls -1 "$out"
