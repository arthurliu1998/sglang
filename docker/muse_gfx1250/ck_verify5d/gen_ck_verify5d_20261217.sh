#!/usr/bin/env bash
# Generates the CK sources ck_verify5d.py compiles: the gfx1250 d64 vectorized (5D page64) split-KV decode
# instances, fp8bf16 dynq and bf16 (mask, nmask each), the combine instances their api names (lse, nlse each),
# and a fmha_fwd_splitkv_api.cpp that dispatches among these only. The instance sources are the same
# generate.py output as the CK build's (F_idx is always 0); only the api is smaller.
#
#   gen_ck_verify5d_20261217.sh [output dir]   (default: ck_gen_20261217 next to this script)
#   CK_VERIFY5D_CK_ROOT (required): projects/composablekernel of rocm-libraries develop 66f4c5e9ca2 with
#   ck_e21_on_66f4c5e9ca2.patch applied
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
ck_root=${CK_VERIFY5D_CK_ROOT:?set CK_VERIFY5D_CK_ROOT to projects/composablekernel of the CK tree}
out=${1:-$here/ck_gen_20261217}

# *bf16: fp8bf16 and bf16, not fp16; nsink_[dv][ye]: dynq (fp8bf16) and no qscale (bf16), not pertensor
combine='fmha_fwd_splitkv_combine_d64_*bf16_batch_b32_unused_ps_*lse_nsquant'
decode='fmha_fwd_splitkv_d64_*bf16_batch_b16x64x64x64x64x64_r1x4x1_r1x4x1_w16x16x*_qr_tdm_decode_pagedkv_vr_pssk_nlogits_nbias_*mask_lse_nsquant_pagedkv_nsink_[dv][ye]*'

mkdir -p "$out"
# no __pycache__ in the CK tree
PYTHONDONTWRITEBYTECODE=1 python3 "$ck_root/example/ck_tile/01_fmha/generate.py" \
    --targets gfx1250 --api fwd_splitkv --optdim 64 --receipt 0 \
    --filter "$combine@$decode" --output_dir "$out"
ls -1 "$out"
