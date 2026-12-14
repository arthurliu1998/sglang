# CK target verify for the vectorized_5d KV pool (muse, gfx1250) — 2026-12-14

This directory makes sglang run TARGET_VERIFY attention on the vectorized_5d KV pool (page 64, FP8) with a CK
Tile split-KV decode kernel. Without it, the 5D pool's target verify goes to unified_attention, which reads the
5D buffer as a 4D one and computes the wrong result.

- sglang base: PR #50844, fork `zijiecode/sglang` commit `58307a60`. The previous commit on this branch adds the
  flag and the call (`environ.py`, `aiter_backend.py`).
- CK: rocm-libraries `develop` `a5d9c79efe93` plus `ck_v7_on_a5d9c79efe93.patch`. The headers in `ck/` are that
  tree, so you do not need a CK checkout.
- The kernel is compiled on first use by sglang's `load_jit`, with the container's hipcc.

## Scope

With `SGLANG_ROCM_CK_VERIFY_5D=1` and the vectorized_5d pool (`SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d`,
`--page-size 64`), every target verify goes to the CK op. It supports:

- head_dim 64, KV cache `fp8_e4m3`, bf16 Q, per-tensor k/v descale;
- no attention sinks, no logit soft cap, no cross attention, GQA (Hkv < Hq);
- 1 to 16 query tokens per request (DFlash uses 8).

Any other target verify raises `NotImplementedError` naming the unsupported field, rather than falling back to
unified_attention, which computes a wrong result on the 5D pool. With the flag unset, sglang is unchanged.

Sliding-window layers use `window_left = sliding_window_size - 1` with a bottom-right causal mask; full layers
use a plain bottom-right causal mask.

## Contents

| Path | What it is |
|---|---|
| `ck_verify5d.py`, `ck_verify5d_gfx1250.cu` | The op (Python module plus the tvm-ffi wrapper), imported from `PYTHONPATH` |
| `ck_gen_20261211/` | CK-generated kernel sources (2 decode instances, 2 combine instances, and their dispatch API) |
| `ck/` | CK headers needed by the build |
| `g4_ck_verify5d_20261211.py` | Single-GPU correctness test against an fp32 reference (optional) |
| `gen_ck_verify5d_20261211.sh`, `ck_v7_on_a5d9c79efe93.patch` | How `ck_gen_20261211/` and `ck/` were produced (needs a full CK tree; not needed to deploy) |
| `MD5SUMS` | Checksums |

## Steps

The examples assume the launch layout of `launch.sh` (`W=/work`, this branch checked out at `$W/sglang`).

1. Set the environment, for steps 2 and 3:

   ```bash
   PKG=$W/sglang/docker/muse_gfx1250/ck_verify5d
   export PYTHONPATH=$W/sglang/python:$PKG
   ```

   `ck_verify5d.py` finds `ck/` and `ck_gen_20261211/` next to itself. `CK_VERIFY5D_CK_ROOT`,
   `CK_VERIFY5D_CK_BUILD_INCLUDE` and `CK_VERIFY5D_GEN_DIR` override them.

2. Build the op once before starting the server (about 1 minute cold). This step is optional: each rank would
   otherwise build it on its first target verify, with a file lock so only one of them compiles. It is required
   if `SGLANG_CRASH_ON_JIT_COMPILE` is set. The build is cached under `$SGLANG_JIT_CACHE_DIR` (default
   `~/.cache/sglang/jit`); a new container starts with an empty cache.

   ```bash
   python3 -c "import ck_verify5d; ck_verify5d.load_ext(); print('ok')"
   ```

3. (Optional) Run the single-GPU correctness test (Hq 16, Hkv 2, d 64; Sq 8 and 1; SWA and full; bs 1 to 64;
   8K and 128K context; sglang's page-table-wide `max_seqlen_k`; keys at the window and causal edges; two
   launches per case on one workspace). Exit code 0 means every case passed:

   ```bash
   HIP_VISIBLE_DEVICES=0 python3 $PKG/g4_ck_verify5d_20261211.py --set full
   ```

4. Launch. With `launch.sh`, the positional `ENV=V` arguments are exported after the script sets its own
   `PYTHONPATH`, so pass the full `PYTHONPATH` there; the later `--page-size 64` in `EXTRA_ARGS` overrides the
   script's `--page-size 16`:

   ```bash
   cd $W/sglang/docker/muse_gfx1250
   EXTRA_ARGS="--page-size 64" ./launch.sh ck5d \
     SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d SGLANG_ROCM_CK_VERIFY_5D=1 \
     PYTHONPATH=$W/sglang/python:$W/sglang/docker/muse_gfx1250/ck_verify5d
   ```

## What we verified (2026-12-11, one MI450 GPU, HIP 7.18 / AMD clang 24, torch 2.14, tvm-ffi 0.1.11)

- Correctness: the test in step 3 passes 43 of 43 cases, with the split counters back at zero after every
  launch. The KV pool is written by sglang's own 5D writer and read back by sglang's gather for the reference.
  Each negative control passes unmutated and fails as expected with a window off by 512, the window off by +1
  or -1 keys, a wrong page, and the causal mask removed.
- The op works under HIP graph capture and runs on torch's current stream.
- Kernel time against CK's own example build of the same kernel: equal or up to 4% faster at 7 of 10 points;
  10–15% slower (0.4–0.5 µs) at the 3 points that use 16 splits. A kernel trace shows the kernel itself runs
  longer (not the launch); the assembly points at the split combine's loads, not yet confirmed.
- sglang passes the page-table width x 64 as the length bound, so on full-attention layers at bs 1 and 4 the op
  uses more splits than the actual length needs (8K context: 16 -> 32 and 8 -> 16), which costs 0.7 µs (16%)
  and 0.1 µs (3%) per call. Sliding-window layers and bs 8 and above are not affected.

## Not verified yet

- The patched sglang has not been run as a server: no end-to-end run, no accuracy check. Note that the 5D layout
  also changes the KV writer and the prefill path, so an accuracy difference against the default NHD page-16
  deployment does not by itself point at this op.
- The sglang-rocm mi45x container's hipcc may be a different version from the one we tested; the kernel is
  compiled by whichever hipcc the container has.
