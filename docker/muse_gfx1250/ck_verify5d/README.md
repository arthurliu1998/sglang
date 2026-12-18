# CK target verify for the vectorized_5d KV pool (muse, gfx1250) — 2026-12-17

This directory makes sglang run TARGET_VERIFY attention on the vectorized_5d KV pool (page 64, FP8 or BF16) with a
CK Tile split-KV decode kernel. Without it, the 5D pool's target verify goes to unified_attention, which reads the
5D buffer as a 4D one and computes the wrong result.

- sglang base: PR #50844, fork `zijiecode/sglang` commit `58307a60`. The previous commit on this branch adds the
  flag and the call (`environ.py`, `aiter_backend.py`).
- CK: rocm-libraries `develop` `66f4c5e9ca2` plus `ck_e21_on_66f4c5e9ca2.patch` (PR #17968, the fp8 decode, plus
  the bf16 decode). The headers in `ck/` are that tree, so you do not need a CK checkout.
- The kernel is compiled on first use by sglang's `load_jit`, with the container's hipcc.

## Scope

With `SGLANG_ROCM_CK_VERIFY_5D=1` and the vectorized_5d pool (`SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d`,
`--page-size 64`), every target verify goes to the CK op, provided the backend runs target verify through unified
attention: unified attention on (automatic with a sliding-window KV pool, as in muse; otherwise set
`SGLANG_USE_AITER_UNIFIED_ATTN=1`), no MLA, topk 1, and `SGLANG_AITER_UNIFIED_VERIFY` not 0. Otherwise the flag
has no effect, and target verify stays on a path that does not support the 5D pool. The op supports:

- head_dim 64, bf16 Q, and either KV cache `fp8_e4m3` with per-tensor k/v descales or KV cache `bf16`;
- no attention sinks, no logit soft cap, no cross attention, GQA (Hkv < Hq);
- 1 to 16 query tokens per request (DFlash uses 8).

A target verify that reaches the CK op with anything else raises `NotImplementedError` naming the unsupported
field, rather than falling back to unified_attention, which computes a wrong result on the 5D pool. With the flag
unset, sglang is unchanged.

Sliding-window layers use `window_left = sliding_window_size - 1` with a bottom-right causal mask; full layers
use a plain bottom-right causal mask.

## Contents

| Path | What it is |
|---|---|
| `ck_verify5d.py`, `ck_verify5d_gfx1250.cu` | The op (Python module plus the tvm-ffi wrapper), imported from `PYTHONPATH` |
| `ck_gen_20261217/` | CK-generated kernel sources (fp8 and bf16: 2 decode and 2 combine instances each, and their dispatch API) |
| `ck/` | CK headers needed by the build |
| `g4_ck_verify5d_20261217.py` | Single-GPU correctness test against an fp32 reference (optional) |
| `perf_ck_verify5d_vs_ua_20261218.py` | Single-GPU speed test of the op against unified_attention and the muse verify kernels (optional) |
| `gen_ck_verify5d_20261217.sh`, `ck_e21_on_66f4c5e9ca2.patch` | How `ck_gen_20261217/` and `ck/` were produced (needs a full CK tree; not needed to deploy) |
| `MD5SUMS` | Checksums |

## Steps

The examples assume the launch layout of `launch.sh` (`W=/work`, this branch checked out at `$W/sglang`).

1. Set the environment, for steps 2 to 4:

   ```bash
   PKG=$W/sglang/docker/muse_gfx1250/ck_verify5d
   export PYTHONPATH=$W/sglang/python:$PKG
   ```

   `ck_verify5d.py` finds `ck/` and `ck_gen_20261217/` next to itself. `CK_VERIFY5D_CK_ROOT`,
   `CK_VERIFY5D_CK_BUILD_INCLUDE` and `CK_VERIFY5D_GEN_DIR` override them.

2. Build the op once before starting the server (about 1 minute cold). This step is optional: each rank would
   otherwise build it on its first target verify, with a file lock so only one of them compiles. It is required
   if `SGLANG_CRASH_ON_JIT_COMPILE` is set. The build is cached under `$SGLANG_JIT_CACHE_DIR` (default
   `~/.cache/sglang/jit`); a new container starts with an empty cache.

   ```bash
   python3 -c "import ck_verify5d; ck_verify5d.load_ext(); print('ok')"
   ```

3. (Optional) Run the single-GPU correctness test (Hq 16, Hkv 2, d 64; Sq 1, 3, 8 and 16; SWA and full; bs 1 to 64;
   8K and 128K context; sglang's page-table-wide `max_seqlen_k`; keys at the window and causal edges; two
   launches per case on one workspace) for the KV dtype you deploy. Exit code 0 means every case passed:

   ```bash
   HIP_VISIBLE_DEVICES=0 python3 $PKG/g4_ck_verify5d_20261217.py --kv bf16 --set full   # or --kv fp8
   ```

4. (Optional) Run the single-GPU speed test (muse TP8 shape, Sq 8; SWA and full; bs 1, 4, 16, 64 at 8K and bs 8 at
   128K; FP8 and BF16 KV) on an idle GPU, about 5 minutes once the kernels are compiled. Per point it times the op,
   aiter `unified_attention` as the target verify calls it on the same 5D pool (with `shuffled_kv_cache=True`,
   without which it computes a wrong result there) and, on FP8, sglang's default muse verify kernels
   (`_muse_verify_attention` on an NHD page-16 copy of the same K / V); the op and unified_attention run both with
   the actual length and with sglang's bound as `max_seqlen_k` (`--bound`, default 131072: page-table width x 64,
   what the deploy passes). Each arm is checked against an fp32 reference before it is timed (one HIP graph replay
   of 3000 calls, 6 rounds, median); exit code 0 means every check passed. It ends with the summary table below
   (the bound arms and the fastest of them per point). We ran it with aiter `2749509b` on `PYTHONPATH` (the
   unified_attention of PR #50844's aiter pin `e279372e`):

   ```bash
   HIP_VISIBLE_DEVICES=0 python3 $PKG/perf_ck_verify5d_vs_ua_20261218.py   # = --kv fp8,bf16 --sq 8 --bound 131072
   ```

5. Launch. With `launch.sh`, the positional `ENV=V` arguments are exported after the script sets its own
   `PYTHONPATH`, so pass the full `PYTHONPATH` there; the later `--page-size 64` in `EXTRA_ARGS` overrides the
   script's `--page-size 16`, and for a BF16 KV cache the later `--kv-cache-dtype bf16` overrides its `fp8_e4m3`:

   ```bash
   cd $W/sglang/docker/muse_gfx1250
   EXTRA_ARGS="--page-size 64 --kv-cache-dtype bf16" ./launch.sh ck5d \
     SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d SGLANG_ROCM_CK_VERIFY_5D=1 \
     PYTHONPATH=$W/sglang/python:$W/sglang/docker/muse_gfx1250/ck_verify5d
   ```

## Speed test results (2026-12-18, one MI450 GPU with 96 CUs, sgl-dev mi45x 20261207 container: torch 2.12, triton 3.9, flydsl 0.5.0; aiter 2749509b)

The summary table step 4 prints with its defaults, µs per call (CK = the op, UA = unified_attention, muse = the
muse verify kernels), all with sglang's `max_seqlen_k` bound of 131072 as the deploy passes it; every check passed.
muse runs only on FP8 (on BF16 the deploy uses unified_attention):

| layer | bs | ctx | fp8 CK | fp8 muse | fp8 UA | fp8 fastest | bf16 CK | bf16 UA | bf16 fastest | CK splits | CK / UA fp8 / bf16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| swa | 1 | 8192 | 3.95 | 5.19 | 24.76 | CK | 4.15 | 13.52 | CK | 8 / 8 | 0.16 / 0.31 |
| swa | 4 | 8192 | 4.87 | 6.35 | 25.58 | CK | 5.69 | 13.83 | CK | 4 / 4 | 0.19 / 0.41 |
| swa | 16 | 8192 | 8.20 | 8.60 | 26.87 | CK | 9.96 | 14.43 | CK | 1 / 1 | 0.31 / 0.69 |
| swa | 64 | 8192 | 18.52 | 18.17 | 56.08 | muse | 30.01 | 22.09 | UA | 1 / 1 | 0.33 / 1.36 |
| swa | 8 | 131072 | 5.95 | 8.05 | 25.98 | CK | 9.49 | 14.06 | CK | 4 / 4 | 0.23 / 0.67 |
| full | 1 | 8192 | 5.65 | 5.75 | 9.71 | CK | 9.00 | 9.11 | CK | 32 / 32 | 0.58 / 0.99 |
| full | 4 | 8192 | 9.85 | 7.22 | 10.88 | muse | 15.41 | 11.25 | UA | 16 / 16 | 0.90 / 1.37 |
| full | 16 | 8192 | 18.74 | 15.25 | 27.77 | muse | 29.62 | 34.64 | CK | 4 / 4 | 0.67 / 0.86 |
| full | 64 | 8192 | 57.30 | 52.52 | 126.27 | muse | 91.68 | 149.46 | CK | 1 / 1 | 0.45 / 0.61 |
| full | 8 | 131072 | 109.32 | 96.05 | 151.21 | muse | 182.80 | 199.88 | CK | 8 / 8 | 0.72 / 0.91 |

- The bound does not change unified_attention (within 0.4%) or the muse kernels (their split counts follow the
  batch size only). It does change the op's split count on full layers: the rule sees 131072 keys, so at 8K bs 1
  and 4 it takes 32 and 16 splits instead of 16 and 8 (with the actual length: FP8 4.71 / 6.95 µs, BF16 5.35 /
  11.93 µs).
- The muse verify kernels are faster than the op at SWA bs 64 and full bs 4 and up; the op is faster at bs 1
  to 16 and 128K on sliding-window layers and bs 1 on full ones. Note that the muse column also merges its splits, which the deploy does in the
  output norm-gate kernel instead.
- The split rule was tuned on a 256-CU MI450. On fewer CUs, `num_splits_for` now scales its workgroup counts by
  CUs / 256 for ranges of 72 key tiles or fewer (sliding-window layers, full layers up to 4.5K), the numbers
  above: on 96 CUs SWA bs 1 / 4 / 16 take 8 / 4 / 1 splits instead of 16 / 8 / 4 (bs 16: FP8 10.1 -> 8.2 µs,
  BF16 15.2 -> 10.0 µs). Over split scans of 36 Sq 8 points (SWA and full, 2K to 128K, bs 1 to 64) the rule is
  within 1.023x of the fastest split count on average, against 1.111x before; at 256 CUs and up it is unchanged.
- With Sq 8, the 64 query rows of a KV head take 4 workgroups of 16 rows, and each reads the whole window: the
  L2 read sectors are 4.0x those of Sq 2 on the same grid. This is why SWA bs 64 on BF16 stays slower than
  unified_attention even with 1 split.

## What we verified (2026-12-17, one MI450 GPU, HIP 7.18 / AMD clang 24, torch 2.14, tvm-ffi 0.1.11)

- Correctness: the test in step 3 passes 51 of 51 cases with `--kv bf16` and 51 of 51 with `--kv fp8`, with the
  split counters back at zero after every launch. The KV pool is written by sglang's own 5D writer and read back
  by sglang's gather for the reference. For each dtype, each negative control (`--negative`) passes unmutated
  and fails as expected with a window off by 512, the window off by +1 or -1 keys, a wrong page, and the causal
  mask removed.
- The JIT build reads its CK headers from `ck/` only.
- bf16 kernel speed (2026-12-16, CK's own example build of the same kernel, not this op): Sq 8 and 1, sliding
  window and full, bs 1 to 64 at 8K and bs 8 at 128K context, 1.2–3.3x faster than aiter `unified_attention`
  (gluon) on the same bf16 5D page-64 cache, both given the actual context length and reading the same KV on
  every call.

Earlier, with the fp8 op on the previous CK tree (2026-12-11):

- The op works under HIP graph capture and runs on torch's current stream.
- Kernel time against CK's own example build of the same kernel: equal or up to 4% faster at 7 of 10 points;
  10–15% slower (0.4–0.5 µs) at the 3 points that use 16 splits. A kernel trace shows the kernel itself runs
  longer (not the launch); the assembly points at the split combine's loads, not yet confirmed.
- sglang passes the page-table width x 64 as the length bound, so on full-attention layers at bs 1 and 4 the op
  uses more splits than the actual length needs (8K context: 16 -> 32 and 8 -> 16), which costs 0.7 µs (16%)
  and 0.1 µs (3%) per call. Sliding-window layers and bs 8 and above are not affected. bf16 picks its splits by
  the same rule, so its bound works the same way.

## Not verified yet

- The patched sglang has not been run as a server: no end-to-end run, no accuracy check. Note that the 5D layout
  also changes the KV writer and the prefill path, so an accuracy difference against the default NHD page-16
  deployment does not by itself point at this op.
- The sglang-rocm mi45x container's hipcc may be a different version from the one we tested; the kernel is
  compiled by whichever hipcc the container has.
- The bf16 op's speed on a 256-CU MI450 (it is measured above on 96 CUs only). The bf16 split rule is fp8's; on
  96 CUs bf16 full layers at 8K prefer fewer splits than fp8 (bs 4: 4 instead of 8, 9.6 against 12.0 µs), not
  yet in the rule.
