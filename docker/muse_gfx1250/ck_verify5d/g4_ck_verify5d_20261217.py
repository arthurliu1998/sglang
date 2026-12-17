#!/usr/bin/env python3
"""G4 for the CK 5D verify op (ck_verify5d.py) on one GPU, muse TP8 shape: Hq 16, Hkv 2, d 64, KV in sglang's
vectorized_5d pool (page 64), bf16 Q: --kv fp8 (default) fp8 e4m3 KV with per-tensor descales, Q quantized per row
inside the kernel (dynq); --kv bf16 bf16 KV, no scales.

The pool is written by sglang's own SHUFFLE writer (launch_reshape_and_cache_shuffle_5d) and read back by its
gather (launch_gather_shuffle_5d_to_linear) for the reference, so the op is checked against sglang's layout,
not CK's runner image of it. Pages are a random permutation; page-table entries past a sequence point at a
NaN page and the unused slots of each last page are NaN, so a read outside a sequence fails the check.

Reference = the CK runner's (fmha_fwd_runner.hpp), fp32 softmax over the pool's K / V: fp8 -> Q quantized per row
like the kernel (scale = amax / 448), K / V times their per-tensor scales; bf16 -> Q, K and V as they are. Pass =
|o - ref| <= atol + rtol |ref| with the runner's limits (fp8bf16: rtol 1e-2, atol 1.8e-1; bf16: rtol 1e-2, atol
1e-2), and no NaN / inf in o.

Every case launches twice on the same workspace without clearing it: both outputs must pass and the split counters
must be zero after each launch. Bound cases pass sglang's host bound (page-table width x 64) as max_seqlen_k, with
a page table that wide, so num_splits is picked for the bound, not the lengths. Spike cases put one key with a
large score at a mask edge (window: the first key the oldest query sees and the key before it; causal: the key
after the oldest query), so a mask off by one key moves O by about MARK. Negative controls (--negative) first run
the same data unmutated, which must pass.

Run with PYTHONPATH = sglang's python/ and this directory (README.md step 3):
  python3 g4_ck_verify5d_20261217.py [--kv fp8|bf16] [--set quick|full] [--seed N] [--negative]
Exit code 0 = every case passed.
"""
import argparse
import math
import sys
import time

import torch

from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
    launch_gather_shuffle_5d_to_linear,
    launch_reshape_and_cache_shuffle_5d,
)

import ck_verify5d

HQ, HKV, D, PAGE = 16, 2, 64, 64
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
# per --kv: the pool's dtype and the runner's limits (get_elimit<FmhaFwdFp8Bf16> / <FmhaFwdBf16>)
KV = {"fp8": (FP8, 1e-2, 1.8e-1), "bf16": (torch.bfloat16, 1e-2, 1e-2)}
SWA_LEFT = 2047  # sliding_window_size 2048 -> CK b:2047,0
QMAX = 3.0  # runner init=3: Q uniform in [-3, 3]
# V[..., 0] of every key no SWA query sees (t < n - sq - SWA_LEFT): random K / V alone leave softmax near uniform,
# so a window a few hundred keys off moves O by less than ATOL; full-causal cases must still see these keys
MARK = 4.0
# spike cases: K of a spike key 2 in every dim, Q + 1 in every dim -> its score ~16 above the others (scale 1/8)
SPIKE_K, SPIKE_Q = 2.0, 1.0
BOUND = 131072  # sglang's host bound: page-table width x 64 (its context length)

# (name, sq, window_left (-1 = full), sequence lengths[, num_splits (0 = num_splits_for), causal][, options])
# options: bound (max_seqlen_k and page-table width x 64), spike ("window" / "causal")
SETS = {
    "quick": [
        ("sq8_swa_b1_8k", 8, SWA_LEFT, [8192]),
        ("sq8_full_b1_8k", 8, -1, [8192]),
        ("sq8_swa_b3_mixed", 8, SWA_LEFT, [65, 2049, 8192]),
        ("sq8_full_b1_8k_bound", 8, -1, [8192], dict(bound=BOUND)),
        ("sq8_swa_b2_spike_window", 8, SWA_LEFT, [8192, 2056], dict(spike="window")),
    ],
}
SETS["full"] = SETS["quick"] + [
    (f"sq{sq}_{m}_b{bs}_{ctx // 1024}k", sq, left, [ctx] * bs)
    for sq in (8, 1)
    for m, left in (("swa", SWA_LEFT), ("full", -1))
    for bs, ctx in ((4, 8192), (16, 8192), (64, 8192), (1, 131072), (4, 131072))
] + [
    ("sq8_full_b3_mixed", 8, -1, [65, 2049, 8192]),
    ("sq8_swa_b5_edges", 8, SWA_LEFT, [8, 9, 64, 72, 2056]),
    ("sq8_full_b5_edges", 8, -1, [8, 9, 64, 72, 2056]),
    ("sq1_swa_b4_edges", 1, SWA_LEFT, [1, 63, 64, 2049]),
    ("sq1_full_b4_edges", 1, -1, [1, 63, 64, 2049]),
    # forced split counts: one split, one cluster, several clusters (split_counters); the no-mask instance
    ("sq8_full_b2_128k_ns1", 8, -1, [131072, 70000], 1),
    ("sq8_full_b2_128k_ns16", 8, -1, [131072, 70000], 16),
    ("sq8_full_b2_128k_ns64", 8, -1, [131072, 70000], 64),
    ("sq8_swa_b2_8k_ns32", 8, SWA_LEFT, [8192, 3000], 32),
    ("sq1_nmask_b4_8k", 1, -1, [8192, 65, 2049, 1], 0, False),
    # sglang's bound: more splits than the lengths need (full b1 16 -> 32, b4 8 -> 16), many of them empty
    ("sq8_full_b4_mixed_bound", 8, -1, [8192, 9, 72, 2056], dict(bound=BOUND)),
    ("sq8_swa_b1_8k_bound", 8, SWA_LEFT, [8192], dict(bound=BOUND)),
    ("sq1_full_b1_8k_bound", 1, -1, [8192], dict(bound=BOUND)),
    ("sq8_full_b1_72_bound1m", 8, -1, [72], dict(bound=1048576)),
    # mask edges
    ("sq1_swa_b2_spike_window", 1, SWA_LEFT, [8192, 2049], dict(spike="window")),
    ("sq8_swa_b2_spike_causal", 8, SWA_LEFT, [8192, 2056], dict(spike="causal")),
    ("sq8_full_b2_spike_causal", 8, -1, [8192, 2056], dict(spike="causal")),
    ("sq8_full_b2_spike_causal_bound", 8, -1, [8192, 2056], dict(spike="causal", bound=BOUND)),
    # other query lengths: 3 (24 merged rows: a full 16-row tile and a partial one) and 16 (MAX_SEQLEN_Q)
    ("sq3_swa_b4_mixed", 3, SWA_LEFT, [3, 65, 2049, 8192]),
    ("sq3_full_b4_mixed", 3, -1, [3, 65, 2049, 8192]),
    ("sq3_full_b1_8k_bound", 3, -1, [8192], dict(bound=BOUND)),
    ("sq3_full_b2_spike_causal", 3, -1, [8192, 2051], dict(spike="causal")),
    ("sq16_swa_b4_mixed", 16, SWA_LEFT, [16, 65, 2049, 8192]),
    ("sq16_full_b4_mixed", 16, -1, [16, 65, 2049, 8192]),
    ("sq16_full_b1_8k_bound", 16, -1, [8192], dict(bound=BOUND)),
    ("sq16_swa_b2_spike_window", 16, SWA_LEFT, [8192, 2064], dict(spike="window")),
]
# G3 negative controls: the op gets a wrong input the reference does not see; the same data unmutated must PASS and
# mutated must FAIL. (name, sq, window_left, lengths, mutation[, options])
NEGATIVE = [
    ("neg_window_off_by_512", 8, SWA_LEFT, [8192, 4096], "window+512"),
    ("neg_page_to_nan_page", 8, SWA_LEFT, [8192, 4096], "page"),
    ("neg_no_causal", 8, -1, [16, 9], "causal"),  # short: 7 future keys of 8192 would hide in the limits
    ("neg_window_plus1_spike", 8, SWA_LEFT, [8192, 2056], "window+1", dict(spike="window")),
    ("neg_window_minus1_spike", 8, SWA_LEFT, [8192, 2056], "window-1", dict(spike="window")),
    ("neg_no_causal_spike_8k", 8, -1, [8192, 2056], "causal", dict(spike="causal")),
]


def spike_keys(spike, n, sq, left):
    """(token, V[..., 1]) of the spike keys of a sequence of n tokens: window -> the first key the oldest query sees
    (+MARK) and the key before it (-MARK); causal -> the key after the oldest query (+MARK)"""
    if spike == "window":
        first = n - sq - left
        return [(first, MARK), (first - 1, -MARK)]
    return [(n - sq + 1, MARK)]


def build_pool(lens, sq, gen, dev, kv_dtype, width=0, spikes=()):
    """K / V bf16 per token, written by sglang's SHUFFLE writer into a permuted 5D pool of kv_dtype. Returns the
    pool, the page table (bs, W) int32 (W at least width), the per-tensor descales (fp8; None for bf16) and the
    slot ids of every sequence. spikes: (token, V[..., 1]) per sequence, keys with K = SPIKE_K."""
    pages = [math.ceil(n / PAGE) for n in lens]
    n_pages = sum(pages) + 1  # + 1 NaN page for the table entries past a sequence
    perm = torch.randperm(n_pages, generator=gen).tolist()
    nan_page = perm[-1]
    width = max(max(pages), width)
    table = torch.full((len(lens), width), nan_page, dtype=torch.int32)
    slots, at = [], 0
    for b, n in enumerate(lens):
        ids = perm[at:at + pages[b]]
        at += pages[b]
        table[b, :pages[b]] = torch.tensor(ids, dtype=torch.int32)
        t = torch.arange(n)
        slots.append(torch.tensor(ids)[t // PAGE] * PAGE + t % PAGE)
    slot = torch.cat(slots).to(dev)
    total = slot.numel()
    k = (torch.rand(total, HKV, D, generator=gen) * 2 - 1).to(torch.bfloat16).to(dev)
    v = torch.rand(total, HKV, D, generator=gen) * 2 - 1
    pos = torch.cat([torch.arange(n) - (n - sq - SWA_LEFT) for n in lens])
    v[pos < 0, :, 0] = MARK
    for at, keys in zip([sum(lens[:b]) for b in range(len(lens))], spikes):
        for t, val in keys:
            k[at + t] = SPIKE_K
            v[at + t, :, 1] = val
    v = v.to(torch.bfloat16).to(dev)
    k_scale = v_scale = None
    if kv_dtype == FP8:
        k_scale = (k.float().abs().amax() / FP8_MAX).reshape(1)
        v_scale = (v.float().abs().amax() / FP8_MAX).reshape(1)
    x = 16 // kv_dtype.itemsize
    raw = {1: torch.uint8, 2: torch.int16}[kv_dtype.itemsize]
    nan = torch.tensor(float("nan")).to(kv_dtype).view(raw)
    k_cache = torch.full((n_pages, HKV, D // x, PAGE, x), nan.item(), dtype=raw, device=dev).view(kv_dtype)
    v_cache = torch.full((n_pages, HKV, PAGE // x, D, x), nan.item(), dtype=raw, device=dev).view(kv_dtype)
    launch_reshape_and_cache_shuffle_5d(k, v, k_cache, v_cache, slot, k_scale=k_scale, v_scale=v_scale)
    return k_cache, v_cache, table.to(dev), k_scale, v_scale, slots


def quantize_q(q):
    """the kernel's per-row Q quantization (runner dynq_row_quantizer), returned dequantized in fp32"""
    x = q.float()
    scale = x.abs().amax(-1, keepdim=True) / FP8_MAX
    inv = 1.0 / scale.clamp_min(1e-20)
    return (x * inv).to(FP8).float() * scale


def reference(q, k_cache, v_cache, k_scale, v_scale, slots, lens, sq, left, scale_s, causal):
    qf = (quantize_q(q) if k_cache.dtype == FP8 else q.float()).view(len(lens), sq, HQ, D)
    out = torch.empty(len(lens), sq, HQ, D, dtype=torch.float32, device=q.device)
    g = HQ // HKV
    for b, n in enumerate(lens):
        k8, v8 = launch_gather_shuffle_5d_to_linear(k_cache, v_cache, slots[b].to(q.device))
        if k_scale is not None:
            k8, v8 = k8.float() * k_scale, v8.float() * v_scale
        kf = k8.float().repeat_interleave(g, dim=1)  # (n, HQ, D)
        vf = v8.float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", qf[b], kf) * scale_s
        pos = torch.arange(n - sq, n, device=q.device)[:, None]
        key = torch.arange(n, device=q.device)[None, :]
        allowed = key <= (pos if causal else n - 1)
        if left >= 0:
            allowed &= key >= pos - left
        s = s.masked_fill(~allowed[None], float("-inf"))
        out[b] = torch.einsum("hqk,khd->qhd", torch.softmax(s, dim=-1), vf)
    return out.view(-1, HQ, D)


def run_case(name, sq, left, lens, gen, dev, kv, ns=0, causal=True, mutation=None, bound=0, spike=None):
    """two launches on one workspace; returns (both outputs pass, counters zero after each, finite, ns, max |err|,
    max err / limit)"""
    kv_dtype, rtol, atol = KV[kv]
    spikes = [spike_keys(spike, n, sq, left) for n in lens] if spike else ()
    k_cache, v_cache, table, k_scale, v_scale, slots = build_pool(lens, sq, gen, dev, kv_dtype, bound // PAGE,
                                                                  spikes)
    bs = len(lens)
    q = (torch.rand(bs * sq, HQ, D, generator=gen) * 2 - 1) * QMAX + (SPIKE_Q if spike else 0.0)
    q = q.to(torch.bfloat16).to(dev)
    seqlens = torch.tensor(lens, dtype=torch.int32, device=dev)
    scale_s = 1.0 / math.sqrt(D)
    max_k = bound or max(lens)
    ns = ns or ck_verify5d.num_splits_for(bs, HQ, HKV, sq, D, max_k, window_left=left, causal=causal)
    ws = ck_verify5d.workspace(bs, sq, ns, dev)
    ck_table, ck_left, ck_causal = table, left, causal
    if mutation in ("window+512", "window+1", "window-1"):
        ck_left = left + int(mutation[len("window"):])
    elif mutation == "page":  # the last page of sequence 0 -> the NaN page (sequence 1 is shorter: its last entry)
        ck_table = table.clone()
        ck_table[0, (lens[0] - 1) // PAGE] = table[1, -1]
    elif mutation == "causal":
        ck_causal = False
    ref = reference(q, k_cache, v_cache, k_scale, v_scale, slots, lens, sq, left, scale_s, causal)
    limit = atol + rtol * ref.abs()
    ok, zero, finite, emax, ratio = True, True, True, 0.0, 0.0
    for _ in range(2):
        o = torch.full((bs * sq, HQ, D), float("nan"), dtype=torch.bfloat16, device=dev)
        ck_verify5d.ck_verify5d(q, k_cache, v_cache, ck_table, seqlens, k_scale, v_scale, o, *ws, scale=scale_s,
                                window_left=ck_left, causal=ck_causal, max_seqlen_k=max_k, num_splits=ns)
        torch.cuda.synchronize()
        zero &= not bool(ws[2].any())
        of = o.float()
        err = (of - ref).abs()
        finite &= bool(torch.isfinite(of).all())
        ok &= bool(torch.isfinite(of).all()) and bool((err <= limit).all())
        emax, ratio = max(emax, err.max().item()), max(ratio, (err / limit).max().item())
    return ok, zero, finite, ns, emax, ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", choices=KV, default="fp8")
    ap.add_argument("--set", choices=SETS, default="quick")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--negative", action="store_true", help="run the G3 negative controls instead (expect FAIL)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    ck_verify5d.load_ext()
    print(f"load_ext {time.time() - t0:.1f} s | {torch.cuda.get_device_name()} | kv {a.kv} | seed {a.seed}")
    print(f"{'case':32} {'ns':>4} {'max|err|':>10} {'err/limit':>10} finite zero result")
    fails = 0
    for i, (name, sq, left, lens, *extra) in enumerate(NEGATIVE if a.negative else SETS[a.set]):
        opts = extra.pop() if extra and isinstance(extra[-1], dict) else {}
        try:
            if a.negative:  # the same data (generator state) clean, then mutated
                runs = [run_case(name, sq, left, lens, torch.Generator().manual_seed(a.seed + i), dev, a.kv,
                                 mutation=m, **opts) for m in (None, extra[0])]
                (clean, clean_zero, *_), (ok, zero, finite, ns, emax, ratio) = runs
                ok = clean and clean_zero and not ok
                verdict = ("FAIL (expected)" if ok else "PASS (G3 broken)" if clean and clean_zero
                           else "clean run FAIL (G3 void)")
            else:
                ok, zero, finite, ns, emax, ratio = run_case(name, sq, left, lens, gen, dev, a.kv, *extra, **opts)
                ok &= zero
                verdict = "PASS" if ok else "FAIL"
            print(f"{name:32} {ns:4d} {emax:10.4g} {ratio:10.4g} {str(finite):6} {str(zero):5} {verdict}")
        except Exception as e:  # report and go on, a bad case must not hide the others
            ok = False
            print(f"{name:32} ERROR {type(e).__name__}: {e}")
        fails += not ok
    total = len(NEGATIVE if a.negative else SETS[a.set])
    print(f"{'G3' if a.negative else 'G4'} {total - fails}/{total} {'caught' if a.negative else 'PASS'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
