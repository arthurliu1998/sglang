#!/usr/bin/env python3
"""Speed of the CK 5D verify op (ck_verify5d.py) against aiter unified_attention on the same vectorized_5d pool, and
against sglang's default muse target verify kernels on an NHD page-16 pool of the same K / V; one GPU, muse TP8
shape (Hq 16, Hkv 2, d 64). Every arm is checked against an fp32 reference before timing.

Per point: one 5D pool (page 64) written by sglang's SHUFFLE writer (g4_ck_verify5d_20261217.build_pool), bf16 Q,
sliding layers with a 2047-token window (window_size (2046, 0), the window the muse verify kernels take), then
- CK: ck_verify5d as aiter_backend calls it, num_splits from num_splits_for; max_seqlen_k = the actual length, and
  with --bound N (default 131072, 0 = off) a second column with max_seqlen_k = N (sglang passes page-table width
  x 64);
- UA: unified_attention as aiter_backend's target verify calls it (bf16 Q, q_descale None, per-tensor k / v
  descales, max_seqlen_k = the actual length, equal_seqlen_q), plus shuffled_kv_cache=True: without it UA reads
  the 5D pool as 4D pages and computes a wrong result. With --bound, "UA bound" takes max_seqlen_k = N as the
  deploy does (its heuristics read it). --ua_q fp8 instead quantizes Q per tensor (q_descale);
- muse (--kv fp8 only): aiter_backend._muse_verify_attention, the deploy's target verify on the default NHD page-16
  fp8 pool with every verify kernel env at its default (gfx1250: FlyDSL muse_verify_fly / Triton gqa_verify_*), on
  the same fp8 K / V gathered from the 5D pool. Its split partials are merged inside the call here; the deploy
  merges them in the output norm-gate kernel (SGLANG_ROCM_MUSE_VERIFY_REDUCE_NORM_GATE), so this arm includes a
  merge the deploy's attention does not.
Timing: one replay of a HIP graph of --calls calls (each call = every kernel it launches), host time per call;
--rounds rounds, the arms in turn in each; us = median over rounds; ratio = arm / UA per round, median.
Check: |o - ref| <= atol + rtol |ref| with the CK runner's limits (fp8 KV: rtol 1e-2, atol 1.8e-1; bf16: 1e-2,
1e-2), no NaN / inf; the reference quantizes Q as each side does (CK fp8: per row in the kernel; UA: per tensor
with --ua_q fp8, none otherwise; muse: none, its FP8 Q / P are inside the kernel).

Run with PYTHONPATH = sglang's python/ and this directory (README.md step 1), on an idle GPU:
  HIP_VISIBLE_DEVICES=0 python3 perf_ck_verify5d_vs_ua_20261218.py   # = --kv fp8,bf16 --sq 8 --bound 131072
Default points: SWA and full x bs 1, 4, 16, 64 at 8192 + bs 8 at 131072. Per KV dtype a table of every arm, then a
summary over the dtypes of the bound arms (CK, muse, UA, the fastest, CK / UA), as the deploy sees them. Exit code
0 = every check passed.
"""
import argparse
import math
import os
import statistics
import subprocess
import sys
import time

import torch

import ck_verify5d
from g4_ck_verify5d_20261217 import D, FP8, FP8_MAX, HKV, HQ, KV, QMAX, build_pool, quantize_q
from sglang.kernels.ops.kvcache.shuffle_5d_cache import launch_gather_shuffle_5d_to_linear
from sglang.srt.layers.attention import aiter_backend as AB

import aiter
import aiter.ops.triton.attention.unified_attention as UA

POINTS = [(m, bs, ctx) for m in ("swa", "full") for bs, ctx in ((1, 8192), (4, 8192), (16, 8192), (64, 8192),
                                                                (8, 131072))]
SWA_LEFT = 2046  # muse's 2047-token window: aiter_backend passes (sliding_window_size - 1, 0)
NHD_PAGE = 16  # the default deploy pool (launch.sh --page-size 16)
# the verify kernels aiter_backend enables on gfx1250 by default (its gfx950-only FlyDSL ones left out)
MUSE_KERNELS = frozenset(("swa_splitkv", "swa_gqa", "full_v2", "full_v2_fp8", "full_gqa"))

# the kernels one call launches: each Triton / Gluon kernel of UA's module, tapped where it is indexed with its
# grid, and the muse verify kernel functions aiter_backend dispatches to
launched = []


class Tap:
    def __init__(self, k):
        self.k, self.name = k, getattr(getattr(k, "fn", k), "__name__", "?")

    def __getitem__(self, grid):
        launched.append(self.name)
        return self.k[grid]

    def __getattr__(self, attr):
        return getattr(self.k, attr)


for _n, _k in list(vars(UA).items()):
    if hasattr(_k, "fn") and hasattr(_k, "__getitem__"):
        setattr(UA, _n, Tap(_k))


def named(owner, attr, label):
    f = getattr(owner, attr)

    def call(*args, **kw):
        launched.append("%s splits %s" % (label, kw.get("splits", kw.get("num_splits", "-"))))
        return f(*args, **kw)

    setattr(owner, attr, call)


for _n in ("gqa_verify_splitkv", "gqa_verify_splitkv_2kv", "swa_verify_splitkv"):
    named(AB, _n, _n)
if AB.muse_verify_fly_gfx1250 is not None:
    named(AB.muse_verify_fly_gfx1250, "muse_verify_fly", "muse_verify_fly (FlyDSL)")


def nhd_pool(k_cache, v_cache, slots, lens, gen, dev):
    """the 5D pool's K / V (gathered by sglang, still fp8) in an NHD pool of NHD_PAGE-key pages over a random page
    permutation -> k, v (pages, NHD_PAGE, Hkv, D), page table (bs, W) int32"""
    pages = [math.ceil(n / NHD_PAGE) for n in lens]
    perm = torch.randperm(sum(pages), generator=gen).to(dev)
    k = torch.zeros((sum(pages), NHD_PAGE, HKV, D), dtype=k_cache.dtype, device=dev)
    v = torch.zeros_like(k)
    table = torch.zeros((len(lens), max(pages)), dtype=torch.int32, device=dev)
    at = 0
    for b, n in enumerate(lens):
        ids = perm[at:at + pages[b]]
        at += pages[b]
        table[b, :pages[b]] = ids.to(torch.int32)
        kb, vb = launch_gather_shuffle_5d_to_linear(k_cache, v_cache, slots[b].to(dev))
        t = torch.arange(n, device=dev)
        k[ids[t // NHD_PAGE], t % NHD_PAGE] = kb
        v[ids[t // NHD_PAGE], t % NHD_PAGE] = vb
    return k, v, table


def reference(qf, k_cache, v_cache, k_scale, v_scale, slots, lens, sq, left):
    """fp32 softmax over the pool's K / V (gathered by sglang); qf: Q as the op under test sees it, fp32"""
    qf = qf.view(len(lens), sq, HQ, D)
    out = torch.empty(len(lens), sq, HQ, D, dtype=torch.float32, device=qf.device)
    g = HQ // HKV
    for b, n in enumerate(lens):
        k, v = launch_gather_shuffle_5d_to_linear(k_cache, v_cache, slots[b].to(qf.device))
        if k_scale is not None:
            k, v = k.float() * k_scale, v.float() * v_scale
        s = torch.einsum("qhd,khd->hqk", qf[b], k.float().repeat_interleave(g, dim=1)) / math.sqrt(D)
        pos = torch.arange(n - sq, n, device=qf.device)[:, None]
        key = torch.arange(n, device=qf.device)[None, :]
        allowed = key <= pos
        if left >= 0:
            allowed &= key >= pos - left
        s = s.masked_fill(~allowed[None], float("-inf"))
        out[b] = torch.einsum("hqk,khd->qhd", torch.softmax(s, dim=-1), v.float().repeat_interleave(g, dim=1))
    return out.view(-1, HQ, D)


def check(o, ref, rtol, atol):
    """(pass, max err / limit, ||o - ref|| / ||ref||)"""
    of = o.float()
    err, limit = (of - ref).abs(), atol + rtol * ref.abs()
    ok = bool(torch.isfinite(of).all()) and bool((err <= limit).all())
    return ok, (err / limit).max().item(), ((of - ref).norm() / ref.norm()).item()


def time_graph(fn, calls):
    """one replay of a graph of `calls` calls -> host us per call, event us per call"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    e0.record()
    graph.replay()
    e1.record()
    torch.cuda.synchronize()
    host = time.perf_counter() - t0
    del graph
    return 1e6 * host / calls, 1000 * e0.elapsed_time(e1) / calls


def git_head(path):
    r = subprocess.run(["git", "-C", path, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "?"


def summary(tables, sq, length):
    """one row per point over the KV dtypes: each dtype's CK, muse (if it ran), UA, the fastest of them, and CK / UA
    (with --bound, the bound arms: what the deploy sees)"""
    pick = lambda res, n: n + " bound" if n + " bound" in res else n
    us = lambda res, n: statistics.median(res[n]["us"]) if n in res else None
    cols = {kv: [n for n in ("CK", "muse", "UA") if any(n in r[3] or n + " bound" in r[3] for r in rows)]
            for kv, rows in tables.items()}
    print(f"\nSummary, Sq {sq}, us per call with max_seqlen_k = the {length}; fastest = the arm with the lowest us:")
    print("| layer | bs | ctx | " + " | ".join(f"{kv} {n}" for kv in tables for n in cols[kv] + ["fastest"]) +
          " | CK splits | CK / UA " + " / ".join(tables) + " |")
    print("|" + "---|" * (5 + sum(len(c) + 1 for c in cols.values())))
    for i, (m, bs, ctx, _) in enumerate(next(iter(tables.values()))):
        cells, splits, ratios = [], [], []
        for kv, rows in tables.items():
            res = rows[i][3]
            t = {n: us(res, pick(res, n)) for n in cols[kv]}
            cells += ["%.2f" % t[n] if t[n] is not None else "-" for n in cols[kv]]
            cells.append(min((v, n) for n, v in t.items() if v is not None)[1])
            splits.append(res[pick(res, "CK")]["info"].replace("ns ", ""))
            ratios.append("%.2f" % (t["CK"] / t["UA"]))
        print(f"| {m} | {bs} | {ctx} | " + " | ".join(cells) + " | " + " / ".join(splits) + " | " +
              " / ".join(ratios) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", default="fp8,bf16", help="comma list of %s" % ",".join(KV))
    ap.add_argument("--sq", type=int, default=8, help="query tokens per request (target verify: 2 to 16)")
    ap.add_argument("--bs", help="comma list; with --ctx replaces the default points")
    ap.add_argument("--ctx", help="comma list of context lengths")
    ap.add_argument("--masks", default="swa,full")
    ap.add_argument("--bound", type=int, default=131072,
                    help="also time CK and UA with this max_seqlen_k, as sglang passes it (0: off)")
    ap.add_argument("--ua_q", choices=("bf16", "fp8"), default="bf16")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--calls", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261218)
    a = ap.parse_args()
    masks = a.masks.split(",")
    points = ([(m, int(b), int(c)) for m in masks for b in a.bs.split(",") for c in a.ctx.split(",")]
              if a.bs else [p for p in POINTS if p[0] in masks])
    dev = torch.device("cuda")
    t0 = time.time()
    ck_verify5d.load_ext()
    props = torch.cuda.get_device_properties(dev)
    adir = os.path.dirname(os.path.dirname(os.path.abspath(aiter.__file__)))
    gen = torch.Generator().manual_seed(a.seed)
    fails, tables = 0, {}
    for kv in a.kv.split(","):
        kv_dtype, rtol, atol = KV[kv]
        print(f"# CK ck_verify5d vs aiter unified_attention, Hq {HQ} Hkv {HKV} d {D} page 64, KV {kv}, Q bf16 (UA Q "
              f"{a.ua_q}), Sq {a.sq}")
        print(f"{props.name} {props.multi_processor_count} CUs | HIP_VISIBLE_DEVICES "
              f"{os.environ.get('HIP_VISIBLE_DEVICES', '-')} | torch {torch.__version__} | aiter {adir} "
              f"{git_head(adir)} | "
              f"load_ext {time.time() - t0:.1f} s | rounds {a.rounds} x graph of {a.calls} calls | "
              f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
        rows, kernels = [], {}
        for m, bs, ctx in points:
            left = SWA_LEFT if m == "swa" else -1
            lens = [ctx] * bs
            k_cache, v_cache, table, k_scale, v_scale, slots = build_pool(lens, a.sq, gen, dev, kv_dtype, a.bound // 64)
            q = ((torch.rand(bs * a.sq, HQ, D, generator=gen) * 2 - 1) * QMAX).to(torch.bfloat16).to(dev)
            seqlens = torch.tensor(lens, dtype=torch.int32, device=dev)
            cu_q = torch.arange(0, (bs + 1) * a.sq, a.sq, dtype=torch.int32, device=dev)
            # UA's Q and the Q each reference sees
            if a.ua_q == "fp8":
                q_descale = (q.float().abs().max() / FP8_MAX).reshape(1)
                q_ua = (q.float() / q_descale).to(FP8)
                qf_ua = q_ua.float() * q_descale
            else:
                q_descale, q_ua, qf_ua = None, q, q.float()
            qf_ck = quantize_q(q) if kv_dtype == FP8 else q.float()
            arms = {}
            for name, max_k in (("CK", ctx), ("CK bound", a.bound)):
                if not max_k:
                    continue
                ns = ck_verify5d.num_splits_for(bs, HQ, HKV, a.sq, D, max_k, window_left=left)
                ws, o = ck_verify5d.workspace(bs, a.sq, ns, dev), torch.empty_like(q)
                fn = (lambda o=o, ws=ws, max_k=max_k, ns=ns: ck_verify5d.ck_verify5d(
                    q, k_cache, v_cache, table, seqlens, k_scale, v_scale, o, *ws, scale=1.0 / math.sqrt(D),
                    window_left=left, causal=True, max_seqlen_k=max_k, num_splits=ns))
                arms[name] = (fn, o, qf_ck, "ns %d" % ns)
            for name, max_k in (("UA", ctx), ("UA bound", a.bound)):
                if not max_k:
                    continue
                o_ua = torch.empty_like(q)
                fn_ua = (lambda o_ua=o_ua, max_k=max_k: UA.unified_attention(
                    q=q_ua, k=k_cache, v=v_cache, out=o_ua, cu_seqlens_q=cu_q, seqused_k=seqlens, max_seqlen_q=a.sq,
                    max_seqlen_k=max_k, softmax_scale=1.0 / math.sqrt(D), causal=True,
                    window_size=(left, 0) if left >= 0 else (-1, -1), block_table=table, softcap=0, q_descale=q_descale,
                    k_descale=k_scale, v_descale=v_scale, sinks=None, equal_seqlen_q=True, shuffled_kv_cache=True))
                arms[name] = (fn_ua, o_ua, qf_ua, None)
            if kv_dtype == FP8:
                k_nhd, v_nhd, table16 = nhd_pool(k_cache, v_cache, slots, lens, gen, dev)
                o_mu = torch.empty_like(q)
                fn_mu = lambda: AB._muse_verify_attention(
                    q, k_nhd, v_nhd, o_mu, cu_q, a.sq, seqlens, seqlens, table16, 1.0 / math.sqrt(D),
                    (left, 0) if left >= 0 else (-1, -1), 0, k_scale, v_scale, None, MUSE_KERNELS)
                arms["muse"] = (fn_mu, o_mu, q.float(), None)
            res = {}
            for name, (fn, o, qf, info) in list(arms.items()):
                launched.clear()
                applied = fn()
                torch.cuda.synchronize()
                if name == "muse" and applied is not True:
                    # not a shape the muse verify kernels take: the deploy runs unified_attention instead
                    print(f"{m:4} bs {bs:3} ctx {ctx:6} | muse: not taken (deploy falls back to unified_attention)")
                    del arms[name]
                    continue
                if info is None:
                    info = "+".join(sorted(set(launched)))
                    kernels.setdefault((name, m), set()).add(info)
                ok, worst, rel = check(o, reference(qf, k_cache, v_cache, k_scale, v_scale, slots, lens, a.sq, left),
                                       rtol, atol)
                fails += not ok
                res[name] = dict(ok=ok, worst=worst, rel=rel, info=info, us=[])
            for _ in range(a.rounds):
                for name, (fn, *_) in arms.items():
                    res[name]["us"].append(time_graph(fn, a.calls)[0])
            for name, r in res.items():
                r["ratio"] = statistics.median(c / u for c, u in zip(r["us"], res["UA"]["us"]))
                print(f"{m:4} bs {bs:3} ctx {ctx:6} | {name:8} {statistics.median(r['us']):8.2f} us "
                      f"(min {min(r['us']):.2f}) / UA {r['ratio']:.3f} | check {'PASS' if r['ok'] else 'FAIL'} "
                      f"err/limit {r['worst']:.3f} rel {r['rel']:.2e} | {r['info']}", flush=True)
            rows.append((m, bs, ctx, res))
            del k_cache, v_cache, table, q, q_ua, arms, o_ua
            torch.cuda.empty_cache()
        names = [n for n in ("CK", "CK bound", "UA", "UA bound", "muse") if any(n in r[3] for r in rows)]
        cell = lambda res, n, f: f(res[n]) if n in res else "-"
        print("\n| layer | bs | ctx | " + " | ".join("%s us" % n for n in names) + " | " +
              " | ".join("%s / UA" % n for n in names if n != "UA") + " | CK splits | checks |")
        print("|" + "---|" * (4 + 2 * len(names)))
        for m, bs, ctx, res in rows:
            print(f"| {m} | {bs} | {ctx} | " +
                  " | ".join(cell(res, n, lambda r: "%.2f" % statistics.median(r["us"])) for n in names) + " | " +
                  " | ".join(cell(res, n, lambda r: "%.3f" % r["ratio"]) for n in names if n != "UA") + " | " +
                  " / ".join(res[n]["info"] for n in ("CK", "CK bound") if n in res) + " | " +
                  ("PASS" if all(r["ok"] for r in res.values()) else "FAIL") + " |")
        print("\n/ UA < 1: faster than UA. muse '-': not a shape its verify kernels take (the deploy runs UA there). "
              "Kernels per call:")
        for (name, m), ks in kernels.items():
            print(f"- {name} {m}: " + ", ".join(sorted(ks)))
        tables[kv] = rows
    summary(tables, a.sq, "bound" if a.bound else "actual length")
    print(f"\nchecks: {'all PASS' if not fails else '%d FAIL' % fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
