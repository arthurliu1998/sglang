// SPDX-License-Identifier: Apache-2.0
// TARGET_VERIFY attention on gfx1250 through CK Tile's split-KV decode: d64 K / V in sglang's
// vectorized_5d pool (page 64), bf16 Q and O; Q and O are bshd: (batch * seqlen_q, nhead_q, 64).
// - ck_verify5d: fp8 e4m3 K / V (X = 16) with per-tensor descales, Q quantized per row by the
//   kernel (dynq);
// - ck_verify5d_bf16: bf16 K / V (X = 8), no scales.
//
// The CK example's split-KV api (fmha_fwd_splitkv) picks the instance and launches the split
// kernel, plus the combine kernel when the splits do not combine in their workgroup clusters.
// The arguments are fmha_fwd_runner.hpp's for -mode=0 -kv_layout=vectorized -page_block_size=64
// -iperm=0 -operm=0 -lse=0, with -prec=fp8bf16 -qscale=dynq or -prec=bf16 -qscale=n.
//
// One file, two roles: ck_verify5d.py compiles it as the module's wrapper, and as one unit per
// CK generated source, with CK_VERIFY5D_SOURCE naming that source.

#if defined(CK_VERIFY5D_SOURCE)
#include CK_VERIFY5D_SOURCE
#else

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>

#include "fmha_fwd.hpp"

namespace sglang {

namespace {

constexpr int64_t kHeadDim = 64;
constexpr int64_t kPage = 64;  // a vectorized page is one tile of 64 keys
// query tokens the decode tile merges with the q heads of a kv head (bm0 of the instance)
constexpr int64_t kMaxSeqLenQ = 16;
constexpr int64_t kMaxSplits = 128;
constexpr DLDataType kFp8E4M3 = {kDLFloat8_e4m3fn, 8, 1};
constexpr DLDataType kBf16 = {kDLBfloat, 16, 1};

// K / V fp8 e4m3 with the descales k_descale / v_descale, or bf16 when those are null
void run_decode(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView seqlens_k,
    const tvm::ffi::TensorView* k_descale,
    const tvm::ffi::TensorView* v_descale,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView lse_acc,
    tvm::ffi::TensorView o_acc,
    tvm::ffi::TensorView split_counters,
    double scale,
    int64_t window_left,
    bool causal,
    int64_t max_seqlen_k,
    int64_t num_splits) {
  using namespace host;
  const bool fp8 = k_descale != nullptr;

  auto B = SymbolicSize{"batch"};
  auto T = SymbolicSize{"batch * seqlen_q"};
  auto Hq = SymbolicSize{"nhead_q"};
  auto Hkv = SymbolicSize{"nhead_k"};
  auto P = SymbolicSize{"pages"};
  auto PageStride = SymbolicSize{"page stride"};
  auto W = SymbolicSize{"block table width"};
  auto TableStride = SymbolicSize{"block table row stride"};
  auto S = SymbolicSize{"workspace splits"};
  auto C = SymbolicSize{"split counters"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  TensorMatcher({T, Hq, kHeadDim}).with_dtype<bf16_t>().with_device(device).verify(q);
  TensorMatcher({T, Hq, kHeadDim}).with_dtype<bf16_t>().with_device(device).verify(out);
  // elements of a 16-byte vector of the 5D layout
  const int64_t vec_x = fp8 ? 16 : 8;
  TensorMatcher({P, Hkv, kHeadDim / vec_x, kPage, vec_x})
      .with_strides({PageStride, kPage * kHeadDim, kPage * vec_x, vec_x, 1})
      .with_dtype(fp8 ? kFp8E4M3 : kBf16)
      .with_device(device)
      .verify(k_cache);
  TensorMatcher({P, Hkv, kPage / vec_x, kHeadDim, vec_x})
      .with_strides({PageStride, kPage * kHeadDim, kHeadDim * vec_x, vec_x, 1})
      .with_dtype(fp8 ? kFp8E4M3 : kBf16)
      .with_device(device)
      .verify(v_cache);
  TensorMatcher({B, W}).with_strides({TableStride, 1}).with_dtype<int32_t>().with_device(device).verify(block_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(seqlens_k);
  if (fp8) {
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(*k_descale);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(*v_descale);
  }

  const int64_t batch = B.unwrap();
  const int64_t tokens = T.unwrap();
  CHECK_HOST(0 < batch && tokens % batch == 0)
      << "q has " << tokens << " rows, not seqlen_q rows for each of the " << batch << " sequences";
  const int64_t seqlen_q = tokens / batch;
  TensorMatcher({B, Hq, S, seqlen_q}).with_dtype<float>().with_device(device).verify(lse_acc);
  TensorMatcher({B, Hq, S, seqlen_q, kHeadDim}).with_dtype<float>().with_device(device).verify(o_acc);
  TensorMatcher({C}).with_dtype<int32_t>().with_device(device).verify(split_counters);

  const int64_t nhead_q = Hq.unwrap();
  const int64_t nhead_k = Hkv.unwrap();
  CHECK_HOST(1 <= seqlen_q && seqlen_q <= kMaxSeqLenQ)
      << "seqlen_q " << seqlen_q << ": the decode instances take 1 to " << kMaxSeqLenQ;
  CHECK_HOST(nhead_q % nhead_k == 0 && nhead_k < nhead_q)
      << "nhead_q " << nhead_q << " must be a multiple of nhead_k " << nhead_k << " above it";
  CHECK_HOST(1 <= num_splits && num_splits <= std::min(S.unwrap(), kMaxSplits))
      << "num_splits " << num_splits << " must be in [1, min(" << S.unwrap() << " workspace splits, "
      << kMaxSplits << ")]";
  CHECK_HOST(C.unwrap() >= batch * nhead_q * ck_tile::kMaxClusterWorkgroups)
      << "split_counters needs batch * nhead_q * " << ck_tile::kMaxClusterWorkgroups << " int32";
  CHECK_HOST(causal || window_left < 0) << "a window needs causal=True (bottom-right SWA)";
  CHECK_HOST(-1 <= window_left && window_left <= INT32_MAX) << "window_left " << window_left;
  CHECK_HOST(0 <= max_seqlen_k && max_seqlen_k <= INT32_MAX) << "max_seqlen_k " << max_seqlen_k;
  // ck_tile's api reads the properties of the current device and launches there
  int current = -1;
  CHECK_HOST(hipGetDevice(&current) == hipSuccess && current == q.device().device_id)
      << "tensors on device " << q.device().device_id << ", current HIP device " << current;

  fmha_fwd_splitkv_traits traits{};
  traits.hdim_q = kHeadDim;
  traits.hdim_v = kHeadDim;
  traits.data_type = fp8 ? "fp8bf16" : "bf16";
  traits.is_group_mode = false;
  traits.is_v_rowmajor = true;
  traits.has_logits_soft_cap = false;
  traits.mask_type = causal ? mask_enum::mask_bottom_right : mask_enum::no_mask;
  traits.bias_type = bias_enum::no_bias;
  traits.has_lse = false;
  traits.do_fp8_static_quant = false;
  traits.has_sink = false;
  traits.qscale_type = fp8 ? quant_scale_enum::dynamic_q : quant_scale_enum::no_scale;
  traits.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;

  // strides in elements, as the runner sets them (index_t)
  const auto idx = [](int64_t v) { return static_cast<ck_tile::index_t>(v); };
  fmha_fwd_splitkv_args args{};
  args.q_ptr = q.data_ptr();
  args.k_ptr = k_cache.data_ptr();
  args.v_ptr = v_cache.data_ptr();
  args.bias_ptr = nullptr;
  args.lse_acc_ptr = lse_acc.data_ptr();
  args.o_acc_ptr = o_acc.data_ptr();
  args.lse_ptr = nullptr;
  args.o_ptr = out.data_ptr();
  args.block_table_ptr = block_table.data_ptr();
  args.batch_stride_block_table = idx(TableStride.unwrap());
  args.page_block_size = idx(kPage);
  args.is_gappy = false;
  args.cache_batch_idx = nullptr;
  args.seqstart_q_ptr = nullptr;
  args.seqstart_k_ptr = nullptr;
  args.seqlen_k_ptr = seqlens_k.data_ptr();
  args.sink_ptr = nullptr;
  args.seqlen_q = idx(seqlen_q);
  // the kernel takes every length from seqlen_k_ptr; this is the host's bound only
  args.seqlen_k = idx(max_seqlen_k);
  args.batch = idx(batch);
  args.max_seqlen_q = idx(seqlen_q);
  args.hdim_q = idx(kHeadDim);
  args.hdim_v = idx(kHeadDim);
  args.nhead_q = idx(nhead_q);
  args.nhead_k = idx(nhead_k);
  args.num_splits = idx(num_splits);
  args.scale_s = static_cast<float>(scale);
  args.scale_p = 1.f;
  args.scale_o = 1.f;
  args.logits_soft_cap = 0.f;
  // bshd Q / O (-iperm=0 -operm=0)
  args.stride_q = idx(nhead_q * kHeadDim);
  args.nhead_stride_q = idx(kHeadDim);
  args.batch_stride_q = idx(seqlen_q * nhead_q * kHeadDim);
  args.stride_o = idx(nhead_q * kHeadDim);
  args.nhead_stride_o = idx(kHeadDim);
  args.batch_stride_o = idx(seqlen_q * nhead_q * kHeadDim);
  // the vectorized pool: page and head strides, the same for K and V; stride_k / stride_v are not read
  args.stride_k = idx(nhead_k * kHeadDim);
  args.stride_v = idx(nhead_k * kHeadDim);
  args.nhead_stride_k = idx(kPage * kHeadDim);
  args.nhead_stride_v = idx(kPage * kHeadDim);
  args.batch_stride_k = idx(PageStride.unwrap());
  args.batch_stride_v = idx(PageStride.unwrap());
  args.stride_bias = 0;
  args.nhead_stride_bias = 0;
  args.batch_stride_bias = 0;
  // no LSE output
  args.nhead_stride_lse = idx(seqlen_q);
  args.batch_stride_lse = idx(nhead_q * seqlen_q);
  // the workspace, contiguous with room for S splits
  args.stride_o_acc = idx(kHeadDim);
  args.split_stride_o_acc = idx(o_acc.stride(2));
  args.nhead_stride_o_acc = idx(o_acc.stride(1));
  args.batch_stride_o_acc = idx(o_acc.stride(0));
  args.split_stride_lse_acc = idx(lse_acc.stride(2));
  args.nhead_stride_lse_acc = idx(lse_acc.stride(1));
  args.batch_stride_lse_acc = idx(lse_acc.stride(0));
  // mask "b:window_left,0" (window_left -1: "b"), or none
  args.window_size_left = causal ? idx(window_left) : -1;
  args.window_size_right = causal ? 0 : -1;
  args.sink_size = 0;
  args.mask_type = static_cast<ck_tile::index_t>(traits.mask_type);
  args.q_descale_ptr = nullptr;
  args.k_descale_ptr = fp8 ? k_descale->data_ptr() : nullptr;
  args.v_descale_ptr = fp8 ? v_descale->data_ptr() : nullptr;
  args.split_counters_ptr = split_counters.data_ptr();

  const auto stream = LaunchKernel::resolve_device(q.device());
  CHECK_HOST(fmha_fwd_splitkv(traits, args, ck_tile::stream_config{stream}) >= 0.f)
      << "no CK split-KV instance for these arguments";
}

}  // namespace

// Writes out. lse_acc / o_acc are the split workspace (batch, nhead_q, >= num_splits, seqlen_q
// [, 64]); split_counters holds batch * nhead_q * 16 int32, zero before the first call (every
// launch leaves them zero; calls that share them must not overlap). No host sync, no allocation.
void ck_verify5d(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView seqlens_k,
    tvm::ffi::TensorView k_descale,
    tvm::ffi::TensorView v_descale,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView lse_acc,
    tvm::ffi::TensorView o_acc,
    tvm::ffi::TensorView split_counters,
    double scale,
    int64_t window_left,
    bool causal,
    int64_t max_seqlen_k,
    int64_t num_splits) {
  run_decode(
      q, k_cache, v_cache, block_table, seqlens_k, &k_descale, &v_descale, out, lse_acc, o_acc, split_counters,
      scale, window_left, causal, max_seqlen_k, num_splits);
}

// ck_verify5d for bf16 K / V: the same arguments less the descales
void ck_verify5d_bf16(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView block_table,
    tvm::ffi::TensorView seqlens_k,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView lse_acc,
    tvm::ffi::TensorView o_acc,
    tvm::ffi::TensorView split_counters,
    double scale,
    int64_t window_left,
    bool causal,
    int64_t max_seqlen_k,
    int64_t num_splits) {
  run_decode(
      q, k_cache, v_cache, block_table, seqlens_k, nullptr, nullptr, out, lse_acc, o_acc, split_counters, scale,
      window_left, causal, max_seqlen_k, num_splits);
}

// Workgroups a cluster holds on the current device (ck_tile::get_max_cluster_size), for the
// num_splits rule; a query, no launch.
int64_t ck_verify5d_max_cluster_size() {
  return ck_tile::get_max_cluster_size();
}

}  // namespace sglang

#endif  // CK_VERIFY5D_SOURCE
