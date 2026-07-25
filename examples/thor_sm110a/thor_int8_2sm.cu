/***************************************************************************************************
 * Thor (Jetson AGX Thor, sm_110a) winning-config example: int8 GEMM (s8 x s8 -> s32).
 *
 * Board-measured winner (thor-bench SEARCH_LOG "OZAKI-IN-CUTLASS", 2026-07):
 *   tile 256x256x128, 2-SM dynamic cluster (2,1,1), scheduler swizzle 8:
 *   CERTIFIED 2026-07-25 (cooled/pinned): 321.4 TOPS @ 4096x8192x8192
 *   (beats cuBLASLt/nvjet's 264; isolated ceiling 377); 310.4 @ 4096^3.
 *   This instantiation is the GEMM backend of the Ozaki fp64-emulation
 *   pipeline (ozaki64, 14.5 TF/s fp64-equivalent).
 *
 * Two Thor findings baked in:
 *   - int8 == fp8 on Thor tensor cores (same 16384 ops/clk/SM; ncu-verified
 *     88.5% duty both). int8's apparent deficit vs fp8 in end-to-end numbers
 *     is entirely the 4-byte s32-D store wall, not the MMA.
 *   - swizzle rule: max_swizzle_size=8 pays iff max(M,N)*K bytes overflows
 *     the 32MB L2 (restores CTA B-tile sharing for L2-overflowing panels);
 *     swizzle 16/32 collapse. L2-resident shapes run best with swizzle 0.
 *
 * Build:
 *   nvcc -O3 -std=c++17 -gencode arch=compute_110a,code=sm_110a \
 *     --expt-relaxed-constexpr -I../../include -I../../tools/util/include \
 *     thor_int8_2sm.cu -o thor_int8_2sm
 *
 * Run:  ./thor_int8_2sm --m=4096 --n=8192 --k=8192 --iterations=20
 **************************************************************************************************/

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <random>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

// NN, column-major convention — exactly the ozaki64 backend instantiation.
using LayoutA = cutlass::layout::ColumnMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::ColumnMajor;

using TileShape    = Shape<_256, _256, _128>;
using ClusterShape = Shape<int, int, _1>;              // dynamic cluster

using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    int32_t, int32_t,
    void, LayoutC, 0,                                  // void-C: +7% on beta=0 (measured)
    int32_t, LayoutC, 4,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    cutlass::epilogue::fusion::LinearCombination<int32_t, int32_t, void, int32_t>
  >::CollectiveOp;

using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    int8_t, LayoutA, 16,
    int8_t, LayoutB, 16,
    int32_t,
    TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100
  >::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int,int>, Mainloop, Epilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static int arg_int(int argc, char** argv, const char* name, int dflt) {
  size_t n = strlen(name);
  for (int i = 1; i < argc; ++i)
    if (!strncmp(argv[i], name, n) && argv[i][n] == '=') return atoi(argv[i] + n + 1);
  return dflt;
}

int main(int argc, char** argv) {
  int m = arg_int(argc, argv, "--m", 4096);
  int n = arg_int(argc, argv, "--n", 8192);
  int k = arg_int(argc, argv, "--k", 8192);
  int iterations = arg_int(argc, argv, "--iterations", 20);
  int swizzle = arg_int(argc, argv, "--swizzle", -1);
  int cx = arg_int(argc, argv, "--cx", 2);      // measured-best runtime config
  int cy = arg_int(argc, argv, "--cy", 1);      // (explicit config sweeps)
  int raster = arg_int(argc, argv, "--raster", 0);  // 0=heuristic 1=alongM 2=alongN

  cudaDeviceProp props;
  CK(cudaGetDeviceProperties(&props, 0));
  printf("thor_int8_2sm  %dx%dx%d  s8 -> s32  tile 256x256x128 2sm dyncluster (2,1,1)  on sm_%d%d\n",
         m, n, k, props.major, props.minor);

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  auto stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  auto stride_b = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  auto stride_d = cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1});
  auto layout_a = make_layout(make_shape(m, k, 1), stride_a);
  auto layout_b = make_layout(make_shape(n, k, 1), stride_b);
  auto layout_d = make_layout(make_shape(m, n, 1), stride_d);

  std::vector<int8_t> ha((size_t)m * k), hb((size_t)n * k);
  std::mt19937 rng(123);
  for (auto& v : ha) v = (int8_t)((int)(rng() % 15) - 7);
  for (auto& v : hb) v = (int8_t)((int)(rng() % 15) - 7);

  int8_t *da, *db; int32_t *dd;
  CK(cudaMalloc(&da, ha.size()));
  CK(cudaMalloc(&db, hb.size()));
  CK(cudaMalloc(&dd, (size_t)m * n * 4));
  CK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice));

  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  hw.cluster_shape          = dim3(cx, cy, 1);   // --cx/--cy: preferred cluster
  hw.cluster_shape_fallback = dim3(2, 1, 1);

  typename Gemm::Arguments args{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {m, n, k, 1},
    {da, stride_a, db, stride_b},
    {{1, 0}, nullptr, stride_d, dd, stride_d},
    hw
  };
  long long panel = 1LL * (m > n ? m : n) * k;
  args.scheduler.max_swizzle_size = swizzle >= 0 ? swizzle : (panel > (32LL << 20) ? 8 : 0);
  using RO = decltype(args.scheduler.raster_order);
  args.scheduler.raster_order = raster == 1 ? RO::AlongM : raster == 2 ? RO::AlongN : RO::Heuristic;

  Gemm gemm;
  auto st = gemm.can_implement(args);
  if (st != cutlass::Status::kSuccess) { printf("can_implement FAILED (%d)\n", (int)st); return 1; }
  size_t ws_bytes = Gemm::get_workspace_size(args);
  void* ws = nullptr;
  if (ws_bytes) CK(cudaMalloc(&ws, ws_bytes));
  if (gemm.initialize(args, ws) != cutlass::Status::kSuccess) { printf("initialize FAILED\n"); return 1; }
  if (gemm.run() != cutlass::Status::kSuccess) { printf("run FAILED\n"); return 1; }
  CK(cudaDeviceSynchronize());

  // Sampled verification — integer arithmetic, must be bit-exact.
  std::vector<int32_t> hd((size_t)m * n);
  CK(cudaMemcpy(hd.data(), dd, hd.size() * 4, cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int s = 0; s < 256; ++s) {
    int i = (int)(rng() % m), j = (int)(rng() % n);
    int64_t acc = 0;
    for (int kk = 0; kk < k; ++kk)
      acc += (int64_t)ha[layout_a(i, kk, 0)] * (int64_t)hb[layout_b(j, kk, 0)];
    if ((int64_t)hd[layout_d(i, j, 0)] != acc) ++bad;
  }
  printf("  Verify (256 samples, exact): %d mismatches -> %s\n", bad, bad == 0 ? "PASS" : "FAIL");
  if (bad) return 1;

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (int i = 0; i < 3; ++i) gemm.run();
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(e0));
  for (int i = 0; i < iterations; ++i) gemm.run();
  CK(cudaEventRecord(e1));
  CK(cudaDeviceSynchronize());
  float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
  ms /= iterations;
  double tops = 2.0 * m * n * k / (ms * 1e-3) / 1e12;
  printf("  Avg runtime: %.3f ms   %.1f TOPS (burst; Thor int8 isolated ceiling ~377)\n",
         ms, tops);
  return 0;
}
