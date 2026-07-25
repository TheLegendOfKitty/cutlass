/***************************************************************************************************
 * Thor (Jetson AGX Thor, sm_110a) winning-config example: plain FP8 (e4m3) GEMM.
 *
 * Board-measured winner class: 256x256x128 2sm dynamic-cluster, bf16 C,
 * e4m3-out. CERTIFIED 2026-07-25 (cooled/pinned 1467): 230.2 TF/s @
 * 4096x8192x8192 (47.9% of the 480.7 roofline; beats the library kernel's
 * plain-default 152.7); 363.9 @ 4096^3 with --swizzle=1 (L2-resident cube).
 * The historical "450.9" was the profiler search's own 4096^3 validation
 * shape (see README). NOTE: mxfp8 (334.5) beats plain fp8 at the streaming
 * shape on Thor — consider thor_mxfp8_2sm for bandwidth-bound work.
 *
 * Same Thor rules as thor_bf16_2sm.cu: dynamic cluster (2,1,1) through
 * KernelHardwareInfo (static clusters collapse), -gencode with the 'a',
 * swizzle iff panel > 32MB L2. Burst numbers; sustained loops meet the OC2
 * power governor.
 *
 * Build:
 *   nvcc -O3 -std=c++17 -gencode arch=compute_110a,code=sm_110a \
 *     --expt-relaxed-constexpr -I../../include -I../../tools/util/include \
 *     thor_fp8_2sm.cu -o thor_fp8_2sm
 *
 * Run:  ./thor_fp8_2sm --m=4096 --n=8192 --k=8192 --iterations=20
 **************************************************************************************************/

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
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

using ElementAB  = cutlass::float_e4m3_t;
using ElementC   = cutlass::bfloat16_t;      // the ladder winner's epilogue source
using ElementD   = cutlass::float_e4m3_t;    // e4m3-out: narrow-out beats bf16-out
using ElementAcc = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::ColumnMajor;

#ifndef THOR_TM
#define THOR_TM 256
#endif
#ifndef THOR_TN
#define THOR_TN 256
#endif
using TileShape    = Shape<Int<THOR_TM>, Int<THOR_TN>, _128>;   // 8-bit K-tile 128
using ClusterShape = Shape<int, int, _1>;                       // dynamic cluster

using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc,
    ElementC, LayoutC, 8,
    ElementD, LayoutC, 16,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    cutlass::epilogue::fusion::LinearCombination<ElementD, ElementAcc, ElementC, ElementAcc>
  >::CollectiveOp;

using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementAB, LayoutA, 16,
    ElementAB, LayoutB, 16,
    ElementAcc,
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
  printf("thor_fp8_2sm  %dx%dx%d  e4m3 in / e4m3 out  tile %dx%dx128 2sm dyncluster  on sm_%d%d\n",
         m, n, k, THOR_TM, THOR_TN, props.major, props.minor);

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  auto stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  auto stride_b = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  auto stride_c = cutlass::make_cute_packed_stride(StrideC{}, {m, n, 1});
  auto layout_a = make_layout(make_shape(m, k, 1), stride_a);
  auto layout_b = make_layout(make_shape(n, k, 1), stride_b);
  auto layout_c = make_layout(make_shape(m, n, 1), stride_c);

  std::vector<ElementAB> ha((size_t)m * k), hb((size_t)n * k);
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> ud(-1.f, 1.f);
  for (auto& v : ha) v = ElementAB(ud(rng));
  for (auto& v : hb) v = ElementAB(ud(rng));

  ElementAB *da, *db; ElementD *dd;
  CK(cudaMalloc(&da, ha.size()));
  CK(cudaMalloc(&db, hb.size()));
  CK(cudaMalloc(&dd, (size_t)m * n));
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
    {{1.0f, 0.0f}, nullptr, stride_c, dd, stride_c},
    hw
  };
  long long panel = 1LL * (m > n ? m : n) * k;      // 1B/elem operands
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

  // Sampled verification. Inputs are e4m3-exact; the only lossy step is the
  // e4m3 output quantization (3 mantissa bits -> ~6% relative).
  std::vector<ElementD> hd((size_t)m * n);
  CK(cudaMemcpy(hd.data(), dd, hd.size(), cudaMemcpyDeviceToHost));
  double maxerr = 0;
  for (int s = 0; s < 256; ++s) {
    int i = (int)(rng() % m), j = (int)(rng() % n);
    double acc = 0;
    for (int kk = 0; kk < k; ++kk)
      acc += double(float(ha[layout_a(i, kk, 0)])) * double(float(hb[layout_b(j, kk, 0)]));
    double ref = double(float(ElementD(float(acc))));   // quantize ref like the epilogue
    double got = double(float(hd[layout_c(i, j, 0)]));
    double err = fabs(ref - got) / (fabs(ref) + 1.0);
    if (err > maxerr) maxerr = err;
  }
  bool passed = maxerr < 8e-2;
  printf("  Verify (256 samples): max rel err %.3g -> %s\n", maxerr, passed ? "PASS" : "FAIL");
  if (!passed) return 1;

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
  double tflops = 2.0 * m * n * k / (ms * 1e-3) / 1e12;
  printf("  Avg runtime: %.3f ms   %.1f TFLOP/s (burst; Thor fp8 roofline 480.7 @ 1467MHz)\n",
         ms, tflops);
  return 0;
}
