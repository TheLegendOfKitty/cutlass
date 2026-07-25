/***************************************************************************************************
 * Thor (Jetson AGX Thor, sm_110a) winning-config example: bf16 GEMM.
 *
 * Board-measured winner: 256x256x64 2sm dynamic-cluster, void-C, bf16-out,
 * EpilogueScheduleAuto. CERTIFIED 2026-07-25 (cooled/pinned 1467):
 *   103.8 TF/s @ 4096x8192x8192 with cluster (4,1) + raster ALONG-N (the
 *     2x lever vs heuristic) — honest streaming-regime number, memory-bound;
 *   221.5 TF/s = 92% of roofline @ 3072^3 with --raster=1 (L2-resident).
 * The historical "220.7 @ big shape" was the profiler search's own 3072^3
 * validation shape. The old "256x256 2sm fails can_implement" lore was the
 * forced TmaWarpSpecialized2Sm epilogue (smem carveout starves mainloop
 * stages) — ScheduleAuto's direct-store epilogue launches and wins. For
 * beta=1/bias variants (real C), llm.c ships a 256x128 TMA-epi config.
 *
 * The load-bearing details, all measured on the board:
 *   1. Thor accepts the SM100 (tcgen05/UMMA) CUTLASS path natively with
 *      CUTLASS >= 4.6:  __CUDA_ARCH__ == 1100 enables the Sm100 kernels.
 *      Compile with -gencode arch=compute_110a,code=sm_110a (plain
 *      -arch=sm_110a with -rdc silently drops the 'a' and ptxas rejects
 *      tcgen05).
 *   2. STATIC clusters (Shape<_2,_4,_1> etc.) collapse to ~0.3-0.7 TF/s on
 *      Thor. The winning class uses a RUNTIME (dynamic) cluster:
 *      ClusterShape = Shape<int,int,_1> and cluster (2,1,1) passed through
 *      KernelHardwareInfo at launch.
 *   3. Rasterization swizzle pays iff the streamed panel max(M,N)*K*2B
 *      overflows Thor's 32MB L2 (the Ozaki per-shape rule); otherwise
 *      leave it off.
 *
 * Numbers quoted are BURST (<=8s windows). Sustained compute-dense loops on
 * Thor are regulated by the OC2 power governor (~480-class plateaus for the
 * hottest kernels); A/B any config inside your real pipeline.
 *
 * Build (see build_thor.sh):
 *   nvcc -O3 -std=c++17 -gencode arch=compute_110a,code=sm_110a \
 *     --expt-relaxed-constexpr -I../../include -I../../tools/util/include \
 *     thor_bf16_2sm.cu -o thor_bf16_2sm
 *
 * Run:  ./thor_bf16_2sm --m=4096 --n=8192 --k=8192 --iterations=20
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

using ElementAB  = cutlass::bfloat16_t;
using ElementCD  = cutlass::bfloat16_t;
using ElementAcc = float;

// llm.c-proven layout combo (forward archetype): A row-major, B/C/D col-major.
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::ColumnMajor;

// The sustained winner: per-cluster tile 256x128 (M divides across the 2 SMs).
// Override at compile time, e.g. -DTHOR_TN=256 for the burst void-C shape —
// but remember: 256x256 2sm with a real C operand fails can_implement on Thor.
#ifndef THOR_TM
#define THOR_TM 256
#endif
#ifndef THOR_TN
#define THOR_TN 256
#endif
using TileShape    = Shape<Int<THOR_TM>, Int<THOR_TN>, _64>;
using ClusterShape = Shape<int, int, _1>;             // dynamic cluster (rule 2)

using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc,
    void, LayoutC, 0,                        // void-C: the burst-winner config
    ElementCD, LayoutC, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    cutlass::epilogue::fusion::LinearCombination<ElementCD, ElementAcc, void, ElementAcc>
  >::CollectiveOp;

using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementAB, LayoutA, 8,
    ElementAB, LayoutB, 8,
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
  int swizzle = arg_int(argc, argv, "--swizzle", 1);
  int cx = arg_int(argc, argv, "--cx", 4);      // measured-best runtime config
  int cy = arg_int(argc, argv, "--cy", 1);      // (explicit config sweeps)
  int raster = arg_int(argc, argv, "--raster", 2);  // 0=heuristic 1=alongM 2=alongN
  int reinit = arg_int(argc, argv, "--reinit", 0);  // re-initialize per timed launch
  int intfill = arg_int(argc, argv, "--intfill", 0); // small-integer operand fill

  cudaDeviceProp props;
  CK(cudaGetDeviceProperties(&props, 0));
  printf("thor_bf16_2sm  %dx%dx%d  tile %dx%dx64 2sm dyncluster (2,1,1)  on sm_%d%d\n",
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
  if (intfill) {
    for (auto& v : ha) v = ElementAB(float((int)(rng() % 5) - 2));
    for (auto& v : hb) v = ElementAB(float((int)(rng() % 5) - 2));
  } else {
    for (auto& v : ha) v = ElementAB(ud(rng));
    for (auto& v : hb) v = ElementAB(ud(rng));
  }

  ElementAB *da, *db; ElementCD *dd;
  CK(cudaMalloc(&da, ha.size() * sizeof(ElementAB)));
  CK(cudaMalloc(&db, hb.size() * sizeof(ElementAB)));
  CK(cudaMalloc(&dd, (size_t)m * n * sizeof(ElementCD)));
  CK(cudaMemcpy(da, ha.data(), ha.size() * sizeof(ElementAB), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, hb.data(), hb.size() * sizeof(ElementAB), cudaMemcpyHostToDevice));

  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  hw.cluster_shape          = dim3(cx, cy, 1);          // --cx/--cy: preferred cluster
  hw.cluster_shape_fallback = dim3(2, 1, 1);

  typename Gemm::Arguments args{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {m, n, k, 1},
    {da, stride_a, db, stride_b},
    {{1.0f, 0.0f}, nullptr, stride_c, dd, stride_c},
    hw
  };
  // Swizzle pays iff the streamed panel overflows the 32MB L2 (Ozaki rule).
  long long panel = 2LL * (m > n ? m : n) * k;
  args.scheduler.max_swizzle_size = swizzle >= 0 ? swizzle : (panel > (32LL << 20) ? 8 : 0);
  using RO = decltype(args.scheduler.raster_order);
  args.scheduler.raster_order = raster == 1 ? RO::AlongM : raster == 2 ? RO::AlongN : RO::Heuristic;

  Gemm gemm;
  auto st = gemm.can_implement(args);
  if (st != cutlass::Status::kSuccess) {
    printf("can_implement FAILED (%d) — on Thor the 256x256 2sm bf16 tile with a real C\n"
           "operand does this; use the default 256x128 tile.\n", (int)st);
    return 1;
  }
  size_t ws_bytes = Gemm::get_workspace_size(args);
  void* ws = nullptr;
  if (ws_bytes) CK(cudaMalloc(&ws, ws_bytes));
  if (gemm.initialize(args, ws) != cutlass::Status::kSuccess) { printf("initialize FAILED\n"); return 1; }
  if (gemm.run() != cutlass::Status::kSuccess) { printf("run FAILED\n"); return 1; }
  CK(cudaDeviceSynchronize());

  // Sampled verification: ~256 host dot products in double.
  std::vector<ElementCD> hd((size_t)m * n);
  CK(cudaMemcpy(hd.data(), dd, hd.size() * sizeof(ElementCD), cudaMemcpyDeviceToHost));
  double maxerr = 0;
  for (int s = 0; s < 256; ++s) {
    int i = (int)(rng() % m), j = (int)(rng() % n);
    double acc = 0;
    for (int kk = 0; kk < k; ++kk)
      acc += double(float(ha[layout_a(i, kk, 0)])) * double(float(hb[layout_b(j, kk, 0)]));
    double got = double(float(hd[layout_c(i, j, 0)]));
    double err = fabs(acc - got) / (fabs(acc) + 1.0);
    if (err > maxerr) maxerr = err;
  }
  bool passed = maxerr < 2e-2;
  printf("  Verify (256 samples): max rel err %.3g -> %s\n", maxerr, passed ? "PASS" : "FAIL");
  if (!passed) return 1;

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (int i = 0; i < 3; ++i) { if (reinit) gemm.initialize(args, ws); gemm.run(); }
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(e0));
  for (int i = 0; i < iterations; ++i) { if (reinit) gemm.initialize(args, ws); gemm.run(); }
  CK(cudaEventRecord(e1));
  CK(cudaDeviceSynchronize());
  float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
  ms /= iterations;
  double tflops = 2.0 * m * n * k / (ms * 1e-3) / 1e12;
  printf("  Avg runtime: %.3f ms   %.1f TFLOP/s (burst; Thor bf16 roofline 240.4 @ 1467MHz)\n",
         ms, tflops);
  return 0;
}
