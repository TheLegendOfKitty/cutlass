/***************************************************************************************************
 * Thor (sm_110a) W8A8 scaled-mm on the MXFP8 winner class: block-scaled fp8
 * GEMM + the same fused dequant EVT as thor_fp8_dequant_2sm:
 *
 *   D[i,j] = s_a[i] * s_b[j] * acc[i,j] + bias[j]
 *
 * where acc already includes the MX (ue8m0, block-32) hardware scales inside
 * the tcgen05 block-scaled MMA. Rationale: on Thor the mxfp8 mainloop
 * (334.5 TF/s certified) beats plain fp8 (230.2) at streaming shapes — this
 * tests whether that edge survives the serving epilogue (per-token/
 * per-channel fp32 scales + bias + bf16 row-major D, runtime-variable M).
 *
 * A: mx_float8<e4m3> row-major [M,K] + SFA ue8m0 [M x K/32]
 * B: mx_float8<e4m3> col-major [N,K] + SFB ue8m0 [N x K/32]
 * s_a fp32 [M], s_b fp32 [N], bias fp32 [N] (nullptr = free no-op)
 * D: bf16 row-major [M,N]
 *
 * Config: 256x256x128, 2sm dynamic cluster (2,1)/(2,1),
 * KernelTmaWarpSpecialized2SmMxf8f6f4Sm100, swizzle by the L2-panel rule
 * (8 at streaming shapes — the 2.8x mxfp8 lever), custom EVT under
 * EpilogueScheduleAuto. Build with -DNDEBUG.
 *
 * Run:  ./thor_mxfp8_dequant_2sm --m=4096 --n=8192 --k=8192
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
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

using ElementAB   = cutlass::mx_float8_t<cutlass::float_e4m3_t>;   // data + ue8m0 SF
using ElementD    = cutlass::bfloat16_t;
using ElementAcc  = float;
using ElementBias = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;

#ifndef THOR_TM
#define THOR_TM 256
#endif
#ifndef THOR_TN
#define THOR_TN 256
#endif
using TileShape    = Shape<Int<THOR_TM>, Int<THOR_TN>, _128>;
using ClusterShape = Shape<int, int, _1>;

// ---- the dequant EVT (identical to thor_fp8_dequant_2sm) ----
namespace fusion = cutlass::epilogue::fusion;
constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;

using ScaleA = fusion::Sm90ColBroadcast<0, TileShape, ElementAcc>;
using ScaleB = fusion::Sm90RowBroadcast<0, TileShape, ElementAcc>;
using BiasN  = fusion::Sm90RowBroadcast<0, TileShape, ElementBias>;
using Accum  = fusion::Sm90AccFetch;

using EVTMul = fusion::Sm90EVT<
    fusion::Sm90Compute<cutlass::multiplies, ElementAcc, ElementAcc, RoundStyle>,
    ScaleB, Accum>;
using EVTDequant = fusion::Sm90EVT<
    fusion::Sm90Compute<cutlass::homogeneous_multiply_add, ElementD, ElementAcc, RoundStyle>,
    ScaleA, EVTMul, BiasN>;

using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAcc, ElementAcc,
    void, LayoutD, 0,
    ElementD, LayoutD, 8,
#ifdef THOR_EPI_TMA
    cutlass::epilogue::TmaWarpSpecialized2Sm,
#else
    cutlass::epilogue::collective::EpilogueScheduleAuto,
#endif
    EVTDequant
  >::CollectiveOp;

using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
    ElementAB, LayoutA, 16,
    ElementAB, LayoutB, 16,
    ElementAcc,
    TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100
  >::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int,int>, Mainloop, Epilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using ElementSF = typename ElementAB::ScaleFactorType;             // ue8m0
using ElementData = typename ElementAB::DataType;                  // e4m3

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
  int cx = arg_int(argc, argv, "--cx", 2);
  int cy = arg_int(argc, argv, "--cy", 1);
  int raster = arg_int(argc, argv, "--raster", 0);
  int use_bias = arg_int(argc, argv, "--bias", 1);

  cudaDeviceProp props;
  CK(cudaGetDeviceProperties(&props, 0));
  printf("thor_mxfp8_dequant_2sm  %dx%dx%d  mxfp8 -> bf16  D=sa*sb*acc%s  tile %dx%dx128 2sm (%d,%d)  sm_%d%d\n",
         m, n, k, use_bias ? "+bias" : "", THOR_TM, THOR_TN, cx, cy, props.major, props.minor);
  if (k % 32 || n % 8) { printf("need K%%32==0 (MX block) and N%%8==0; M is free\n"); return 1; }

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  using BlkCfg  = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  auto stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  auto stride_b = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  auto stride_d = cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1});
  auto layout_a = make_layout(make_shape(m, k, 1), stride_a);
  auto layout_b = make_layout(make_shape(n, k, 1), stride_b);
  auto layout_d = make_layout(make_shape(m, n, 1), stride_d);
  auto layout_sfa = BlkCfg::tile_atom_to_shape_SFA(make_shape(m, n, k, 1));
  auto layout_sfb = BlkCfg::tile_atom_to_shape_SFB(make_shape(m, n, k, 1));

  std::vector<ElementData> ha((size_t)m * k), hb((size_t)n * k);
  std::vector<ElementSF> hsfa(cosize(filter_zeros(layout_sfa)));
  std::vector<ElementSF> hsfb(cosize(filter_zeros(layout_sfb)));
  std::vector<float> hsa(m), hsb(n), hbias(n);
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> ud(-1.f, 1.f);
  std::uniform_real_distribution<float> us(0.5f, 2.f);
  const float sfvals[3] = {1.f, 2.f, 4.f};                 // ue8m0 = power-of-two scales
  for (auto& v : ha) v = ElementData(ud(rng));
  for (auto& v : hb) v = ElementData(ud(rng));
  for (auto& v : hsfa) v = ElementSF(sfvals[rng() % 3]);
  for (auto& v : hsfb) v = ElementSF(sfvals[rng() % 3]);
  for (auto& v : hsa) v = us(rng);
  for (auto& v : hsb) v = us(rng);
  for (auto& v : hbias) v = ud(rng);

  ElementData *da, *db; ElementSF *dsfa, *dsfb; ElementD *dd; float *dsa, *dsb, *dbias;
  CK(cudaMalloc(&da, ha.size()));
  CK(cudaMalloc(&db, hb.size()));
  CK(cudaMalloc(&dsfa, hsfa.size()));
  CK(cudaMalloc(&dsfb, hsfb.size()));
  CK(cudaMalloc(&dd, (size_t)m * n * sizeof(ElementD)));
  CK(cudaMalloc(&dsa, m * 4));
  CK(cudaMalloc(&dsb, n * 4));
  CK(cudaMalloc(&dbias, n * 4));
  CK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsfa, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsfb, hsfb.data(), hsfb.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsa, hsa.data(), m * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dsb, hsb.data(), n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dbias, hbias.data(), n * 4, cudaMemcpyHostToDevice));

  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  hw.cluster_shape          = dim3(cx, cy, 1);
  hw.cluster_shape_fallback = dim3(2, 1, 1);

  typename Gemm::Arguments args{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {m, n, k, 1},
    {da, stride_a, db, stride_b, dsfa, layout_sfa, dsfb, layout_sfb},
    {{}, nullptr, stride_d, dd, stride_d},
    hw
  };
  args.epilogue.thread = {
    {dsa, 0.f, {}},
    {
      {dsb, 0.f, {}},
      {},
      {}
    },
    {use_bias ? dbias : nullptr, 0.f, {}},
    {}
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

  // Sampled verification of the FULL chain: MX block scales + outer scales + bias.
  auto t_sfa = make_tensor(hsfa.data(), layout_sfa);
  auto t_sfb = make_tensor(hsfb.data(), layout_sfb);
  std::vector<ElementD> hd((size_t)m * n);
  CK(cudaMemcpy(hd.data(), dd, hd.size() * sizeof(ElementD), cudaMemcpyDeviceToHost));
  double maxerr = 0;
  for (int s = 0; s < 256; ++s) {
    int i = (int)(rng() % m), j = (int)(rng() % n);
    double acc = 0;
    for (int kk = 0; kk < k; ++kk) {
      double av = double(float(ha[layout_a(i, kk, 0)])) * double(float(t_sfa(i, kk, 0)));
      double bv = double(float(hb[layout_b(j, kk, 0)])) * double(float(t_sfb(j, kk, 0)));
      acc += av * bv;
    }
    double ref = double(hsa[i]) * double(hsb[j]) * acc + (use_bias ? double(hbias[j]) : 0.0);
    double got = double(float(hd[layout_d(i, j, 0)]));
    double err = fabs(ref - got) / (fabs(ref) + 1.0);
    if (err > maxerr) maxerr = err;
  }
  bool passed = maxerr < 2e-2;
  printf("  Verify (256 samples, MX+dequant chain): max rel err %.3g -> %s\n",
         maxerr, passed ? "PASS" : "FAIL");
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
  printf("  Avg runtime: %.3f ms   %.1f TFLOP/s (burst; fp8-dequant certified 227.0, plain mxfp8 334.5)\n",
         ms, tflops);
  return 0;
}
