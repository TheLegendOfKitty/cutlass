# CUTLASS winning configurations for Jetson AGX Thor (sm_110a)

Self-contained examples instantiating, per dtype, the fastest CUTLASS
configuration measured on a Jetson AGX Thor devboard (20 SMs, GPU pinned at
1467 MHz, LPDDR5X ~258 GB/s, 32 MB L2). Every number below was produced with
a cooled, clock-pinned measurement protocol; the configs come from a full
`cutlass_profiler` autotune sweep plus in-pipeline A/Bs (see the thor-bench
`SEARCH_LOG.md` for the falsification ledger).

## The ladder (burst, 4096x8192x8192 unless noted)

| dtype | example | config | TF/s | % of roofline |
|---|---|---|---|---|
| nvfp4 (ue4m3 scales) | `thor_nvfp4_2sm.cu` | 256x256x256 2sm dyncluster, C=f16, D=e5m2 | **868.4** | 90.3% of 961.4 |
| fp8 e4m3 | `thor_fp8_2sm.cu` | 256x256x128 2sm dyncluster, C=bf16, D=e4m3 | **450.9** | 93.8% of 480.7 |
| MXFP8 (ue8m0) | `thor_mxfp8_2sm.cu` | 256x256x128 2sm dyncluster, D=e5m2 | 438.3 | 91.2% of 480.7 |
| bf16 | `thor_bf16_2sm.cu` | 256x128 2sm dyncluster + TMA epilogue | 220.7¹ | 91.8% of 240.4 |
| int8 → s32 | `thor_int8_2sm.cu` | 256x256x128 2sm dyncluster, void-C, swizzle rule | 290 TOPS² | — |

¹ 220.7 is the burst number for the 2sm class (void-C 256x256 shape); the
  file defaults to the 256x128 tile — the only 2sm bf16 config that passes
  `can_implement` with a real C operand on Thor, and the sustained winner
  from the llm.c training-loop autotune.
² beats cuBLASLt/nvjet's 264 TOPS on the same shape; isolated int8 ceiling
  is 377 TOPS — the gap is the 4-byte s32-D store wall, not the MMA.

MXFP6 was measured too (405.9) and is strictly dominated on Thor: fp6 shares
the fp8 pipe (no rate gain) and pays a ~7% packing tax. No example provided.

## The three Thor rules (all measured, all load-bearing)

1. **Dynamic cluster or death.** Static `ClusterShape` like `Shape<_2,_4,_1>`
   collapses to ~0.3–0.7 TF/s on Thor. The winning class uses
   `ClusterShape = Shape<int,int,_1>` with the cluster given at launch
   through `KernelHardwareInfo{.cluster_shape = dim3(2,1,1),
   .cluster_shape_fallback = dim3(2,1,1)}`. Every example here does this.

2. **The `a` in the arch flag.** Compile with
   `-gencode arch=compute_110a,code=sm_110a`. Plain `-arch=sm_110a` combined
   with `-rdc` silently drops the `a` and ptxas rejects the tcgen05
   instructions. CUTLASS ≥ 4.6 enables the Sm100 kernel path for
   `__CUDA_ARCH__ == 1100` natively — no macro shims needed.

3. **Swizzle by L2 footprint.** `scheduler.max_swizzle_size = 8` pays iff the
   streamed panel `max(M,N) × K` bytes overflows the 32 MB L2 (it restores
   cross-CTA B-tile sharing); on L2-resident shapes it loses. Swizzle 16/32
   always collapse. The examples default to this rule (`--swizzle=N`
   overrides).

## Build & run

```bash
cd examples/thor_sm110a
./build_thor.sh            # builds all five (needs CUDA >= 12.8; 13.x fine)
./thor_nvfp4_2sm --m=1024 --n=1024 --k=1024     # verified vs host reference
./thor_nvfp4_2sm --m=4096 --n=8192 --k=8192     # the ladder shape
```

The block-scaled examples (nvfp4, mxfp8) verify against CUTLASS's host
reference and auto-skip it above 2³¹ MACs (`--verify=1` forces). The dense
examples (bf16, fp8, int8) verify 256 sampled entries on every run.

## Caveats that travel with the numbers

- **Burst ≠ sustained.** All ladder numbers are short-window bursts. Under
  sustained ≥1 s compute-dense loops Thor's OC2 power governor regulates the
  hottest kernel families to a ~480-class plateau (bf16/int8 families are
  less affected). cuBLASLt's nvjet kernels keep a sustained edge on bf16
  gradient/beta=1 GEMMs. A/B inside your real pipeline, cooled, and check
  the OC event counters.
- **Warm-L2 autotune trap.** `cutlass_profiler` repetitions re-read operands;
  any operand < 32 MB stays L2-resident and isolated TF/s inflates up to
  1.7× vs cold in-context. Never pick tiles from profiler numbers alone on
  operand-resident shapes.
- **2-SM UMMA (`cta_group::2`) is different from 2-SM clusters.** Thor
  hardware-accelerates the dynamic-cluster 2sm kernels used here; explicit
  `tcgen05` `cta_group::2` code paths written by hand run correct on
  sm_110a (with the right barriers) — see the thor-bench repo for a working
  hand-written 2-CTA UMMA kernel recipe.

Measured 2026-07 on JetPack 7.x, CUDA 13.2, CUTLASS @ ad9bd53.
