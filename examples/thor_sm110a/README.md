# CUTLASS winning configurations for Jetson AGX Thor (sm_110a)

Self-contained examples instantiating, per dtype, the fastest CUTLASS
configuration measured on a Jetson AGX Thor devboard (20 SMs, GPU pinned at
1467 MHz, LPDDR5X ~258 GB/s, 32 MB L2). Every number below is certified:
cooled below 50 °C before each run, clock pin verified under load, 3
repetitions, OC-throttle event counters checked (0–6 events per run). The
configs match the `cutlass_profiler` library winners at identical shapes —
these examples reproduce the library kernels' performance exactly (verified
against the profiler binaries kernel-for-kernel).

## Certified numbers (burst, 20-iteration windows)

| dtype | example | 4096×8192×8192 | % roofline | L2-resident cube¹ |
|---|---|---|---|---|
| nvfp4 (ue4m3 scales) | `thor_nvfp4_2sm.cu` | **703.1 TF/s** | 73.1% of 961.4 | 658.5 @ 6144³ |
| MXFP8 (ue8m0) | `thor_mxfp8_2sm.cu` | **334.5 TF/s** | 69.6% of 480.7 | 328.4 @ 4096³ |
| fp8 e4m3 | `thor_fp8_2sm.cu` | **230.2 TF/s** | 47.9% of 480.7 | 363.9² @ 4096³ |
| int8 → s32 | `thor_int8_2sm.cu` | **321.4 TOPS** | — | 310.4 @ 4096³ |
| bf16 | `thor_bf16_2sm.cu` | **103.8 TF/s** | 43.2% of 240.4 | 221.5³ @ 3072³ |

¹ Shapes where the streamed B panel fits (or nearly fits) the 32 MB L2 —
  operands stay cache-resident across profiling reps, which inflates
  throughput vs. the honest streaming regime. Historical "ceiling" figures
  for this board (bf16 220.7, fp8 458.6, mxfp8 444.2, nvfp4 863.4) were
  measured at exactly these cube shapes by the profiler's performance
  search — see the traps section.
² fp8 cube prefers `--swizzle=1` (the default L2-panel rule picks 0 there).
³ bf16 cube prefers `--raster=1` (along-M); the default along-N is the
  big-shape winner. 221.5 TF/s = 92% of roofline.

Surprise finding: with correct per-dtype runtime configs, **block-scaled
MXFP8 (334.5) beats plain fp8 (230.2)** at the streaming shape on Thor.

## W8A8 scaled-mm: `thor_fp8_dequant_2sm.cu`

The serving pattern on the fp8 winner class, with a custom EVT epilogue:

    D[i,j] = s_a[i] * s_b[j] * acc[i,j] + bias[j]

e4m3 A (row, per-token scales s_a[M]) x e4m3 B (col, per-channel s_b[N]),
fp32 compute, optional fp32 bias[N] (nullptr = free no-op), bf16 row-major D.
M is runtime-variable (only K%16, N%8 required — M=777 verified). Certified
2026-07-25 (ncu-tuned, TN=128 tile): **241.9 TF/s ±0.3% @ 4096x8192x8192**
vs 234.3 plain-fp8 — the fused dequant chain + bf16-out is effectively FREE
(ncu: ALU/FMA pipes 1.1%; isolated single-launch ceiling 333 TF/s = 69%
tensor duty; the rest is the back-to-back streaming regime, not the
epilogue). A separate dequant/bias pass over D would cost ~+45% at LPDDR
speeds. M-sweep @ N=K=8192: 206.0 @ M=512, 228.2 @ 2048, 241.9 @ 4096,
255.9 @ 8192. The 256x256 tile (-DTHOR_TN=256) wins only around M≈2048
(260) but is noisy (±5%) elsewhere — TN=128's N-tile store/L2 pattern is
what kills the variance.

EVT recipe (the part worth stealing): `Sm90EVT` nodes compose with the Sm100
builder under `EpilogueScheduleAuto` — `Sm90ColBroadcast` (s_a),
`Sm90RowBroadcast` (s_b, bias), ternary `homogeneous_multiply_add`, and the
argument tree mirrors the visitor tree as nested braces with the op last.

**Autotune results for the dequant pair** (tile x cluster x raster x
swizzle, 42 cooled points + confirmations, 2026-07-25):
- fp8-dequant's heuristic defaults survive: `--raster=2 --swizzle=8` gains
  3-8% at large fixed M (236-249 vs 227-230) but collapses at M=512
  (111 vs 197) — heuristic adapts across the M range, so it stays default.
- swizzle 8 is mandatory for both dequant kernels at streaming shapes
  (swz 1 halves throughput).
- **The 128x256 tile is silently WRONG with this EVT** — can_implement
  passes and results are garbage (per-CTA M=64 breaks the broadcast
  indexing; the built-in per-run verification catches it). Keep 256-M.
- mxfp8-dequant's best raster is heuristic: 262 TF/s median at the big
  shape but ±8% run-to-run variance. **TN=128 kills the variance for both
  dtypes** (the 256-wide N tile's store/L2 pattern was the noise source) —
  but stable mxfp8@TN128 (235.6) then loses to stable fp8@TN128 (241.9),
  which settles the serving question: **fp8-dequant TN=128 is the pick.**
- ncu (isolated): the EVT is free (ALU/FMA ~1%); fp8-dequant hits 333 TF/s
  single-launch (69% tensor duty). mxfp8's direct-store epilogue writes
  3.6× amplified sectors with row-major bf16 D (its TMA-epi variant,
  -DTHOR_EPI_TMA, doesn't recover the difference).

**MXFP8 variant** (`thor_mxfp8_dequant_2sm.cu`): the same EVT on the
block-scaled mxfp8 mainloop (ue8m0 block-32 scales inside the MMA + the
outer per-token/per-channel scales). Verified through the full MX+dequant
chain (3.8e-3, runtime-M). Verdict: **the mxfp8 mainloop's 334-class edge
does NOT survive the serving epilogue** — with bf16 row-major D it lands at
~240 TF/s median with 5-17% run-to-run variance (vs fp8-dequant's stable
227.0 ±0.4%). The 334.5 plain-mxfp8 number depended on the e5m2 col-major
void-C output; once the output stream is bf16 row-major, both mainloops hit
the same store-side wall. swizzle=8 is still mandatory (2.3×) and along-M
raster is the default. Use the mxfp8 variant only if you want MX block
scales for quantization quality; for speed, fp8-dequant is the pick.

## Baked-in per-dtype runtime configs (all measured optima)

| dtype | cluster (pref/fallback) | swizzle | raster |
|---|---|---|---|
| nvfp4 | (2,1) / (2,1) | 1 | along-M |
| MXFP8 | (2,1) / (2,1) | 8 | heuristic |
| fp8 | (2,1) / (2,1) | L2-panel rule (8 at big shapes) | heuristic |
| int8 | (2,1) / (2,1) | L2-panel rule | heuristic |
| bf16 | (4,1) / (2,1) | 1 | **along-N** (2× over heuristic) |

Override at runtime: `--cx/--cy` (preferred cluster), `--swizzle`, `--raster`
(0=heuristic 1=alongM 2=alongN). Clusters larger than 2 CTAs generally lose
on this 20-SM part; raster/swizzle optima flip per dtype AND per shape — no
universal rule survives contact with measurement.

## The Thor rules (all measured, all load-bearing)

1. **Dynamic cluster or death.** Static `ClusterShape` like `Shape<_2,_4,_1>`
   collapses to ~0.3–0.7 TF/s on Thor. Use `ClusterShape = Shape<int,int,_1>`
   with the cluster given at launch through `KernelHardwareInfo`.

2. **The `a` in the arch flag.** Compile with
   `-gencode arch=compute_110a,code=sm_110a`. Plain `-arch=sm_110a` with
   `-rdc` silently drops the `a` and ptxas rejects tcgen05. CUTLASS ≥ 4.6
   enables the Sm100 path for `__CUDA_ARCH__ == 1100` natively.

3. **`-DNDEBUG` is load-bearing, not cosmetic.** Without it, device-side
   asserts in the CUTLASS sm100 collectives cost 40% on nvfp4
   (411 → 577 TF/s measured). CMake Release builds always pass it; a plain
   nvcc invocation does not. `build_thor.sh` includes it.

4. **Epilogue schedule/tile must match the library's choices.**
   - 256-wide-M dense 2sm kernels: `EpilogueScheduleAuto` (resolves to the
     direct-store epilogue). Forcing `TmaWarpSpecialized2Sm` starves the
     mainloop stage count through `StageCountAutoCarveout` (bf16 ran 4×
     slow; the July "256×256 2sm bf16 can_implement failure" was this).
   - nvfp4 256×256×256: `TmaWarpSpecialized2Sm` **with an explicit
     `Shape<_128,_64>` epilogue tile** (`EpilogueTileAuto` picks too big:
     222 → 417 TF/s). C/D column-major (`tnn`), as the library emits.

## cutlass_profiler traps (cost this campaign a day)

- **Search-shape trap:** `--enable-kernel-performance-search` CSV rows
  report the search's *own validation shape* (bf16 3072³, fp8/mxfp8 4096³,
  nvfp4 6144³), **not the requested `--m/--n/--k`**, and the cluster/raster
  config columns are final-state, not winner-state. Any "ceiling" derived
  from search-mode output is a cube-shape, L2-resident number.
- Runtime-dtype kernels (name marker `_q_`) silently produce zero rows
  without `--runtime_input_datatype_a/b=...`.
- Block-scaled kernels don't appear under `--operation=Gemm` — omit the
  operation filter.
- Profiler reps re-read operands: anything < 32 MB stays L2-hot (up to
  1.7× inflation vs. cold). Always confirm at a streaming shape in-context.

## Build & run

```bash
cd examples/thor_sm110a
./build_thor.sh            # needs CUDA >= 12.8; 13.x fine
./thor_nvfp4_2sm --m=1024 --n=1024 --k=1024     # verified vs host reference
./thor_nvfp4_2sm --m=4096 --n=8192 --k=8192     # certified: 703 TF/s
```

The block-scaled examples (nvfp4, mxfp8) verify against CUTLASS's host
reference and auto-skip it above 2³¹ MACs (`--verify=1` forces). The dense
examples (bf16, fp8, int8) verify 256 sampled entries on every run
(integer path bit-exact).

## Caveats that travel with the numbers

- **Burst ≠ sustained.** Under sustained ≥1 s compute-dense loops Thor's OC2
  power governor regulates the hottest kernel families toward a ~480-class
  plateau. cuBLASLt's nvjet keeps a sustained edge on bf16 gradient/beta=1
  GEMMs. A/B inside your real pipeline, cooled, and watch the OC counters.
- bf16 at streaming shapes is honestly memory-bound (~104 TF/s); the
  220-class figure only exists where operands are L2-resident.

Measured 2026-07-25 on JetPack 7.x, CUDA 13.2, CUTLASS @ ad9bd53.
