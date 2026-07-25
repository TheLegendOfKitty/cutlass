#!/usr/bin/env bash
# Build the Thor sm_110a winning-config examples.
# Rule: -gencode with the explicit 'a' — plain -arch=sm_110a with -rdc
# silently drops it and ptxas rejects tcgen05.
set -e
cd "$(dirname "$0")"

NVCC=${NVCC:-nvcc}
FLAGS="-O3 -DNDEBUG -std=c++17 -gencode arch=compute_110a,code=sm_110a --expt-relaxed-constexpr"
INC="-I../../include -I../../tools/util/include -I../common"

for ex in thor_bf16_2sm thor_fp8_2sm thor_fp8_dequant_2sm thor_mxfp8_dequant_2sm thor_int8_2sm thor_nvfp4_2sm thor_mxfp8_2sm; do
  echo "== $ex"
  $NVCC $FLAGS $INC "$ex.cu" -o "$ex"
done
echo "done."
