#!/bin/sh
# wsmft.sh CKPT SYN.txt|- OUTDIR [wsmtrain train's options]: WSM's training step as the third loss test passed it (docs/unroll.md): nwc's auto precision, temporaries of 40 MB and more in bf16, recomputing
# instead of offloading; peak rate 5e-6 (the trainer's own default, 2e-5, is too high for v3). An option or variable given by the caller wins. PRECISION=f32: full f32, 4.5 x as long a step
set -e
[ $# -ge 3 ] || { sed -n 2,3p "$0"; exit 2; }
c=$1 s=$2 o=$3; shift 3; W=${WSMTRAIN:-$(dirname "$0")/../out/wsmtrain}
if [ "$PRECISION" = f32 ]; then export NWC_GEMM=f32 NWC_PREC=f32; else export NWC_STORE_BF16="${NWC_STORE_BF16:-40}" NWC_PLAN="${NWC_PLAN:-recompute}"; fi
exec "$W" train "$c" "$s" "$o" --lr 5e-6 --warmup 100 "$@"
