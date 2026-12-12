#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export AGENTREL3D_ASSET_ROOT="${AGENTREL3D_ASSET_ROOT:-$(cd .. && pwd)}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
PYTHON_BIN=${PYTHON_BIN:-python3}
MODE=${1:---check-only}
if [[ $# -gt 1 || ( "$MODE" != --check-only && "$MODE" != --run ) ]]; then
    echo "Usage: bash train.sh [--check-only|--run]" >&2
    exit 2
fi

if [[ "$MODE" == --check-only ]]; then
    CUDA_VISIBLE_DEVICES="" "$PYTHON_BIN" check_resource_paths_cpu.py
    exit 0
fi
CUDA_VISIBLE_DEVICES="" "$PYTHON_BIN" check_resource_paths_cpu.py --full-hash

BATCH_SIZE=${BATCH_SIZE:-1}
[[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || exit 2
(( 32 % BATCH_SIZE == 0 )) || { echo "BATCH_SIZE must divide 32" >&2; exit 2; }
ACCUM=${ACCUM:-$((32 / BATCH_SIZE))}
[[ "$ACCUM" =~ ^[1-9][0-9]*$ ]] || exit 2
(( 4 * BATCH_SIZE * ACCUM == 128 )) || { echo "Effective batch size must be 128" >&2; exit 2; }
LR_CONFIG=$("$PYTHON_BIN" -c 'import sys; print(6.4e-4 / (4 * int(sys.argv[1])))' "$BATCH_SIZE")

OUTPUT_DIR=${OUTPUT_DIR:-$PWD/outputs/train}
if [[ -d "$OUTPUT_DIR" && -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Output directory is nonempty: $OUTPUT_DIR" >&2
    exit 1
fi
mkdir -p "$OUTPUT_DIR/a2o_snapshot"
cp train.sh scripts/config_main.py resource_checksums.json "$OUTPUT_DIR/"
cp "${A2O_WEIGHTS:-$AGENTREL3D_ASSET_ROOT/model_weights/a2o/a2o_cf400_best108.pth}" "$OUTPUT_DIR/a2o_snapshot/geometry.pth"
cp "${A2O_WHITENING:-$AGENTREL3D_ASSET_ROOT/model_weights/a2o/whitening_pca3.pth}" "$OUTPUT_DIR/a2o_snapshot/whitening.pth"

echo "4 GPUs, batch/GPU=$BATCH_SIZE, accumulation=$ACCUM, effective batch=128, peak LR=6.4e-4"
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=4 --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29671}" \
    tasks/train.py scripts/config_main.py \
    output_dir "$OUTPUT_DIR" batch_size "$BATCH_SIZE" accumulate_grad_batches "$ACCUM" \
    optimizer.lr "$LR_CONFIG" optimizer.max_grad_norm 0.01 gpu_num 4 scheduler.epochs "${EPOCHS:-3}" \
    num_workers "${NUM_WORKERS:-2}" eval_batch_size 1 \
    evaluate False resume False auto_resume False wandb.enable False \
    2>&1 | tee "$OUTPUT_DIR/train.log"
