#!/usr/bin/env bash
# Train CF-CLASP (3D scene encoder) with language supervision.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
ASSETS="${AGENTREL3D_ASSET_ROOT:-$(cd .. && pwd)}"
export COMPETITORFORMER_CHECKPOINT="${COMPETITORFORMER_CHECKPOINT:-$ASSETS/scene_encoder_weights/competitorformer_scannet.pth}"

MODE="${1:---run}"
shift || true

: "${COMPETITORFORMER_ROOT:?Set COMPETITORFORMER_ROOT}"
: "${SCANNET_ALIGNED_ROOT:?Set SCANNET_ALIGNED_ROOT}"
: "${CLASP_LANGDATA_ROOT:?Set CLASP_LANGDATA_ROOT}"
: "${BERT_PATH:?Set BERT_PATH}"

export PYTHONPATH="${COMPETITORFORMER_ROOT}:${ROOT}:${PYTHONPATH:-}"
export MASTER_PORT="${MASTER_PORT:-29501}"
CONFIG="${CONFIG:-configs/scannet_400q.yaml}"

case "$MODE" in
  --check-only|--check)
    test -f "$CONFIG"
    test -d "$COMPETITORFORMER_ROOT"
    test -f "$COMPETITORFORMER_CHECKPOINT"
    test -d "$SCANNET_ALIGNED_ROOT"
    test -d "$CLASP_LANGDATA_ROOT"
    test -d "$BERT_PATH"
    echo "OK: env paths and config look present."
    exit 0
    ;;
  --smoke)
    NPROC="${NPROC:-1}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    python -m torch.distributed.run --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
      cf_clasp/train.py --config "$CONFIG" --smoke --output-dir outputs/smoke "$@"
    ;;
  --run|"")
    NPROC="${NPROC:-2}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
    python -m torch.distributed.run --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
      cf_clasp/train.py --config "$CONFIG" "$@"
    ;;
  *)
    echo "Usage: bash train.sh [--check-only|--smoke|--run] [extra train.py args...]"
    exit 1
    ;;
esac
