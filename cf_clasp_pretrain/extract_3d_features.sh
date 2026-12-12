#!/usr/bin/env bash
# Extract 3D object features for all 400 CF-CLASP queries.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
ASSETS="${AGENTREL3D_ASSET_ROOT:-$(cd .. && pwd)}"
export COMPETITORFORMER_CHECKPOINT="${COMPETITORFORMER_CHECKPOINT:-$ASSETS/scene_encoder_weights/competitorformer_scannet.pth}"

: "${COMPETITORFORMER_ROOT:?Set COMPETITORFORMER_ROOT}"
: "${SCANNET_ALIGNED_ROOT:?Set SCANNET_ALIGNED_ROOT}"
: "${CLASP_LANGDATA_ROOT:?Set CLASP_LANGDATA_ROOT}"
: "${BERT_PATH:?Set BERT_PATH}"

CKPT="${CKPT:-$ASSETS/scene_encoder_weights/epoch0199.pth}"
OUT="${OUT:-${ROOT}/outputs/export_3d}"
PREFIX="${PREFIX:-scannet_clasp_cf}"
export PYTHONPATH="${COMPETITORFORMER_ROOT}:${ROOT}:${PYTHONPATH:-}"

test -f "$CKPT" || { echo "Missing checkpoint: $CKPT"; exit 1; }

python extract_3d_features.py \
  --config configs/scannet_400q.yaml \
  --checkpoint "$CKPT" \
  --output-root "$OUT" \
  --export-prefix "$PREFIX" \
  --split "${SPLIT:-all}" \
  --gpus "${GPUS:-0}" \
  "$@"
