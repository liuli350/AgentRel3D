#!/usr/bin/env bash
# Extract 2D (DINOv2) features aligned to exported 400-query 3D masks.
# Uses frozen DINOv2 ViT-L/14 weights (no separate 2D CF-CLASP pretraining).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
ASSETS="${AGENTREL3D_ASSET_ROOT:-$(cd .. && pwd)}"

: "${SCANNET_2D_ROOT:?Set SCANNET_2D_ROOT}"
: "${DINOV2_REPO:?Set DINOV2_REPO to a local facebookresearch/dinov2 checkout}"
: "${TRAIN_SPLIT:?Set TRAIN_SPLIT}"
: "${VAL_SPLIT:?Set VAL_SPLIT}"
: "${SCANS_ROOT:?Set SCANS_ROOT (ScanNet scans/ for --unalign-coords)}"

CLASP_3D_ROOT="${CLASP_3D_ROOT:-${ROOT}/outputs/export_3d}"
OUT="${OUT:-${ROOT}/outputs/export_2d}"
REFERENCE_3D="${REFERENCE_3D:-$CLASP_3D_ROOT/final/scannet_clasp_cf_feats.pt}"
DINO_WEIGHTS="${DINO_WEIGHTS:-$ASSETS/scene_encoder_weights/dinov2_vitl14_pretrain.pth}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

test -d "$CLASP_3D_ROOT" || { echo "Missing 3D export root: $CLASP_3D_ROOT"; exit 1; }
test -f "$DINO_WEIGHTS" || { echo "Missing DINOv2 weights: $DINO_WEIGHTS"; exit 1; }

python extract_2d_features.py \
  --clasp-output-root "$CLASP_3D_ROOT" \
  --scannet-2d-root "$SCANNET_2D_ROOT" \
  --dinov2-repo "$DINOV2_REPO" \
  --dinov2-weights "$DINO_WEIGHTS" \
  --output-root "$OUT" \
  --reference-3d-features "$REFERENCE_3D" \
  --min-query-identity-fraction 0.0 \
  --batch-size "${BATCH_SIZE:-8}" \
  --allow-processor-download \
  --final-output "$OUT/final/scannet_clasp_cf_videofeats.pt" \
  --train-split "$TRAIN_SPLIT" \
  --val-split "$VAL_SPLIT" \
  --unalign-coords \
  --scans-root "$SCANS_ROOT" \
  --split "${SPLIT:-all}" \
  --gpu "${GPU:-0}" \
  "$@"
