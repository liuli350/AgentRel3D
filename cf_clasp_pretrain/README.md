# CF-CLASP Scene Encoder Pretraining and Feature Extraction

Language-aware 400-query 3D scene encoder built on [CompetitorFormer](https://github.com/DuanchuWang/CompetitorFormer) with [CLASP / Grounded 3D-LLM](https://github.com/InternRobotics/Grounded_3D-LLM) referring supervision, paired with mask-pooled [DINOv2](https://github.com/facebookresearch/dinov2) 2D features. This stage produces the cached object features under `annotations/CLASP-CF/` used by AgentRel3D.

> If you only need to train or evaluate AgentRel3D on ScanNet, you can skip this stage and download the pre-extracted `annotations/CLASP-CF/*.pt` features directly from [LinZijun123/AgentRel3D](https://huggingface.co/datasets/LinZijun123/AgentRel3D).

Run all commands below from `cf_clasp_pretrain/` as the working directory.

## 1. Environment Setup

Use Linux with CUDA 11.8 (or a matching PyTorch CUDA build). Install [CompetitorFormer](https://github.com/DuanchuWang/CompetitorFormer) (including its `spconv`, `torch_scatter`, `gorilla`, and `pointgroup_ops` dependencies) separately and point `COMPETITORFORMER_ROOT` to its repository path.

```bash
conda create -n cf_clasp python=3.9 -y
conda activate cf_clasp
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install -U huggingface_hub
```

## 2. Data and Checkpoints

Download the scene encoder weights into `../scene_encoder_weights/`:

```bash
hf download LinZijun123/AgentRel3D --repo-type dataset --local-dir .. \
    --include "scene_encoder_weights/*"
```

Set `AGENTREL3D_ASSET_ROOT` if the release asset folders are stored outside the repository root (`..`). Export the external paths required by CompetitorFormer, ScanNet, and CLASP:

```bash
export COMPETITORFORMER_ROOT=/path/to/CompetitorFormer
export SCANNET_ALIGNED_ROOT=/path/to/scannet_aligned_scenes
export CLASP_LANGDATA_ROOT=/path/to/Grounded_3D-LLM/data/langdata
export BERT_PATH=/path/to/bert-base-uncased

# Additional paths for 2D DINOv2 extraction only:
export SCANNET_2D_ROOT=/path/to/scannet_2d
export DINOV2_REPO=/path/to/dinov2
export SCANS_ROOT=/path/to/scannet/scans
export TRAIN_SPLIT=/path/to/scannetv2_train.txt
export VAL_SPLIT=/path/to/scannetv2_val.txt
```

## 3. Training

```bash
bash train.sh --check-only
bash train.sh --smoke
CUDA_VISIBLE_DEVICES=0,1 bash train.sh --run
```

The released checkpoint `scene_encoder_weights/epoch0199.pth` corresponds to epoch 200 (0-based epoch 199); `configs/scannet_400q.yaml` retains the original 1201-epoch schedule.

## 4. 3D Feature Extraction

```bash
bash extract_3d_features.sh
```

This writes `outputs/export_3d/final/scannet_clasp_cf_feats.pt` together with the train/val attribute files.

## 5. 2D Feature Extraction (DINOv2 ViT-L/14)

Requires a completed 3D export. Projects the 400 instance masks onto depth-aligned multi-view ScanNet frames and pools frozen DINOv2 ViT-L/14 features weighted by projected mask area while preserving query indices.

Prepare ScanNet RGB, depth, and camera poses following the [Chat-Scene preprocessing guide](https://github.com/ZzZZCHS/Chat-Scene/tree/dev/preprocess):

```text
scannet_2d/
  intrinsics.txt
  <scene_id>/
    color/<frame_id>.jpg
    depth/<frame_id>.png
    pose/<frame_id>.txt
```

Run 2D extraction:

```bash
CLASP_3D_ROOT=outputs/export_3d \
OUT=outputs/export_2d \
bash extract_2d_features.sh
```

To use freshly extracted features with [`model/`](../model/), copy the exported files into `../annotations/CLASP-CF/`:
- `scannet_clasp_cf_feats.pt`
- `scannet_clasp_cf_train.pt`
- `scannet_clasp_cf_val.pt`
- `scannet_clasp_cf_videofeats.pt`

## 6. Unit Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

---

For citation, acknowledgments, and upstream notices, see [NOTICE.md](NOTICE.md), the [root README](../README.md), and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
