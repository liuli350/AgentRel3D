# AgentRel3D Model: SelfRel-a2o Pretraining, Joint Fine-Tuning, and Evaluation

Run all commands below from `model/` as the working directory.

## 1. Environment Setup

Tested on Linux with CUDA 11.8 and Python 3.9. Install Java (`default-jre`) if running captioning evaluation (`METEOR`/`CIDEr`) on Chat-Scene++ benchmarks.

```bash
conda create -n agentrel3d python=3.9 -y
conda activate agentrel3d
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.5.6 --no-build-isolation
python -m pip install -U huggingface_hub
```

## 2. Data and Checkpoints

Download the unified release bundle from Hugging Face and Vicuna-7B-v1.5:

- **Release bundle**: [LinZijun123/AgentRel3D](https://huggingface.co/datasets/LinZijun123/AgentRel3D)
- **Base LLM**: [lmsys/vicuna-7b-v1.5](https://huggingface.co/lmsys/vicuna-7b-v1.5)

From `model/`, download the assets into the repository root (`..`):

```bash
# Use `huggingface-cli download` if your huggingface_hub version does not provide `hf`
hf download LinZijun123/AgentRel3D --repo-type dataset --local-dir .. \
    --include "annotations/*" --include "datasets/*" \
    --include "model_weights/*" --include "scene_encoder_weights/*"

hf download lmsys/vicuna-7b-v1.5 --local-dir ../annotations/checkpoints/vicuna-7b-v1.5
```

All default paths are resolved relative to `AGENTREL3D_ASSET_ROOT` (defaults to `..`) in [`scripts/config_main.py`](scripts/config_main.py). Override individual paths with `VICUNA_PATH`, `STAGE1_CHECKPOINT`, `SFT_CHECKPOINT`, `A2O_WEIGHTS`, or `A2O_WHITENING` if needed.

### Asset roles

- **`annotations/checkpoints/ckpt_01_3446.pth`**: Stage-1 backbone initialization checkpoint on 400-query CF-CLASP features. Loaded before fine-tuning and as the base before applying fine-tuned weights during evaluation.
- **`model_weights/a2o/a2o_cf400_best108.pth`** & **`whitening_pca3.pth`**: Frozen SelfRel-a2o geometry encoder and matching rank-3 PCA transform.
- **`model_weights/agentrel3d_esqa_sft.pth`**: Jointly fine-tuned AgentRel3D weights (LoRA, FiLM, projectors, and token embeddings) used for evaluation.

### Additional data for full joint fine-tuning (not needed for ESQA evaluation)

- **ESQA evaluation only** requires **only** the Hugging Face bundle above plus Vicuna-7B-v1.5. Verify with:
  ```bash
  python check_resource_paths_cpu.py --eval-only
  ```
- **Full 22-task joint fine-tuning** (`train.sh`) mixes the 11 ESQA tasks with the 11 Chat-Scene++ tasks. Because third-party Chat-Scene++ annotations are not redistributed in our HF bundle, download them from [Chat-Scene](https://github.com/ZzZZCHS/Chat-Scene) and place them as follows:
  - Training JSONs (11 tasks) -> `../datasets/chat-scenepp/train/`
  - Validation JSONs (5 tasks) -> `../datasets/chat-scenepp/val/`
  - Official Chat-Scene++ evaluation auxiliary files (`scannet_val_attributes.pt`, `scanrefer_unique_multiple_lookup.json`, `scan2cap_val_corpus.json`) -> `../annotations/`

<details>
<summary>Expected asset layout (relative to the repository root)</summary>

```text
annotations/
  CLASP-CF/
    scannet_clasp_cf_feats.pt
    scannet_clasp_cf_videofeats.pt
    scannet_clasp_cf_train.pt
    scannet_clasp_cf_val.pt
  checkpoints/
    vicuna-7b-v1.5/
    ckpt_01_3446.pth
  # Required for joint training / Chat-Scene++ eval only (from Chat-Scene):
  scannet_val_attributes.pt
  scanrefer_unique_multiple_lookup.json
  scan2cap_val_corpus.json
datasets/
  esqa_pose_field/<task>/<task>_sqa_format_{train,val}_ego.json
  # Required for joint training / Chat-Scene++ eval only (from Chat-Scene):
  chat-scenepp/train/
  chat-scenepp/val/
model_weights/
  a2o/a2o_cf400_best108.pth
  a2o/whitening_pca3.pth
  agentrel3d_esqa_sft.pth
scene_encoder_weights/
```

</details>

## 3. SelfRel-a2o Pretraining and PCA Fitting

The released `model_weights/a2o/` directory already includes the pretrained encoder and its matching PCA transform. To train SelfRel-a2o from scratch using numeric poses from `datasets/esqa_pose_field/` and 400-query CF-CLASP scene centers:

```bash
# CPU preflight check
python -m tasks.pretrain_a2o --check-only

# Pretrain geometry encoder (120 epochs, batch size 512)
CUDA_VISIBLE_DEVICES=0 python -m tasks.pretrain_a2o --device cuda

# Fit rank-3 PCA on training poses only (runs on CPU by default)
python -m tasks.fit_a2o_whitening \
    --checkpoint outputs/a2o_pretrain/ckpt_best.pth
```

Loss weights for reconstruction, invariance, variance, mean, and covariance are `1`, `1`, `0.02`, `0.001`, and `0.001`, respectively. To use newly trained weights during downstream training, export `A2O_WEIGHTS` and `A2O_WHITENING` before running `train.sh`.

## 4. Joint Fine-Tuning

Run 3-epoch joint fine-tuning on ESQA + Chat-Scene++ across 4 GPUs (effective global batch size 128, peak learning rate `6.4e-4`):

```bash
# Verify all 22 training / 16 validation files and checksums
bash train.sh --check-only

# Launch 4-GPU DDP training
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh --run
```

## 5. ESQA Inference and Scoring

### Inference

Evaluate all 11 ESQA tasks on a single GPU using `../model_weights/agentrel3d_esqa_sft.pth` (override via `SFT_CHECKPOINT` or `eval_checkpoint`):

```bash
esqa_tags='action_consequence#object_size#passability#placement#reachability#relative_angle#relative_position#size_comparison#speed#understand_position#understand_rotation'
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
    tasks/train.py scripts/config_main.py \
    evaluate True gpu_num 1 eval_batch_size 1 \
    val_tag "$esqa_tags" output_dir outputs/eval_esqa
```

To evaluate a single task, set `val_tag` to that task name (e.g., `val_tag relative_angle`).

### Scoring

Score a directory of prediction JSON files (or a single prediction JSON via `--task`):

```bash
python scripts/evaluate_esqa.py outputs/eval_esqa > esqa_scores.json
```

Scores follow the paper protocol: accuracies are reported in percent, grouped metrics (`Perception`, `Metric`, `Action`) use equal task weights, tolerances are `7°` (angle), `0.1 m` (distance/size), `0.1 s` (speed), and `0.25` XY-circle IoU (`placement`).

---

For citation, acknowledgments, and license details, see the [root README](../README.md) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
