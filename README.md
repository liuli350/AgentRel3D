<div align="center">

# AgentRel3D

### Beyond Scene Geometry: Benchmarking and Enhancing Embodied Metric Reasoning

Zhijie Lin<sup>*</sup>, Shimao Chen<sup>*</sup>, Duanchu Wang, Di Wang<sup>&dagger;</sup>

Xi'an Jiaotong University

<sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding author

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Datasets%20%26%20Weights-yellow)](https://huggingface.co/datasets/LinZijun123/AgentRel3D)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9](https://img.shields.io/badge/Python-3.9-green.svg)](https://www.python.org/)
[![PyTorch 2.2.1](https://img.shields.io/badge/PyTorch-2.2.1-ee4c2c.svg)](https://pytorch.org/)

</div>

---

## Overview

Understanding a 3D scene alone does not tell an embodied agent what it can safely do. Such judgments require interpreting geometric quantities relative to the agent's pose and, where relevant, its physical attributes. Existing evaluations cover quantitative scene geometry and qualitative relations from a given pose, leaving quantitative judgments grounded in the agent's configuration insufficiently examined. We introduce Embodied Situated Question Answering (ESQA), a benchmark of 170,251 questions in ScanNet scenes, with eleven tasks spanning situated perception, metric reasoning, and action-oriented geometric assessment. Each question specifies a numerical agent pose and, where needed, physical attributes, so that judgments depend on the agent's configuration as well as the scene. To support this reasoning, we address the separation between object-level visual features and the agent's pose, which is typically supplied as text for subsequent language-model reasoning. We propose SelfRel-a2o, which learns agent–object geometric representations through self-supervised consistency under joint scene–agent transformations and pose-conditioned reconstruction, then uses them for query-wise modulation of the corresponding visual features. On ESQA, our model improves pose-dependent measurement and action judgments, reaching relative-angle and relative-position threshold accuracies of 39.93% and 52.10%, 23.53 and 25.34 percentage points above the respective strongest competitors. SelfRel-a2o also consistently improves multiple object-level backbones on established situated question answering benchmarks and retains its benefits on robot-captured scenes without target-domain fine-tuning.

---

## Repository Structure

| Directory | Description | Documentation |
| --- | --- | --- |
| [`model/`](model/) | SelfRel-a2o pretraining, downstream fine-tuning, ESQA inference & scoring | [model/README.md](model/README.md) |
| [`cf_clasp_pretrain/`](cf_clasp_pretrain/) | CF-CLASP 400-query 3D scene encoder training and 3D/2D feature extraction | [cf_clasp_pretrain/README.md](cf_clasp_pretrain/README.md) |
| [`dataset_generation/`](dataset_generation/) | ESQA (ScanNet) and REAL-500 (Robot@Home2) QA generation & postprocessing | [dataset_generation/README.md](dataset_generation/README.md) |

---

## Quick Start

### 1. Environment Setup

```bash
conda create -n agentrel3d python=3.9 -y
conda activate agentrel3d
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r model/requirements.txt
pip install flash-attn==2.5.6 --no-build-isolation
pip install -U huggingface_hub
```

> Java (`default-jre`) is required only if running captioning metrics (`METEOR`/`CIDEr`) on Chat-Scene++ tasks.

### 2. Download Assets

Download the datasets, cached ScanNet features, and checkpoints from [LinZijun123/AgentRel3D](https://huggingface.co/datasets/LinZijun123/AgentRel3D) and [lmsys/vicuna-7b-v1.5](https://huggingface.co/lmsys/vicuna-7b-v1.5) from the repository root:

```bash
# Use `huggingface-cli download` on older huggingface_hub versions
hf download LinZijun123/AgentRel3D --repo-type dataset --local-dir . \
    --include "annotations/*" --include "datasets/*" \
    --include "model_weights/*" --include "scene_encoder_weights/*"

hf download lmsys/vicuna-7b-v1.5 --local-dir annotations/checkpoints/vicuna-7b-v1.5
```

If you store assets outside the repository root, set `export AGENTREL3D_ASSET_ROOT=/abs/path/to/assets`. For full joint fine-tuning (not required for ESQA evaluation), also download the Chat-Scene++ annotations from [Chat-Scene](https://github.com/ZzZZCHS/Chat-Scene); see [`model/README.md`](model/README.md).

### 3. Evaluate AgentRel3D on ESQA

```bash
cd model

# Verify evaluation files and checksums on CPU
python check_resource_paths_cpu.py --eval-only

# Run inference across all 11 ESQA tasks on 1 GPU
esqa_tags='action_consequence#object_size#passability#placement#reachability#relative_angle#relative_position#size_comparison#speed#understand_position#understand_rotation'
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
    tasks/train.py scripts/config_main.py \
    evaluate True gpu_num 1 eval_batch_size 1 \
    val_tag "$esqa_tags" output_dir outputs/eval_esqa

# Compute per-task and grouped metrics
python scripts/evaluate_esqa.py outputs/eval_esqa > esqa_scores.json
```

### 4. Training, Feature Extraction, and Dataset Generation

- **SelfRel-a2o pretraining & joint fine-tuning**: See [`model/README.md`](model/README.md).
- **CF-CLASP 3D/2D feature extraction from ScanNet**: See [`cf_clasp_pretrain/README.md`](cf_clasp_pretrain/README.md).
- **ESQA & REAL-500 dataset generation**: See [`dataset_generation/README.md`](dataset_generation/README.md).

---

## Citation

If you find this repository or the ESQA / REAL-500 benchmarks useful in your research, please cite:

```bibtex
@misc{lin2026beyond,
  title  = {Beyond Scene Geometry: Benchmarking and Enhancing Embodied Metric Reasoning},
  author = {Lin, Zhijie and Chen, Shimao and Wang, Duanchu and Wang, Di},
  year   = {2026},
  url    = {https://github.com/liuli350/AgentRel3D}
}
```

---

## Acknowledgments

This project builds on several open-source codebases, models, and datasets. We thank the authors and maintainers of:

- **3D Vision-Language Models**: [Chat-Scene / Chat-Scene++](https://github.com/ZzZZCHS/Chat-Scene), [Grounded 3D-LLM](https://github.com/InternRobotics/Grounded_3D-LLM)
- **3D & 2D Encoders**: [CompetitorFormer](https://github.com/DuanchuWang/CompetitorFormer), [DINOv2](https://github.com/facebookresearch/dinov2)
- **Language Models & Libraries**: [Llama 2](https://arxiv.org/abs/2307.09288), [Vicuna](https://huggingface.co/lmsys/vicuna-7b-v1.5), [Transformers](https://github.com/huggingface/transformers)
- **3D Datasets**: [ScanNet](https://github.com/ScanNet/ScanNet), [Robot@Home2](https://github.com/goyoambrosio/RobotAtHome2), [ScanRefer](https://github.com/daveredrum/ScanRefer), [ReferIt3D](https://github.com/referit3d/referit3d), [Scan2Cap](https://github.com/daveredrum/Scan2Cap), [ScanQA](https://github.com/ATR-DBI/ScanQA), [SQA3D](https://github.com/SilongYong/SQA3D), [Multi3DRefer](https://github.com/3dlg-hcvc/M3DRef-CLIP)

## License

Original code in this repository is released under the [MIT License](LICENSE). Third-party components, pretrained backbones, and source datasets remain subject to their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
