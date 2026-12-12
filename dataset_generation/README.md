# Dataset Generation and Annotation

This directory contains the data generation and postprocessing pipelines for **ESQA** (ScanNet) and **REAL-500** (Robot@Home2).

> If you only need the released benchmarks for training or evaluation, download the ready-to-use JSON splits directly from [LinZijun123/AgentRel3D](https://huggingface.co/datasets/LinZijun123/AgentRel3D) (`datasets/esqa/`, `datasets/esqa_pose_field/`, and `datasets/real500/`).

## Setup

```bash
cd dataset_generation
conda create -n esqa python=3.9 -y
conda activate esqa
pip install -r requirements.txt
```

## Pipelines

- **ESQA (ScanNet, 170,251 QAs)**: see [`ESQA/README.md`](ESQA/README.md) (run commands from `dataset_generation/ESQA/`).
- **REAL-500 (Robot@Home2, 500 QAs)**: see [`REAL-500/README.md`](REAL-500/README.md) (run commands from `dataset_generation/`).
