# Third-Party Notices

This repository incorporates or builds upon code, models, and datasets from the following projects. Please comply with their respective licenses and terms of use when using or redistributing derived code, features, or weights.

## Codebases

- **Chat-Scene / Chat-Scene++** ([ZzZZCHS/Chat-Scene](https://github.com/ZzZZCHS/Chat-Scene)) — MIT License (`Copyright (c) 2024 Chat-Scene`). Portions of `model/` (training loop, dataset wrappers, evaluation utilities, and base `Chat3D` architecture) are adapted from Chat-Scene.
- **Hugging Face Transformers** ([huggingface/transformers](https://github.com/huggingface/transformers)) — Apache License 2.0 (`Copyright 2018- The Hugging Face team`). `model/models/configuration_llama.py` and `model/models/modeling_llama.py` are derived from Transformers.
- **CompetitorFormer** ([DuanchuWang/CompetitorFormer](https://github.com/DuanchuWang/CompetitorFormer)) — Used externally as the 3D instance segmentation backbone for `cf_clasp_pretrain/` (not vendored in this repository).
- **Grounded 3D-LLM / CLASP** ([InternRobotics/Grounded_3D-LLM](https://github.com/InternRobotics/Grounded_3D-LLM)) — Language-grounded 3D feature pretraining design referenced by `cf_clasp_pretrain/`.
- **DINOv2** ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)) — Apache License 2.0. Used for mask-pooled 2D visual feature extraction.

## Pretrained Models and Datasets

- **Vicuna-7B-v1.5** ([lmsys/vicuna-7b-v1.5](https://huggingface.co/lmsys/vicuna-7b-v1.5)) — Subject to the Llama 2 Community License Agreement and Vicuna terms of use. Not redistributed in this repository.
- **ScanNet** ([ScanNet/ScanNet](https://github.com/ScanNet/ScanNet)) — Subject to the ScanNet Terms of Use (non-commercial research and educational use). Raw ScanNet scans are not redistributed.
- **Robot@Home2** ([goyoambrosio/RobotAtHome2](https://github.com/goyoambrosio/RobotAtHome2)) — Used as the underlying scene source for REAL-500.
- **3D Language Benchmarks** — ScanRefer, ReferIt3D / Nr3D, Scan2Cap, ScanQA, SQA3D, and Multi3DRefer follow their respective dataset licenses and terms of use.
