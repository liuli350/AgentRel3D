# ESQA Dataset Generation (ScanNet)

Run all commands below from `dataset_generation/ESQA/` as the working directory.

## 1. Environment Setup

If you have not already created the `esqa` environment from [`dataset_generation/README.md`](../README.md):

```bash
conda create -n esqa python=3.9 -y
conda activate esqa
pip install -r ../requirements.txt
```

## 2. Prepare ScanNet Scene Data

Obtain the official ScanNet download script by following the [ScanNet access instructions](https://github.com/ScanNet/ScanNet#scannet-data), then download the required scene files:

```bash
python download-scannet.py -o ./scannet --type _vh_clean_2.ply
python download-scannet.py -o ./scannet --type _vh_clean_2.labels.ply
python download-scannet.py -o ./scannet --type _vh_clean_2.0.010000.segs.json
python download-scannet.py -o ./scannet --type .aggregation.json
python download-scannet.py -o ./scannet --type .txt
```

Place the per-scene directories from `scannet/scans/` under `datasets/scenedata/scannet/`:

```text
datasets/
├── scenedata/
│   └── scannet/
│       ├── scene0000_00/
│       │   ├── scene0000_00.txt
│       │   ├── scene0000_00_vh_clean_2.ply
│       │   ├── scene0000_00_vh_clean_2.labels.ply
│       │   ├── scene0000_00_vh_clean_2.0.010000.segs.json
│       │   └── scene0000_00.aggregation.json
│       ├── scene0000_01/
│       └── val_scene_ids.txt
└── list_cache.json
```

## 3. Align Point Clouds and Compute Bounding Boxes

Align each ScanNet point cloud using its axis-alignment matrix, then compute aligned 3D object bounding boxes:

```bash
python generate_dataset/prepocess/align_scannet_pointcloud.py datasets/scenedata/scannet
python generate_dataset/prepocess/build_scannet_aligned_bboxes.py datasets/scenedata/scannet
```

## 4. Generate Questions and Answers

For the `placement` task, configure the OpenAI-compatible API endpoint in `generate_dataset/generate_placement_questions.py`:

```python
BASEURL = "<API base URL>"
MODEL_NAME = "<model name>"
APIKEY = "<API key>"
```

Run QA generation across all 11 task categories (use `--scene-id`, `--types`, or `--skip-existing` for partial runs):

```bash
python generate_dataset/run_all_qa_generation.py --root .
```

## 5. Postprocess and Split

Set the directory path constants at the top of the corresponding scripts under `generate_dataset/postprocess/`:

| Script | Variable | Example Path (relative to `dataset_generation/ESQA/`) | Description |
| --- | --- | --- | --- |
| `deduplicate_questions.py` | `BASE_DIR` | `./datasets/question_answers` | Raw per-scene QA JSONs produced in Step 4 |
| `filter.py` | `DATA_DIR` | `./datasets/SQAFormat` | Converted SQA-format JSON directory |
| `split_train_val.py` | `SQA_PATH` | `./datasets/SQAFormat` | Converted SQA-format JSON directory |
| `split_train_val.py` | `SPLIT_TXT_PATH` | `./datasets/scenedata/scannet/val_scene_ids.txt` | Official ScanNet validation scene list |
| `woCoT.py` | `INPUT_DIR` | `./datasets/SQAFormat` | SQA-format directory for CoT removal |

### Deduplicate and convert to SQA format

`deduplicate_questions.py` updates `datasets/question_answers/` in place, after which `convert_to_sqa_format.py` exports SQA-format files:

```bash
python generate_dataset/postprocess/deduplicate_questions.py
python generate_dataset/postprocess/convert_to_sqa_format.py \
    --input-dir ./datasets/question_answers \
    --output-dir ./datasets/SQAFormat
```

### Filter and split into train / val

```bash
python generate_dataset/postprocess/filter.py
python generate_dataset/postprocess/split_train_val.py
```

### Remove chain-of-thought traces (optional)

Writes CoT-free files to `datasets/SQAFormat_woCoT/`:

```bash
python generate_dataset/postprocess/woCoT.py
```
