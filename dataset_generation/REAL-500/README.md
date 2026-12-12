# REAL-500 Dataset Generation (Robot@Home2)

REAL-500 contains 500 evaluation QA pairs constructed from real-world robot-captured [Robot@Home2](https://github.com/goyoambrosio/RobotAtHome2) indoor scenes.

Run all commands below from `dataset_generation/` as the working directory (after installing `requirements.txt` from [`dataset_generation/README.md`](../README.md)).

## 1. Download Robot@Home2

Download and extract the following archives from the [Robot@Home2 Zenodo release](https://zenodo.org/records/7811795):

| Archive | Contents Used |
| --- | --- |
| `Robot@Home2_db.tgz` | SQLite database containing `rh_lblscene_bboxes` annotations |
| `Robot@Home2_files.tgz` | Per-scene point cloud files |

## 2. Prepare Scene Geometry

### Export bounding boxes from SQLite

Export the `rh_lblscene_bboxes` table from the extracted SQLite database to `REAL-500/rh_lblscene_bboxes.csv` (a pre-exported copy is also included under `REAL-500/rh_lblscene_bboxes.csv`):

```bash
sqlite3 -header -csv /path/to/rh.db "SELECT * FROM rh_lblscene_bboxes;" > REAL-500/rh_lblscene_bboxes.csv
```

Then configure `CSV_PATH` / `OUTPUT_DIR` in `REAL-500/generate_dataset_robothome2/prepocess/export_bbox_by_scene.py` and group bounding boxes by scene:

```bash
python REAL-500/generate_dataset_robothome2/prepocess/export_bbox_by_scene.py
```

### Align point clouds and bounding boxes to the floor plane

Set `BBOX_DIR` and `SCENE_DIR` in `REAL-500/generate_dataset_robothome2/prepocess/align_scenes_to_floor.py`, then run:

```bash
python REAL-500/generate_dataset_robothome2/prepocess/align_scenes_to_floor.py
```

## 3. Generate Candidate Questions and Answers

Configure the API variables in `REAL-500/generate_dataset_robothome2/generate_placement_questions.py` (as in [`ESQA/README.md`](../ESQA/README.md)) and set `SCORE = Path("REAL-500/score.txt")` in `REAL-500/generate_dataset_robothome2/run_all_qa_generation.py`. Then generate candidate QAs:

```bash
python REAL-500/generate_dataset_robothome2/run_all_qa_generation.py --root REAL-500
```

Because REAL-500 is an evaluation-only benchmark, skip `split_train_val.py` during postprocessing.

## 4. Manual Quality Review and Sampling

Candidate QAs undergo two rounds of manual screening (`step1` and `step2`) along four criteria:

- **Agent position**: verify the sampled agent location lies inside the valid scene bounds.
- **Scene evidence**: remove samples where the target object is missing or too incomplete to verify the answer.
- **Duplicate questions**: remove exact or near-duplicate QAs.
- **Bounding box accuracy**: remove samples where inaccurate source bounding boxes yield invalid answers.

Set the directory variables in the two postprocessing scripts under `REAL-500/generate_dataset_robothome2/postprocess/`:

| Script | Input Variable(s) | Output Variable |
| --- | --- | --- |
| `merge_steps.py` | `STEP1_DIR`, `STEP2_DIR` | `OUTPUT_DIR` (`step3`) |
| `sample_to_step4.py` | `STEP3_DIR` (`step3`) | `OUTPUT_DIR` (`step4`, final 500 samples) |

Run in order:

```bash
python REAL-500/generate_dataset_robothome2/postprocess/merge_steps.py
python REAL-500/generate_dataset_robothome2/postprocess/sample_to_step4.py
```
