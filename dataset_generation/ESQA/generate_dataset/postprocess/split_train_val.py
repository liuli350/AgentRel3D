import json
import argparse
from pathlib import Path

DATASET_TYPE = ["action_consequence", "object_size", "passability", "placement", "reachability", "relative_angle", "relative_position", "size_comparison", "speed", "understand_position", "understand_rotation", "all_datasets"]
SQA_PATH = "" # TODO e.g. "/path/to/datasets/SQAFormat"
SPLIT_TXT_PATH = "" # TODO e.g. "/path/to/datasets/val_scene_ids.txt"

def split_train_val(dataset_type):
    if dataset_type == "ALL":
        for type in DATASET_TYPE:
            print(type)
            split_train_val(type)
        return
    
    sqa_json = Path(SQA_PATH + f"/{dataset_type}_sqa_format.json")
    val_scene_ids_txt = Path(SPLIT_TXT_PATH)

    output_dir = Path(SQA_PATH)
    train_output = output_dir / f"{dataset_type}_sqa_format_train.json"
    val_output = output_dir / f"{dataset_type}_sqa_format_val.json"

    with open(val_scene_ids_txt, 'r', encoding='utf-8') as f:
        val_scene_ids = set(line.strip() for line in f if line.strip())

    print(f"Loaded {len(val_scene_ids)} val scene_ids")

    with open(sqa_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} total samples")

    train_samples = []
    val_samples = []

    for item in data:
        scene_id = item["scene_id"]
        if scene_id in val_scene_ids:
            val_item = item.copy()
            if "caption" in val_item:
                val_item["ref_captions"] = [val_item.pop("caption")]
            val_samples.append(val_item)
        else:
            train_samples.append(item)

    with open(train_output, 'w', encoding='utf-8') as f:
        json.dump(train_samples, f, ensure_ascii=False, indent=2)

    with open(val_output, 'w', encoding='utf-8') as f:
        json.dump(val_samples, f, ensure_ascii=False, indent=2)

    print(f"\nSplit complete:")
    print(f"  Train: {len(train_samples)} samples -> {train_output}")
    print(f"  Val:   {len(val_samples)} samples -> {val_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_type", type=str, default="ALL")
    args = parser.parse_args()

    split_train_val(args.dataset_type)
