import json
from pathlib import Path
import argparse


def extract_scene_id_from_filename(filename, dataset_type):
    stem = filename.replace("_questions_with_answers", "")

    if f"_{dataset_type}" in stem:
        scene_id = stem.split(f"_{dataset_type}")[0]
    else:
        parts = stem.rsplit("_", 1)
        scene_id = parts[0] if len(parts) > 1 else stem

    return scene_id


def convert_to_sqa(input_file, output_samples, scene_id, dataset_type, qid_counter):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for idx, item in enumerate(data):
        pos = item["situation"]["pos"]
        rot = item["situation"]["rot"]
        yaw = rot["yaw"]
        pitch = rot.get("pitch", 0.0)

        qid = f"{dataset_type}_{scene_id}_{qid_counter[dataset_type]:06d}"
        qid_counter[dataset_type] += 1

        pos_str = f"({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})"

        prompt = (
            f"The agent floor position is {pos_str}. "
            f"The agent yaw is {yaw} degrees, and the agent pitch is {pitch} degrees. "
        )

        if "agent_profile" in item:
            profile = item["agent_profile"]
            prompt += "The agent profile is as follows: "
            profile_parts = []
            for key, value in profile.items():
                profile_parts.append(f"{key}={value}")
            prompt += ", ".join(profile_parts) + ". "

        question = item.get("question", "")
        if isinstance(question, list):
            question = " ".join(question)
        prompt += question

        caption = item.get("answer", "")

        sqa_sample = {
            "scene_id": scene_id,
            "obj_id": 0,
            "pred_id": 0,
            "qid": qid,
            "type_info": 0,
            "prompt": prompt,
            "caption": caption
        }

        output_samples.append(sqa_sample)


def process_dataset(dataset_type, input_base_dir, output_dir, all_samples):
    input_dir = input_base_dir / dataset_type

    if not input_dir.exists():
        print(f"Skipping {dataset_type}: directory not found")
        return 0

    json_files = sorted(input_dir.glob("*.json"))

    if not json_files:
        print(f"Skipping {dataset_type}: no JSON files found")
        return 0

    print(f"\nProcessing {dataset_type}: found {len(json_files)} files")

    dataset_samples = []
    qid_counter = {dataset_type: 0}

    for json_file in json_files:
        scene_id = extract_scene_id_from_filename(json_file.stem, dataset_type)

        try:
            convert_to_sqa(json_file, dataset_samples, scene_id, dataset_type, qid_counter)
        except Exception as e:
            print(f"    Error: {e}")
            continue

    if dataset_samples:
        all_samples[dataset_type] = dataset_samples

        output_file = output_dir / f"{dataset_type}_sqa_format.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(dataset_samples, f, ensure_ascii=False, indent=2)

        print(f"  Converted {len(dataset_samples)} samples -> {output_file.name}")

    return len(dataset_samples)


def main():
    parser = argparse.ArgumentParser(description="Convert dataset to SQA format")
    parser.add_argument("--input-dir", type=Path,
                        help="Base input directory containing dataset subdirectories")
    parser.add_argument("--output-dir", type=Path,
                        help="Output directory for SQA format files")
    parser.add_argument("--datasets", nargs="+",
                        help="Specific datasets to process (default: all)")

    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.datasets:
        dataset_types = args.datasets
    else:
        dataset_types = [d.name for d in input_dir.iterdir() if d.is_dir()]

    print(f"Found {len(dataset_types)} dataset types: {', '.join(dataset_types)}")

    all_samples = {}
    total_samples = 0

    for dataset_type in sorted(dataset_types):
        count = process_dataset(dataset_type, input_dir, output_dir, all_samples)
        total_samples += count

    if all_samples:
        combined_output = output_dir / "all_datasets_sqa_format.json"
        combined_list = []
        for dataset_type in sorted(all_samples.keys()):
            combined_list.extend(all_samples[dataset_type])

        with open(combined_output, 'w', encoding='utf-8') as f:
            json.dump(combined_list, f, ensure_ascii=False, indent=2)

        print(f"Total: {total_samples} samples across {len(all_samples)} dataset types")
        print(f"Combined output: {combined_output}")
        print(f"Individual outputs in: {output_dir}")
    else:
        print("\nNo samples were converted.")


if __name__ == "__main__":
    main()
