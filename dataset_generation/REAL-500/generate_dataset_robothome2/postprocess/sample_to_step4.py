import json
import random
from pathlib import Path
from collections import defaultdict

STEP3_DIR = "" # TODO: Specify the path to the step3 directory
OUTPUT_DIR = "" # TODO: Specify the path to the step4 directory

def sample_qa_from_category(step3_dir, output_dir, category, target_count):
    step3_path = Path(step3_dir) / category
    output_path = Path(output_dir) / category

    output_path.mkdir(parents=True, exist_ok=True)

    all_qa_items = []
    file_mapping = {}

    json_files = list(step3_path.glob('*.json'))

    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    all_qa_items.append(item)
                    file_mapping[len(all_qa_items) - 1] = json_file.name

    original_count = len(all_qa_items)

    if original_count > target_count:
        random.seed(42)
        sampled_indices = random.sample(range(original_count), target_count)
        sampled_items = [all_qa_items[i] for i in sampled_indices]
        sampled_count = len(sampled_items)
    else:
        sampled_items = all_qa_items
        sampled_count = original_count

    scene_groups = defaultdict(list)
    for item in sampled_items:
        scene_id = item.get('scene_id', 'unknown')
        scene_groups[scene_id].append(item)

    files_written = 0
    for scene_id, items in scene_groups.items():
        output_file = output_path / f"{scene_id}_{category}_questions_with_answers.json"

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(items, f, indent=2, ensure_ascii=False)

        files_written += 1

    return original_count, sampled_count, files_written

def main():
    step3_dir = STEP3_DIR
    output_dir = OUTPUT_DIR

    sampling_plan = {
        'understand_position': 50,
        'understand_rotation': 50,
        'reachability': 50,
        'relative_position': 50,
        'speed': 50,
        'object_size': 50,
        'passability': 50,
        'relative_angle': 50,
        'size_comparison': 50,
        'action_consequence': 36,
        'placement': 14,
    }

    total_original = 0
    total_sampled = 0

    for category, target in sampling_plan.items():
        step3_path = Path(step3_dir) / category
        output_path = Path(output_dir) / category

        if not step3_path.exists():
            continue

        if target is None:
            output_path.mkdir(parents=True, exist_ok=True)
            json_files = list(step3_path.glob('*.json'))

            qa_count = 0
            for json_file in json_files:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    qa_count += len(data) if isinstance(data, list) else 0

                output_file = output_path / json_file.name
                with open(json_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(content)

            print(f"\n{category}:")
            print(f"  Original: {qa_count} Q&A")
            print(f"  Action: Copied all (no sampling)")
            print(f"  Files: {len(json_files)}")

            total_original += qa_count
            total_sampled += qa_count
        else:
            original, sampled, files = sample_qa_from_category(
                step3_dir, output_dir, category, target
            )

            print(f"\n{category}:")
            print(f"  Original: {original} Q&A")
            print(f"  Target: {target} Q&A")
            print(f"  Sampled: {sampled} Q&A")
            print(f"  Files written: {files}")

            total_original += original
            total_sampled += sampled

if __name__ == "__main__":
    main()
