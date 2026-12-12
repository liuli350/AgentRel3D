import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple

BASE_DIR = "" # TODO: Set the base directory for your JSON files, e.g., /path/to/datasets_rhqa/question_answers
OUTPUT_DIR = BASE_DIR # Default setting, which overwrites the original files.

def get_question_type(file_path):
    if file_path:
        parent_dir = file_path.parent.name
        return parent_dir

    return "unknown"


def create_dedup_key(item):
    scene_id = item.get("scene_id", "")
    question = item.get("question", "")

    situation = item.get("situation", {})
    pos = tuple(situation.get("pos", []))
    rot = situation.get("rot", {})
    yaw = rot.get("yaw", 0)
    pitch = rot.get("pitch", 0)

    key_str = f"{scene_id}|{question}|{pos}|{yaw}|{pitch}"

    return hashlib.md5(key_str.encode('utf-8')).hexdigest()


def deduplicate_items(items, file_path):
    seen_keys = set()
    deduplicated = []
    duplicate_counts = defaultdict(int)

    for item in items:
        key = create_dedup_key(item)
        question_type = get_question_type(file_path)

        if key not in seen_keys:
            seen_keys.add(key)
            deduplicated.append(item)
        else:
            duplicate_counts[question_type] += 1

    return deduplicated, dict(duplicate_counts)


def process_json_file(file_path, output_dir):
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        print(f"  Warning: Expected a list, got {type(data)}")
        return {"error": "invalid_format"}

    original_count = len(data)

    deduplicated, duplicate_counts = deduplicate_items(data, file_path)
    deduplicated_count = len(deduplicated)
    total_duplicates = original_count - deduplicated_count

    if output_dir:
        output_path = output_dir / file_path.name
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(deduplicated, f, ensure_ascii=False, indent=2)
    else:
        with file_path.open("w", encoding="utf-8") as f:
            json.dump(deduplicated, f, ensure_ascii=False, indent=2)


    return {
        "file": file_path.name,
        "original_count": original_count,
        "deduplicated_count": deduplicated_count,
        "total_duplicates": total_duplicates,
        "duplicate_counts_by_type": duplicate_counts
    }

def main():
    base_dir = Path(BASE_DIR)
    output_dir = Path(OUTPUT_DIR)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")
    else:
        print("Mode: Overwriting original files")

    json_files = list(base_dir.rglob("*.json"))

    if not json_files:
        print(f"No JSON files found in {base_dir}")
        return

    print(f"Found {len(json_files)} JSON files")

    all_stats = []
    for json_file in sorted(json_files):
        if output_dir:
            relative_path = json_file.relative_to(base_dir)
            current_output_dir = output_dir / relative_path.parent
            current_output_dir.mkdir(parents=True, exist_ok=True)
        else:
            current_output_dir = None

        stats = process_json_file(json_file, current_output_dir)
        all_stats.append(stats)

    total_original = sum(s["original_count"] for s in all_stats if "original_count" in s)
    total_deduplicated = sum(s["deduplicated_count"] for s in all_stats if "deduplicated_count" in s)
    total_removed = sum(s["total_duplicates"] for s in all_stats if "total_duplicates" in s)

    print(f"\nOverall:")
    print(f"  Total original questions: {total_original}")
    print(f"  Total after deduplication: {total_deduplicated}")
    print(f"  Total duplicates removed: {total_removed}")
    print(f"  Duplicate rate: {total_removed / total_original * 100:.2f}%" if total_original > 0 else "  Duplicate rate: 0%")

    print("\nDuplicates by question type (across all files):")
    all_type_counts = Counter()
    for stats in all_stats:
        if "duplicate_counts_by_type" in stats:
            for q_type, count in stats["duplicate_counts_by_type"].items():
                all_type_counts[q_type] += count

    if all_type_counts:
        for q_type, count in sorted(all_type_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {q_type}: {count}")
    else:
        print("  No duplicates found")

if __name__ == "__main__":
    main()
