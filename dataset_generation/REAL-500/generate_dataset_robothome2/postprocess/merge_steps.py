import json
import os
from pathlib import Path

STEP1_DIR = ""  # TODO: Specify the path to the step1 directory
STEP2_DIR = ""  # TODO: Specify the path to the step2 directory 
OUTPUT_DIR = ""  # TODO: Specify the path to the step3 directory

def merge_json_files(step1_dir, step2_dir, output_dir):
    step1_path = Path(step1_dir)
    step2_path = Path(step2_dir)
    output_path = Path(output_dir)

    output_path.mkdir(parents=True, exist_ok=True)

    subdirs = [d for d in step1_path.iterdir() if d.is_dir()]

    stats = {
        'total_files': 0,
        'merged_files': 0,
        'step1_only': 0,
        'step2_only': 0
    }

    for subdir in subdirs:
        subdir_name = subdir.name
        print(f"\nProcessing subdirectory: {subdir_name}")

        step1_subdir = step1_path / subdir_name
        step2_subdir = step2_path / subdir_name
        output_subdir = output_path / subdir_name

        output_subdir.mkdir(parents=True, exist_ok=True)

        step1_files = {f.name: f for f in step1_subdir.glob('*.json')}
        step2_files = {f.name: f for f in step2_subdir.glob('*.json')}

        all_filenames = set(step1_files.keys()) | set(step2_files.keys())

        for filename in sorted(all_filenames):
            stats['total_files'] += 1
            output_file = output_subdir / filename

            data1 = []
            data2 = []

            if filename in step1_files:
                with open(step1_files[filename], 'r', encoding='utf-8') as f:
                    data1 = json.load(f)

            if filename in step2_files:
                with open(step2_files[filename], 'r', encoding='utf-8') as f:
                    data2 = json.load(f)

            if filename in step1_files and filename in step2_files:
                stats['merged_files'] += 1
                status = f"[MERGED] ({len(data1)} + {len(data2)} = {len(data1 + data2)} items)"
            elif filename in step1_files:
                stats['step1_only'] += 1
                status = f"[STEP1] ({len(data1)} items)"
            else:
                stats['step2_only'] += 1
                status = f"[STEP2] ({len(data2)} items)"

            merged_data = data1 + data2

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(merged_data, f, indent=2, ensure_ascii=False)

            print(f"  {filename}: {status}")

if __name__ == "__main__":
    step1_dir = STEP1_DIR
    step2_dir = STEP2_DIR
    output_dir = OUTPUT_DIR

    print("Starting merge process...")
    print(f"Step1: {step1_dir}")
    print(f"Step2: {step2_dir}")
    print(f"Output: {output_dir}")

    merge_json_files(step1_dir, step2_dir, output_dir)

    print("\nMerge completed successfully!")
