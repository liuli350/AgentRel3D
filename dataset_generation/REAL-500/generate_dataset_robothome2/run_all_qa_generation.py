from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DATASET = "robothome2"
ROOT = Path(__file__).parent.parent
SCORE = Path("") # TODO: .\score.txt


# You can change count/seed here for each question type.
QUESTION_TYPES = {
    "understand_position": {"count": 10, "seed": 37},
    "understand_rotation": {"count": 10, "seed": 38},
    "object_size": {"count": 10, "seed": 39},
    "size_comparison": {"count":10, "seed": 40},
    "relative_position": {"count": 5, "seed": 41},
    "relative_angle": {"count": 5, "seed": 42},
    "reachability": {"count": 5, "seed": 43},
    "speed": {"count": 5, "seed": 44},
    "passability": {"count": 10, "seed": 45},
    "action_consequence": {"count": 5, "seed": 46},
    "placement": {"count": 5, "seed": 47},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scene-id", default=None, help="Only run one scene. If omitted, run all scene* folders.")
    parser.add_argument(
        "--types",
        default=None,
        help="Comma-separated question types. If omitted, run all types in QUESTION_TYPES.",
    )
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--decimals", type=int, default=2, help="Number of decimal places for positions, rotations, and answers")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def scene_ids(scans_dir: Path, one_scene_id: str | None) -> list[str]:
    if one_scene_id:
        aligned_files = list(scans_dir.rglob(f"{one_scene_id}_aligned.txt"))
        if not aligned_files:
            raise FileNotFoundError(
                f"Cannot find {one_scene_id}_aligned.txt under {scans_dir}"
            )
        return [one_scene_id]

    aligned_files = scans_dir.rglob("*_aligned.txt")
    scenes = set()
    for file_path in aligned_files:
        scene_id = file_path.stem.removesuffix("_aligned")
        scenes.add(scene_id)
    
    if SCORE.exists():
        valid_scenes = set()
        with open(SCORE, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    scene_id = parts[0]
                    try:
                        score1 = int(parts[1])
                        score2 = int(parts[2])
                        if score1 + score2 >= 3:
                            valid_scenes.add(scene_id)
                    except ValueError:
                        continue
        scenes = scenes.intersection(valid_scenes)
    else:
        print(f"Warning: score file not found at {SCORE}, skipping score filter")

    if not scenes:
        raise RuntimeError(f"No *_aligned.txt files found in {scans_dir}")
    return sorted(scenes)


def selected_types(type_text: str | None) -> list[str]:
    if not type_text:
        return list(QUESTION_TYPES.keys())

    result = [item.strip() for item in type_text.split(",") if item.strip()]
    unknown = [item for item in result if item not in QUESTION_TYPES]
    if unknown:
        raise ValueError(f"Unknown question types: {unknown}")
    return result


def command_for(
    python_exe: str,
    script_dir: Path,
    out_root: Path,
    scene_id: str,
    question_type: str,
    decimals: int = 2,
) -> tuple[list[str], Path, Path]:
    config = QUESTION_TYPES[question_type]
    script_path = script_dir / f"generate_{question_type}_questions.py"
    question_out = out_root / "questions" / question_type / f"{scene_id}_{question_type}_questions.json"
    answer_out = (
        out_root
        / "question_answers"
        / question_type
        / f"{scene_id}_{question_type}_questions_with_answers.json"
    )
    command = [
        python_exe,
        str(script_path),
        "--scene-id",
        scene_id,
        "--count",
        str(config["count"]),
        "--seed",
        str(config["seed"]),
        "--decimals",
        str(decimals),
        "--out",
        str(question_out),
        "--answer-out",
        str(answer_out),
    ]
    return command, question_out, answer_out


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    scans_dir = root / "scene"
    script_dir = root / "generate_dataset_robothome2"
    out_root = root / "datasets_rhqa"

    if not scans_dir.is_dir():
        raise FileNotFoundError(f"Cannot find scans dir: {scans_dir}")
    if not script_dir.is_dir():
        raise FileNotFoundError(f"Cannot find script dir: {script_dir}")

    scenes = scene_ids(scans_dir, args.scene_id)
    qtypes = selected_types(args.types)

    env = os.environ.copy()

    failed: list[str] = []
    total = 0

    started = False
    if args.start is None:
        started = True
    
    for scene_id in scenes:
        if not started and scene_id != args.start:
            continue
        else:
            started = True
        for question_type in qtypes:
            total += 1
            command, question_out, answer_out = command_for(
                sys.executable,
                script_dir,
                out_root,
                scene_id,
                question_type,
                decimals=args.decimals,
            )

            if args.skip_existing and question_out.is_file() and answer_out.is_file():
                print(f"[skip] {scene_id} {question_type}")
                continue

            question_out.parent.mkdir(parents=True, exist_ok=True)
            answer_out.parent.mkdir(parents=True, exist_ok=True)

            print(f"[run] {scene_id} {question_type}")
            print(" ".join(command))
            if args.dry_run:
                continue

            result = subprocess.run(command, env=env)
            if result.returncode != 0:
                failed.append(f"{scene_id}\t{question_type}\treturncode={result.returncode}")
                print(f"[failed] {scene_id} {question_type}")
            else:
                print(f"[done] {scene_id} {question_type}")

    failed_file = out_root / "failed_qa_generation.txt"
    failed_file.parent.mkdir(parents=True, exist_ok=True)
    failed_file.write_text("\n".join(failed) + ("\n" if failed else ""), encoding="utf-8")

    print(f"[summary] tasks={total}, failed={len(failed)}")
    if failed:
        print(f"[failed file] {failed_file}")
        sys.exit(1)


if __name__ == "__main__":
    main()
