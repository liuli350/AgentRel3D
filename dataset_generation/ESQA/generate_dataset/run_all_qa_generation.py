from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DATASET = "scannet"
ROOT = Path(__file__).parent.parent

# You can change count/seed here for each question type.
QUESTION_TYPES = {
    "understand_position": {"count": 20, "seed": 37},
    "understand_rotation": {"count": 20, "seed": 38},
    "object_size": {"count": 20, "seed": 39},
    "size_comparison": {"count":20, "seed": 40},
    "relative_position": {"count": 10, "seed": 41},
    "relative_angle": {"count": 10, "seed": 42},
    "reachability": {"count": 10, "seed": 43},
    "speed": {"count": 10, "seed": 44},
    "passability": {"count": 20, "seed": 45},
    "action_consequence": {"count": 10, "seed": 46},
    "placement": {"count": 10, "seed": 47},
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
        scene_dir = scans_dir / one_scene_id
        if not scene_dir.is_dir():
            raise FileNotFoundError(f"Cannot find scene directory: {scene_dir}")
        return [one_scene_id]

    scenes = sorted(path.name for path in scans_dir.iterdir() if path.is_dir())
    if not scenes:
        raise RuntimeError(f"No scene folders found in {scans_dir}")
    return scenes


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
    scans_dir = root / "datasets" / "scenedata" / DATASET
    script_dir = root / "generate_dataset"
    out_root = root / "datasets"

    if not scans_dir.is_dir():
        raise FileNotFoundError(f"Cannot find scans dir: {scans_dir}")
    if not script_dir.is_dir():
        raise FileNotFoundError(f"Cannot find script dir: {script_dir}")

    scenes = scene_ids(scans_dir, args.scene_id)
    qtypes = selected_types(args.types)

    env = os.environ.copy()
    env["SCANNET_DATA_DIR"] = str(scans_dir)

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
