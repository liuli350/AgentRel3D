from __future__ import annotations

import argparse
import collections
import json
import random
import numpy as np
from pathlib import Path
from typing import Any

from utils import valid_position, samples_without_answers, load_bboxes_for_scene

UNIQUE_OBJECTS = True


def load_bboxes(path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {path}")
    return data


def yaw_pitch_rotation(yaw_deg, pitch_deg=0.0, decimals=2):
    return {
        "yaw": round(float(yaw_deg), decimals),
        "pitch": round(float(pitch_deg), decimals),
    }


def object_classes_for_questions(bboxes, unique_objects):
    filter = ["wall", "floor"]
    class_counts = collections.Counter(box["class"] for box in bboxes if str(box.get("class", "")).strip().lower() not in filter)
    if unique_objects:
        return sorted(cls for cls, count in class_counts.items() if count == 1)
    return sorted(class_counts)


def generate_questions(scene_id, bboxes, count, seed, unique_objects, decimals, use_grounding=False):
    rng = random.Random(seed)

    samples = []
    attempts = 0
    max_attempts = count * 10

    while len(samples) < count and attempts < max_attempts:
        attempts += 1

        pos = valid_position(scene_id)
        if pos is None:
            continue

        objects_within_1m = []
        for box in bboxes:
            bbox_center = np.array(box["bbox_center"])
            distance = np.linalg.norm(bbox_center - np.array(pos))
            if distance <= 1.0:
                objects_within_1m.append(box)

        if len(objects_within_1m) < 2:
            continue

        question_type = rng.choice(["highest", "largest_base_area"])

        if question_type == "highest":
            sorted_by_height = sorted(objects_within_1m, key=lambda b: b.get("bbox_length", [0, 0, 0])[2], reverse=True)
            target_box = sorted_by_height[0]
            second_box = sorted_by_height[1]

            max_height = float(target_box.get("bbox_length", [0, 0, 0])[2])
            second_height = float(second_box.get("bbox_length", [0, 0, 0])[2])

            if max_height == 0 or (max_height - second_height) / max_height <= 0.2:
                continue

            height = round(max_height, decimals)

            question = "What is the tallest object within 1-meter XY-plane distance?"

            yaw_deg = round(rng.uniform(0, 360), decimals)
            pitch_deg = round(0.0, decimals)
            rot = yaw_pitch_rotation(yaw_deg, pitch_deg=pitch_deg, decimals=decimals)

            pos = tuple(round(v, decimals) for v in pos)
            target_bbox_center = tuple(round(v, decimals) for v in target_box["bbox_center"])

            base_answer = f"<grounding>The target is \"{target_box.get('class')}\", with bbox center {target_bbox_center}.</grounding> " if use_grounding else f"<grounding>The target is \"{target_box.get('class')}\".</grounding> "

            answer = base_answer + (
                f"<reasoning>Within 1 meter, there are {len(objects_within_1m)} objects. "
                f"The tallest object is the {target_box.get('class')} at {target_bbox_center}, "
                f"with a height of {height} m.</reasoning> "
                f"<answer>The {target_box.get('class')}, with a height of {height} m.</answer>"
            )

            reason_data = {
                "height": height,
                "question_type": "highest",
                "object_id": target_box.get("object_id"),
                "object_class": target_box.get("class"),
                "objects_count": len(objects_within_1m),
            }

        else:
            sorted_by_area = sorted(objects_within_1m, key=lambda b: b.get("bbox_length", [0, 0, 0])[0] * b.get("bbox_length", [0, 0, 0])[1], reverse=True)
            target_box = sorted_by_area[0]
            second_box = sorted_by_area[1]

            max_area = float(target_box.get("bbox_length", [0, 0, 0])[0] * target_box.get("bbox_length", [0, 0, 0])[1])
            second_area = float(second_box.get("bbox_length", [0, 0, 0])[0] * second_box.get("bbox_length", [0, 0, 0])[1])

            if max_area == 0 or (max_area - second_area) / max_area <= 0.2:
                continue

            length = round(float(target_box.get("bbox_length", [0, 0, 0])[0]), decimals)
            width = round(float(target_box.get("bbox_length", [0, 0, 0])[1]), decimals)
            base_area = round(length * width, decimals)

            question = "What is the object with the largest base area within 1 meter?"

            yaw_deg = round(rng.uniform(0, 360), decimals)
            pitch_deg = round(0.0, decimals)
            rot = yaw_pitch_rotation(yaw_deg, pitch_deg=pitch_deg, decimals=decimals)

            pos = tuple(round(v, decimals) for v in pos)
            target_bbox_center = tuple(round(v, decimals) for v in target_box["bbox_center"])

            base_answer = f"<grounding>The target is \"{target_box.get('class')}\", with bbox center {target_bbox_center}.</grounding> " if use_grounding else f"<grounding>The target is \"{target_box.get('class')}\".</grounding> "

            answer = base_answer + (
                f"<reasoning>Within 1 meter, there are {len(objects_within_1m)} objects. "
                f"The object with the largest base area is the {target_box.get('class')} at {target_bbox_center}, "
                f"with dimensions {length} × {width} and base area of {base_area} square meters.</reasoning> "
                f"<answer>The {target_box.get('class')}, with dimensions {length} × {width} meters and a base area of {base_area} square meters.</answer>"
            )

            reason_data = {
                "length": length,
                "width": width,
                "base_area": base_area,
                "question_type": "largest_base_area",
                "object_id": target_box.get("object_id"),
                "object_class": target_box.get("class"),
                "objects_count": len(objects_within_1m),
            }

        samples.append({
            "scene_id": scene_id,
            "question": question,
            "situation": {
                "pos": pos,
                "rot": rot,
            },
            "answer": answer,
            "reason": reason_data,
        })

    if len(samples) == 0:
        raise RuntimeError(f"Only generated 0 / {count} samples after {attempts} attempts")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-id", default="scene0000_00")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decimals", type=int, default=2)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--answer-out", type=Path)
    parser.add_argument("--use-grounding", type=bool, default=True)

    args = parser.parse_args()

    out_path = args.out
    answer_out = args.answer_out
    bboxes = load_bboxes_for_scene(args.scene_id)
    dropout = ["wall", "floor", "ceiling", "object", "item"]
    filtered_bboxes = []
    for bbox in bboxes:
        if bbox["class"] not in dropout:
            filtered_bboxes.append(bbox)
    
    if not filtered_bboxes:
        raise ValueError("No bboxes found")
    
    samples = generate_questions(args.scene_id, filtered_bboxes, args.count, args.seed, UNIQUE_OBJECTS, args.decimals, args.use_grounding)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    answer_out.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(samples_without_answers(samples), ensure_ascii=False, indent=2), encoding="utf-8")
    answer_out.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(samples)} questions to {out_path}")
    print(f"Wrote {len(samples)} answered questions to {answer_out}")


if __name__ == "__main__":
    main()
