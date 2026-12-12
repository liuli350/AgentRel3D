from __future__ import annotations

import argparse
import collections
import json
import math
import random
import itertools
from pathlib import Path

from utils import valid_position_nearby_object, look_at_yaw_pitch, samples_without_answers, load_bboxes_for_scene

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
    object_classes = object_classes_for_questions(bboxes, unique_objects)

    if not object_classes:
        raise ValueError("No usable object classes found")

    boxes_by_class = collections.defaultdict(list)
    for box in bboxes:
        boxes_by_class[box["class"]].append(box)

    shuffled_classes = object_classes.copy()
    rng.shuffle(shuffled_classes)
    class_cycle = itertools.cycle(shuffled_classes)
    
    samples = []
    attempts = 0
    max_attempts = len(object_classes) * 3

    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        object_class = next(class_cycle)
        target_box = rng.choice(boxes_by_class[object_class])
        pos = valid_position_nearby_object(scene_id, target_box["object_id"])
        if pos is None:
            continue
        yaw_rad, _ = look_at_yaw_pitch(pos, target_box["bbox_center"])

        question_type = rng.choice(["length_width", "height"])

        if question_type == "length_width":
            if unique_objects:
                question = f"What are the length and width of the {object_class}?"
            else:
                question = f"What are the length and width of the nearest {object_class}?"
        else:
            if unique_objects:
                question = f"What is the height of the {object_class}?"
            else:
                question = f"What is the height of the nearest {object_class}?"

        bbox_extent = target_box.get("bbox_length", [0, 0, 0])
        length = round(float(bbox_extent[0]), decimals)
        width = round(float(bbox_extent[1]), decimals)
        height = round(float(bbox_extent[2]), decimals)

        pos = tuple(round(v, decimals) for v in pos)
        target_bbox_center = tuple(round(v, decimals) for v in target_box["bbox_center"])
        yaw_deg = round(math.degrees(yaw_rad), decimals)
        rot = yaw_pitch_rotation(yaw_deg, pitch_deg=0.0, decimals=decimals)

        base_answer = f"<grounding>The target is \"{target_box.get('class')}\", with bbox center {target_bbox_center}.</grounding> " if use_grounding else f"<grounding>The target is \"{target_box.get('class')}\".</grounding> "

        if question_type == "length_width":
            answer = base_answer + (
                f"<reasoning>The {target_box.get('class')} is located at {target_bbox_center}, "
                f"with a length and width of {length} and {width}.</reasoning> "
                f"<answer>{length} m × {width} m</answer>"
            )
            reason_data = {
                "length": length,
                "width": width,
                "question_type": "length_width",
                "object_id": target_box.get("object_id"),
                "object_class": target_box.get("class"),
            }
        else:
            answer = base_answer + (
                f"<reasoning>The {target_box.get('class')} is located at {target_bbox_center}, "
                f"with a height of {height}.</reasoning> "
                f"<answer>{height} m</answer>"
            )
            reason_data = {
                "height": height,
                "question_type": "height",
                "object_id": target_box.get("object_id"),
                "object_class": target_box.get("class"),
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
