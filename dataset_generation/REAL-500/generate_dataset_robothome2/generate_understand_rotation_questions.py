from __future__ import annotations

import argparse
import collections
import json
import math
import random
import numpy as np
from pathlib import Path

from utils import valid_position, samples_without_answers, load_bboxes_for_scene

UNIQUE_OBJECTS = True
SEARCH_RADIUS = 1.0  # 1m radius to search for nearby objects
MIN_ANGLE_BETWEEN_OBJECTS = 60.0  # degrees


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


def horizontal_distance(agent_pos, box):
    dx = float(box["bbox_center"][0]) - agent_pos[0]
    dy = float(box["bbox_center"][1]) - agent_pos[1]
    return math.hypot(dx, dy)



def object_classes_for_questions(bboxes, unique_objects):
    filter = ["wall", "floor"]
    class_counts = collections.Counter(box["class"] for box in bboxes if str(box.get("class", "")).strip().lower() not in filter)
    if unique_objects:
        return sorted(cls for cls, count in class_counts.items() if count == 1)
    return sorted(class_counts)


def find_objects_within_radius(agent_pos, bboxes, radius):
    nearby_objects = []

    for box in bboxes:
        if str(box.get("class", "")).strip().lower() == "wall":
            continue

        dx = float(box["bbox_center"][0]) - agent_pos[0]
        dy = float(box["bbox_center"][1]) - agent_pos[1]
        distance = math.hypot(dx, dy)

        if distance <= radius:
            nearby_objects.append((box, distance, dx, dy))

    return nearby_objects


def calculate_angle_between_vectors(dx1, dy1, dx2, dy2):
    angle1 = math.atan2(dy1, dx1)
    angle2 = math.atan2(dy2, dx2)

    angle_diff = abs(angle1 - angle2)

    if angle_diff > math.pi:
        angle_diff = 2 * math.pi - angle_diff

    return math.degrees(angle_diff)


def check_angular_separation(nearby_objects, min_angle):
    if len(nearby_objects) < 2:
        return True

    for i in range(len(nearby_objects)):
        for j in range(i + 1, len(nearby_objects)):
            _, _, dx1, dy1 = nearby_objects[i]
            _, _, dx2, dy2 = nearby_objects[j]

            angle = calculate_angle_between_vectors(dx1, dy1, dx2, dy2)

            if angle < min_angle:
                return False

    return True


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

        nearby_objects = find_objects_within_radius(pos, bboxes, SEARCH_RADIUS)

        if len(nearby_objects) == 0:
            continue

        if not check_angular_separation(nearby_objects, MIN_ANGLE_BETWEEN_OBJECTS):
            continue

        target_box, target_distance, dx, dy = rng.choice(nearby_objects)

        horizontal_dist = math.hypot(dx, dy)

        yaw_rad = math.atan2(dy, dx)

        question = "Which object am I currently facing?"

        pos = tuple(round(v, decimals) for v in pos)
        target_bbox_center = tuple(round(v, decimals) for v in target_box["bbox_center"])
        yaw_deg = round(math.degrees(yaw_rad), decimals)
        rot = yaw_pitch_rotation(yaw_deg, pitch_deg=0, decimals=decimals)
        target_distance = round(target_distance, decimals)

        base_answer = f"<grounding>The target is \"{target_box.get('class')}\", with bbox center {target_bbox_center}.</grounding> " if use_grounding else f"<grounding>The target is \"{target_box.get('class')}\".</grounding> "

        answer = base_answer + (
            f"<reasoning>"
            f"The agent orientation is yaw {yaw_deg} degrees. "
            f"Considering the agent's viewing direction, "
            f"the object aligned with the view is identified as "
            f"\"{target_box.get('class')}\", located at {target_bbox_center}."
            f"</reasoning> "
            f"<answer>{target_box.get('class')}</answer>"
        )

        samples.append({
            "scene_id": scene_id,
            "question": question,
            "situation": {
                "pos": pos,
                "rot": rot,
            },
            "answer": answer,
            "reason": {
                "target_bbox_center": target_bbox_center,
                "object_id": target_box.get("object_id"),
                "object_class": target_box.get("class"),
                "nearby_objects_count": len(nearby_objects),
            },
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
