from __future__ import annotations

import argparse
import collections
import json
import math
import random
import numpy as np
from pathlib import Path

from utils import find_target_pc, valid_position, samples_without_answers, load_bboxes_for_scene

UNIQUE_OBJECTS = True


def load_bboxes(path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {path}")
    return data


def yaw_pitch_rotation(yaw_rad, pitch_rad=0.0, decimals=2):
    return {
        "yaw": round(float(yaw_rad), decimals),
        "pitch": round(float(pitch_rad), decimals),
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


def find_closest_point_on_object(scene_id, object_id, agent_pos):
    object_points = find_target_pc(scene_id, object_id)

    if object_points is None or len(object_points) == 0:
        return None

    agent_xy = np.array([agent_pos[0], agent_pos[1]], dtype=float)
    object_xy = object_points[:, :2]

    distances = np.linalg.norm(object_xy - agent_xy, axis=1)
    closest_idx = np.argmin(distances)
    closest_point = object_points[closest_idx]

    return (float(closest_point[0]), float(closest_point[1]))


def find_closest_object(scene_id, bboxes, agent_pos):
    valid_boxes = [box for box in bboxes if not str(box.get("class", "")).strip().lower() == "wall"]

    if not valid_boxes:
        return None, None

    closest_box = None
    min_distance = float('inf')
    for box in valid_boxes:
        target_xy = find_closest_point_on_object(scene_id, box["object_id"], agent_pos)
        if target_xy is None:
            target_xy = (box["bbox_center"][0], box["bbox_center"][1])

        dx = target_xy[0] - agent_pos[0]
        dy = target_xy[1] - agent_pos[1]
        distance = math.sqrt(dx**2 + dy**2)

        if distance < min_distance:
            min_distance = distance
            closest_box = box

    return closest_box, min_distance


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

        yaw_rad = rng.uniform(-math.pi, math.pi)
        closest_box, distance = find_closest_object(scene_id, bboxes, pos)
        if closest_box is None:
            continue

        question = "What is the closest object from my position?"

        pos = tuple(round(v, decimals) for v in pos)
        target_bbox_center = tuple(round(v, decimals) for v in closest_box["bbox_center"])
        yaw_deg = round(math.degrees(yaw_rad), decimals)
        rot = yaw_pitch_rotation(yaw_deg, 0, decimals)
        distance = round(distance, decimals)

        base_answer = f"<grounding>The target is \"{closest_box.get('class')}\", with bbox center {target_bbox_center}.</grounding> " if use_grounding else f"<grounding>The target is \"{closest_box.get('class')}\".</grounding> "

        answer = base_answer + (
            f"<reasoning>Given the agent position at {pos}, "
            f"the closest object is \"{closest_box.get('class')}\", "
            f"which is located at {target_bbox_center}.</reasoning> "
            f"<answer>{closest_box.get('class')}</answer>"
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
                "object_location": target_bbox_center,
                "object_id": closest_box.get("object_id"),
                "object_class": closest_box.get("class"),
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
