from __future__ import annotations

import argparse
import collections
import json
import math
import random
import numpy as np
import itertools
from pathlib import Path

from utils import find_target_pc,  valid_position_far_range, look_at_yaw_pitch, samples_without_answers, load_bboxes_for_scene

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


def relative_angle_deg(agent_xy, target_xy, yaw_rad):
    dx = target_xy[0] - agent_xy[0]
    dy = target_xy[1] - agent_xy[1]
    world_angle = math.atan2(dy, dx)
    ans = math.degrees(world_angle - yaw_rad)
    if ans <= -180.0:
        ans += 360.0
    elif ans > 180.0:
        ans -= 360.0
    return ans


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


def agent_profile(rng):
    return {
        "velocity": round(rng.uniform(0.4, 1.4), 2),
        "diameter": round(rng.uniform(0.2, 0.75), 2),
        "height": round(rng.uniform(0.6, 1.8), 2),
    }


def choose_time(rng, distance, velocity):
    required = distance / max(velocity, 1e-6)
    factor = rng.uniform(0.75, 1.35)
    return round(max(1.0, min(required * factor, 20.0)), 2)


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
    # attempts = 0
    # max_attempts = count * 500

    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        profile = agent_profile(rng)
        object_class = next(class_cycle)
        target_box = rng.choice(boxes_by_class[object_class])
        pos = valid_position_far_range(scene_id, target_box["object_id"])
        if pos is None:
            continue
        target_center = target_box["bbox_center"]
        yaw_rad, pitch_rad = look_at_yaw_pitch(pos, target_center, eye_height=float(profile["height"]) / 2.0)
        target_xy = find_closest_point_on_object(scene_id, target_box["object_id"], pos)
        if target_xy is None:
            continue

        pos = tuple(round(v, decimals) for v in pos)
        target_xy = tuple(round(v, decimals) for v in target_xy)
        target_bbox_center = tuple(round(v, decimals) for v in target_box["bbox_center"])
        yaw_deg = round(math.degrees(yaw_rad), decimals)
        pitch_deg = round(math.degrees(pitch_rad), decimals)
        rot = yaw_pitch_rotation(yaw_deg, pitch_deg, decimals)
        dx = round(target_xy[0] - pos[0], decimals)
        dy = round(target_xy[1] - pos[1], decimals)
        distance = round(math.sqrt(dx**2 + dy**2), decimals)

        required_time = distance / float(profile["velocity"])
        rounded_required_time = round(required_time, decimals)
        seconds = choose_time(rng, distance, float(profile["velocity"]))
        can_reach = "yes" if required_time <= seconds else "no"

        if unique_objects:
            question = f"Can I currently reach the {target_box['class']} in front of me within {seconds} seconds?"
            
        else:
            question = f"Can I currently reach the nearest {target_box['class']} in front of me within {seconds} seconds?"

        base_answer = f"<grounding>The target is \"{target_box.get('class')}\", with bbox center {target_bbox_center}.</grounding> " if use_grounding else f"<grounding>The target is \"{target_box.get('class')}\".</grounding> "
        answer = base_answer + (
                f"<reasoning>The closest reachable point is at {target_xy}. The horizontal offset from the agent is (dx, dy) = " 
                f"({dx}, {dy}), so the Euclidean distance from the agent center to the target is {distance} m. "
                f"At a speed of {profile['velocity']} m/s, the required travel time is {rounded_required_time} s, "
                f"compared with the limit of {seconds} s. so the agent can reach the {target_box['class']} "
                f"within the time limit, and the distance is {distance} m. </reasoning> "
                f"<answer>{can_reach.capitalize()}, and the required travel time is {rounded_required_time} s.</answer>"
        ) if can_reach == "yes" else base_answer + (
                f"<reasoning>The closest reachable point is at {target_xy}. The horizontal offset from the agent is (dx, dy) = " 
                f"({dx}, {dy}), so the Euclidean distance from the agent center to the target is {distance} m. "
                f"At a speed of {profile['velocity']} m/s, the required travel time is {rounded_required_time} s, "
                f"compared with the limit of {seconds} s. so the agent can't reach the {target_box['class']} "
                f"within the time limit, and the distance is {distance} m. </reasoning> "
                f"<answer>{can_reach.capitalize()}, and the required travel time is {rounded_required_time} s.</answer>"
        )
        samples.append({
            "scene_id": scene_id,
            "question": question,
            "situation": {
                "pos": pos,
                "rot": rot,
            },
            "agent_profile": profile,
            "answer": answer,
            "reason": {
                "can_reach": can_reach,
                "distance": distance,
                "target_xy": target_xy,
                "time_limit": seconds,
                "required_time": rounded_required_time,
                "object_id": target_box.get("object_id"),
                "object_class": target_box.get("class"),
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
