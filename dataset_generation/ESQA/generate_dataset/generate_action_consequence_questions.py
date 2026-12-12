from __future__ import annotations

import argparse
import math
import json
import random
from pathlib import Path
from typing import Any

from utils import valid_position, samples_without_answers, load_bboxes_for_scene, bbox_bottom_z, bbox_center_xy, bbox_top_z


MIN_MOVE_DISTANCE = 0.4
MAX_MOVE_DISTANCE = 2.0


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def point_on_segment(p, a, b, eps=1e-8):
    if abs(cross(sub(p, a), sub(b, a))) > eps:
        return False

    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and
        min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def orientation(a, b, c):
    val = cross(sub(b, a), sub(c, a))

    if abs(val) < 1e-8:
        return 0

    return 1 if val > 0 else -1


def segment_intersect(p1, p2, q1, q2):
    o1 = orientation(p1, p2, q1)
    o2 = orientation(p1, p2, q2)
    o3 = orientation(q1, q2, p1)
    o4 = orientation(q1, q2, p2)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and point_on_segment(q1, p1, p2):
        return True

    if o2 == 0 and point_on_segment(q2, p1, p2):
        return True

    if o3 == 0 and point_on_segment(p1, q1, q2):
        return True

    if o4 == 0 and point_on_segment(p2, q1, q2):
        return True

    return False

def point_in_polygon(point, polygon):
    x, y = point
    inside = False

    n = len(polygon)

    for i in range(n):

        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]

        if ((y1 > y) != (y2 > y)):
            x_intersect = ((x2 - x1) * (y - y1) / (y2 - y1) + x1)
            if x < x_intersect:
                inside = not inside

    return inside


def segment_rectangle_intersect(segment, corner):
    p1, p2 = segment
    for i in range(4):
        q1 = corner[i]
        q2 = corner[(i + 1) % 4]
        if segment_intersect(p1, p2, q1, q2):
            return True

    if point_in_polygon(p1, corner):
        return True

    if point_in_polygon(p2, corner):
        return True
    return False


def moving_line_collision_distance(corner, l_center, l_length, n, d, eps=0.01):
    norm = math.sqrt(n[0] ** 2 + n[1] ** 2)
    move_dir = (n[0] / norm, n[1] / norm)
    line_dir = ( -move_dir[1], move_dir[0])
    def get_line(distance):
        cx = (l_center[0] + move_dir[0] * distance)
        cy = ( l_center[1] + move_dir[1] * distance)
        half = l_length / 2
        p1 = (
            cx - line_dir[0] * half,
            cy - line_dir[1] * half
        )
        p2 = (
            cx + line_dir[0] * half,
            cy + line_dir[1] * half
        )
        return [p1, p2]

    if segment_rectangle_intersect(get_line(0), corner):
        return 0.0
    if not segment_rectangle_intersect(get_line(d), corner):
        return None
    left = 0.0
    right = d
    while right - left > eps:
        mid = (left + right) / 2
        if segment_rectangle_intersect(get_line(mid), corner):
            right = mid
        else:
            left = mid
    return right


def get_bbox_xy_corners_ordered(box):
    center = box["bbox_center"]
    length = box["bbox_length"]
    cx, cy = float(center[0]), float(center[1])
    lx, ly = float(length[0]) / 2.0, float(length[1]) / 2.0

    corners = [
        (cx - lx, cy - ly), 
        (cx + lx, cy - ly), 
        (cx + lx, cy + ly), 
        (cx - lx, cy + ly), 
    ]
    return corners


def compute_swept_rectangle(agent_pos, yaw_rad, move_distance, diameter):
    forward = (math.cos(yaw_rad), math.sin(yaw_rad))
    right = (-math.sin(yaw_rad), math.cos(yaw_rad))

    half_width = diameter / 2.0
    agent_xy = (agent_pos[0], agent_pos[1])

    back_left = (
        agent_xy[0] - right[0] * half_width,
        agent_xy[1] - right[1] * half_width
    )
    back_right = (
        agent_xy[0] + right[0] * half_width,
        agent_xy[1] + right[1] * half_width
    )

    end_center = (
        agent_xy[0] + forward[0] * move_distance,
        agent_xy[1] + forward[1] * move_distance
    )
    front_left = (
        end_center[0] - right[0] * half_width,
        end_center[1] - right[1] * half_width
    )
    front_right = (
        end_center[0] + right[0] * half_width,
        end_center[1] + right[1] * half_width
    )

    return [back_left, back_right, front_right, front_left]


def yaw_pitch_rotation(yaw_deg, pitch_deg=0.0, decimals=2):
    return {
        "yaw": round(float(yaw_deg), decimals),
        "pitch": round(float(pitch_deg), decimals),
    }


def action_profile(rng):
    return {
        "diameter": round(rng.uniform(0.35, 0.75), 2),
        "height": round(rng.uniform(1.2, 1.8), 2),
    }


def yaw_to_forward_right(yaw_rad):
    forward = (math.cos(yaw_rad), math.sin(yaw_rad))
    right = (-math.sin(yaw_rad), math.cos(yaw_rad))
    return forward, right


def swept_line_collision(box, agent_pos, yaw_rad, move_distance, diameter, height):
    if bbox_top_z(box) < agent_pos[2] or bbox_bottom_z(box) > agent_pos[2] + height:
        return None

    bbox_corners = get_bbox_xy_corners_ordered(box)

    agent_xy = (agent_pos[0], agent_pos[1])

    move_dir = (math.cos(yaw_rad), math.sin(yaw_rad))

    collision_dist = moving_line_collision_distance(
        corner=bbox_corners,
        l_center=agent_xy,
        l_length=diameter,
        n=move_dir,
        d=move_distance,
        eps=0.01
    )

    return collision_dist


def nearest_collision(bboxes, agent_pos, yaw_rad, move_distance, profile):
    collisions = []
    for box in bboxes:
        distance = swept_line_collision(
            box,
            agent_pos,
            yaw_rad,
            move_distance,
            diameter=float(profile["diameter"]),
            height=float(profile["height"]),
        )
        if distance is not None and distance <= move_distance:
            collisions.append((box, distance))
    if not collisions:
        return None
    return min(collisions, key=lambda item: item[1])


def random_yaw_toward_scene(rng, agent_pos, bboxes):
    if rng.random() < 0.75 and bboxes:
        box = rng.choice(bboxes)
        cx, cy = bbox_center_xy(box)
        if math.hypot(cx - agent_pos[0], cy - agent_pos[1]) > 1e-6:
            return math.atan2(cy - agent_pos[1], cx - agent_pos[0])
    return rng.uniform(-math.pi, math.pi)


def generate_questions(scene_id, bboxes, count, seed, decimals):

    rng = random.Random(seed)
    samples = []
    attempts = 0
    max_attempts = count * 10

    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        profile = action_profile(rng)
        pos = valid_position(scene_id, diameter=profile["diameter"], height=profile["height"])
        if pos is None:
            continue
        yaw_rad = random_yaw_toward_scene(rng, pos, bboxes)
        yaw_deg = round(math.degrees(yaw_rad), decimals)
        rot = yaw_pitch_rotation(yaw_deg, pitch_deg=0, decimals=decimals)
        move_distance = round(rng.uniform(MIN_MOVE_DISTANCE, MAX_MOVE_DISTANCE), 2)
        collision = nearest_collision(bboxes, pos, yaw_rad, move_distance, profile)

        pos = tuple(round(v, decimals) for v in pos)

        swept_rect = compute_swept_rectangle(list(pos), yaw_rad, move_distance, profile['diameter'])
        swept_rect_rounded = [
            (round(x, decimals), round(y, decimals)) for x, y in swept_rect
        ]

        if collision is None:
            answer = (
                f"<grounding> No collision target is found </grounding> "
                f"<reasoning> Based on the agent position {pos}, rotation yaw = {yaw_deg} degrees, "
                f"forward movement of {move_distance} m, and the agent diameter {profile['diameter']} m, "
                f"the swept rectangle area has corners at {swept_rect_rounded}. "
                f"This swept volume along the path does not intersect any object. </reasoning> "
                f"<answer> The agent will not collide with anything during this forward movement. </answer>"
            )
            reason = {
                "collision_distance": None,
                "object_id": None,
                "object_class": None,
                "swept_rectangle": swept_rect_rounded,
                "move_distance": move_distance
            }
        else:
            box, collision_distance = collision
            collision_distance = round(collision_distance, decimals)
            target_bbox_center = tuple(round(v, decimals) for v in box["bbox_center"])
            answer = (
                f"<grounding> The agent will collide with \"{box.get('class')}\", with bbox center "
                f"{target_bbox_center}. </grounding> "
                f"<reasoning> Based on the agent position {pos}, rotation yaw = {yaw_deg} degrees, "
                f"forward movement of {move_distance} m, and the agent diameter {profile['diameter']} m, "
                f"the swept rectangle area has corners at {swept_rect_rounded}. "
                f"This swept volume intersects the target after about {collision_distance} m of forward travel. </reasoning> "
                f"<answer> The nearest collision object is the {box.get('class')}, "
                f"collision occurs at approximately {collision_distance} m forward. </answer>"
            )
            reason = {
                "collision_distance": collision_distance,
                "object_id": box.get("object_id"),
                "object_class": box.get("class"),
                "swept_rectangle": swept_rect_rounded,
                "move_distance": move_distance,
            }

        samples.append({
            "scene_id": scene_id,
            "question": f"If I currently move {move_distance}m forward in my view direction, will a collision occur? Please provide the nearest object that would collide.",
            "situation": {
                "pos": pos,
                "rot": rot,
            },
            "agent_profile": profile,
            "answer": answer,
            "reason": reason,
        })

    if len(samples) == 0:
        raise RuntimeError(f"Only generated 0 / {count} samples after {attempts} attempts")

    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-id", default="scene0000_01")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decimals", type=int, default=6, help="Number of decimal places for positions, rotations, and answers")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--answer-out", type=Path)
    args = parser.parse_args()

    out_path = args.out
    answer_out = args.answer_out
    bboxes = load_bboxes_for_scene(args.scene_id)

    dropout = ["floor", "ceiling", "object", "item"]
    filtered_bboxes = []
    for bbox in bboxes:
        if bbox["class"] not in dropout:
            filtered_bboxes.append(bbox)
    
    if not filtered_bboxes:
        raise ValueError("No bboxes found")

    samples = generate_questions(args.scene_id, filtered_bboxes, args.count, args.seed, args.decimals)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    answer_out.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(samples_without_answers(samples), ensure_ascii=False, indent=2), encoding="utf-8")
    answer_out.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(samples)} questions to {out_path}")
    print(f"Wrote {len(samples)} answered questions to {answer_out}")


if __name__ == "__main__":
    main()


