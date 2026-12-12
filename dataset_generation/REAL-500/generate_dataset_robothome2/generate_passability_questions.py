from __future__ import annotations

import argparse
import math
import random
import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from scipy.ndimage import distance_transform_edt

from utils import sample_from_floor, samples_without_answers, load_bboxes_for_scene, bbox_bottom_z, bbox_center_xy, bbox_top_z, bbox_xy_bounds, bbox_xy_corners, point_in_polygon, closest_points_between_bboxes

Point2D = tuple[float, float]
Cell = tuple[int, int]
NO_OWNER = -1
FRONT_HALF_FOV_DEG = 45.0
FLOOR_CLEARANCE = 0.08
MAX_RAY_DISTANCE = 2.5
MAX_GAP_CANDIDATES = 2500
MAX_FLOOR_CANDIDATES = 1200
PREFERRED_AGENT_GAP_DISTANCE = 1.8
MAX_NORMAL_ANGLE_DEG = 45.0
GRID_RESOLUTION = 0.1 # used for map building
MIN_GAP = 0.1
MAX_GAP = 1.4
SAME_CLASS_CLEARANCE = 0.5


def yaw_pitch_rotation(yaw_deg, pitch_deg=0.0, decimals=2):
    '''
    warp yaw and pitch using a dict
    '''
    return {
        "yaw": round(float(yaw_deg), decimals),
        "pitch": round(float(pitch_deg), decimals),
    }



@dataclass
class Grid2D:
    '''
    2d map generation
    '''
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    resolution: float

    def __post_init__(self) -> None:
        self.width = max(1, int(math.ceil((self.max_x - self.min_x) / self.resolution)) + 1)
        self.height = max(1, int(math.ceil((self.max_y - self.min_y) / self.resolution)) + 1)

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def cell_to_xy(self, cell: Cell) -> Point2D:
        return (
            self.min_x + cell[0] * self.resolution,
            self.min_y + cell[1] * self.resolution,
        )

    def xy_to_cell(self, point: Point2D) -> Cell:
        i = int(round((point[0] - self.min_x) / self.resolution))
        j = int(round((point[1] - self.min_y) / self.resolution))
        return max(0, min(self.width - 1, i)), max(0, min(self.height - 1, j))


@dataclass
class MapGap:
    '''
    necessary for question generation
    '''
    cell: Cell
    center_xy: Point2D
    gap_width: float
    side_a_xy: Point2D
    side_b_xy: Point2D
    object_a_index: int
    object_b_index: int


def relative_angle_deg(agent_xy: Point2D, yaw_rad: float, target_xy: Point2D) -> float:
    world_angle = math.atan2(target_xy[1] - agent_xy[1], target_xy[0] - agent_xy[0])
    angle = math.degrees(world_angle - yaw_rad)
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle


def class_name(box: dict[str, Any]) -> str:
    return str(box.get("class", "")).strip()


def same_class_neighbor_clear(bboxes, target_index, clearance):
    '''
    check if objects with same class is within close range
    '''
    if clearance <= 0.0:
        return True
    target = bboxes[target_index]
    target_class = class_name(target).lower()
    target_xy = bbox_center_xy(target)
    for other_index, other in enumerate(bboxes):
        if other_index == target_index:
            continue
        if class_name(other).lower() == "floor":
            continue
        if class_name(other).lower() != target_class:
            continue
        other_xy = bbox_center_xy(other)
        if math.hypot(target_xy[0] - other_xy[0], target_xy[1] - other_xy[1]) < clearance:
            return False
    return True


def recomputed_object_gap(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, Point2D, Point2D, Point2D]:
    point_a, point_b = closest_points_between_bboxes(a, b)
    gap_width = math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])
    gap_center = ((point_a[0] + point_b[0]) / 2.0, (point_a[1] + point_b[1]) / 2.0)
    return gap_width, point_a, point_b, gap_center


def scene_bounds_from_bboxes(bboxes: list[dict[str, Any]]) -> tuple[float, float, float, float]:
    '''
    obtain scene range by bbox
    '''
    min_xs, max_xs, min_ys, max_ys = [], [], [], []
    for box in bboxes:
        min_x, max_x, min_y, max_y = bbox_xy_bounds(box)
        min_xs.append(min_x)
        max_xs.append(max_x)
        min_ys.append(min_y)
        max_ys.append(max_y)
    if not min_xs:
        return 0.0, 0.0, 0.0, 0.0
    return min(min_xs), max(max_xs), min(min_ys), max(max_ys)


def obstacle_boxes_for_height(
    bboxes: list[dict[str, Any]],
    floor_z: float,
    agent_height: float,
) -> list[tuple[int, dict[str, Any]]]:
    '''
    filter all possible collision object
    '''
    agent_min_z = floor_z + FLOOR_CLEARANCE
    agent_max_z = floor_z + agent_height
    result = []
    for index, box in enumerate(bboxes):
        if class_name(box).lower() == "floor":
            continue
        if not ((agent_max_z > bbox_bottom_z(box)) and (bbox_top_z(box) > agent_min_z)):
            continue
        result.append((index, box))
    return result


def mark_bbox_cells(grid: Grid2D, obstacle_boxes: list[tuple[int, dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray]:
    
    raw_blocked = np.zeros((grid.height, grid.width), dtype=bool)
    owner = np.full((grid.height, grid.width), NO_OWNER, dtype=np.int32)
    for box_index, box in obstacle_boxes:
        min_x, max_x, min_y, max_y = bbox_xy_bounds(box)
        min_cell = grid.xy_to_cell((min_x, min_y))
        max_cell = grid.xy_to_cell((max_x, max_y))
        for i in range(min(min_cell[0], max_cell[0]), max(min_cell[0], max_cell[0]) + 1):
            for j in range(min(min_cell[1], max_cell[1]), max(min_cell[1], max_cell[1]) + 1):
                if not grid.in_bounds((i, j)):
                    continue
                if point_in_polygon(grid.cell_to_xy((i, j)), bbox_xy_corners(box)):
                    raw_blocked[j, i] = True
                    owner[j, i] = box_index
    return raw_blocked, owner


def build_maps(bboxes, floor_z, agent_height, agent_diameter, resolution):
    '''
    obtain necessary infomation for map
    grid: basic boundary for map
    raw_blocked & owner: obstacle mask and what object id they belong to
    clearence_cells & nearest_indices: rough gap map and index to closest ovstacle
    inflated_blocked: obstacle mask considering agent agent profile
    '''
    
    grid = Grid2D(*scene_bounds_from_bboxes(bboxes), resolution=resolution)
    obstacle_boxes = obstacle_boxes_for_height(bboxes,floor_z=floor_z,agent_height=agent_height)
    raw_blocked, owner = mark_bbox_cells(grid, obstacle_boxes)
    free_mask = ~raw_blocked

    # find the closest obstacle in the map
    clearance_cells, nearest_indices = distance_transform_edt(free_mask, return_indices=True)
    inflated_blocked = raw_blocked | (clearance_cells * resolution <= agent_diameter / 2.0)
    return grid, raw_blocked, owner, clearance_cells, nearest_indices, inflated_blocked


def line_cells(grid: Grid2D, start_xy: Point2D, end_xy: Point2D) -> list[Cell]:
    start = grid.xy_to_cell(start_xy)
    end = grid.xy_to_cell(end_xy)
    steps = max(abs(end[0] - start[0]), abs(end[1] - start[1]), 1)
    cells = []
    previous = None
    for step in range(steps + 1):
        t = step / steps
        cell = (
            int(round(start[0] + (end[0] - start[0]) * t)),
            int(round(start[1] + (end[1] - start[1]) * t)),
        )
        if cell != previous and grid.in_bounds(cell):
            cells.append(cell)
            previous = cell
    return cells


def line_clear(blocked: np.ndarray, grid: Grid2D, start_xy: Point2D, end_xy: Point2D) -> bool:
    for i, j in line_cells(grid, start_xy, end_xy):
        if blocked[j, i]:
            return False
    return True


def ray_hit_obstacle(
    grid: Grid2D,
    raw_blocked: np.ndarray,
    owner: np.ndarray,
    start_xy: Point2D,
    direction: Point2D,
    max_distance: float,
) -> tuple[Cell, int] | None:
    length = math.hypot(direction[0], direction[1])
    if length <= 1e-9:
        return None
    ux, uy = direction[0] / length, direction[1] / length
    steps = max(1, int(math.ceil(max_distance / (grid.resolution * 0.5))))
    for step in range(1, steps + 1):
        distance = step * grid.resolution * 0.5
        point = (start_xy[0] + ux * distance, start_xy[1] + uy * distance)
        cell = grid.xy_to_cell(point)
        if not grid.in_bounds(cell):
            return None
        cell_owner = int(owner[cell[1], cell[0]])
        if raw_blocked[cell[1], cell[0]] and cell_owner != NO_OWNER:
            return cell, cell_owner
    return None


def gap_segment_has_third_object(grid, raw_blocked, owner, side_a_xy, side_b_xy, object_a_index, object_b_index):
    allowed = {object_a_index, object_b_index, NO_OWNER}
    for i, j in line_cells(grid, side_a_xy, side_b_xy):
        cell_owner = int(owner[j, i])
        if raw_blocked[j, i] and cell_owner not in allowed:
            return True
    return False


def find_map_gaps(
    grid: Grid2D,
    raw_blocked: np.ndarray,
    owner: np.ndarray,
    clearance_cells: np.ndarray,
    nearest_indices: np.ndarray,
    bboxes: list[dict[str, Any]],
    min_gap: float,
    max_gap: float,
    same_class_clearance: float,
    rng: random.Random,
) -> list[MapGap]:
    candidate_cells = []
    for j in range(grid.height):
        for i in range(grid.width):
            if raw_blocked[j, i]:
                continue
            estimated_width = 2.0 * float(clearance_cells[j, i]) * grid.resolution
            if min_gap <= estimated_width <= max_gap:
                candidate_cells.append((estimated_width, (i, j)))
    candidate_cells.sort(key=lambda item: (item[0], rng.random()))
    if len(candidate_cells) > MAX_GAP_CANDIDATES:
        candidate_cells = candidate_cells[:MAX_GAP_CANDIDATES]

    best_by_pair: dict[tuple[int, int], MapGap] = {}
    for _, cell in candidate_cells:
        i, j = cell
        nearest_j = int(nearest_indices[0, j, i])
        nearest_i = int(nearest_indices[1, j, i])
        object_a_index = int(owner[nearest_j, nearest_i])
        if object_a_index == NO_OWNER:
            continue
        center_xy = grid.cell_to_xy(cell)
        side_a_xy = grid.cell_to_xy((nearest_i, nearest_j))
        direction = (center_xy[0] - side_a_xy[0], center_xy[1] - side_a_xy[1])
        hit = ray_hit_obstacle(grid, raw_blocked, owner, center_xy, direction, MAX_RAY_DISTANCE)
        if hit is None:
            continue
        side_b_cell, object_b_index = hit
        box_a = bboxes[object_a_index]
        box_b = bboxes[object_b_index]
        if class_name(box_a).lower() == class_name(box_b).lower():
            continue
        if not same_class_neighbor_clear(bboxes, object_a_index, same_class_clearance):
            continue
        if not same_class_neighbor_clear(bboxes, object_b_index, same_class_clearance):
            continue

        # accurate gap
        gap_width, side_a_xy, side_b_xy, gap_center = recomputed_object_gap(box_a, box_b)
        if gap_width < min_gap or gap_width > max_gap:
            continue
        if gap_segment_has_third_object(grid, raw_blocked, owner, side_a_xy, side_b_xy, object_a_index, object_b_index):
            continue
        key = tuple(sorted((object_a_index, object_b_index)))
        gap = MapGap(
            cell=cell,
            center_xy=gap_center,
            gap_width=gap_width,
            side_a_xy=side_a_xy,
            side_b_xy=side_b_xy,
            object_a_index=object_a_index,
            object_b_index=object_b_index,
        )

        # deduplicate
        previous = best_by_pair.get(key)
        if previous is None or gap.gap_width < previous.gap_width:
            best_by_pair[key] = gap
    gaps = list(best_by_pair.values())
    rng.shuffle(gaps)
    return gaps


def gap_normal_angle(pos_xy: Point2D, gap: MapGap) -> float:
    sx = gap.side_b_xy[0] - gap.side_a_xy[0]
    sy = gap.side_b_xy[1] - gap.side_a_xy[1]
    vx = pos_xy[0] - gap.center_xy[0]
    vy = pos_xy[1] - gap.center_xy[1]
    s_len = math.hypot(sx, sy)
    v_len = math.hypot(vx, vy)
    if s_len <= 1e-9 or v_len <= 1e-9:
        return 90.0
    parallel_cos = abs((sx * vx + sy * vy) / (s_len * v_len))
    parallel_cos = max(0.0, min(1.0, parallel_cos))
    return math.degrees(math.asin(parallel_cos))


def object_centers_in_front(
    pos_xy: Point2D,
    yaw_rad: float,
    a: dict[str, Any],
    b: dict[str, Any],
) -> tuple[bool, float, float]:
    angle_a = relative_angle_deg(pos_xy, yaw_rad, bbox_center_xy(a))
    angle_b = relative_angle_deg(pos_xy, yaw_rad, bbox_center_xy(b))
    return abs(angle_a) <= FRONT_HALF_FOV_DEG and abs(angle_b) <= FRONT_HALF_FOV_DEG, angle_a, angle_b


def candidate_pos_order(
    floor_points: np.ndarray,
    gap: MapGap,
    rng: random.Random,
) -> list[int]:
    def score(index: int) -> tuple[float, float, float]:
        pos_xy = (float(floor_points[index, 0]), float(floor_points[index, 1]))
        distance = math.hypot(pos_xy[0] - gap.center_xy[0], pos_xy[1] - gap.center_xy[1])
        return (
            gap_normal_angle(pos_xy, gap),
            abs(distance - PREFERRED_AGENT_GAP_DISTANCE),
            rng.random(),
        )

    indices = list(range(len(floor_points)))
    indices.sort(key=score)
    return indices[:MAX_FLOOR_CANDIDATES]


def approach_point_for_pos(pos_xy: Point2D, gap_center: Point2D, stop_distance: float) -> Point2D:
    dx = gap_center[0] - pos_xy[0]
    dy = gap_center[1] - pos_xy[1]
    length = math.hypot(dx, dy)
    if length <= stop_distance or length <= 1e-9:
        return pos_xy
    return (
        gap_center[0] - dx / length * stop_distance,
        gap_center[1] - dy / length * stop_distance,
    )


def build_sample_for_gap(
    scene_id: str,
    bboxes: list[dict[str, Any]],
    gap: MapGap,
    profile: dict[str, float],
    grid: Grid2D,
    inflated_blocked: np.ndarray,
    floor_points: np.ndarray,
    rng: random.Random,
    stop_before_gap: float,
    decimals: int,
) -> dict[str, Any] | None:
    box_a = bboxes[gap.object_a_index]
    box_b = bboxes[gap.object_b_index]
    pos_indices = candidate_pos_order(
        floor_points,
        gap,
        rng,
    )
    for index in pos_indices:
        pos = tuple(float(v) for v in floor_points[index, :3])
        pos_xy = (pos[0], pos[1])
        pos_cell = grid.xy_to_cell(pos_xy)
        if inflated_blocked[pos_cell[1], pos_cell[0]]:
            continue
        normal_angle = gap_normal_angle(pos_xy, gap)
        if normal_angle > MAX_NORMAL_ANGLE_DEG:
            continue
        yaw_rad = math.atan2(gap.center_xy[1] - pos_xy[1], gap.center_xy[0] - pos_xy[0])
        yaw_deg = round(math.degrees(yaw_rad), decimals)
        pos = tuple(round(v, decimals) for v in pos)
        rot = yaw_pitch_rotation(yaw_deg, pitch_deg=0, decimals=decimals)
        centers_ok, angle_a, angle_b = object_centers_in_front(pos_xy, yaw_rad, box_a, box_b)
        if not centers_ok:
            continue
        approach_xy = approach_point_for_pos(pos_xy, gap.center_xy, stop_before_gap)
        approach_cell = grid.xy_to_cell(approach_xy)
        if inflated_blocked[approach_cell[1], approach_cell[0]]:
            continue
        if not line_clear(inflated_blocked, grid, pos_xy, approach_xy):
            continue

        target_a_bbox_center = tuple(round(v, decimals) for v in box_a["bbox_center"])
        target_b_bbox_center = tuple(round(v, decimals) for v in box_b["bbox_center"])

        can_pass = "yes" if gap.gap_width >= float(profile["diameter"]) else "no"

        if can_pass == "yes":
            answer = (
                f"<grounding>The target objects are the \"{box_a['class']}\" and the \"{box_b['class']}\", with bbox centers {target_a_bbox_center} and {target_b_bbox_center}.</grounding> "
                f"<reasoning>The center of the gap between them is at "
                f"({round(gap.center_xy[0], decimals)}, {round(gap.center_xy[1], decimals)}) on the 2D occupancy map, "
                f"and the gap width is {round(gap.gap_width, decimals)} m. "
                f"The agent diameter is {profile['diameter']} m. "
                f"Since the gap is wider than the agent diameter, the agent can pass through it.</reasoning> "
                f"<answer>Yes, and the gap size is {round(gap.gap_width, decimals)} m.</answer>"
            )
        else:
            answer = (
                f"<grounding>The target objects are the \"{box_a['class']}\" and the \"{box_b['class']}\", with bbox centers {target_a_bbox_center} and {target_b_bbox_center}.</grounding> "
                f"<reasoning>The center of the gap between them is at "
                f"({round(gap.center_xy[0], decimals)}, {round(gap.center_xy[1], decimals)}) on the 2D occupancy map, "
                f"and the gap width is {round(gap.gap_width, decimals)} m. "
                f"The agent diameter is {profile['diameter']} m. "
                f"Since the gap is narrower than the agent diameter, the agent cannot pass through it.</reasoning> "
                f"<answer>No, and the gap size is {round(gap.gap_width, decimals)} m.</answer>"
            )

        return {
            "scene_id": scene_id,
            "question": f"Can I currently pass through the gap between the {box_a['class']} and {box_b['class']} in front of me? Please provide the gap size.",
            "situation": {
                "pos": pos,
                "rot": rot,
            },
            "agent_profile": profile,
            "question_type": ["action_ability", "passability"],
            "answer": answer,
            "reason": {
                "gap": round(gap.gap_width, decimals),
                "object_ids": [box_a.get("object_id"), box_b.get("object_id")],
                "object_classes": [box_a.get("class"), box_b.get("class")],
                "gap_center": [round(gap.center_xy[0], decimals), round(gap.center_xy[1], decimals)],
                "gap_side_points": [
                    [round(gap.side_a_xy[0], decimals), round(gap.side_a_xy[1], decimals)],
                    [round(gap.side_b_xy[0], decimals), round(gap.side_b_xy[1], decimals)],
                ],
                "approach_xy": [round(approach_xy[0], decimals), round(approach_xy[1], decimals)],
                "distance_to_gap_center": round(math.hypot(pos_xy[0] - gap.center_xy[0], pos_xy[1] - gap.center_xy[1]), decimals),
            },
        }
    return None


def action_profile(rng: random.Random) -> dict[str, float]:
    return {
        "diameter": round(rng.uniform(0.35, 0.75), 2),
        "height": round(rng.uniform(1.2, 1.8), 2),
    }


def generate_questions(scene_id, bboxes, count, seed, resolution, min_gap, max_gap, same_class_clearance, decimals):
    rng = random.Random(seed)
    floor_points = sample_from_floor(scene_id)
    floor_z = float(np.median(floor_points[:, 2]))
    samples = []
    used_pairs = set()
    attempts = 20

    for _ in range(attempts):
        if len(samples) >= count:
            break
        profile = action_profile(rng)
        grid, raw_blocked, owner, clearance_cells, nearest_indices, inflated_blocked = build_maps(
            bboxes=bboxes,
            floor_z=float(floor_z),
            agent_height=float(profile["height"]),
            agent_diameter=float(profile["diameter"]),
            resolution=resolution,
        )
        gaps = find_map_gaps(
            grid=grid,
            raw_blocked=raw_blocked,
            owner=owner,
            clearance_cells=clearance_cells,
            nearest_indices=nearest_indices,
            bboxes=bboxes,
            min_gap=min_gap,
            max_gap=max_gap,
            same_class_clearance=same_class_clearance,
            rng=rng,
        )
        for gap in gaps:
            if len(samples) >= count:
                break
            pair_key = tuple(sorted((
                bboxes[gap.object_a_index].get("object_id"),
                bboxes[gap.object_b_index].get("object_id"),
            )))
            if pair_key in used_pairs:
                continue
            stop_before_gap = max(float(profile["diameter"]) / 2.0 + resolution, resolution)
            sample = build_sample_for_gap(
                scene_id=scene_id,
                bboxes=bboxes,
                gap=gap,
                profile=profile,
                grid=grid,
                inflated_blocked=inflated_blocked,
                floor_points=floor_points,
                rng=rng,
                stop_before_gap=stop_before_gap,
                decimals=decimals
            )
            if sample is None:
                continue
            sample["reason"].update({
                "grid_resolution": resolution,
                "floor_z": round(float(floor_z), decimals),
                "agent_radius": round(float(profile["diameter"]) / 2.0, decimals),
                "map_shape": [grid.width, grid.height],
                "raw_blocked_cell_count": int(np.count_nonzero(raw_blocked)),
                "inflated_blocked_cell_count": int(np.count_nonzero(inflated_blocked)),
                "gap_recomputed_from_object_bbox": True,
                "same_class_clearance": same_class_clearance,
            })
            samples.append(sample)
            used_pairs.add(pair_key)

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
    
    samples = generate_questions(
        scene_id=args.scene_id,
        bboxes=bboxes,
        count=args.count,
        seed=args.seed,
        resolution=GRID_RESOLUTION,
        min_gap=MIN_GAP,
        max_gap=MAX_GAP,
        same_class_clearance=SAME_CLASS_CLEARANCE,
        decimals=args.decimals
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    answer_out.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(samples_without_answers(samples), ensure_ascii=False, indent=2), encoding="utf-8")
    answer_out.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(samples)} questions to {out_path}")
    print(f"Wrote {len(samples)} answered questions to {answer_out}")

if __name__ == "__main__":
    main()
