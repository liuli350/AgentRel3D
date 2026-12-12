import os
import sys
import json
import numpy as np
from copy import deepcopy
from scipy.spatial.transform import Rotation as R
import ast
from openai import OpenAI
from shapely.geometry import box, Point, Polygon, LineString
from shapely.ops import unary_union
import argparse
from pathlib import Path
import math
import random

from utils import scene_bbox_path, load_json, valid_position_nearby_object, samples_without_answers

BASEURL = "" # TODO: set your own base url
MODEL_NAME = "" # TODO: set your own model
APIKEY = "" # TODO: set your own api key
UNIQUE_OBJECTS = True

root = Path(__file__).parent.parent
CACHE_FILE_PATH = root / "datasets" / "list_cache.json"

list_cache = {}

def load_list_cache():
    global list_cache
    if os.path.exists(CACHE_FILE_PATH):
        try:
            with open(CACHE_FILE_PATH, 'r', encoding='utf-8') as f:
                list_cache = json.load(f)
            print(f"Loaded cache from {CACHE_FILE_PATH}, {len(list_cache)} scenes cached")
        except Exception as e:
            print(f"Failed to load cache from {CACHE_FILE_PATH}: {e}")
            list_cache = {}
    else:
        print(f"No cache file found at {CACHE_FILE_PATH}, starting with empty cache")
        list_cache = {}

def save_list_cache():
    try:
        os.makedirs(os.path.dirname(CACHE_FILE_PATH), exist_ok=True)
        with open(CACHE_FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(list_cache, f, ensure_ascii=False, indent=2)
        print(f"Saved cache to {CACHE_FILE_PATH}, {len(list_cache)} scenes cached")
    except Exception as e:
        print(f"Failed to save cache to {CACHE_FILE_PATH}: {e}")

def bbox_center_length_to_corners(bbox_center, bbox_length):
    center = np.array(bbox_center, dtype=float)
    lengths = np.array(bbox_length, dtype=float)
    half_lengths = lengths / 2.0

    corners = []

    for z_sign in [-1, 1]:
        for y_sign in [-1, 1]:
            for x_sign in [-1, 1]:

                offset = (
                    x_sign * half_lengths[0], 
                    y_sign * half_lengths[1], 
                    z_sign * half_lengths[2]
                )

                corner = center + offset
                corners.append(corner.tolist())

    return corners

def get_object_list(scene_id):
    bboxes = load_json(scene_bbox_path(scene_id))
    object_list = []
    for obj in bboxes:
        dict = {
            "id" : obj["object_id"], 
            "cls" : obj["class"]
        }
        object_list.append(dict)

    return object_list

def single_object_list(object_list):
    counter = {}

    for obj in object_list:
        counter[obj["cls"]] = counter.get(obj["cls"], 0) + 1

    unique_objects = [obj for obj in object_list if counter[obj["cls"]] == 1]

    return unique_objects

def placeable_object_list(scene_id, object_list):
    if not list_cache:
        load_list_cache()

    if list_cache.get(scene_id):
        return list_cache[scene_id]

    prompt = f"""
        You are given a list of detected objects in a scene.
        Each object is a dictionary with format:
        {{"id": int, "cls": str}}

        Objects:
        {object_list}

        Task:
        1. Identify which objects are suitable for **placing other objects on top of them**.
        2. Suitable surfaces typically include (but are not limited to):
        - Furniture with horizontal surfaces: tables, desks, counters, shelves, cabinets, nightstands, dressers, drawers, benches, stools, ottomans
        - Support structures: racks, stands, platforms, pallets
        - Appliances with flat tops: refrigerator, washing machine, microwave, oven, dishwasher
        - Other stable horizontal surfaces: workbench, countertop, island, buffet, console table, filing cabinet
        3. NOT suitable for placing objects on top:
        - Ceilings, floors, grounds, pavements (too large/vague, or not a "placed upon" surface)
        - Walls, pillars, columns (vertical surfaces)
        - Chairs, sofas, beds, sofas, couches (typically sat/laid on, not placed on top)
        - Vague or non-specific names: "REMOVE", "object", "item", "thing", "stuff", "entity", "unknown", "misc"
        - People, animals, vehicles, plants (unless specifically a plant stand)
        - Ceiling fans, lights, fixtures
        4. IMPORTANT:
        - Do NOT deduplicate objects. Keep all original objects that satisfy the condition.
        - Do NOT merge or rename categories. Preserve the original "cls" value as-is.
        - Do NOT remove objects based on vagueness unless they are the listed vague terms.
        - Preserve the original "id" for every returned object.
        5. Return ONLY a valid Python list of dictionaries, in the exact same format as input.
        6. Do not include any explanation, commentary, or extra text.

        Output format example:
        [
        {{"id": 12, "cls": "desk"}},
        {{"id": 25, "cls": "nightstand"}},
        {{"id": 31, "cls": "shelf"}}
        ]

        Now process the given object list.
    """
    client = OpenAI(
        api_key=APIKEY,
        base_url=BASEURL)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": prompt}
        ],
        stream=False,
        reasoning_effort="medium",
        extra_body={"thinking": {"type": "enabled"}}
    )
    try:
        result_list = ast.literal_eval(response.choices[0].message.content)
    except Exception:
        print("Parse failed, raw output:", response.choices[0].message.content)
        result_list = []

    list_cache[scene_id] = result_list
    save_list_cache()

    return result_list

def find_close_objects(filtered_object_list, scene_id):
    valid_id = [obj["id"] for obj in filtered_object_list]
    bboxes = load_json(scene_bbox_path(scene_id))
    bbox_list = []
    for bbox in bboxes:
        if(bbox["object_id"] in valid_id):
            bbox_list.append(bbox)

    if len(bbox_list) < 2:
        return None, None

    centers = [np.array(b["bbox_center"]) for b in bbox_list]

    min_dist = float("inf")
    closest_pair = None

    for i in range(len(centers)):
        for j in range(i+1, len(centers)):
            dist = np.linalg.norm(centers[i] - centers[j])
            if dist < min_dist:
                min_dist = dist
                closest_pair = (bbox_list[i], bbox_list[j])

    return closest_pair[0], closest_pair[1]

def obb_to_2d_polygon(center, lengths):

    corners_3d = bbox_center_length_to_corners(center, lengths)
    corners_2d = np.array(corners_3d)[:, :2]

    corners_2d = np.unique(
        np.round(corners_2d, 6),
        axis=0
    )

    center2d = corners_2d.mean(axis=0)

    angles = np.arctan2(
        corners_2d[:,1] - center2d[1],
        corners_2d[:,0] - center2d[0]
    )

    corners_2d = corners_2d[np.argsort(angles)]

    return Polygon(corners_2d)

def is_inside_enclosed_space(point, wall_list, ray_length=100.0):

    px, py = point[0], point[1]
    wall_polygons = []
    for wall in wall_list:
        poly = obb_to_2d_polygon(wall["bbox_center"], wall["bbox_length"])
        wall_polygons.append(poly)
    if len(wall_polygons) == 0:
        return True
    wall_union = unary_union(wall_polygons)
    directions = [
        (1, 0), 
        (-1, 0), 
        (0, 1), 
        (0, -1), 
    ]

    for dx, dy in directions:
        ray = LineString([
            (px, py),
            (px + dx * ray_length, py + dy * ray_length)
        ])

        inter = ray.intersection(wall_union)
        if inter.is_empty:
            return False
    return True

def is_point_in_polygon(px, py, segments):

    polygons = build_polygons_from_segments(segments)
    
    if not polygons:
        return True
    
    for polygon in polygons:
        if point_in_polygon_ray_casting(px, py, polygon):
            return True
    
    return False

def build_polygons_from_segments(segments):

    if len(segments) < 3:
        return []
    
    points = []
    for seg in segments:
        points.append(seg[0])
        points.append(seg[1])
    
    points = list(set(points))
    
    if len(points) < 3:
        return []
    
    from scipy.spatial import ConvexHull
    import numpy as np
    
    points_array = np.array(points)
    try:
        hull = ConvexHull(points_array)
        polygon = [points_array[vertex] for vertex in hull.vertices]
        return [polygon]
    except:
        return []

def point_in_polygon_ray_casting(px, py, polygon):
    inside = False
    n = len(polygon)
    
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        
        if ((y1 > py) != (y2 > py)) and \
           (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1):
            inside = not inside
    
    return inside

def point_in_obb(point, bbox_center, bbox_length, bbox_axes):

    point = np.asarray(point, dtype=float)
    center = np.asarray(bbox_center, dtype=float)
    lengths = np.asarray(bbox_length, dtype=float)
    d = point - center
    for i in range(3):
        if abs(d[i]) > lengths[i] / 2.0:
            return False

    return True


def look_at_yaw_pitch(agent_pos, target_xyz, eye_height: float = 0.0):
    origin_z = float(agent_pos[2]) + float(eye_height)
    dx = float(target_xyz[0]) - float(agent_pos[0])
    dy = float(target_xyz[1]) - float(agent_pos[1])
    dz = float(target_xyz[2]) - origin_z
    horizontal = math.hypot(dx, dy)
    if horizontal <= 1e-6 and abs(dz) <= 1e-6:
        return None
    yaw_rad = math.atan2(dy, dx) if horizontal > 1e-6 else 0.0
    pitch_rad = math.atan2(dz, max(horizontal, 1e-6))
    return yaw_rad, pitch_rad


def placement_template(scene_id, rng, decimals=2):

    object_list = single_object_list(get_object_list(scene_id))
    filtered_object_list = placeable_object_list(scene_id, object_list)
    if len(filtered_object_list) == 0:
        return None, None, None, None
    object = rng.choice(filtered_object_list)
    size = rng.randint(10, 50) * 0.01
    size = round(size, decimals)

    question = f"Would I be able to place an object with a diameter of {size} meters on the nearest {object['cls']}?"  
    position = valid_position_nearby_object(scene_id, object["id"])

    if position is None:
        return None, None, None, None

    return question, position, object["id"], size


def find_largest_inscribed_circle(poly, resolution=100):

    minx, miny, maxx, maxy = poly.bounds

    xs = np.linspace(minx, maxx, resolution + 1)
    ys = np.linspace(miny, maxy, resolution + 1)

    best_point = None
    best_radius = -1

    center_x = (maxx + minx) / 2
    center_y = (maxy + miny) / 2
    xs_sorted = sorted(xs, key=lambda v: abs(v - center_x))
    ys_sorted = sorted(ys, key=lambda v: abs(v - center_y))

    for x in xs_sorted:
        for y in ys_sorted:

            p = Point(x, y)

            if not poly.contains(p):
                continue

            dist = poly.boundary.distance(p)


            if dist > (best_radius + 0.001): 
                best_radius = dist
                best_point = p

    return best_point, best_radius

def get_obb_top_bottom(center, lengths):

    center = np.asarray(center, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    top = center + lengths / 2
    bottom = center - lengths / 2

    return top[2], bottom[2]

def placement_answer(scene_id, object_id, diameter):

    if object_id is None:
        return

    bboxes = load_json(scene_bbox_path(scene_id))
    target = None
    target_top = None

    for bbox_info in bboxes:

        if bbox_info["object_id"] != object_id:
            continue

        rect = obb_to_2d_polygon(
            bbox_info["bbox_center"],
            bbox_info["bbox_length"]
        )

        target = {
            "bbox": bbox_info,
            "poly": rect
        }

        target_top, target_bottom = get_obb_top_bottom(
            bbox_info["bbox_center"],
            bbox_info["bbox_length"],
        )

        break

    if target is None:
        raise ValueError(f"object_id {object_id} not found")

    occupy = []

    for bbox_info in bboxes:

        if bbox_info["object_id"] == object_id:
            continue

        obj_top, obj_bottom = get_obb_top_bottom(
            bbox_info["bbox_center"],
            bbox_info["bbox_length"],
        )

        if abs(obj_bottom - target_top) > 0.3:
            continue

        rect = obb_to_2d_polygon(
            bbox_info["bbox_center"],
            bbox_info["bbox_length"]
        )

        occupy.append(rect)

    target_poly = target["poly"]

    occupied_union = unary_union(occupy)

    free_region = target_poly.difference(occupied_union)

    best_point = None
    max_radius = 0.0

    if not free_region.is_empty:

        if free_region.geom_type == "Polygon":

            best_point, max_radius = find_largest_inscribed_circle(
                free_region,
                resolution=120
            )

        elif free_region.geom_type == "MultiPolygon":

            for poly in free_region.geoms:

                point, radius = find_largest_inscribed_circle(
                    poly,
                    resolution=120
                )
                

                if radius > max_radius:
                    max_radius = radius
                    best_point = point

    max_diameter = max_radius * 2
    can_place = max_diameter >= diameter
    placement_point = None
    if best_point:
        px, py = best_point.x, best_point.y
        placement_point = [px, py, target_top]
    else:
        return None
    
    return {
        "can_place": can_place,
        "required_diameter": diameter,
        "max_diameter": max_diameter,
        "placement_point": placement_point,
        "target_bbox": target["bbox"]
    }

def random_agent_profile():
    return {
        "diameter": np.random.uniform(0.4, 0.6),
        "height":np.random.uniform(1.2, 1.8),
        "reach": np.random.uniform(0.5, 0.7)
    }


def yaw_pitch_rotation(yaw_deg, pitch_deg=0.0, decimals=2):
    return {
        "yaw": round(float(yaw_deg), decimals),
        "pitch": round(float(pitch_deg), decimals),
    }


def generate_questions(scene_id, count, seed, unique_objects, decimals, use_grounding=False):
    rng = random.Random(seed)
    samples = []
    attempts = 0
    max_attempts = count * 10

    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        question, position, object_id, diameter = placement_template(scene_id, rng, decimals=2)

        if question is None or position is None:
            continue

        reason = placement_answer(scene_id, object_id, diameter)

        if reason is None:
            continue

        target_box = reason["target_bbox"]
        pos = tuple(round(v, decimals) for v in position)

        yaw_pitch = look_at_yaw_pitch(position, target_box["bbox_center"], eye_height=target_box["bbox_center"][2])
        if yaw_pitch is None:
            continue

        yaw_rad, pitch_rad = yaw_pitch
        yaw_deg = round(math.degrees(yaw_rad), decimals)
        pitch_deg = round(math.degrees(pitch_rad), decimals)
        rot = yaw_pitch_rotation(yaw_deg, pitch_deg, decimals)

        target_bbox_center = tuple(round(v, decimals) for v in target_box["bbox_center"])
        placement_point = tuple(round(float(v), decimals) for v in reason["placement_point"])
        max_diameter = round(reason["max_diameter"], decimals)
        required_diameter = round(reason["required_diameter"], decimals)

        grounding = f"<grounding>The target is \"{target_box.get('class')}\", with bbox center {target_bbox_center}.</grounding> " if use_grounding else f"<grounding>The target is \"{target_box.get('class')}\".</grounding> "

        if reason["can_place"]:
            reasoning = (
                f"<reasoning>"
                f"The object requires a diameter of {required_diameter} m for placement. "
                f"Analyzing the top surface of the {target_box.get('class')}, the optimal placement point is at {placement_point}, "
                f"the largest available free space has a diameter of {max_diameter} m, "
                f"which is sufficient for the required diameter of {required_diameter} m. "
                f"</reasoning> "
            )
            answer_text = f"<answer>Yes, the placement point closest to the object's center is {placement_point}, and the maximum allowable diameter for placement is {max_diameter} m.</answer>"
        else:
            reasoning = (
                f"<reasoning>"
                f"The object requires a diameter of {required_diameter} m for placement. "
                f"Analyzing the top surface of the {target_box.get('class')}, the optimal placement point is at {placement_point}, "
                f"the largest available free space has a diameter of {max_diameter} m, "
                f"which is insufficient for the required diameter of {required_diameter} m."
                f"</reasoning> "
            )
            answer_text = f"<answer>No, the placement point closest to the object's center is {placement_point}, and the maximum allowable diameter for placement is {max_diameter} m.</answer>"

        answer = grounding + reasoning + answer_text

        samples.append({
            "scene_id": scene_id,
            "question": question,
            "situation": {
                "pos": pos,
                "rot": rot,
            },
            "answer": answer,
            "reason": reason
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
    samples = generate_questions(args.scene_id, args.count, args.seed, UNIQUE_OBJECTS, args.decimals, args.use_grounding)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    answer_out.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(samples_without_answers(samples), ensure_ascii=False, indent=2), encoding="utf-8")
    answer_out.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(samples)} questions to {out_path}")
    print(f"Wrote {len(samples)} answered questions to {answer_out}")


if __name__ == "__main__":
    main()
