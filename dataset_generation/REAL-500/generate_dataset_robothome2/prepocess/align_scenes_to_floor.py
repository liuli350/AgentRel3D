import json
import numpy as np
from pathlib import Path
import os

BBOX_DIR = "" # TODO .\REAL-500\bbox_by_scene
SCENE_DIR = "" # TODO .\REAL-500\scene

def load_bboxes(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_bboxes(bboxes, json_path):
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(bboxes, f, indent=2)


def find_floor_rotation(bboxes):
    for bbox in bboxes:
        if 'floor' in bbox.get('class', '').lower():
            return np.array(bbox['rotation_matrix'])
    return None


def compute_aligned_bbox(bbox, inv_floor_rotation):
    center = np.array(bbox['bbox_center'])
    extent = np.array(bbox['bbox_length'])
    rotation = np.array(bbox['rotation_matrix'])

    new_center = inv_floor_rotation @ center

    new_rotation = inv_floor_rotation @ rotation

    corners_local = np.array([
        [-1, -1, -1],
        [-1, -1,  1],
        [-1,  1, -1],
        [-1,  1,  1],
        [ 1, -1, -1],
        [ 1, -1,  1],
        [ 1,  1, -1],
        [ 1,  1,  1],
    ]) * extent

    corners_world = (new_rotation @ corners_local.T).T + new_center
    min_corner = corners_world.min(axis=0)
    max_corner = corners_world.max(axis=0)

    aligned_center = (min_corner + max_corner) / 2
    aligned_extent = (max_corner - min_corner) / 2

    aligned_bbox = bbox.copy()
    aligned_bbox['bbox_center'] = aligned_center.tolist()
    aligned_bbox['bbox_length'] = aligned_extent.tolist()
    aligned_bbox['rotation_matrix'] = np.eye(3).tolist()

    return aligned_bbox


def align_bboxes(input_json_path, output_json_path):

    bboxes = load_bboxes(input_json_path)

    floor_rotation = find_floor_rotation(bboxes)
    if floor_rotation is None:
        return None

    inv_floor_rotation = np.linalg.inv(floor_rotation)

    aligned_bboxes = []
    for bbox in bboxes:
        aligned_bbox = compute_aligned_bbox(bbox, inv_floor_rotation)
        aligned_bboxes.append(aligned_bbox)

    save_bboxes(aligned_bboxes, output_json_path)

    return inv_floor_rotation


def align_point_cloud(input_txt_path, output_txt_path, inv_floor_rotation):

    with open(input_txt_path, 'r') as f_in, open(output_txt_path, 'w') as f_out:
        header_lines = []
        for line in f_in:
            if line.startswith('#'):
                f_out.write(line)
                header_lines.append(line)
            else:
                num_points = int(line.strip())
                f_out.write(f"{num_points}\n")
                break

        for line in f_in:
            parts = line.strip().split()
            if len(parts) < 6:
                continue

            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            r, g, b = parts[3], parts[4], parts[5]

            point = np.array([x, y, z])
            transformed_point = inv_floor_rotation @ point

            f_out.write(f"{round(transformed_point[0], 6)} {round(transformed_point[1], 6)} {round(transformed_point[2], 6)} {r} {g} {b}\n")



def process_all_scenes():
    bbox_dir = Path(BBOX_DIR)
    scene_dir = Path(SCENE_DIR)

    all_bbox_files = bbox_dir.glob("*_scene_bboxes.json")
    bbox_files = sorted([f for f in all_bbox_files if 'aligned' not in f.stem])

    scene_rotations = {}

    for bbox_file in bbox_files:
        scene_id = bbox_file.stem.replace('scene_', '').replace('_bboxes', '')

        output_file = bbox_dir / f"{scene_id}_scene_aligned_bboxes.json"

        if output_file.exists():
            bboxes = load_bboxes(bbox_file)
            floor_rotation = find_floor_rotation(bboxes)
            if floor_rotation is not None:
                inv_rotation = np.linalg.inv(floor_rotation)
                scene_rotations[scene_id] = inv_rotation
            continue

        inv_rotation = align_bboxes(bbox_file, output_file)

        if inv_rotation is not None:
            scene_rotations[scene_id] = inv_rotation

    scene_files = sorted(scene_dir.glob("**/[0-9]*_scene.txt"))

    for scene_file in scene_files:
        scene_id = scene_file.stem.replace('_scene', '')

        if scene_id not in scene_rotations:
            continue

        output_file = scene_file.parent / f"{scene_id}_scene_aligned.txt"

        align_point_cloud(scene_file, output_file, scene_rotations[scene_id])

if __name__ == "__main__":
    process_all_scenes()
