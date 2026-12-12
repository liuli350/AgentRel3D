import csv
import json
import numpy as np
from pathlib import Path

CSV_PATH = "" # TODO .\REAL-500\rh_lblscene_bboxes.csv
OUTPUT_DIR = "" # TODO .\REAL-500\bbox_by_scene

def build_rotation_matrix(yaw, pitch, roll):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)

    # Rz(yaw) * Ry(pitch) * Rx(roll)
    R = np.array([
        [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
        [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
        [-sp,    cp*sr,             cp*cr           ]
    ])
    return R

def calculate_obb_extent(corner1, corner2, R):
    D = corner2 - corner1
    ux = R[:, 0]
    uy = R[:, 1]
    uz = R[:, 2]

    Lx = abs(np.dot(D, ux))
    Ly = abs(np.dot(D, uy))
    Lz = abs(np.dot(D, uz))

    return [Lx, Ly, Lz]

def export_bboxes_by_scene(csv_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenes = {}

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        i = 0
        for row in reader:
            scene_id = int(row['scene_id'])

            R = build_rotation_matrix(
                float(row['bb_pose_yaw']),
                float(row['bb_pose_pitch']),
                float(row['bb_pose_roll'])
            )

            corner1 = np.array([
                float(row['bb_corner1_x']),
                float(row['bb_corner1_y']),
                float(row['bb_corner1_z'])
            ])
            corner2 = np.array([
                float(row['bb_corner2_x']),
                float(row['bb_corner2_y']),
                float(row['bb_corner2_z'])
            ])
            extent = calculate_obb_extent(corner1, corner2, R)

            bbox_data = {
                'object_id': int(row['object_id']) if row['object_id'].strip() else i,
                'class': row['object_name'].rsplit('_', 1)[0] if '_' in row['object_name'] else row['object_name'],
                'bbox_center': [
                    float(row['bb_pose_x']),
                    float(row['bb_pose_y']),
                    float(row['bb_pose_z'])
                ],
                'bbox_length': extent,
                'rotation_matrix': R.tolist()
            }

            if scene_id not in scenes:
                scenes[scene_id] = []
            scenes[scene_id].append(bbox_data)

            i += 1

    for scene_id, bboxes in scenes.items():
        output_file = output_dir / f'{scene_id}_scene_bboxes.json'

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(bboxes, f, indent=2, ensure_ascii=False)

    return scenes

if __name__ == '__main__':
    csv_path = CSV_PATH
    output_dir = OUTPUT_DIR

    scenes = export_bboxes_by_scene(csv_path, output_dir)

