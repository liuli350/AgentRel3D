from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from align_scannet_pointcloud import (
    apply_axis_alignment,
    find_one,
    parse_axis_alignment,
    read_ply_vertices,
    scene_dirs_from_input,
)


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def xyz_from_ply(ply_path):
    vertices, _ = read_ply_vertices(ply_path)
    return np.column_stack(
        [
            vertices["x"].astype(np.float64),
            vertices["y"].astype(np.float64),
            vertices["z"].astype(np.float64),
        ]
    )


def aligned_xyz_for_scene(scene_dir, aligned_ply):
    scene_id = scene_dir.name
    if aligned_ply is not None:
        return xyz_from_ply(aligned_ply)

    meta_path = find_one(scene_dir, [f"{scene_id}.txt", "*.txt"], "metadata txt")
    ply_path = find_one(scene_dir, [f"{scene_id}_vh_clean_2.ply", "*_vh_clean_2.ply"], "mesh ply")
    axis_alignment = parse_axis_alignment(meta_path)
    vertices, _ = read_ply_vertices(ply_path)
    return apply_axis_alignment(vertices, axis_alignment)


def build_segment_index(seg_indices):
    segment_to_vertices: dict[int, list[int]] = {}
    for vertex_index, segment_id in enumerate(seg_indices):
        segment_to_vertices.setdefault(int(segment_id), []).append(vertex_index)
    return segment_to_vertices


def build_scene_bboxes(scene_dir, aligned_ply):
    scene_id = scene_dir.name
    aggregation_path = find_one(scene_dir, [f"{scene_id}.aggregation.json", "*.aggregation.json"], "aggregation json")
    segs_path = find_one(scene_dir, [f"{scene_id}_vh_clean_2*.segs.json", "*.segs.json"], "segmentation json")

    xyz = aligned_xyz_for_scene(scene_dir, aligned_ply)
    aggregation = load_json(aggregation_path)
    segs = load_json(segs_path)
    seg_indices = segs.get("segIndices")
    if not isinstance(seg_indices, list):
        raise ValueError(f"segIndices missing or invalid: {segs_path}")
    if len(seg_indices) != len(xyz):
        raise ValueError(
            f"segIndices length ({len(seg_indices)}) does not match vertex count ({len(xyz)}) in {scene_dir}"
        )

    segment_to_vertices = build_segment_index(seg_indices)
    results: list[dict] = []
    for group in aggregation.get("segGroups", []):
        vertex_indices: list[int] = []
        for segment_id in group.get("segments", []):
            vertex_indices.extend(segment_to_vertices.get(int(segment_id), []))
        if not vertex_indices:
            continue

        object_xyz = xyz[np.asarray(vertex_indices, dtype=np.int64)]
        min_xyz = object_xyz.min(axis=0)
        max_xyz = object_xyz.max(axis=0)
        center = (min_xyz + max_xyz) / 2.0
        length = max_xyz - min_xyz

        object_id = int(group.get("objectId", group.get("id", len(results))))
        label = str(group.get("label", "object"))
        result = {
            "object_id": object_id,
            "class": label,
            "bbox_center": center.tolist(),
            "bbox_length": length.tolist(),
        }
        results.append(result)

    results.sort(key=lambda item: item["object_id"])
    return results


def default_out_path(scene_dir):
    return scene_dir / f"{scene_dir.name}_aligned_bbox.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, help="A ScanNet scene folder or the scans folder.")
    parser.add_argument("--scene-id", default=None, help="Optional scene id when path is the scans folder.")
    parser.add_argument("--aligned-ply", type=Path, default=None, help="Optional already aligned point PLY for one scene.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path. Only valid for one scene.")
    args = parser.parse_args()

    scene_dirs = scene_dirs_from_input(args.path.resolve(), args.scene_id)
    if not scene_dirs:
        raise FileNotFoundError(f"No ScanNet scenes found under {args.path}")
    if args.aligned_ply and len(scene_dirs) != 1:
        raise ValueError("--aligned-ply can only be used for a single scene")
    if args.out and len(scene_dirs) != 1:
        raise ValueError("--out can only be used for a single scene")

    for scene_dir in scene_dirs:
        bboxes = build_scene_bboxes(scene_dir, args.aligned_ply.resolve() if args.aligned_ply else None)
        out_path = args.out.resolve() if args.out else default_out_path(scene_dir)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bboxes, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] {scene_dir.name}: {len(bboxes)} boxes -> {out_path}")


if __name__ == "__main__":
    main()
