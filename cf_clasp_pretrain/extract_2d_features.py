#!/usr/bin/env python3
"""Extract Chat-Scene-style DINOv2 video features for CLASP queries."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError
from transformers import AutoImageProcessor

KNOWN_BAD_SCENES = {"scene0154_00", "scene0636_00"}
NUM_QUERIES = 400


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--clasp-output-root", type=Path, required=True,
                   help="Root containing scene_outputs/train and scene_outputs/validation")
    p.add_argument("--scannet-2d-root", type=Path, required=True)
    p.add_argument("--dinov2-repo", type=Path, required=True)
    p.add_argument(
        "--dinov2-weights",
        type=Path,
        default=None,
        help="Local dinov2_vitl14_pretrain.pth (skip torch.hub download when set)",
    )
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--train-split", type=Path, required=True)
    p.add_argument("--val-split", type=Path, required=True)
    p.add_argument("--split", choices=["train", "val", "validation", "all"], default="all")
    p.add_argument("--scene", action="append", default=[])
    p.add_argument("--scene-list", type=Path)
    p.add_argument("--include-known-bad", action="store_true")
    p.add_argument("--reference-3d-features", type=Path,
                   help="Existing repro 3D feature file used to verify query order")
    p.add_argument("--min-query-mean-cosine", type=float, default=0.99)
    p.add_argument("--min-query-identity-fraction", type=float, default=0.95)
    p.add_argument("--processor", default="facebook/dinov2-large")
    p.add_argument("--allow-processor-download", action="store_true")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--gpu", default="0")
    p.add_argument("--device", default="cuda")
    p.add_argument("--depth-scale", type=float, default=1000.0)
    p.add_argument("--visibility-threshold", type=float, default=0.25)
    p.add_argument("--cut-bound", type=int, default=10)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--verify-queries-only", action="store_true")
    p.add_argument("--no-aggregate", action="store_true")
    p.add_argument("--final-output", type=Path)
    p.add_argument(
        "--unalign-coords",
        action="store_true",
        help="Map axis-aligned point coords back to raw ScanNet world using inv(axisAlignment) before pose projection",
    )
    p.add_argument(
        "--scans-root",
        type=Path,
        default=None,
        help="ScanNet scans root containing <scene>/<scene>.txt with axisAlignment (required with --unalign-coords)",
    )
    return p.parse_args()


def load_torch(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_scene_records(args: argparse.Namespace) -> list[tuple[str, str]]:
    train = args.train_split.read_text().split()
    val = args.val_split.read_text().split()
    split = "val" if args.split == "validation" else args.split
    records = (
        [(s, "train") for s in train] if split == "train" else
        [(s, "validation") for s in val] if split == "val" else
        [(s, "train") for s in train] + [(s, "validation") for s in val]
    )
    if not args.include_known_bad:
        records = [record for record in records if record[0] not in KNOWN_BAD_SCENES]
    explicit = set(args.scene)
    if args.scene_list:
        explicit.update(args.scene_list.read_text().split())
    if explicit:
        known = set(train) | set(val)
        missing = explicit - known
        if missing:
            raise KeyError(f"Scenes absent from train/val splits: {sorted(missing)}")
        records = [record for record in records if record[0] in explicit]
    if not records:
        raise RuntimeError("No scenes selected")
    return sorted(records)


def unpack_masks(value: dict) -> np.ndarray:
    if "pred_masks_packed" in value:
        array = np.unpackbits(
            value["pred_masks_packed"].cpu().numpy(), axis=0,
            count=int(value["pred_masks_num_points"]),
        ).astype(bool, copy=False)
    elif "pred_masks_full" in value:
        array = value["pred_masks_full"].bool().cpu().numpy()
    else:
        raise KeyError("Scene output has neither packed nor full masks")
    if array.ndim != 2 or array.shape[1] != NUM_QUERIES:
        raise RuntimeError(f"Expected masks [N,{NUM_QUERIES}], got {array.shape}")
    return array




def read_axis_alignment(scene_txt: Path) -> np.ndarray:
    for line in scene_txt.read_text().splitlines():
        if line.startswith("axisAlignment"):
            values = line.split("=", 1)[1].split()
            if len(values) != 16:
                raise RuntimeError(f"Invalid axisAlignment in {scene_txt}")
            return np.asarray([float(v) for v in values], dtype=np.float64).reshape(4, 4)
    raise RuntimeError(f"axisAlignment missing: {scene_txt}")


def unalign_coords(coords: np.ndarray, axis_alignment: np.ndarray) -> np.ndarray:
    """Map axis-aligned xyz back to raw ScanNet world: X_raw = inv(A) @ X_aligned."""
    inv = np.linalg.inv(axis_alignment)
    ones = np.ones((coords.shape[0], 1), dtype=np.float64)
    homo = np.concatenate([coords.astype(np.float64, copy=False), ones], axis=1)
    return (homo @ inv.T)[:, :3]

def numeric_stem(path: Path) -> int:
    return int(path.stem)


def project_visible_points(
    coords: np.ndarray, camera_to_world: np.ndarray, depth_m: np.ndarray,
    intrinsics: np.ndarray, cut_bound: int, visibility_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords_h = np.concatenate(
        [coords, np.ones((coords.shape[0], 1), dtype=coords.dtype)], axis=1
    ).T
    camera = np.linalg.inv(camera_to_world) @ coords_h
    pixel_x = np.round(camera[0] * intrinsics[0, 0] / camera[2] + intrinsics[0, 2]).astype(np.int64)
    pixel_y = np.round(camera[1] * intrinsics[1, 1] / camera[2] + intrinsics[1, 2]).astype(np.int64)
    height, width = depth_m.shape
    inside = (
        (pixel_x >= cut_bound) & (pixel_y >= cut_bound)
        & (pixel_x < width - cut_bound) & (pixel_y < height - cut_bound)
    )
    inside_ids = np.flatnonzero(inside)
    visible = np.zeros(coords.shape[0], dtype=bool)
    if inside_ids.size:
        depth_cur = depth_m[pixel_y[inside_ids], pixel_x[inside_ids]]
        visible[inside_ids] = (
            np.abs(depth_cur - camera[2, inside_ids]) <= visibility_threshold * depth_cur
        )
    return visible, pixel_y, pixel_x


@torch.inference_mode()
def extract_patch_features(
    image_paths: list[Path], processor, model: torch.nn.Module,
    batch_size: int, device: torch.device,
) -> torch.Tensor:
    batches = []
    for start in range(0, len(image_paths), batch_size):
        images = []
        for path in image_paths[start:start + batch_size]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        patch_tokens = model.forward_features(pixel_values)["x_norm_patchtokens"]
        grid = math.isqrt(patch_tokens.shape[1])
        if grid * grid != patch_tokens.shape[1]:
            raise RuntimeError(f"Non-square patch token count: {patch_tokens.shape[1]}")
        batches.append(
            patch_tokens.detach().cpu().float().reshape(
                -1, grid, grid, patch_tokens.shape[-1]
            )
        )
        del inputs, pixel_values, patch_tokens, images
    result = torch.cat(batches, dim=0)
    if tuple(result.shape[1:]) != (16, 16, 1024):
        raise RuntimeError(f"Expected patch features [F,16,16,1024], got {tuple(result.shape)}")
    return result


def verify_query_order(
    scene: str, scene_output: dict, reference_3d: dict | None,
    min_mean_cosine: float, min_identity_fraction: float,
) -> dict:
    if reference_3d is None:
        return {"checked": False}
    current = scene_output["queries_hidden_state"].float()
    reference = torch.stack([
        reference_3d[f"{scene}_{i:02d}"].float() for i in range(NUM_QUERIES)
    ])
    current_norm = torch.nn.functional.normalize(current, dim=1)
    reference_norm = torch.nn.functional.normalize(reference, dim=1)
    similarity = current_norm @ reference_norm.T
    direct = similarity.diag()
    rows, cols = linear_sum_assignment((-similarity).numpy())
    identity_fraction = float(np.mean(rows == cols))
    result = {
        "checked": True, "minimum": float(direct.min()),
        "mean": float(direct.mean()), "median": float(direct.median()),
        "hungarian_identity_fraction": identity_fraction,
        "hungarian_nonidentity_pairs": [
            [int(row), int(col), float(similarity[row, col])]
            for row, col in zip(rows, cols) if row != col
        ],
    }
    if (
        not torch.isfinite(direct).all()
        or float(direct.mean()) < min_mean_cosine
        or identity_fraction < min_identity_fraction
    ):
        raise RuntimeError(
            f"{scene}: direct 3D query correspondence failed: {result}; "
            "do not generate video features with mismatched masks"
        )
    return result


def valid_scene_file(path: Path, scene: str) -> bool:
    if not path.exists():
        return False
    try:
        value = load_torch(path)
        return (
            isinstance(value, dict)
            and all(key.startswith(scene + "_") for key in value)
            and all(tuple(feature.shape) == (1024,) for feature in value.values())
            and all(torch.isfinite(feature).all() for feature in value.values())
        )
    except Exception:
        return False


def extract_scene(
    scene: str, split: str, args: argparse.Namespace, processor,
    model: torch.nn.Module, device: torch.device, intrinsics: np.ndarray,
    reference_3d: dict | None,
) -> tuple[Path, dict]:
    output_path = args.output_root / "scene_features" / split / f"{scene}.pt"
    diagnostics_path = args.output_root / "diagnostics" / split / f"{scene}.json"
    if valid_scene_file(output_path, scene) and not args.overwrite:
        return output_path, {"scene_id": scene, "split": split, "status": "skipped_existing"}

    scene_path = args.clasp_output_root / "scene_outputs" / split / f"{scene}.pth"
    if not scene_path.exists():
        raise FileNotFoundError(scene_path)
    scene_output = load_torch(scene_path)
    query_check = verify_query_order(
        scene, scene_output, reference_3d,
        args.min_query_mean_cosine, args.min_query_identity_fraction,
    )
    masks = unpack_masks(scene_output)
    npy_path = Path(scene_output["npy_path"])
    points = np.load(npy_path, mmap_mode="r")
    coords = np.asarray(points[:, :3], dtype=np.float64)
    if masks.shape[0] != coords.shape[0]:
        raise RuntimeError(f"{scene}: masks/points mismatch {masks.shape[0]} != {coords.shape[0]}")
    unalign_meta = {"enabled": False}
    if args.unalign_coords:
        if args.scans_root is None:
            raise ValueError("--unalign-coords requires --scans-root")
        scene_txt = args.scans_root / scene / f"{scene}.txt"
        if not scene_txt.exists():
            raise FileNotFoundError(scene_txt)
        axis_alignment = read_axis_alignment(scene_txt)
        coords = unalign_coords(coords, axis_alignment)
        unalign_meta = {
            "enabled": True,
            "scene_txt": str(scene_txt),
            "coords_mean_after": coords.mean(axis=0).tolist(),
        }
    # Query masks are sparse. Indexing only a query's own points is exactly
    # equivalent to `visible & masks[:, query_id]`, while avoiding 400 full
    # point-cloud scans for every camera frame.
    query_point_indices = [
        np.flatnonzero(masks[:, query_id]) for query_id in range(NUM_QUERIES)
    ]

    scene_2d = args.scannet_2d_root / scene
    image_paths = sorted((scene_2d / "color").glob("*.jpg"), key=numeric_stem)
    if not image_paths:
        raise FileNotFoundError(f"No RGB frames in {scene_2d / 'color'}")
    patch_features = extract_patch_features(
        image_paths, processor, model, args.batch_size, device
    )

    per_query = defaultdict(list)
    visible_counts = defaultdict(list)
    invalid_poses = 0
    for frame_index, image_path in enumerate(image_paths):
        frame_id = numeric_stem(image_path)
        depth_path = scene_2d / "depth" / f"{frame_id}.png"
        pose_path = scene_2d / "pose" / f"{frame_id}.txt"
        if not depth_path.exists() or not pose_path.exists():
            raise FileNotFoundError(f"Missing depth/pose for {scene} frame {frame_id}")
        depth_m = imageio.imread(depth_path).astype(np.float64) / args.depth_scale
        pose = np.loadtxt(pose_path)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            invalid_poses += 1
            continue
        visible, pixel_y, pixel_x = project_visible_points(
            coords, pose, depth_m, intrinsics, args.cut_bound, args.visibility_threshold
        )
        if not visible.any():
            continue
        height, width = depth_m.shape
        delta_h, delta_w = height // 16, width // 16
        for query_id in range(NUM_QUERIES):
            query_ids = query_point_indices[query_id]
            overlap_ids = query_ids[visible[query_ids]]
            count = int(overlap_ids.size)
            if count < 3:
                continue
            projected = np.stack([pixel_y[overlap_ids], pixel_x[overlap_ids]], axis=1)
            try:
                hull = ConvexHull(projected)
            except QhullError:
                continue
            area = float(hull.volume)
            if area < delta_h * delta_w:
                continue
            hull_points = projected[hull.vertices]
            row0, col0 = hull_points.min(axis=0)
            row1, col1 = hull_points.max(axis=0)
            crop = patch_features[
                frame_index,
                row0 // delta_h:(row1 + delta_h - 1) // delta_h,
                col0 // delta_w:(col1 + delta_w - 1) // delta_w,
            ]
            if crop.numel() == 0:
                continue
            per_query[query_id].append((area, crop.flatten(0, 1).mean(0)))
            visible_counts[query_id].append(count)

    features = {}
    query_diagnostics = {}
    for query_id in range(NUM_QUERIES):
        observations = per_query.get(query_id, [])
        if observations:
            total_area = sum(area for area, _ in observations)
            feature = sum(
                (area / total_area) * view_feature.float()
                for area, view_feature in observations
            )
            features[f"{scene}_{query_id:02d}"] = feature.contiguous()
        query_diagnostics[f"{query_id:02d}"] = {
            "mask_points": int(masks[:, query_id].sum()),
            "valid_views": len(observations),
            "total_hull_area": float(sum(area for area, _ in observations)),
            "visible_point_counts": visible_counts.get(query_id, []),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".pt.tmp")
    torch.save(features, temporary)
    os.replace(temporary, output_path)
    diagnostics = {
        "scene_id": scene, "split": split, "status": "written",
        "scene_output": str(scene_path), "npy": str(npy_path),
        "frames": len(image_paths), "invalid_poses": invalid_poses,
        "feature_count": len(features), "feature_shape": [1024],
        "query_correspondence": query_check,
        "query_diagnostics": query_diagnostics,
        "unalign_coords": unalign_meta,
    }
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_json = diagnostics_path.with_suffix(".json.tmp")
    temporary_json.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    os.replace(temporary_json, diagnostics_path)
    return output_path, diagnostics


def aggregate(records: list[tuple[str, str]], args: argparse.Namespace) -> Path:
    features = {}
    counts = Counter()
    for scene, split in records:
        path = args.output_root / "scene_features" / split / f"{scene}.pt"
        if not valid_scene_file(path, scene):
            raise RuntimeError(f"Missing or invalid scene feature file: {path}")
        value = load_torch(path)
        overlap = set(features) & set(value)
        if overlap:
            raise RuntimeError(f"Duplicate feature keys: {sorted(overlap)[:5]}")
        for key, feature in value.items():
            features[key] = feature.float().contiguous()
        counts[split] += len(value)
    output = args.final_output or args.output_root / "final" / "scannet_clasp_videofeats_repro.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(features, temporary)
    os.replace(temporary, output)
    report = {
        "selected_scenes": len(records), "feature_keys": len(features),
        "split_feature_keys": dict(counts), "feature_shape": [1024],
        "dtype": "torch.float32", "output": str(output),
    }
    output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return output


def verify_all_queries(
    records: list[tuple[str, str]], args: argparse.Namespace, reference_3d: dict,
) -> Path:
    results = []
    for index, (scene, split) in enumerate(records, 1):
        scene_path = args.clasp_output_root / "scene_outputs" / split / f"{scene}.pth"
        if not scene_path.exists():
            raise FileNotFoundError(scene_path)
        value = load_torch(scene_path)
        result = verify_query_order(
            scene, value, reference_3d,
            args.min_query_mean_cosine, args.min_query_identity_fraction,
        )
        result.update({"scene_id": scene, "split": split})
        results.append(result)
        if index % 100 == 0 or index == len(records):
            print(f"query verification {index}/{len(records)}", flush=True)
    means = np.asarray([r["mean"] for r in results])
    identities = np.asarray([r["hungarian_identity_fraction"] for r in results])
    report = {
        "scene_count": len(results),
        "direct_mean_cosine": {
            "minimum_scene_mean": float(means.min()),
            "mean_of_scene_means": float(means.mean()),
            "median_of_scene_means": float(np.median(means)),
        },
        "hungarian_identity_fraction": {
            "minimum": float(identities.min()),
            "mean": float(identities.mean()),
            "fully_identity_scenes": int((identities == 1.0).sum()),
        },
        "scenes": results,
    }
    output = args.output_root / "query_correspondence_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({k: report[k] for k in report if k != "scenes"}, indent=2))
    print(f"query correspondence report={output}")
    return output


def main() -> None:
    args = parse_args()
    if args.unalign_coords and args.scans_root is None:
        raise ValueError("--unalign-coords requires --scans-root")
    records = read_scene_records(args)
    if args.aggregate_only:
        aggregate(records, args)
        return
    if args.verify_queries_only:
        if not args.reference_3d_features:
            raise ValueError("--verify-queries-only requires --reference-3d-features")
        verify_all_queries(records, args, load_torch(args.reference_3d_features))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    torch.manual_seed(1457)
    np.random.seed(1457)
    device = torch.device(args.device)
    intrinsics = np.loadtxt(args.scannet_2d_root / "intrinsics.txt")
    reference_3d = load_torch(args.reference_3d_features) if args.reference_3d_features else None
    processor = AutoImageProcessor.from_pretrained(
        args.processor, local_files_only=not args.allow_processor_download
    )
    model = torch.hub.load(
        str(args.dinov2_repo),
        "dinov2_vitl14",
        source="local",
        pretrained=args.dinov2_weights is None,
    )
    if args.dinov2_weights is not None:
        weights_path = Path(args.dinov2_weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing DINOv2 weights: {weights_path}")
        try:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state, strict=True)
        print(f"loaded DINOv2 weights from {weights_path}", flush=True)
    model = model.to(device).eval()
    print(f"selected scenes={len(records)} device={device}")
    for index, (scene, split) in enumerate(records, 1):
        path, diagnostics = extract_scene(
            scene, split, args, processor, model, device, intrinsics, reference_3d
        )
        print(
            f"[{index}/{len(records)}] {scene} {diagnostics['status']} "
            f"features={diagnostics.get('feature_count', 'existing')} path={path}",
            flush=True,
        )
    if not args.no_aggregate:
        aggregate(records, args)


if __name__ == "__main__":
    main()
