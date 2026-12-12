#!/usr/bin/env python3
"""Export all 400 CF-CLASP query/mask pairs."""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.multiprocessing as mp
import yaml
from tqdm import tqdm

from cf_clasp.data import SCANNET_EMPTY_GT_SCENES
from cf_clasp.exporting import (
    EXPORT_VERSION,
    export_one_scene,
    load_export_model,
    sha256_file,
    valid_scene_output,
)


def _expand_env(value):
    if not isinstance(value, str):
        return value

    def repl(match):
        key = match.group(1)
        if key not in os.environ:
            raise RuntimeError(
                f"Missing environment variable for config placeholder: {key}"
            )
        return os.environ[key]

    return re.sub(r"\$\{([A-Z0-9_]+)\}", repl, value)


def _expand_cfg(node):
    if isinstance(node, dict):
        return {key: _expand_cfg(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_expand_cfg(value) for value in node]
    return _expand_env(node)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/scannet_400q.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scene-root")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--export-prefix", required=True)
    parser.add_argument("--split", choices=["train", "val", "validation", "all"], default="all")
    parser.add_argument("--scene", action="append", default=[])
    parser.add_argument("--scene-list", type=Path)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--expect-completed-epochs", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return _expand_cfg(yaml.safe_load(handle))


def list_scenes(scene_root: Path, split: str) -> List[Tuple[str, str, str]]:
    prefix = "val" if split in ("val", "validation") else "train"
    export_split = "validation" if prefix == "val" else "train"
    directory = scene_root / prefix
    return [(path.name, str(path.resolve()), export_split)
            for path in sorted(directory.iterdir()) if path.is_dir()]


def select_scenes(cfg: dict, args: argparse.Namespace) -> List[Tuple[str, str, str]]:
    root = Path(args.scene_root or cfg["data"]["scene_root"])
    scenes: List[Tuple[str, str, str]] = []
    if args.split in ("train", "all"):
        scenes.extend(list_scenes(root, "train"))
    if args.split in ("val", "validation", "all"):
        scenes.extend(list_scenes(root, "val"))
    explicit = set(args.scene)
    if args.scene_list:
        explicit.update(args.scene_list.read_text(encoding="utf-8").split())
    if explicit:
        available = {scene_id for scene_id, _, _ in scenes}
        missing = explicit - available
        if missing:
            raise KeyError(f"Scenes not found: {sorted(missing)}")
        scenes = [row for row in scenes if row[0] in explicit]
    scenes = [row for row in scenes if row[0] not in SCANNET_EMPTY_GT_SCENES]
    if not scenes:
        raise RuntimeError("No scenes selected")
    return scenes


def worker(
    rank: int, world_size: int, gpu_ids: List[int], workers_per_gpu: int,
    scenes: List[Tuple[str, str, str]], config_path: str, checkpoint_path: str,
    checkpoint_sha256: str, output_root: str, overwrite: bool,
) -> None:
    gpu = gpu_ids[rank // workers_per_gpu]
    torch.cuda.set_device(gpu)
    device = torch.device("cuda:%d" % gpu)
    cfg = load_cfg(config_path)
    model, checkpoint, worker_sha = load_export_model(cfg, checkpoint_path, device)
    if worker_sha != checkpoint_sha256:
        raise RuntimeError("Checkpoint changed after export started")
    num_queries, query_dim = 400, 256
    shard = [row for index, row in enumerate(scenes) if index % world_size == rank]
    for scene_id, scene_dir, export_split in tqdm(
        shard, desc="rank=%d gpu=%d scenes=%d" % (rank, gpu, len(shard)), position=rank
    ):
        output = Path(output_root) / "scene_outputs" / export_split / (scene_id + ".pth")
        if not overwrite and valid_scene_output(output, checkpoint_sha256, num_queries, query_dim):
            continue
        export_one_scene(
            scene_id, scene_dir, export_split, model, checkpoint,
            checkpoint_path, checkpoint_sha256, cfg, device, output,
        )


def aggregate(
    scenes: List[Tuple[str, str, str]], output_root: Path, prefix: str,
    checkpoint_sha256: str, checkpoint_epoch: int, num_queries: int, query_dim: int,
) -> None:
    features: Dict[str, torch.Tensor] = {}
    attrs: Dict[str, Dict[str, dict]] = {"train": {}, "validation": {}}
    nonempty_hist = Counter()
    repeated_mask_scenes = 0
    for scene_id, _, export_split in tqdm(scenes, desc="aggregate"):
        path = output_root / "scene_outputs" / export_split / (scene_id + ".pth")
        if not valid_scene_output(path, checkpoint_sha256, num_queries, query_dim):
            raise RuntimeError(f"Missing, stale, or invalid output: {path}")
        value = torch.load(path, map_location="cpu")
        queries = value["queries_hidden_state"].float()
        boxes = value["pred_boxes"].float()
        for slot in range(num_queries):
            features[f"{scene_id}_{slot:02d}"] = queries[slot].contiguous()
        attrs[export_split][scene_id] = {
            "locs": torch.cat([boxes.mean(1), boxes[:, 1] - boxes[:, 0]], dim=-1)
        }
        nonempty_hist[int((value["pred_mask_point_counts"] > 0).sum())] += 1
        packed = torch.as_tensor(value["pred_masks_packed"]).t().contiguous()
        if packed.unique(dim=0).shape[0] < packed.shape[0]:
            repeated_mask_scenes += 1

    final = output_root / "final"
    final.mkdir(parents=True, exist_ok=True)
    feature_path = final / f"{prefix}_feats.pt"
    torch.save(features, feature_path)
    torch.save(attrs["train"], final / f"{prefix}_train_attributes.pt")
    torch.save(attrs["validation"], final / f"{prefix}_val_attributes.pt")
    metadata = {
        "source": "cf_clasp_400q", "export_version": EXPORT_VERSION,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_epoch_zero_based": checkpoint_epoch,
        "completed_epochs": checkpoint_epoch + 1, "query_dim": query_dim,
        "num_queries": num_queries,
        "scene_counts": {key: len(value) for key, value in attrs.items()},
        "feature_keys": len(features),
        "feature_shapes": {str(key): value for key, value in Counter(tuple(x.shape) for x in features.values()).items()},
        "nonempty_mask_count_histogram": dict(sorted(nonempty_hist.items())),
        "scenes_with_repeated_binary_masks": repeated_mask_scenes,
        "repeated_masks_are_intentionally_not_deduplicated": True,
        "feature_output": str(feature_path),
    }
    (final / f"{prefix}_export_meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


def main() -> None:
    args = parse_args()
    config_path = str(Path(args.config).resolve())
    checkpoint_path = str(Path(args.checkpoint).resolve())
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(config_path)
    scenes = select_scenes(cfg, args)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_epoch = int(checkpoint.get("epoch", -1))
    if args.expect_completed_epochs is not None and checkpoint_epoch + 1 != args.expect_completed_epochs:
        raise RuntimeError(
            f"Expected {args.expect_completed_epochs} completed epochs, got {checkpoint_epoch + 1}"
        )
    num_queries, query_dim = 400, 256
    checkpoint_sha256 = sha256_file(checkpoint_path)

    if not args.aggregate_only:
        gpu_ids = [int(value) for value in args.gpus.split(",") if value.strip()]
        if not gpu_ids:
            raise ValueError("--gpus must contain at least one CUDA device")
        workers_per_gpu = max(1, int(args.workers_per_gpu))
        world_size = len(gpu_ids) * workers_per_gpu
        worker_args = (
            world_size, gpu_ids, workers_per_gpu, scenes, config_path, checkpoint_path,
            checkpoint_sha256, str(output_root), args.overwrite,
        )
        if world_size == 1:
            worker(0, *worker_args)
        else:
            mp.spawn(worker, nprocs=world_size, args=worker_args, join=True)
    aggregate(
        scenes, output_root, args.export_prefix, checkpoint_sha256,
        checkpoint_epoch, num_queries, query_dim,
    )


if __name__ == "__main__":
    main()
