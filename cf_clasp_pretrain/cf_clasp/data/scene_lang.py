"""Official-style CLASP grounding sampling on aligned ScanNet CF inputs."""
from __future__ import annotations

import copy
import json
import logging
import os
import os.path as osp
import random
import sys
from collections import defaultdict
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


SCANNET_EMPTY_GT_SCENES = frozenset({"scene0154_00", "scene0636_00"})


def _normalize_inst_lists(value) -> List[List[int]]:
    result = []
    for group in value or []:
        if isinstance(group, (list, tuple, np.ndarray)):
            flat = []
            for item in group:
                if isinstance(item, (list, tuple, np.ndarray)):
                    flat.extend(int(x) for x in item)
                elif item is not None:
                    flat.append(int(item))
            result.append(flat)
        elif group is not None:
            result.append([int(group)])
    return result


def load_language(
    root: str, sources: Sequence[str], scene_ids: Optional[set] = None
) -> Tuple[Dict[str, List[dict]], List[dict]]:
    by_scene: Dict[str, List[dict]] = defaultdict(list)
    all_items: List[dict] = []
    for filename in sources:
        with open(osp.join(root, filename), "r", encoding="utf-8") as handle:
            rows = json.load(handle)
        for row in rows:
            scene_id = row["scene_id"]
            if scene_ids is not None and scene_id not in scene_ids:
                continue
            text = row.get("description") or ""
            spans = row.get("all_phrases_positions") or []
            inst_lists = _normalize_inst_lists(row.get("object_ids") or [])
            clean_spans, clean_insts = [], []
            for span, instances in zip(spans, inst_lists):
                if isinstance(span, (list, tuple)) and len(span) >= 2:
                    begin, end = int(span[0]), int(span[1])
                    if 0 <= begin < end <= len(text):
                        clean_spans.append((begin, end))
                        clean_insts.append(instances)
            if not text or not clean_spans:
                continue
            item = {
                "scene_id": scene_id, "text": text,
                "spans": clean_spans, "inst_lists": clean_insts,
                "type": row.get("lang_type", osp.splitext(filename)[0]),
            }
            by_scene[scene_id].append(item)
            all_items.append(item)
    return by_scene, all_items


class SceneLangDataset(Dataset):
    """Scene list plus official 20-query (0.9 positive) language sampling."""

    def __init__(
        self, scene_root: str, prefix: str, lang_root: str,
        lang_sources: Sequence[str], lang_query: int = 20,
        positive_ratio: float = 0.9, seed: int = 1,
        training: bool = True, exclude_scene_ids: Optional[Sequence[str]] = None,
    ):
        split = osp.join(scene_root, prefix)
        excluded = set(SCANNET_EMPTY_GT_SCENES) | set(exclude_scene_ids or [])
        directories = sorted(
            osp.join(split, name) for name in os.listdir(split)
            if osp.isdir(osp.join(split, name))
        )
        self.excluded_scene_ids_found = sorted(
            osp.basename(path) for path in directories if osp.basename(path) in excluded
        )
        directories = [path for path in directories if osp.basename(path) not in excluded]
        ids = {osp.basename(path) for path in directories}
        self.by_scene, self.all_language = load_language(lang_root, lang_sources, ids)
        self.samples = [
            {"scene_id": osp.basename(path), "scene_dir": path}
            for path in directories if osp.basename(path) in self.by_scene
        ]
        self.lang_query = int(lang_query)
        self.positive_ratio = float(positive_ratio)
        self.seed = int(seed)
        self.epoch = 0
        self.training = bool(training)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        positives = self.by_scene[sample["scene_id"]]
        rng = random.Random(f"{self.seed}:{self.epoch}:{sample['scene_id']}")
        if self.training:
            positive_count = min(int(self.lang_query * self.positive_ratio), len(positives))
            chosen = rng.sample(positives, positive_count)
            # This deliberately mirrors the released CLASP integer formula.
            negative_count = min(
                self.lang_query - positive_count,
                int(positive_count * (1 - self.positive_ratio)),
            )
            candidates = [x for x in self.all_language if x["scene_id"] != sample["scene_id"]]
            for item in rng.sample(candidates, min(negative_count, len(candidates))):
                negative = copy.deepcopy(item)
                negative["inst_lists"] = [[] for _ in negative["spans"]]
                chosen.append(negative)
            rng.shuffle(chosen)
        else:
            chosen = list(positives)
        return {**sample, "groundings": chosen}


def collate_scenes(batch: List[dict]) -> List[dict]:
    return batch


_DATASET_CACHE: Dict[str, object] = {}


def _dataset(scene_dir: str, cf_repo_root: str, training: bool):
    if cf_repo_root not in sys.path:
        sys.path.insert(0, cf_repo_root)
    from competitorformer.dataset.scannetv2 import ScanNetDataset

    parent = osp.dirname(scene_dir)
    prefix, root = osp.basename(parent), osp.dirname(parent)
    key = f"{root}|{prefix}|{int(training)}"
    if key not in _DATASET_CACHE:
        logger = logging.getLogger("cf_clasp.data")
        logger.setLevel(logging.WARNING)
        _DATASET_CACHE[key] = ScanNetDataset(
            data_root=root, prefix=prefix, suffix=".npy", training=training,
            mode=4, with_elastic=training, use_xyz=True, with_normals=True,
            voxel_cfg=SimpleNamespace(
                scale=50, spatial_shape=[128, 512], max_npoint=1000000
            ), logger=logger,
        )
    return _DATASET_CACHE[key]


def _prepare_item(scene_dir: str, ds, training: bool):
    scan_id = osp.basename(scene_dir)
    xyz, rgb, superpoint, semantic, instance, normal = ds.load(scene_dir)
    segment200_path = osp.join(scene_dir, "segment200.npy")
    if not osp.exists(segment200_path):
        raise FileNotFoundError(
            f"CF-CLASP requires ScanNet200 labels: {segment200_path}"
        )
    # Aligned segment200 ids follow CLASS_LABELS_200: wall=0, chair=1,
    # floor=2, and remaining thing classes start at 3.
    semantic = np.load(segment200_path).reshape(-1).astype(np.int64, copy=False)
    original_instance = np.asarray(instance).copy()
    if training:
        xyz_middle, normal = ds.data_aug(xyz, True, True, True, normal)
        rgb = rgb + np.random.randn(3) * 0.1
        xyz_voxel = xyz_middle * ds.voxel_cfg.scale
        if ds.with_elastic:
            xyz_voxel = ds.elastic(xyz_voxel, 6, 40.0)
            xyz_voxel = ds.elastic(xyz_voxel, 20, 160.0)
        xyz_voxel -= xyz_voxel.min(0)
        xyz_voxel, valid = ds.crop(xyz_voxel)
        xyz_middle, rgb = xyz_middle[valid], rgb[valid]
        semantic = semantic[valid]
        superpoint = np.unique(superpoint[valid], return_inverse=True)[1]
        original_instance = original_instance[valid]
        instance = ds.get_cropped_inst_label(instance, valid)
        if normal is not None:
            normal = normal[valid]
    else:
        xyz_voxel, xyz_middle, rgb, superpoint, semantic, instance, normal = ds.transform_test(
            xyz, rgb, superpoint, semantic, instance, normal
        )
    coord = torch.from_numpy(xyz_voxel).long()
    coord_float = torch.from_numpy(xyz_middle).float()
    feat = torch.from_numpy(rgb).float()
    superpoint_t = torch.from_numpy(superpoint)
    normal_t = None if normal is None else torch.from_numpy(normal).float()
    semantic_raw = torch.from_numpy(np.asarray(semantic)).long()
    semantic_t = torch.full_like(semantic_raw, -100)
    semantic_t[semantic_raw == 1] = 0
    semantic_t[semantic_raw >= 3] = semantic_raw[semantic_raw >= 3] - 2
    instance_t = torch.from_numpy(np.asarray(instance)).long()
    inst = ds.get_instance3D(
        instance_t, semantic_t, superpoint_t, coord_float, scan_id
    )
    target_instance_ids: List[int] = []
    original_t = torch.from_numpy(original_instance).long()
    for mask in inst.gt_masks.bool() if torch.is_tensor(inst.gt_masks) else []:
        values, counts = original_t[mask & (original_t >= 0)].unique(return_counts=True)
        target_instance_ids.append(-1 if values.numel() == 0 else int(values[counts.argmax()]))
    from torch_scatter import scatter_mean
    sp_instance = scatter_mean(instance_t, superpoint_t)
    return (
        scan_id, coord, coord_float, feat, superpoint_t, inst, normal_t,
        sp_instance,
    ), target_instance_ids


def build_cf_batch(
    scene_dir: str, cf_repo_root: str, device: torch.device, training: bool = False
) -> dict:
    ds = _dataset(scene_dir, cf_repo_root, training)
    item, target_instance_ids = _prepare_item(scene_dir, ds, training)
    batch = ds.collate_fn([item])
    output = {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    output["target_instance_ids"] = target_instance_ids
    output["scene_dir"] = scene_dir
    return output


def _detection_items(batch: dict, rng: random.Random, training: bool) -> List[dict]:
    from competitorformer.dataset.scannet200_constants import CLASSES

    labels = batch["insts"][0].gt_labels.cpu().tolist()
    instance_ids = batch["target_instance_ids"]
    positive_ids = sorted(set(int(x) for x in labels if 0 <= int(x) < len(CLASSES)))
    items = []
    emitted_ids = positive_ids if training else list(range(len(CLASSES)))
    for class_id in emitted_ids:
        name = CLASSES[class_id]
        ids = [instance_ids[i] for i, value in enumerate(labels) if int(value) == class_id]
        items.append({"text": name + ".", "spans": [(0, len(name))], "inst_lists": [ids]})
    if training:
        negative_ids = list(set(range(len(CLASSES))) - set(positive_ids))
        rng.shuffle(negative_ids)
        negative_ids = negative_ids[:int(len(positive_ids) * (rng.random() * 2.0))]
        for class_id in negative_ids:
            name = CLASSES[class_id]
            items.append({"text": name + ".", "spans": [(0, len(name))], "inst_lists": [[]]})
    return items


def pack_language(
    scene: dict, batch: dict, tokenizer, max_tokens: int,
    num_concat_texts: int, training: bool, seed: int, epoch: int,
) -> Tuple[List[str], List[Tuple[int, int]], List[int], List[List[int]]]:
    """Detection prompts first, then shuffled grounding, packed into two texts."""
    rng = random.Random(f"{seed}:{epoch}:{scene['scene_id']}:pack")
    detections = _detection_items(batch, rng, training)
    groundings = list(scene["groundings"])
    if training:
        rng.shuffle(groundings)
    raw = detections + groundings
    texts: List[str] = []
    spans: List[Tuple[int, int]] = []
    text_ids: List[int] = []
    inst_lists: List[List[int]] = []
    current = ""
    current_tokens = 2
    for item in raw:
        item_tokens = len(tokenizer(item["text"]).input_ids) - 2
        if current and current_tokens + item_tokens >= max_tokens:
            texts.append(current)
            current = ""
            current_tokens = 2
            if len(texts) >= num_concat_texts:
                break
        if len(texts) >= num_concat_texts:
            break
        text_id = len(texts)
        offset = len(current)
        current += item["text"] + " "
        current_tokens += item_tokens
        for span, ids in zip(item["spans"], item["inst_lists"]):
            spans.append((offset + int(span[0]), offset + int(span[1])))
            text_ids.append(text_id)
            inst_lists.append([int(value) for value in ids])
    if current and len(texts) < num_concat_texts:
        texts.append(current)
    while len(texts) < num_concat_texts:
        texts.append("")
    return texts, spans, text_ids, inst_lists
