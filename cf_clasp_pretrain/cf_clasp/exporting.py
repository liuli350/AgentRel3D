"""Unfiltered 400-query export for CF-CLASP checkpoints."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from .models import CFClasp


EXPORT_VERSION = "cf_clasp_faithful_400q_export_1"


def sha256_file(path: str, chunk_size=8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk: break
            digest.update(chunk)
    return digest.hexdigest()


def pack_masks(masks_nq: torch.Tensor) -> Dict[str, Any]:
    array = masks_nq.detach().cpu().numpy().astype(np.uint8, copy=False)
    return {
        "pred_masks_packed": torch.from_numpy(np.packbits(array, axis=0)),
        "pred_masks_num_points": int(array.shape[0]),
        "pred_masks_num_queries": int(array.shape[1]),
    }


def unpack_masks(value: Dict[str, Any]) -> torch.Tensor:
    packed = torch.as_tensor(value["pred_masks_packed"]).numpy()
    count = int(value["pred_masks_num_points"])
    return torch.from_numpy(np.unpackbits(packed, axis=0, count=count).astype(bool))


def make_boxes(masks_nq: torch.Tensor, coords: torch.Tensor):
    boxes = torch.zeros(masks_nq.shape[1], 2, 3, dtype=torch.float32)
    counts = masks_nq.sum(0).long()
    for query_id in range(masks_nq.shape[1]):
        if counts[query_id]:
            xyz = coords[masks_nq[:, query_id]]
            boxes[query_id, 0] = xyz.min(0).values
            boxes[query_id, 1] = xyz.max(0).values
    return boxes, counts


def load_export_model(cfg, checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    expected = CFClasp.architecture_version
    if checkpoint.get("architecture_version") != expected:
        raise RuntimeError(f"Checkpoint {checkpoint.get('architecture_version')} != {expected}")
    model = CFClasp(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    return model, checkpoint, sha256_file(checkpoint_path)


def valid_scene_output(path: Path, checkpoint_sha256: str, num_queries=400, query_dim=256):
    if not path.exists(): return False
    try:
        value = torch.load(path, map_location="cpu")
        ids = torch.as_tensor(value["raw_query_ids"])
        return (
            value.get("export_version") == EXPORT_VERSION
            and value.get("checkpoint_sha256") == checkpoint_sha256
            and tuple(value["queries_hidden_state"].shape) == (num_queries, query_dim)
            and tuple(value["pred_boxes"].shape) == (num_queries, 2, 3)
            and int(value["pred_masks_num_queries"]) == num_queries
            and torch.equal(ids, torch.arange(num_queries))
            and torch.isfinite(value["queries_hidden_state"]).all().item()
        )
    except Exception:
        return False


@torch.inference_mode()
def export_one_scene(
    scene_id, scene_dir, split, model, checkpoint, checkpoint_path,
    checkpoint_sha256, cfg, device, output_path,
):
    from .data import build_cf_batch

    batch = build_cf_batch(scene_dir, cfg["cf"]["repo_root"], device, training=False)
    coords = torch.from_numpy(
        np.load(Path(scene_dir) / "coord.npy").astype(np.float32, copy=False)
    )
    return export_from_batch(
        scene_id, split, batch, coords, str((Path(scene_dir) / "coord.npy").resolve()),
        model, checkpoint, checkpoint_path, checkpoint_sha256, cfg, output_path,
    )


@torch.inference_mode()
def export_from_batch(
    scene_id, split, batch, coords, npy_path, model, checkpoint,
    checkpoint_path, checkpoint_sha256, cfg, output_path,
):
    """Export a prebuilt aligned batch (also used by ScanNet++ N×12 inputs)."""
    from .data import pack_language

    batch.setdefault("target_instance_ids", [])
    scene = {"scene_id": scene_id, "groundings": []}
    texts, spans, text_ids, inst_ids = pack_language(
        scene, batch, model.lang.tokenizer, int(cfg["bert"]["max_length"]),
        int(cfg["data"]["num_concat_texts"]), False, int(cfg["seed"]),
        int(checkpoint.get("epoch", 0)),
    )
    output = model(
        batch, texts, spans, text_ids, inst_ids,
        int(checkpoint.get("epoch", 0)), return_raw=True,
    )
    raw = output["raw"]
    exported = model.cf.export_all_queries(raw, batch["superpoints"])
    masks = exported["masks_nq"].cpu()
    features = output["queries_hidden_state"].cpu().float()
    coords = coords.detach().cpu().float()
    boxes, counts = make_boxes(masks, coords)
    result = {
        "scene_id": scene_id, "split": split,
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_epoch_zero_based": int(checkpoint.get("epoch", -1)),
        "completed_epochs": int(checkpoint.get("epoch", -1)) + 1,
        "architecture_version": checkpoint.get("architecture_version"),
        "export_version": EXPORT_VERSION,
        "selection_policy": "all_native_queries_in_raw_query_id_order",
        "raw_query_ids": torch.arange(400),
        "queries_hidden_state": features,
        "pred_boxes": boxes, "pred_mask_point_counts": counts,
        "num_points": int(coords.shape[0]), "query_dim": 256,
        "npy_path": npy_path,
        "language_context": "all_scannet200_198_thing_detection_class_prompts",
        "repeated_masks_are_intentionally_preserved": True,
        "note": "Post-BiFormer features; no top-k, NMS, class expansion or mask deduplication.",
    }
    result.update(pack_masks(masks))
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(result, temporary); os.replace(temporary, output_path)
    return result
