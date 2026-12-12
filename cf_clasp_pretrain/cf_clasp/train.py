#!/usr/bin/env python3
"""Train CF-CLASP on CompetitorFormer."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Sampler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cf_clasp.data import (
    SceneLangDataset, build_cf_batch, collate_scenes, pack_language,
)
from cf_clasp.models import CFClasp


def expand_env(value):
    """Resolve ${ENV_VAR} placeholders in config strings."""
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
    return expand_env(node)


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as handle:
        return _expand_cfg(yaml.safe_load(handle))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cfg_hash(cfg):
    value = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def distributed():
    return dist.is_available() and dist.is_initialized()


def rank0():
    return not distributed() or dist.get_rank() == 0


def setup_dist():
    if "RANK" not in os.environ:
        return 0, 1, 0
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    return rank, world, local


class EvalSampler(Sampler):
    def __init__(self, dataset, rank, world):
        self.indices = list(range(rank, len(dataset), world))
    def __iter__(self): return iter(self.indices)
    def __len__(self): return len(self.indices)


def validate_config(cfg):
    if int(cfg["cf"]["num_queries"]) != 400:
        raise ValueError("This version requires native CF num_queries=400")
    if int(cfg["data"]["num_concat_texts"]) != 2:
        raise ValueError("Official CLASP training uses num_concat_texts=2")
    if cfg["data"].get("semantic_label_space") != "scannet200_198_thing_classes":
        raise ValueError("CF-CLASP requires ScanNet200 thing-instance supervision")
    if int(cfg["data"]["lang_query"]) != 20 or float(cfg["data"]["positive_ratio"]) != 0.9:
        raise ValueError("Official CLASP uses lang_query=20 and positive_ratio=0.9")
    if int(cfg["bert"]["max_length"]) != 256:
        raise ValueError("Official CLASP uses 256 language tokens")
    expected = {"cost_class": 2.0, "cost_mask": 5.0, "cost_dice": 2.0}
    if any(float(cfg["matcher"][key]) != value for key, value in expected.items()):
        raise ValueError("Matcher weights must be official CLASP 2/5/2")
    if float(cfg["train"]["weight_decay"]) != 1e-4:
        raise ValueError("Released CLASP uses weight_decay=1e-4")
    if float(cfg["train"]["grad_clip"]) != 0.1:
        raise ValueError("Released CLASP uses gradient clip norm 0.1")


def make_dataset(cfg, prefix, training, seed_offset=0):
    return SceneLangDataset(
        scene_root=cfg["data"]["scene_root"], prefix=prefix,
        lang_root=cfg["data"]["lang_root"],
        lang_sources=cfg["data"]["lang_sources"],
        lang_query=int(cfg["data"]["lang_query"]),
        positive_ratio=float(cfg["data"]["positive_ratio"]),
        seed=int(cfg["seed"]) + seed_offset, training=training,
        exclude_scene_ids=cfg["data"].get("exclude_scene_ids", []),
    )


def loader(dataset, cfg, sampler, training):
    return DataLoader(
        dataset, batch_size=1, sampler=sampler,
        shuffle=training and sampler is None,
        num_workers=int(cfg["train"]["num_workers"]),
        collate_fn=collate_scenes, pin_memory=True, persistent_workers=False,
    )


def forward_scene(model, scene, cfg, device, epoch, training, metrics=False, raw=False):
    batch = build_cf_batch(
        scene["scene_dir"], cfg["cf"]["repo_root"], device, training=training
    )
    module = model.module if isinstance(model, DDP) else model
    texts, spans, text_ids, inst_ids = pack_language(
        scene, batch, module.lang.tokenizer,
        int(cfg["bert"]["max_length"]), int(cfg["data"]["num_concat_texts"]),
        training, int(cfg["seed"]), epoch,
    )
    return model(
        batch, texts, spans, text_ids, inst_ids, epoch,
        return_mask_metrics=metrics, return_raw=raw,
    )


def reduce(values, device):
    keys = list(values)
    tensor = torch.tensor([values[key] for key in keys], dtype=torch.float64, device=device)
    if distributed(): dist.all_reduce(tensor)
    return dict(zip(keys, tensor.cpu().tolist()))


def run_epoch(epoch, data_loader, model, optimizer, scheduler, cfg, device, smoke):
    model.train(); data_loader.dataset.set_epoch(epoch)
    accumulation = int(cfg["train"]["accumulate_grad_batches"])
    limit = int(cfg["smoke"]["max_steps"]) if smoke else cfg["train"].get("max_steps_per_epoch")
    totals = {key: 0.0 for key in (
        "loss", "class", "mask", "dice", "matches", "phrases",
        "pairs", "targets", "empty", "scenes",
    )}
    optimizer.zero_grad(set_to_none=True); pending = 0; opt_steps = 0
    started = time.time()
    progress = tqdm(data_loader, disable=not rank0(), desc=f"train {epoch}")
    for step, scenes in enumerate(progress):
        if limit is not None and step >= int(limit): break
        output = forward_scene(model, scenes[0], cfg, device, epoch, True)
        (output["loss_total"] / accumulation).backward(); pending += 1
        totals["loss"] += float(output["loss_total"].detach())
        totals["class"] += float(output["loss_class"])
        totals["mask"] += float(output["loss_mask"])
        totals["dice"] += float(output["loss_dice"])
        totals["matches"] += output["n_match"]
        totals["phrases"] += output["n_language_phrases"]
        totals["pairs"] += output["n_positive_pairs"]
        totals["targets"] += output["n_instance_targets"]
        totals["empty"] += output["empty_gt_scene"]
        totals["scenes"] += 1
        if pending == accumulation:
            clip = float(cfg["train"].get("grad_clip", 0))
            if clip: torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            if scheduler is not None: scheduler.step()
            pending = 0; opt_steps += 1
        if rank0() and (step + 1) % int(cfg["train"]["log_every"]) == 0:
            progress.set_postfix(loss=f"{totals['loss']/totals['scenes']:.3f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")
    if pending:
        for parameter in model.parameters():
            if parameter.grad is not None: parameter.grad.mul_(accumulation / pending)
        clip = float(cfg["train"].get("grad_clip", 0))
        if clip: torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        if scheduler is not None: scheduler.step()
        opt_steps += 1
    totals = reduce(totals, device); count = max(totals["scenes"], 1)
    return {
        "epoch": epoch, "train_loss": totals["loss"] / count,
        "train_class_loss_unweighted": totals["class"] / count,
        "train_mask_loss_unweighted": totals["mask"] / count,
        "train_dice_loss_unweighted": totals["dice"] / count,
        "train_avg_matches": totals["matches"] / count,
        "train_avg_phrases": totals["phrases"] / count,
        "train_avg_positive_pairs": totals["pairs"] / count,
        "train_avg_targets": totals["targets"] / count,
        "train_empty_scenes": int(totals["empty"]),
        "train_scenes": int(totals["scenes"]), "optimizer_steps": opt_steps,
        "lr": optimizer.param_groups[0]["lr"], "lr_bert": optimizer.param_groups[1]["lr"],
        "sec": time.time() - started,
    }


@torch.inference_mode()
def validate(epoch, data_loader, model, cfg, device):
    model.eval(); data_loader.dataset.set_epoch(0)
    totals = {key: 0.0 for key in (
        "loss", "gt", "iou", "r25", "r50", "scenes",
    )}
    limit = cfg["train"].get("max_validation_scenes")
    if limit is not None and distributed(): limit = math.ceil(int(limit) / dist.get_world_size())
    for step, scenes in enumerate(tqdm(data_loader, disable=not rank0(), desc=f"val {epoch}")):
        if limit is not None and step >= int(limit): break
        output = forward_scene(model, scenes[0], cfg, device, epoch, False, metrics=True)
        totals["loss"] += float(output["loss_total"])
        totals["gt"] += output["mask_gt_count"]
        totals["iou"] += output["mask_gt_best_iou_sum"]
        totals["r25"] += output["mask_gt_recall025_count"]
        totals["r50"] += output["mask_gt_recall050_count"]
        totals["scenes"] += 1
    totals = reduce(totals, device); scenes = max(totals["scenes"], 1); gt = max(totals["gt"], 1)
    return {
        "val_loss": totals["loss"] / scenes,
        "val_mask_best_iou_mean": totals["iou"] / gt,
        "val_mask_recall_at_025": totals["r25"] / gt,
        "val_mask_recall_at_050": totals["r50"] / gt,
        "val_gt_instances": int(totals["gt"]), "val_scenes": int(totals["scenes"]),
    }


def optimizer_for(model, cfg):
    module = model.module if isinstance(model, DDP) else model
    bert_ids = {id(p) for p in module.lang.bert.parameters()}
    main = [p for p in module.parameters() if p.requires_grad and id(p) not in bert_ids]
    bert = [p for p in module.lang.bert.parameters() if p.requires_grad]
    lr = float(cfg["train"]["lr"])
    return torch.optim.AdamW(
        [{"params": main, "lr": lr, "name": "model"},
         {"params": bert, "lr": lr * 0.1, "name": "language_model"}],
        weight_decay=float(cfg["train"]["weight_decay"]),
    )


def _cpu_snapshot(value):
    """Detach checkpoint tensors from live storages before serialization."""
    if torch.is_tensor(value):
        tensor = value.detach()
        if tensor.device.type != "cpu":
            return tensor.to(device="cpu").contiguous()
        return tensor.contiguous().clone()
    if isinstance(value, dict):
        copied = value.__class__(
            (key, _cpu_snapshot(item)) for key, item in value.items()
        )
        if hasattr(value, "_metadata"):
            copied._metadata = _cpu_snapshot(value._metadata)
        return copied
    if isinstance(value, list):
        return [_cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_snapshot(item) for item in value)
    return value


def _scheduler_snapshot(scheduler):
    """Return numeric scheduler state without a bound-method object graph.

    Torch 1.13 includes OneCycleLR.anneal_func in ``state_dict()``.  After a
    resume, that bound method still owns the deserialized old scheduler and
    optimizer, causing every optimizer tensor to be serialized a second time.
    The method is derived from the freshly constructed scheduler and must not be
    loaded or saved; all schedule position and phase values remain in the state.
    """
    state = dict(scheduler.state_dict())
    state.pop("anneal_func", None)
    return _cpu_snapshot(state)


def save(path, model, optimizer, scheduler, epoch, cfg, history):
    module = model.module if isinstance(model, DDP) else model
    value = {
        "architecture_version": module.architecture_version,
        "epoch": epoch, "completed_epochs": epoch + 1,
        "model": _cpu_snapshot(module.state_dict()),
        "optimizer": _cpu_snapshot(optimizer.state_dict()),
        "scheduler": None if scheduler is None else _scheduler_snapshot(scheduler),
        "cfg": cfg, "config_sha256": cfg_hash(cfg), "history": history,
    }
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/scannet_400q.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", default="")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args(); cfg = load_cfg(args.config)
    if args.output_dir: cfg["output_dir"] = args.output_dir
    elif args.smoke: cfg["output_dir"] += "_smoke"
    if args.smoke:
        cfg["train"]["max_validation_scenes"] = 2
    validate_config(cfg)
    rank, world, local = setup_dist(); device = torch.device(f"cuda:{local}")
    seed_all(int(cfg["seed"]) + rank)
    out = Path(cfg["output_dir"])
    if rank0():
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    train_ds = make_dataset(cfg, cfg["data"]["train_prefix"], True)
    val_ds = make_dataset(cfg, cfg["data"]["val_prefix"], False, 100000)
    train_sampler = DistributedSampler(train_ds, shuffle=True) if world > 1 else None
    val_sampler = EvalSampler(val_ds, rank, world) if world > 1 else None
    train_loader = loader(train_ds, cfg, train_sampler, True)
    val_loader = loader(val_ds, cfg, val_sampler, False)
    if rank0(): print(f"[cf-clasp] train={len(train_ds)} val={len(val_ds)} world={world}")
    model = CFClasp(cfg).to(device)
    if world > 1: model = DDP(model, device_ids=[local], find_unused_parameters=True)
    optimizer = optimizer_for(model, cfg)
    accumulation = int(cfg["train"]["accumulate_grad_batches"])
    steps = math.ceil(len(train_loader) / accumulation)
    total_steps = int(cfg["train"]["epochs"]) * steps
    scheduler = None if args.smoke else torch.optim.lr_scheduler.OneCycleLR(
        # The released CLASP YAML passes a scalar max_lr to both param groups.
        optimizer, max_lr=float(cfg["train"]["lr"]),
        total_steps=total_steps,
    )
    start, history = 0, []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        module = model.module if isinstance(model, DDP) else model
        if checkpoint.get("architecture_version") != module.architecture_version:
            raise RuntimeError("Resume checkpoint architecture mismatch")
        if checkpoint.get("config_sha256") != cfg_hash(cfg):
            raise RuntimeError("Resume config differs from checkpoint")
        module.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None:
            scheduler_state = dict(checkpoint["scheduler"])
            scheduler_state.pop("anneal_func", None)
            scheduler.load_state_dict(scheduler_state)
        start = int(checkpoint["epoch"]) + 1; history = checkpoint.get("history", [])
    stop = {"value": False}
    def request_stop(_signal, _frame): stop["value"] = True
    signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)
    end = start + 1 if args.smoke else int(cfg["train"]["epochs"])
    for epoch in range(start, end):
        seed_all(int(cfg["seed"]) + rank + epoch * 100003)
        if train_sampler is not None: train_sampler.set_epoch(epoch)
        stats = run_epoch(epoch, train_loader, model, optimizer, scheduler, cfg, device, args.smoke)
        if args.smoke or (epoch + 1) % int(cfg["train"]["validate_every_epochs"]) == 0:
            stats.update(validate(epoch, val_loader, model, cfg, device))
        if rank0():
            history.append(stats); print(json.dumps(stats))
            (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            save(out / "last.pth", model, optimizer, scheduler, epoch, cfg, history)
            if args.smoke or (epoch + 1) % int(cfg["train"]["save_every_epochs"]) == 0:
                save(out / f"epoch{epoch:04d}.pth", model, optimizer, scheduler, epoch, cfg, history)
        if distributed():
            flag = torch.tensor([int(stop["value"])], device=device); dist.broadcast(flag, 0)
            stop["value"] = bool(flag.item()); dist.barrier()
        if stop["value"]: break
    if distributed(): dist.destroy_process_group()


if __name__ == "__main__": main()
