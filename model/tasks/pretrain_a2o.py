"""Train the pitch-aware seven-dimensional SelfRel encoder on CF scene queries."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.selfrel_geometry import SPEC, SCHEMA, ConditionalReconstruction, SelfRelationGeometry, position_scale
from tasks.a2o_pretraining_utils import WEIGHTS, collate, objective, views, masked_mean, save

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("AGENTREL3D_ASSET_ROOT", ROOT)).expanduser().resolve()
QUERIES = 400
BATCH = 512
ESQA_TASKS = (
    "action_consequence", "object_size", "passability", "placement",
    "reachability", "relative_angle", "relative_position", "size_comparison",
    "speed", "understand_position", "understand_rotation",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pose_files(pose_root, split):
    return [pose_root / task / f"{task}_sqa_format_{split}_ego.json"
            for task in ESQA_TASKS]


def load_pose_rows(pose_root, split):
    """Read numeric poses from the complete ESQA split."""
    return [row for path in pose_files(pose_root, split)
            for row in json.loads(path.read_text(encoding="utf-8"))]


class Poses(Dataset):
    def __init__(self, rows, attrs):
        self.locs = {}
        for scene, attr in attrs.items():
            centers = attr["locs"][:, :3].float()
            if tuple(centers.shape) != (QUERIES, 3) or not torch.isfinite(centers).all():
                raise ValueError("bad centers for %s: %s" % (scene, tuple(centers.shape)))
            self.locs[scene] = centers
        self.samples = []
        seen = set()
        missing = 0
        scenes = set()
        for row in rows:
            pose = row["pose_field"]
            pos, yaw, pitch = pose["xyz"], float(pose["yaw"]), float(pose["pitch"])
            if len(pos) != 3 or not all(math.isfinite(float(v)) for v in (*pos, yaw, pitch)):
                raise ValueError(f"Invalid pose: {row['scene_id']}")
            scene = row["scene_id"]
            key = (scene, *[round(float(v), 4) for v in pos], round(yaw, 5), round(pitch, 5))
            if key in seen:
                continue
            seen.add(key)
            if scene not in self.locs:
                missing += 1
                continue
            self.samples.append((scene, torch.tensor(pos, dtype=torch.float32), yaw, pitch))
            scenes.add(scene)
        self.report = {
            "raw_rows": len(rows),
            "unique_pose_keys": len(seen),
            "missing_attributes_unique": missing,
            "kept_pairs": len(self.samples),
            "scenes": len(scenes),
            "nonzero_pitch_pairs": sum(float(item[3]) != 0 for item in self.samples),
            "num_queries": QUERIES,
        }
        self.scenes = scenes

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        scene, pos, yaw, pitch = self.samples[index]
        return self.locs[scene], pos, torch.tensor(yaw), torch.tensor(pitch)


@torch.no_grad()
def evaluate(geometry, decoder, loader, device):
    """Compute the fixed validation objective and latent covariance."""
    geometry.eval()
    decoder.eval()
    generator = torch.Generator(device=device).manual_seed(142)
    sums = {key: torch.zeros((), device=device) for key in list(WEIGHTS) + ["self_mae_m", "cross_mae_m"]}
    count = torch.zeros((), device=device)
    code_sum = torch.zeros(7, dtype=torch.float64, device=device)
    gram = torch.zeros(7, 7, dtype=torch.float64, device=device)
    for batch in loader:
        mask, view = views(batch, device, generator, False)
        _loss, parts, (z1, z2, pred, targets) = objective(geometry, decoder, mask, view)
        weight = mask.sum()
        count += weight
        for key, value in parts.items():
            sums[key] += value.detach() * weight
        def pair_mae(left, right):
            return masked_mean((left - right).abs() * position_scale(left), mask)
        sums["self_mae_m"] += 0.5 * (pair_mae(pred[0], targets[0]) + pair_mae(pred[1], targets[1])) * weight
        sums["cross_mae_m"] += 0.5 * (pair_mae(pred[2], targets[2]) + pair_mae(pred[3], targets[3])) * weight
        coded = torch.cat((z1[mask], z2[mask]), 0).double()
        code_sum += coded.sum(0)
        gram += coded.T @ coded
    if not bool(torch.isfinite(count).item()) or int(count.item()) == 0:
        raise FloatingPointError("Validation is nonfinite")
    total = int(count.item())
    result = {key: float(value.item()) / total for key, value in sums.items()}
    mean = code_sum / (2 * total)
    cov = (gram - 2 * total * mean[:, None] * mean[None, :]) / (2 * total - 1)
    eigen = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
    result.update(
        objects=total,
        selection_score=sum(result[key] * WEIGHTS[key] for key in WEIGHTS),
        code_mean=mean.tolist(),
        code_std=cov.diag().clamp_min(0).sqrt().tolist(),
        code_covariance_eigenvalues=eigen.tolist(),
    )
    return result


def load_split(name, pose_root, attribute_file):
    return Poses(load_pose_rows(pose_root, name), torch.load(attribute_file, map_location="cpu"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--pose-root", type=Path, default=ASSETS / "datasets/esqa_pose_field")
    parser.add_argument("--train-attributes", type=Path, default=ASSETS / "annotations/CLASP-CF/scannet_clasp_cf_train.pt")
    parser.add_argument("--val-attributes", type=Path, default=ASSETS / "annotations/CLASP-CF/scannet_clasp_cf_val.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "model/outputs/a2o_pretrain")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.device == "cpu" or args.check_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(2)
    torch.manual_seed(42)
    train_attr, val_attr = args.train_attributes, args.val_attributes
    data = {name: load_split(name, args.pose_root, path)
            for name, path in (("train", train_attr), ("val", val_attr))}
    if data["train"].scenes & data["val"].scenes:
        raise ValueError("Scene overlap")
    if any(split.report["nonzero_pitch_pairs"] <= 0 for split in data.values()):
        raise ValueError(json.dumps({name: split.report for name, split in data.items()}))
    if not data["train"] or not data["val"]:
        raise ValueError("No valid pose/scene pairs")
    print("DATA " + json.dumps({name: split.report for name, split in data.items()}), flush=True)
    device = torch.device("cuda:0" if args.device == "cuda" and not args.check_only else "cpu")
    geometry = SelfRelationGeometry().to(device)
    decoder = ConditionalReconstruction().to(device)
    params = list(geometry.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.001)
    if args.check_only:
        if device.type != "cpu":
            raise SystemExit("CPU check only")
        generator = torch.Generator().manual_seed(43)
        batch = collate([data["train"][i] for i in range(4)])
        mask, view = views(batch, device, generator, True)
        loss, _, _ = objective(geometry, decoder, mask, view, 0.1)
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in params):
            raise SystemExit("Nonfinite gradient")
        if geometry.pose_enc[0].weight.grad[:, 5:].abs().sum() <= 0:
            raise SystemExit("Pitch columns got no gradient")
        opt.step()
        if torch.cuda.is_initialized():
            raise SystemExit("CPU check initialized CUDA")
        print("CPU_CHECK_PASS cf400: finite gradients, pitch columns active; no GPU.", flush=True)
        return
    out = args.output_dir
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    (out / "epoch_checkpoints").mkdir()
    run = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": 42,
        "lr": 0.001,
        "weight_decay": 0.001,
        "clip": 1.0,
        "ramp_epochs": 10,
        "num_queries": QUERIES,
        "selection": "minimum fixed validation weighted FULL objective, all 5 losses, seed142; no task-accuracy selection",
        "weights": WEIGHTS,
        "spec": SPEC,
        "schema": SCHEMA,
        "data": {name: split.report for name, split in data.items()},
        "attributes": {
            "train": str(train_attr),
            "val": str(val_attr),
            "train_sha256": sha(train_attr),
            "val_sha256": sha(val_attr),
        },
        "poses": str(args.pose_root),
        "pose_files_sha256": {
            str(path.relative_to(args.pose_root)): sha(path)
            for split in ("train", "val") for path in pose_files(args.pose_root, split)
        },
        "pitch_augmentation": "Real pitch retained. Original 50% xyz/yaw physical perturbation unchanged; no random pitch.",
    }
    (out / "run_config.json").write_text(json.dumps(run, indent=2) + "\n")
    loaders = {
        name: DataLoader(
            split,
            batch_size=args.batch_size,
            shuffle=name == "train",
            collate_fn=collate,
            num_workers=0,
            generator=torch.Generator().manual_seed(42),
        )
        for name, split in data.items()
    }
    generator = torch.Generator(device=device).manual_seed(43)
    (out / "initial_metrics.json").write_text(json.dumps(evaluate(geometry, decoder, loaders["val"], device), indent=2))
    best = float("inf")
    best_epoch = -1
    for epoch in range(args.epochs):
        start = time.monotonic()
        geometry.train()
        decoder.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for group in opt.param_groups:
            group["lr"] = 0.001 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * epoch / max(args.epochs - 1, 1))))
        sums = {key: torch.zeros((), device=device) for key in WEIGHTS}
        count = torch.zeros((), device=device)
        ramp = min(1.0, (epoch + 1) / 10)
        for step, batch in enumerate(loaders["train"]):
            mask, view = views(batch, device, generator, True)
            loss, parts, _ = objective(geometry, decoder, mask, view, ramp)
            if step % 40 == 0 and not torch.isfinite(loss).item():
                raise FloatingPointError("Training is nonfinite")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            weight = mask.sum()
            count += weight
            for key, value in parts.items():
                sums[key] += value.detach() * weight
        total = int(count.item())
        if total == 0:
            raise FloatingPointError("Training is nonfinite")
        train_means = {key: float(value.item()) / total for key, value in sums.items()}
        val = evaluate(geometry, decoder, loaders["val"], device)
        row = {
            "epoch": epoch,
            "train": train_means,
            "val": val,
            "seconds": time.monotonic() - start,
            "peak_allocated_MiB": (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else 0.0,
        }
        print(json.dumps(row), flush=True)
        with (out / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        checkpoint = {
            "schema": SCHEMA,
            "spec": SPEC,
            "epoch": epoch,
            "weights": WEIGHTS,
            "args": run,
            "metrics": val,
            "selection": {"fixed_validation_objective": True, "score": val["selection_score"]},
            "model": {"selfrel_geometry." + key: value.detach().cpu() for key, value in geometry.state_dict().items()},
            "decoder": {key: value.detach().cpu() for key, value in decoder.state_dict().items()},
        }
        save(out / "epoch_checkpoints", "ckpt_epoch_%03d.pth" % epoch, checkpoint)
        save(out, "ckpt_last.pth", {**checkpoint, "optimizer": opt.state_dict()})
        if val["selection_score"] < best:
            best = val["selection_score"]
            best_epoch = epoch
            save(out, "ckpt_best.pth", checkpoint)
    report = {
        "best_epoch_zero_based": best_epoch,
        "best_epoch_human": best_epoch + 1,
        "epochs_completed": args.epochs,
        "selection": "minimum fixed validation full objective",
    }
    (out / "final_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("TRAINING_COMPLETE " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
