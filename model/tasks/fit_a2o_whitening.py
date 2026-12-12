"""Fit rank-three PCA whitening on the A2O training poses and CF scene queries."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.selfrel_geometry import SCHEMA as GEOM_SCHEMA
from models.selfrel_geometry import SelfRelationGeometry, validate_checkpoint
from models.selfrel_whitening import SCHEMA, geometry_digest as digest
from tasks.pretrain_a2o import ASSETS, ROOT, Poses, load_pose_rows, pose_files
from tasks.a2o_pretraining_utils import WEIGHTS, collate

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=ASSETS / "model_weights/a2o/a2o_cf400_best108.pth")
    parser.add_argument("--pose-root", type=Path, default=ASSETS / "datasets/esqa_pose_field")
    parser.add_argument("--train-attributes", type=Path, default=ASSETS / "annotations/CLASP-CF/scannet_clasp_cf_train.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "model/outputs/a2o_pca/whitening.pth")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    out, source, attr = args.output, args.checkpoint, args.train_attributes
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(2)
    device = torch.device(args.device)
    ckpt = validate_checkpoint(source)
    if ckpt["weights"] != WEIGHTS:
        raise ValueError(ckpt["weights"])
    dataset = Poses(load_pose_rows(args.pose_root, "train"), torch.load(attr, map_location="cpu"))
    print("DATA " + json.dumps(dataset.report), flush=True)
    if not len(dataset):
        raise ValueError("No training pose/scene pairs")
    geometry = SelfRelationGeometry().eval().requires_grad_(False).to(device)
    geometry.load_state_dict({k.removeprefix("selfrel_geometry."): v for k, v in ckpt["model"].items()})
    total = 0
    sums = torch.zeros(7, dtype=torch.float64)
    gram = torch.zeros(7, 7, dtype=torch.float64)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate, num_workers=0)
    with torch.no_grad():
        for step, (loc, mask, pos, yaw, pitch) in enumerate(loader):
            code = geometry(loc.to(device), mask.to(device), pos.to(device), yaw.to(device), pitch.to(device))
            flat = code[mask.to(device)].detach().double().cpu()
            if not torch.isfinite(flat).all():
                raise FloatingPointError("nonfinite code")
            total += len(flat)
            sums += flat.sum(0)
            gram += flat.T @ flat
            if step % 200 == 0:
                print("PCA", step, total, flush=True)
    mean = sums / total
    cov = (gram - total * mean[:, None] * mean[None, :]) / (total - 1)
    eigen, vectors = torch.linalg.eigh(cov)
    eigen = eigen.flip(0).clamp_min(0)
    vectors = vectors.flip(1)
    gap_ok = bool(eigen[2] >= 1e-6 and eigen[3] / eigen[2] <= 0.01)
    for axis in range(3):
        pivot = int(vectors[:, axis].abs().argmax())
        if vectors[pivot, axis] < 0:
            vectors[:, axis] *= -1
    matrix = torch.zeros(7, 7, dtype=torch.float64)
    matrix[:, :3] = vectors[:, :3] / eigen[:3].clamp_min(1e-12).sqrt()[None, :]
    check = matrix.float().double().T @ cov @ matrix.float().double()
    meta = {
        "schema": SCHEMA,
        "fit_split": "train",
        "rank": 3,
        "analytic_targets_used": False,
        "geometry_digest": digest(ckpt["model"]),
        "source_checkpoint_schema": GEOM_SCHEMA,
        "source_geometry": str(source),
        "source_geometry_sha256": sha(source),
        "source_epoch": ckpt["epoch"],
        "sampling": "All unique TRAIN scene/xyz/yaw/pitch pairs and all 400 scene queries; no validation statistics.",
        "records": len(dataset),
        "num_queries": 400,
        "scenes": dataset.report["scenes"],
        "nonzero_pitch_pairs": dataset.report["nonzero_pitch_pairs"],
        "missing_attributes_unique": dataset.report["missing_attributes_unique"],
        "object_pose_samples": total,
        "attribute_sha256": sha(attr),
        "pose_files_sha256": {
            str(path.relative_to(args.pose_root)): sha(path)
            for path in pose_files(args.pose_root, "train")
        },
        "eigenvalues": eigen.tolist(),
        "rank3_gap_ok": gap_ok,
        "retained_variance": float(eigen[:3].sum() / eigen.sum()),
        "whitened_train_covariance": check.tolist(),
        "GPU_initialized": torch.cuda.is_initialized(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    if not gap_ok:
        fail = out.with_name(out.stem + "_GAP_FAILED.json")
        fail.write_text(json.dumps(meta, indent=2) + "\n")
        raise ValueError("No safe rank3 eigengap: " + str(eigen.tolist()))
    torch.testing.assert_close(check[:3, :3], torch.eye(3, dtype=torch.float64), atol=2e-5, rtol=2e-5)
    torch.save({**meta, "state": {"mean": mean.float(), "matrix": matrix.float()}}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print("PCA_COMPLETE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
