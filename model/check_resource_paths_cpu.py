"""Validate input files for AgentRel3D training or ESQA evaluation without importing PyTorch."""

import argparse
import hashlib
import json
import os
import runpy
from pathlib import Path

CHATSCENE_VAL_TASKS = {"scanrefer", "multi3dref", "scan2cap", "scanqa", "sqa3d"}
CHATSCENE_AUX_FILES = (
    "scannet_val_attributes.pt",
    "scanrefer_unique_multiple_lookup.json",
    "scan2cap_val_corpus.json",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-hash", action="store_true", help="also read and hash the large input files")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="validate only the assets required for 11-task ESQA evaluation (no Chat-Scene++ files needed)",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent
    os.chdir(repo)
    cfg = runpy.run_path(str(repo / "scripts/config_main.py"))
    model = cfg["model"]
    vicuna = Path(model["llama_model_path"])

    train = cfg["train_file_dict"]
    val = cfg["val_file_dict"]
    esqa_val = {k: v for k, v in val.items() if k not in CHATSCENE_VAL_TASKS}
    sample = next(iter(esqa_val.values()))

    resources = {
        "vicuna_shard_1": vicuna / "pytorch_model-00001-of-00002.bin",
        "vicuna_shard_2": vicuna / "pytorch_model-00002-of-00002.bin",
        "stage1_checkpoint": Path(cfg["pretrained_path"]),
        "scene_features_3d": Path(sample[0]),
        "scene_features_2d": Path(sample[1]),
        "a2o_checkpoint": Path(cfg["warmup_path"]),
        "a2o_whitening": Path(model["selfrel_whitening_path"]),
    }

    files = set(resources.values())
    files.update(vicuna / name for name in ("config.json", "tokenizer.model", "pytorch_model.bin.index.json"))
    files.update(Path(model[key]) for key in ("system_path", "instruction_path"))

    if args.eval_only:
        files.update(Path(path) for paths in esqa_val.values() for path in paths)
        sft_ckpt = cfg.get("eval_checkpoint") or cfg.get("sft_checkpoint")
        if sft_ckpt:
            files.add(Path(sft_ckpt))
    else:
        files.update(Path(path) for paths in (*train.values(), *val.values()) for path in paths)
        files.update(Path(cfg["annotation_root"]) / name for name in CHATSCENE_AUX_FILES)

    missing = sorted(str(path) for path in files if not path.is_file())
    if missing:
        msg = "Missing required files:\n  " + "\n  ".join(missing)
        if not args.eval_only and any(
            "chat-scenepp" in p or any(aux in p for aux in CHATSCENE_AUX_FILES) for p in missing
        ):
            msg += (
                "\n\nNote: Chat-Scene++ annotations (datasets/chat-scenepp/) and auxiliary eval files "
                "are not bundled in the AgentRel3D Hugging Face release; obtain them from "
                "https://github.com/ZzZZCHS/Chat-Scene. "
                "If you only want to evaluate on ESQA, run with --eval-only."
            )
        raise SystemExit(msg)

    expected = json.loads((repo / "resource_checksums.json").read_text())
    custom_a2o = bool(os.environ.get("A2O_WEIGHTS") and os.environ.get("A2O_WHITENING"))
    for name, spec in expected.items():
        path = resources[name]
        if custom_a2o and name.startswith("a2o_"):
            print(f"Custom {name}: encoder/PCA compatibility is checked at model load.")
            continue
        if path.stat().st_size != spec["bytes"]:
            raise SystemExit(f"Unexpected file size for {name}: {path}")
        if args.full_hash or name.startswith("a2o_"):
            if sha256(path) != spec["sha256"]:
                raise SystemExit(f"SHA-256 mismatch for {name}: {path}")

    if args.eval_only:
        if len(esqa_val) != 11:
            raise SystemExit("Expected 11 ESQA validation tasks")
        print(f"Checked {len(files)} evaluation resource files and 11 ESQA validation tasks.")
    else:
        if len(train) != 22 or len(val) != 16:
            raise SystemExit("Expected 22 training and 16 validation tasks")
        print(f"Checked {len(files)} resource files, 22 training tasks and 16 validation tasks.")


if __name__ == "__main__":
    main()
