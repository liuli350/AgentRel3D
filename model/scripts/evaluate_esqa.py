"""Score ESQA prediction JSONs using the per-task and task-macro paper metrics."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean


PERCEPTION = ("understand_position", "understand_rotation")
MEASUREMENT = ("relative_angle", "relative_position", "object_size", "size_comparison")
ACTION = ("passability", "placement", "reachability", "action_consequence", "speed")
NUMBER = r"[-+]?\d*\.?\d+"
DIMENSIONS = r"(\d+\.?\d*)\s*[×x]\s*(\d+\.?\d*)"


def first_number(text):
    match = re.search(NUMBER, text)
    return float(match[0]) if match else None


def measurement(text, dimensions=False):
    # Keep the original parser for Table 1. Units between the two numbers
    # prevent a match to the paired format, so we use the first number.
    match = re.search(DIMENSIONS, text) if dimensions else None
    if match:
        return tuple(float(value) for value in match.groups())
    number = first_number(text)
    return (number,) if number is not None else ()


def object_name(text):
    name = text.strip().lower()
    if name.startswith("the "):
        name = name[4:]
    return re.split(r"[,.]", name, maxsplit=1)[0].strip()


def yes_no(text):
    text = text.strip().lower()
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"


def collision(text):
    text = text.lower()
    if "collision" in text:
        return True
    if "not collide" in text:
        return False


def percent(correct, total):
    return 100 * correct / total if total else None


def classification(pairs):
    return percent(sum(pred == ref for pred, ref in pairs), len(pairs))


def circular_error(pred, ref):
    gap = abs(pred - ref) % 360
    return min(gap, 360 - gap)


def numeric_metrics(errors, eligible, threshold, count_missing=False):
    hits = sum(error <= threshold for error in errors)
    denominator = eligible if count_missing else len(errors)
    return {
        "Acc@tau": percent(hits, denominator) if denominator else (0.0 if eligible else None),
        "MAE": mean(errors) if errors else None,
        "numeric_pairs": len(errors),
        "numeric_eligible": eligible,
    }


def score_measurement(rows, threshold, dimensions=False, error=None):
    errors = []
    eligible = 0
    for pred, ref in rows:
        target = measurement(ref, dimensions)
        estimate = measurement(pred, dimensions and len(target) == 2)
        eligible += len(target)
        if len(target) != len(estimate):
            continue
        errors.extend(
            error(a, b) if error else abs(a - b) for a, b in zip(estimate, target)
        )
    return numeric_metrics(errors, eligible, threshold)


def score_understand_position(rows):
    return {"Acc": classification([(object_name(pred), object_name(ref)) for pred, ref in rows])}


def score_understand_rotation(rows):
    return score_understand_position(rows)


def score_relative_angle(rows):
    return score_measurement(rows, 7.0, error=circular_error)


def score_relative_position(rows):
    return score_measurement(rows, 0.1)


def score_object_size(rows):
    return score_measurement(rows, 0.1, dimensions=True)


def score_size_comparison(rows):
    pairs = [(object_name(pred), object_name(ref)) for pred, ref in rows if measurement(ref)]
    return {"Acc": classification(pairs), **score_measurement(rows, 0.1, dimensions=True)}


def score_yes_no_with_value(rows, count_missing=False):
    decisions = []
    errors = []
    eligible = 0
    for pred, ref in rows:
        ref_number = first_number(ref)
        ref_decision = yes_no(ref)
        if ref_number is None:
            continue
        eligible += 1
        if ref_decision is not None:
            decisions.append((yes_no(pred), ref_decision))
        pred_number = first_number(pred)
        if pred_number is not None:
            errors.append(abs(pred_number - ref_number))
    return {"Acc": classification(decisions), **numeric_metrics(errors, eligible, 0.1, count_missing)}


def score_passability(rows):
    return score_yes_no_with_value(rows)


def score_reachability(rows):
    return score_yes_no_with_value(rows)


def score_speed(rows):
    return score_yes_no_with_value(rows, count_missing=True)


def score_action_consequence(rows):
    decisions = []
    errors = []
    collision_questions = 0
    for pred, ref in rows:
        ref_collision = collision(ref)
        ref_distance = first_number(ref) if ref_collision else None
        if ref_collision is None or (ref_collision and ref_distance is None):
            continue
        pred_collision = collision(pred)
        decisions.append((pred_collision, ref_collision))
        if ref_collision:
            collision_questions += 1
            pred_distance = first_number(pred) if pred_collision else None
            if pred_distance is not None:
                errors.append(abs(pred_distance - ref_distance))
    return {"Acc": classification(decisions), **numeric_metrics(errors, collision_questions, 0.1)}


def placement_region(text):
    match = re.search(rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*,\s*({NUMBER})\s*\)", text)
    diameters = re.findall(r"(\d+\.?\d*)\s*m", text)
    if not match or not diameters:
        return None
    return float(match[1]), float(match[2]), float(diameters[-1]) / 2


def circle_iou(pred, ref):
    x, y, r = pred
    u, v, s = ref
    distance = math.hypot(x - u, y - v)
    if r <= 0 or s <= 0 or distance >= r + s:
        return 0.0
    if distance <= abs(r - s):
        intersection = math.pi * min(r, s) ** 2
    else:
        c1 = (distance**2 + r**2 - s**2) / (2 * distance * r)
        c2 = (distance**2 + s**2 - r**2) / (2 * distance * s)
        chord = (r + s - distance) * (distance + r - s) * (distance - r + s) * (distance + r + s)
        intersection = (
            r**2 * math.acos(max(-1, min(1, c1)))
            + s**2 * math.acos(max(-1, min(1, c2)))
            - 0.5 * math.sqrt(max(0, chord))
        )
    return intersection / (math.pi * (r**2 + s**2) - intersection)


def score_placement(rows):
    decisions = []
    hits = 0
    for pred, ref in rows:
        target = placement_region(ref)
        ref_decision = yes_no(ref)
        if target is None or ref_decision is None:
            continue
        decisions.append((yes_no(pred), ref_decision))
        region = placement_region(pred)
        if region is not None and circle_iou(region, target) >= 0.25:
            hits += 1
    return {"Acc": classification(decisions), "Acc@tau": percent(hits, len(decisions))}


def macro_average(values):
    valid = [value for value in values if value is not None]
    return mean(valid) if valid else None


def score_perception(tasks):
    return {"Acc": macro_average(tasks[task]["Acc"] for task in PERCEPTION)}


def score_metric_reasoning(tasks):
    scores = [tasks[task] for task in MEASUREMENT]
    errors = [
        tasks[task]["MAE"] / (180 if task == "relative_angle" else 1)
        for task in MEASUREMENT if tasks[task]["MAE"] is not None
    ]
    return {
        "Acc@tau": macro_average(score["Acc@tau"] for score in scores if score["numeric_pairs"]),
        "NMAE": macro_average(errors),
    }


def score_action(tasks):
    return {
        "Acc": macro_average(tasks[task]["Acc"] for task in ACTION),
        "Acc@tau": macro_average(
            tasks[task]["Acc@tau"] for task in ACTION
            if task == "placement" or tasks[task]["numeric_pairs"] or task == "speed"
        ),
    }


SCORERS = {
    "understand_position": score_understand_position,
    "understand_rotation": score_understand_rotation,
    "relative_angle": score_relative_angle,
    "relative_position": score_relative_position,
    "object_size": score_object_size,
    "size_comparison": score_size_comparison,
    "passability": score_passability,
    "placement": score_placement,
    "reachability": score_reachability,
    "action_consequence": score_action_consequence,
    "speed": score_speed,
}


def task_from_filename(path):
    for task in SCORERS:
        if path.stem in (task, f"preds_{task}") or re.fullmatch(
            rf"preds_epoch-?\d+_step\d+_{task}", path.stem
        ):
            return task


def read_predictions(path):
    items = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a non-empty JSON list")
    rows = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict) or "pred" not in item:
            raise ValueError(f"{path}, row {index}: missing 'pred'")
        pred = item["pred"]
        refs = item.get("ref_captions") or item.get("gt")
        if isinstance(refs, list) and refs:
            refs = refs[0]
        if (pred is not None and not isinstance(pred, str)) or not isinstance(refs, str) or not refs.strip():
            raise ValueError(f"{path}, row {index}: expected prediction text and a reference answer")
        rows.append((pred or "", refs))
    return rows


def prediction_files(path, task):
    if path.is_file():
        name = task or task_from_filename(path)
        if not name:
            raise ValueError("Pass --task to score a file with a nonstandard name.")
        return {name: path}
    if not path.is_dir():
        raise ValueError(f"Prediction path does not exist: {path}")
    files = {}
    for file in sorted(path.glob("*.json")):
        name = task_from_filename(file)
        if name is None or (task and name != task):
            continue
        if name in files:
            raise ValueError(f"Multiple prediction files for {name}. Use one directory per checkpoint.")
        files[name] = file
    if not files:
        raise ValueError(f"No ESQA prediction files found in {path}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="A prediction JSON or a directory containing one file per task.")
    parser.add_argument("--task", choices=SCORERS, help="Select a single task or label one input file.")
    args = parser.parse_args()
    try:
        files = prediction_files(args.predictions, args.task)
        tasks = {}
        for name, path in files.items():
            rows = read_predictions(path)
            tasks[name] = {"n": len(rows), **SCORERS[name](rows)}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    groups = {}
    if all(task in tasks for task in PERCEPTION):
        groups["Perception"] = score_perception(tasks)
    if all(task in tasks for task in MEASUREMENT):
        groups["Metric"] = score_metric_reasoning(tasks)
    if all(task in tasks for task in ACTION):
        groups["Action"] = score_action(tasks)
    print(json.dumps({"tasks": tasks, "groups": groups}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
