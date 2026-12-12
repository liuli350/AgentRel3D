import json
import os
import re

DATA_DIR = "" # TODO e.g. "/path/to/datasets_rhqa/SQAFormat"

BAD_PATTERNS = [
    r"<answer>.*?0\.0m.*?</answer>",
    r"<answer>.*?0\.0 .*?</answer>",
    r'<grounding>.*?\"wall\".*?</grounding>',
    r'<grounding>.*?\"floor\".*?</grounding>',
    r'<grounding>.*?\"ceiling\".*?</grounding>',
    r'<grounding>.*?\"object\".*?</grounding>',
    r'<grounding>.*?\"item\".*?</grounding>',
]

WALL_PATTERN = r'<grounding>.*?\"wall\".*?</grounding>'
WALL_EXEMPT_SUBSTRINGS = ("action_consequence", "passability")


def compile_patterns(skip_wall=False):
    pats = []
    for p in BAD_PATTERNS:
        if skip_wall and p == WALL_PATTERN:
            continue
        pats.append(re.compile(p))
        pats.append(re.compile(p.replace(r'\\"', '"')))
    return pats


def is_bad(text, patterns):
    return any(p.search(text) for p in patterns)


def filter_file(path, patterns, patterns_no_wall):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    kept = []
    dropped = 0
    for rec in data:
        qid = rec.get("qid", "")
        pats = patterns_no_wall if any(s in qid for s in WALL_EXEMPT_SUBSTRINGS) else patterns

        caption = rec.get("caption")
        if caption is not None and is_bad(caption, pats):
            dropped += 1
            continue

        ref_captions = rec.get("ref_captions")
        if ref_captions:
            refs = [c for c in ref_captions if not is_bad(c, pats)]
            if refs:
                rec["ref_captions"] = refs
                kept.append(rec)
            else:
                dropped += 1
            continue

        kept.append(rec)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=1)

    return len(data), dropped


def main():
    patterns = compile_patterns()
    patterns_no_wall = compile_patterns(skip_wall=True)
    total_kept = total_dropped = 0
    for name in sorted(os.listdir(DATA_DIR)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(DATA_DIR, name)
        n, dropped = filter_file(path, patterns, patterns_no_wall)
        total_kept += n - dropped
        total_dropped += dropped
        print(f"{name}: {n} -> {n - dropped} (dropped {dropped})")
    print(f"\nTotal: dropped {total_dropped} / {total_kept + total_dropped} samples")


if __name__ == "__main__":
    main()
