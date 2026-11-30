"""Link existing visual-screening records to Pico shots without asserting hits."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from annotate_clean import GROUPS, read_jsonl


def link_group(root, annotation_dir, group, base=None):
    reviews = defaultdict(list)
    base = Path(base) if base is not None else root / (group + "_clean")
    for row in read_jsonl(base / "shot_review.jsonl"):
        reviews[row["source"], row["source_t_us"]].append(row)
    seen = set()
    for event in read_jsonl(annotation_dir / (group + "_commands.jsonl")):
        command = event["command"]
        if command["type"] != "button_down" or command.get("key") != "LB":
            continue
        key = (event["source"], command["source_t_us"])
        if key in seen:
            raise ValueError(f"Duplicate shot: {group} {key}")
        seen.add(key)
        matches = reviews[key]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one review for {group} {key}; found {len(matches)}")
        yield {"group": group, "source": event["source"], "episode_id": event["episode_id"],
               "sent_qpc_ns": command["sent_qpc_ns"], "source_t_us": command["source_t_us"],
               "decision_association": event["association"],
               "policy_step": event["associated_policy_step"],
               "visual_screening": matches[0], "hit": None, "kill": None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("annotation_dir", type=Path)
    args = parser.parse_args()
    directory = args.annotation_dir.resolve(strict=True)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "static-target-weak-annotations/1.0":
        raise ValueError("Unsupported annotation format")
    root = Path(manifest["data_root"]).resolve(strict=True)
    output = directory / "shot_visual_evidence.jsonl"
    counts = Counter()
    with output.open("x", encoding="utf-8") as target:
        groups = manifest["groups"]
        if not groups or set(groups) - set(GROUPS):
            raise ValueError("Invalid annotation groups")
        for group in groups:
            base = groups[group].get("dataset_path")
            for record in link_group(root, directory, group, base=base):
                counts[record["visual_screening"]["review"]] += 1
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "shots": sum(counts.values()), "screening_counts": dict(counts),
                      "limitation": "Existing visual screening only; not verified hit or kill labels."}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
