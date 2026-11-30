"""Derive auditable weak labels from clean episodes without changing recordings."""

import argparse
import bisect
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path


GROUPS = ("single_front", "single_side", "single_back", "five_front", "five_side", "five_back")
MAX_ASSOCIATION_NS = 30_000_000


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def safe_name(name):
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Invalid source or episode name: {name!r}")
    return name


def episode_range(episode):
    start = episode["source_start_qpc_ns"] + episode["source_t_start_us"] * 1000
    end = start + episode["duration_us"] * 1000
    if end <= start:
        raise ValueError("Invalid episode interval")
    return start, end


def associate_commands(trace, valid_indices, commands):
    times = [row["decision_qpc_ns"] for row in trace]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Decision times must be strictly increasing")
    linked = {index: [] for index in valid_indices}
    events = []
    for event in commands:
        sent = event["sent_qpc_ns"]
        index = bisect.bisect_right(times, sent) - 1
        if event["type"] == "button_up":
            association = "release_event_not_assigned_to_decision"
        elif event["type"] not in ("button_down", "mouse_move"):
            association = "unsupported_event_type"
        elif index not in valid_indices:
            association = "no_decision_in_episode"
        elif sent - times[index] >= MAX_ASSOCIATION_NS:
            association = "decision_gap_exceeds_limit"
        else:
            association = "matched_initiation"
            linked[index].append(event)
        events.append({"association": association,
                       "associated_policy_step": trace[index]["step"] if association == "matched_initiation" else None,
                       "command": event})
    return linked, events


def derive_teacher(record, config):
    target = record.get("selected_target")
    error = record.get("crosshair_error_px")
    tolerance = config.get("fire_alignment_tolerance_px")
    if not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Missing or invalid alignment tolerance")
    if target is None:
        aligned = None
    else:
        if not isinstance(error, list) or len(error) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in error):
            raise ValueError(f"Invalid target offset at step {record['step']}")
        aligned = all(abs(value) <= tolerance for value in error)
    return {"source": "recorded_yolo_rule_teacher_unreviewed",
            "selected_detection": target, "candidate_detection": record.get("candidate_target"),
            "primary_detections": record.get("detections"),
            "rescue_640_detections": record.get("rescue_640_detections"),
            "fallback_detections": record.get("fallback_detections"),
            "candidate_source": record.get("candidate_source"),
            "low_confidence_status": record.get("low_confidence_status"),
            "aim_point_px": record.get("aim_point_px"), "crosshair_error_px": error,
            "aligned_to_selected_detection": aligned,
            "alignment_tolerance_px": tolerance,
            "fire_status": record.get("fire_status"), "fire_ready": record.get("fire_ready"),
            "fire_deferred_for_alignment": record.get("fire_deferred_for_alignment"),
            "requested_mouse_counts": record.get("requested_mouse_counts"),
            "searching": record.get("searching"), "search_waiting": record.get("search_waiting")}


def annotate_group(root, output, group, base=None):
    base = Path(base) if base is not None else root / (group + "_clean")
    episodes = read_jsonl(base / "episodes.jsonl")
    if not episodes:
        raise ValueError(f"No episodes in {base}")
    traces, configs, seen, intervals = {}, {}, set(), {}
    counts = Counter()
    with (output / (group + "_decisions.jsonl")).open("x", encoding="utf-8") as decisions_out, \
         (output / (group + "_commands.jsonl")).open("x", encoding="utf-8") as commands_out:
        for episode in episodes:
            source = safe_name(episode["source"])
            episode_id = safe_name(episode["episode_id"])
            if episode_id in seen:
                raise ValueError(f"Duplicate episode: {episode_id}")
            seen.add(episode_id)
            policy_dir = root / source / "policy"
            if source not in traces:
                traces[source] = sorted(read_jsonl(policy_dir / "trace.jsonl"), key=lambda row: row["decision_qpc_ns"])
                configs[source] = json.loads((policy_dir / "config.json").read_text(encoding="utf-8"))
                if len({row["step"] for row in traces[source]}) != len(traces[source]):
                    raise ValueError(f"Duplicate decision step: {source}")
            trace, config = traces[source], configs[source]
            start, end = episode_range(episode)
            for other_start, other_end in intervals.setdefault(source, []):
                if start < other_end and other_start < end:
                    raise ValueError(f"Overlapping episodes for {source}")
            intervals[source].append((start, end))
            valid = {i for i, row in enumerate(trace)
                     if start <= row["frame_received_qpc_ns"] < end and start <= row["decision_qpc_ns"] < end}
            for index in valid:
                if trace[index]["frame_received_qpc_ns"] > trace[index]["decision_qpc_ns"]:
                    raise ValueError(f"Noncausal frame in {source}")
            commands = read_jsonl(base / "episodes" / episode_id / "pico_commands.jsonl")
            linked, events = associate_commands(trace, valid, commands)
            for event in events:
                counts["commands_" + event["association"]] += 1
                commands_out.write(json.dumps({"group": group, "source": source, "episode_id": episode_id, **event}, ensure_ascii=False) + "\n")
            for index in sorted(valid):
                row = trace[index]
                frame = safe_name(row["frame"])
                if not (policy_dir / frame).is_file():
                    raise ValueError(f"Missing policy frame: {source} {frame}")
                teacher = derive_teacher(row, config)
                matched = linked[index]
                matched_fire = any(e["type"] == "button_down" and e.get("key") == "LB" for e in matched)
                if (row.get("fire_status") == "fire") != matched_fire:
                    counts["fire_status_command_mismatches"] += 1
                record = {"group": group, "source": source, "source_session_id": episode["source_session_id"],
                          "episode_id": episode_id, "policy_step": row["step"],
                          "frame_path": str(Path(source) / "policy" / frame),
                          "image_size_px": row["image_size"],
                          "frame_received_qpc_ns": row["frame_received_qpc_ns"],
                          "decision_qpc_ns": row["decision_qpc_ns"],
                          "teacher": teacher, "matched_initiating_commands": matched,
                          "matched_left_button_down": matched_fire,
                          "hit": None, "kill": None}
                decisions_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["decisions"] += 1
                counts["selected_detections"] += teacher["selected_detection"] is not None
                counts["alignment_unknown"] += teacher["aligned_to_selected_detection"] is None
                counts["matched_left_button_down"] += matched_fire
            counts["episodes"] += 1
    return {"counts": dict(counts), "sources": configs}


def main():
    parser = argparse.ArgumentParser()
    data = Path(__file__).resolve().parents[2] / "data"
    parser.add_argument("--data-root", type=Path, default=data / "collected" / "static_target")
    parser.add_argument("--output", type=Path, help="New output directory; must not already exist")
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    output = args.output.resolve() if args.output else data / "annotations" / "static_target" / ("weak_annotations_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    result = {group: annotate_group(root, output, group) for group in GROUPS}
    manifest = {"format": "static-target-weak-annotations/1.0", "data_root": str(root), "groups": result,
                "coordinate_system": "original policy screenshot pixels; detector boxes x1,y1,x2,y2",
                "time_basis": "Windows QPC nanoseconds: frame receipt, decision, and Pico send/ACK; not game display/effect time",
                "command_link": "Most recent decision within same clean episode and <30ms before initiating command. Releases remain unlinked events. No match is not proof of no action.",
                "weak_label_caveat": "YOLO detections and alignment are unreviewed teacher outputs. No detection means alignment unknown, not target absent. Hit and kill are unknown. Game action execution is unverified.",
                "raw_input": "Per-episode input_events.jsonl remains separate; initial states and physical device source may be unknown.",
                "initial_state": "Preserved in each clean episode record; do not infer a released key/button at its start."}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "counts": {group: result[group]["counts"] for group in GROUPS}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
