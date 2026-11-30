"""Join cleaned Pico events to the policy image that produced each decision."""

import bisect
from collections import Counter
from pathlib import Path
import random

import bc_data


MAX_SEND_DELAY_NS = 30_000_000
MAX_FRAME_GAP_NS = 500_000_000


def episode_windows(base, episode, trace, times, policy_path, split, group):
    start = episode["source_start_qpc_ns"] + episode["source_t_start_us"] * 1000
    end = start + episode["duration_us"] * 1000
    relevant = {i: [] for i, decision in enumerate(trace)
                if start <= decision["frame_received_qpc_ns"] < end and start <= decision["decision_qpc_ns"] < end}
    counts = Counter()
    for event in bc_data.read_jsonl(Path(base) / "episodes" / episode["episode_id"] / "pico_commands.jsonl"):
        if event["type"] == "button_up":
            continue
        if event["type"] not in ("button_down", "mouse_move"):
            raise ValueError(f"Unsupported action: {event}")
        index = bisect.bisect_right(times, event["sent_qpc_ns"]) - 1
        if index not in relevant:
            counts["commands_outside_aligned_decisions"] += 1
            continue
        if event["sent_qpc_ns"] - times[index] >= MAX_SEND_DELAY_NS:
            raise ValueError(f"Command is too late for decision: {episode['episode_id']}, {event}")
        relevant[index].append(event)

    runs = []
    current = []
    previous = None
    for index, commands in relevant.items():
        decision = trace[index]
        if decision["frame_received_qpc_ns"] > decision["decision_qpc_ns"]:
            raise ValueError(f"Decision precedes its input frame at step {decision['step']}")
        fires = [event for event in commands if event["type"] == "button_down"]
        moves = [event for event in commands if event["type"] == "mouse_move"]
        if len(fires) > 1 or len(moves) > 1 or any(event.get("key") != "LB" for event in fires):
            raise ValueError(f"Unexpected actions at step {decision['step']}")
        if bool(fires) != (decision.get("fire_status") == "fire"):
            raise ValueError(f"Fire status disagrees with command at step {decision['step']}")
        if moves and [moves[0]["dx"], moves[0]["dy"]] != decision.get("requested_mouse_counts"):
            raise ValueError(f"Movement disagrees with decision at step {decision['step']}")
        name = decision["frame"]
        image = policy_path / name
        if Path(name).name != name or not image.is_file():
            raise ValueError(f"Missing or unsafe policy frame: {image}")
        if previous is not None and (decision["step"] != previous["step"] + 1 or
                                     decision["frame_received_qpc_ns"] - previous["frame_received_qpc_ns"] > MAX_FRAME_GAP_NS):
            runs.append(current)
            current = []
        if previous is not None and decision["frame_received_qpc_ns"] <= previous["frame_received_qpc_ns"]:
            raise ValueError("Policy frames are not strictly time ordered")
        current.append({"frame_index": int(Path(name).stem), "frame": name, "step": decision["step"],
                        "frame_received_qpc_ns": decision["frame_received_qpc_ns"],
                        "decision_qpc_ns": decision["decision_qpc_ns"],
                        "left_down": bool(fires), "dx": moves[0]["dx"] if moves else 0,
                        "dy": moves[0]["dy"] if moves else 0})
        previous = decision
        counts["decisions"] += 1
        counts["fire_commands"] += len(fires)
    runs.append(current)

    windows = []
    for run in runs:
        for start_index in range(0, len(run) - bc_data.WINDOW_SIZE + 1, bc_data.WINDOW_SIZE):
            windows.append({"episode_id": episode["episode_id"], "source": episode["source"],
                            "source_session_id": episode["source_session_id"], "path": str(policy_path),
                            "split": split, "group": group,
                            "cells": run[start_index:start_index + bc_data.WINDOW_SIZE]})
    counts["windows"] = len(windows)
    return windows, counts


def load_source_windows(data_root, dataset, source, split):
    root = Path(data_root)
    base = Path(dataset)
    if not source or Path(source).name != source:
        raise ValueError(f"Invalid source name: {source!r}")
    episodes = [e for e in bc_data.read_jsonl(base / "episodes.jsonl") if e["source"] == source]
    if not episodes or len({e["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError(f"Missing or duplicate episodes for {source}")
    sessions = {e["source_session_id"] for e in episodes}
    if len(sessions) != 1:
        raise ValueError(f"Expected one session for {source}")
    policy_path = root / source / "policy"
    trace = bc_data.read_jsonl(policy_path / "trace.jsonl")
    if any(not entry.get("frame_received_qpc_ns") or not entry.get("decision_qpc_ns") for entry in trace):
        raise ValueError(f"Missing policy timestamps in {source}")
    trace.sort(key=lambda entry: entry["decision_qpc_ns"])
    times = [entry["decision_qpc_ns"] for entry in trace]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"Policy decision timestamps not strictly ordered in {source}")
    windows, audit = [], Counter()
    intervals = []
    for episode in episodes:
        start = episode["source_start_qpc_ns"] + episode["source_t_start_us"] * 1000
        end = start + episode["duration_us"] * 1000
        if end <= start or any(start < b and a < end for a, b in intervals):
            raise ValueError(f"Invalid or overlapping episodes for {source}")
        intervals.append((start, end))
        selected, counts = episode_windows(base, episode, trace, times, policy_path, split, "single")
        windows.extend(selected)
        audit.update(counts)
    if not windows:
        raise ValueError(f"No usable windows for {source}")
    return windows, next(iter(sessions)), dict(audit)


def load_split(data_root, train_count=200, validation_count=26, test_count=None, seed=42):
    root = Path(data_root)
    sources = {"train": {"single": {f"single_front_{i}" for i in range(1, 9)}, "five": {"five_front_1"}},
               "validation": {"single": {"single_front_9"}, "five": {"five_front_3"}},
               "test_reserved": {"single": {"single_front_10"}, "five": {"five_front_2"}}}
    included = ("train", "validation", "test_reserved") if test_count is not None else ("train", "validation")
    candidates = {(split, group): [] for split in included for group in ("single", "five")}
    session_ids = {split: set() for split in sources}
    audit = Counter()
    for group in ("single", "five"):
        base = root / f"{group}_front_clean"
        episodes = bc_data.read_jsonl(base / "episodes.jsonl")
        actual = {episode["source"] for episode in episodes}
        expected = set().union(*(sources[split][group] for split in sources))
        if actual != expected:
            raise ValueError(f"Unexpected sources for {group}: {actual ^ expected}")
        for source in sorted(actual):
            split = next(name for name in sources if source in sources[name][group])
            source_episodes = [episode for episode in episodes if episode["source"] == source]
            session_ids[split].update(episode["source_session_id"] for episode in source_episodes)
            if split not in included:
                continue
            policy_path = root / source / "policy"
            trace = bc_data.read_jsonl(policy_path / "trace.jsonl")
            if any(not entry.get("frame_received_qpc_ns") or not entry.get("decision_qpc_ns") for entry in trace):
                raise ValueError(f"Missing policy timestamps in {source}")
            trace.sort(key=lambda entry: entry["decision_qpc_ns"])
            times = [entry["decision_qpc_ns"] for entry in trace]
            if any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError(f"Policy decision timestamps not strictly ordered in {source}")
            for episode in source_episodes:
                windows, counts = episode_windows(base, episode, trace, times, policy_path, split, group)
                candidates[split, group].extend(windows)
                audit.update({f"{split}_{group}_{name}": value for name, value in counts.items()})
    names = list(session_ids)
    if any(session_ids[a] & session_ids[b] for i, a in enumerate(names) for b in names[i + 1:]):
        raise ValueError("Source session leakage between splits")
    rng = random.Random(seed)
    counts = [("train", train_count), ("validation", validation_count)]
    if test_count is not None:
        counts.append(("test_reserved", test_count))
    selected = {}
    for split, count in counts:
        for group in ("single", "five"):
            group_count = count[group] if isinstance(count, dict) else count
            selected[split, group] = bc_data.select_windows(candidates[split, group], group_count, rng, False)
    return selected, {name: sorted(values) for name, values in session_ids.items()}, dict(audit)
