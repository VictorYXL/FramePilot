"""Causal 20 Hz mouse labels for the cleaned static-target recordings."""

import bisect
import json
from pathlib import Path
import random

INTERVAL_US = 50_000
WINDOW_SIZE = 8
MAX_FRAME_AGE_US = 100_000


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def build_cells(frames, events, duration_us):
    if not frames or frames[0]["t_us"] != 0:
        raise ValueError("An episode must start with an indexed frame at t=0")
    times = [frame["t_us"] for frame in frames]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Frame capture times must be strictly increasing")
    if any(frame["frame_index"] != i for i, frame in enumerate(frames)):
        raise ValueError("Frame indices must be consecutive and start at zero")
    event_times = [event["t_us"] for event in events]
    if any(t < 0 or t >= duration_us for t in event_times):
        raise ValueError("Pico event is outside the episode")
    if any(b < a for a, b in zip(event_times, event_times[1:])):
        raise ValueError("Pico events are not in chronological order")

    cells = []
    event_index = 0
    left = None
    for grid in range(0, duration_us - INTERVAL_US + 1, INTERVAL_US):
        frame_index = bisect.bisect_right(times, grid) - 1
        if frame_index < 0:
            raise ValueError("No frame available at the grid time")
        dx = dy = transitions = 0
        while event_index < len(events) and events[event_index]["t_us"] < grid + INTERVAL_US:
            event = events[event_index]
            if event["t_us"] < grid:
                raise ValueError("An input event was skipped")
            kind = event["type"]
            if kind == "mouse_move":
                dx += event["dx"]
                dy += event["dy"]
            elif kind in ("button_down", "button_up") and event.get("key") == "LB":
                left = kind == "button_down"
                transitions += 1
            else:
                raise ValueError(f"Unsupported Pico event: {event}")
            event_index += 1
        cells.append({
            "grid_us": grid,
            "frame_index": frame_index,
            "frame_t_us": times[frame_index],
            "dx": dx,
            "dy": dy,
            "left_down": left,
            "valid": left is not None and transitions < 2 and grid - times[frame_index] <= MAX_FRAME_AGE_US,
        })
    return cells


def episode_candidates(base, episode, split, group):
    path = Path(base) / "episodes" / episode["episode_id"]
    frames = read_jsonl(path / "frames.jsonl")
    events = read_jsonl(path / "pico_commands.jsonl")
    cells = build_cells(frames, events, episode["duration_us"])
    result = []
    for start in range(0, len(cells) - WINDOW_SIZE + 1, WINDOW_SIZE):
        window = cells[start : start + WINDOW_SIZE]
        if not all(cell["valid"] for cell in window):
            continue
        result.append({
            "episode_id": episode["episode_id"],
            "source": episode["source"],
            "source_session_id": episode["source_session_id"],
            "path": str(path),
            "split": split,
            "group": group,
            "cells": window,
        })
    return result


def select_windows(candidates, count, rng, activity_balanced):
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} valid windows available; need {count}")
    pool = list(candidates)
    rng.shuffle(pool)
    if not activity_balanced:
        return pool[:count]
    active = [window for window in pool if any(cell["dx"] or cell["dy"] or cell["left_down"] for cell in window["cells"])]
    if len(active) < count // 2:
        raise ValueError(f"Only {len(active)} active windows available")
    selected = active[: count // 2]
    selected_ids = {id(window) for window in selected}
    selected.extend(window for window in pool if id(window) not in selected_ids and len(selected) < count)
    rng.shuffle(selected)
    return selected


def load_split(data_root, train_count=48, validation_count=32, seed=42, test_count=None):
    roots = {
        "single": Path(data_root) / "single_front_clean",
        "five": Path(data_root) / "five_front_clean",
    }
    sources = {
        "train": {"single": {f"single_front_{i}" for i in range(1, 9)}, "five": {"five_front_1"}},
        "validation": {"single": {"single_front_9"}, "five": {"five_front_3"}},
        "test_reserved": {"single": {"single_front_10"}, "five": {"five_front_2"}},
    }
    sessions = {split: set() for split in sources}
    included = ("train", "validation", "test_reserved") if test_count is not None else ("train", "validation")
    candidates = {(split, group): [] for split in included for group in roots}
    for group, base in roots.items():
        episodes = read_jsonl(base / "episodes.jsonl")
        actual_sources = {episode["source"] for episode in episodes}
        expected_sources = set().union(*(sources[split][group] for split in sources))
        if actual_sources != expected_sources:
            raise ValueError(f"Unexpected source sessions for {group}: {actual_sources ^ expected_sources}")
        for episode in episodes:
            split = next(name for name in sources if episode["source"] in sources[name][group])
            sessions[split].add(episode["source_session_id"])
            if split in included:
                candidates[split, group].extend(episode_candidates(base, episode, split, group))
    names = list(sessions)
    if any(sessions[a] & sessions[b] for i, a in enumerate(names) for b in names[i + 1 :]):
        raise ValueError("Source session leakage between splits")
    rng = random.Random(seed)
    selected = {}
    counts = [("train", train_count), ("validation", validation_count)]
    if test_count is not None:
        counts.append(("test_reserved", test_count))
    for split, count in counts:
        for group in roots:
            selected[split, group] = select_windows(candidates[split, group], count, rng, split == "train")
    return selected, {name: sorted(values) for name, values in sessions.items()}
