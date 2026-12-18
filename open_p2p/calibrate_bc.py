"""Calibrate an offline left-button decision on validation sessions only."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import bc_data
import train_bc


def metrics(predicted, actual):
    predicted = predicted.bool().reshape(-1)
    actual = actual.bool().reshape(-1)
    if predicted.shape != actual.shape:
        raise ValueError("Predictions and labels have different shapes")
    tp = int((predicted & actual).sum().item())
    fp = int((predicted & ~actual).sum().item())
    fn = int((~predicted & actual).sum().item())
    tn = int((~predicted & ~actual).sum().item())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": train_bc.ratio(tp, tp + fp), "recall": train_bc.ratio(tp, tp + fn),
            "f1": train_bc.ratio(2 * tp, 2 * tp + fp + fn),
            "accuracy": train_bc.ratio(tp + tn, tp + tn + fp + fn)}


def choose_thresholds(probabilities, actual):
    curve = []
    for i in range(1, 100):
        threshold = i / 100
        row = {"threshold": threshold, **metrics(probabilities >= threshold, actual)}
        curve.append(row)
    best_f1 = max(curve, key=lambda row: (row["f1"] or 0, row["threshold"]))
    eligible = [row for row in curve if row["precision"] is not None and row["precision"] >= 0.30
                and row["recall"] is not None and row["recall"] >= 0.10]
    precision_target = max(eligible, key=lambda row: (row["recall"], row["precision"], row["threshold"])) if eligible else None
    return curve, {"best_f1": best_f1, "precision_at_least_30pct_and_recall_10pct": precision_target}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--test-windows", type=train_bc.positive_int, default=128)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    settings = SimpleNamespace(**manifest["args"])
    selected, sessions = bc_data.load_split(train_bc.runtime.DATA, settings.train_windows,
                                            settings.validation_windows, settings.seed, args.test_windows)
    if sessions != manifest["source_sessions"]:
        raise ValueError("Source sessions do not match the recorded training manifest")
    for (split, group), windows in selected.items():
        if split != "test_reserved" and windows != manifest["windows"][f"{split}_{group}"]:
            raise ValueError(f"Windows differ from manifest for {split} {group}")
    chosen = {key: value for key, value in selected.items() if key[0] != "train"}
    model = train_bc.prepare_model()
    checkpoint = train_bc.load_mouse_heads(model, args.run / "best_mouse_heads.pt")
    data = train_bc.make_cache(model, chosen)
    output = args.run / ("calibration_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir()

    def logits_for(split, group):
        with torch.no_grad():
            logits, labels = train_bc.predictions(model, data[split, group])
            return logits[0].detach().cpu(), labels[0].detach().cpu()

    val = {group: logits_for("validation", group) for group in ("single", "five")}
    val_logits = torch.cat([val[g][0].reshape(-1, val[g][0].shape[-1]) for g in val])
    val_actual = torch.cat([val[g][1].reshape(-1) for g in val])
    curve, selected_thresholds = choose_thresholds(val_logits.softmax(-1)[:, 1], val_actual)
    locked = {"checkpoint_step": checkpoint["step"], "curve": curve, "selected": selected_thresholds,
              "selection_rule": "Validation only: maximize F1; separately maximize recall subject to precision >= 0.30 and recall >= 0.10. Ties favor higher threshold.",
              "limitation": "Teacher-forced preceding observed action tokens; thresholds affect future predictions in a real rollout and require separate rollout evaluation."}
    (output / "validation_selection.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")

    def evaluate_split(entries):
        scores = {}
        for group in ("single", "five", "combined"):
            if group == "combined":
                logits = torch.cat([entries[g][0].reshape(-1, entries[g][0].shape[-1]) for g in entries])
                labels = torch.cat([entries[g][1].reshape(-1) for g in entries])
            else:
                logits, labels = entries[group]
            probability = logits.softmax(-1)[..., 1]
            result = {"argmax": metrics(logits.argmax(-1) == 1, labels)}
            for name, row in selected_thresholds.items():
                result[name] = metrics(probability >= row["threshold"], labels) if row is not None else None
            scores[group] = result
        return scores

    test = {group: logits_for("test_reserved", group) for group in ("single", "five")}
    result = {"validation": evaluate_split(val), "test_reserved": evaluate_split(test),
              "test_windows": {group: selected["test_reserved", group] for group in ("single", "five")}}
    (output / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "selected": selected_thresholds,
                      "validation": result["validation"], "test_reserved": result["test_reserved"]}, indent=2))


if __name__ == "__main__":
    main()
