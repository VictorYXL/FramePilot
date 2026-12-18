"""Offline replay of the VA purchase test split. Never sends input."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


@torch.inference_mode()
def evaluate(model_dir, samples, offset):
    # Match the deployed TorchScript runtime and its one-frame input.
    torch._C._set_graph_executor_optimize(False)
    model = torch.jit.load(str(model_dir / "policy.pt"), map_location="cuda").eval()
    goals = json.loads((model_dir / "goals.json").read_text(encoding="utf8"))
    rows = json.loads((samples / "rows.json").read_text(encoding="utf8"))
    # The test sessions used by goal_more.py, independent of manifest ordering.
    sessions = {"7e791709", "6ce094aa", "aeb1fee6"}
    results = []
    for row in rows:
        if row["name"].split("_")[0] not in sessions:
            continue
        path = samples / f"{row['name']}_{offset}.npz"
        with np.load(path) as saved:
            rgb = torch.tensor(saved["rgb"][:1], device="cuda")
        goal = torch.tensor([goals[row["item"]]], device="cuda")
        z = model(rgb[None].permute(0, 1, 4, 2, 3), goal)[0].cpu().numpy()
        if z.shape != (12, 4) or not np.isfinite(z).all():
            raise ValueError(f"Invalid output for {path}")
        events = np.argwhere(z[:, :2] > 0.5)
        result = dict(name=row["name"], item=row["item"], events=events.tolist())
        if events[:, 1].tolist() == [0, 1, 0] and np.all(np.diff(events[:, 0]) > 0):
            start, click, _ = events[:, 0]
            predicted = z[start + 1 : click, 2:].sum(0)
            target = np.load(path.with_suffix(".npy"))[:, 2:].sum(0)
            result["rounded_abs_error_xy"] = np.abs(
                predicted.round() - target.round()
            ).tolist()
        results.append(result)
    if not results:
        raise ValueError("No matching test sessions")
    errors = [r["rounded_abs_error_xy"] for r in results if "rounded_abs_error_xy" in r]
    return dict(
        samples=len(results),
        ordered=len(errors),
        rounded_mae_960x540=float(np.mean(errors)) if errors else None,
        trials=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", dest="model_dir", type=Path, default=ROOT / "models/va_v1.1"
    )
    parser.add_argument("--samples", type=Path, default=ROOT / "others/temp/va_v1")
    parser.add_argument("--offset", type=int, default=25000)
    print(
        json.dumps(evaluate(**vars(parser.parse_args())), ensure_ascii=False, indent=2)
    )
