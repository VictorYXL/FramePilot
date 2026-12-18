from pathlib import Path
import numpy as np, json, torch

d = Path("models/va1")
a = Path("others/temp/va_v1")
torch._C._set_graph_executor_optimize(False)
m = torch.jit.load(str(d / "policy.pt"), map_location="cuda").eval()
g = json.loads((d / "goals.json").read_text())
for r in json.loads((a / "rows.json").read_text())[32:]:
    f = a / (r["name"] + "_25000.npz")
    x = torch.tensor(np.load(f)["rgb"][:1], device="cuda")[None].permute(0, 1, 4, 2, 3)
    y = np.load(f.with_suffix(".npy"))[:, 2:].sum(0)
    for item in [r["item"], "短炮"]:
        z = m(x, torch.tensor([g[item]], device="cuda"))[0].cpu().numpy()
        print(
            r["name"],
            item,
            (z[:, :2] > 0.5).nonzero(),
            z[1:8, 2:].sum(0).round(),
            y.round(),
        )
