"""Train the existing action head with corrective supervision and replay distillation."""
import torch, numpy as np, json
from torch.nn import functional as F
from train_va12_context import WIN, D, features, GOALS

torch.manual_seed(42)
torch._C._set_graph_executor_optimize(False)
m = torch.jit.load(str(D / "exposure/policy.pt"), map_location="cuda").eval()
images, goals, labels = [], [], []
for stamp in ("154554", "155733", "171332", "171454"):
    root, = WIN.glob("20261219_" + stamp + "_*")
    for task in json.loads((root / "result.json").read_text())["tasks"]:
        idx = task["queue_index"]
        for i, frame in enumerate(np.load(root / task["input_trace"])):
            close = stamp == "171332" and idx in (1, 3) and i == 1
            stop = stamp == "171454" and idx == 7 and i == 4
            for goal in GOALS.values() if close or stop else [task["goal_ids"]]:
                images.append(frame)
                goals.append(goal)
                labels.append(1 if close else 0 if stop else -1)
            if stop:
                break
x = torch.cat([features(m, a, b) for a,b in zip(
    torch.tensor(np.stack(images),device="cuda").split(32),
    torch.tensor(goals,device="cuda").split(32))])
y = torch.tensor(labels,device="cuda")
mask = y >= 0
target = torch.stack([y,1-y],1)[mask].float()
for p in m.head.parameters():
    p.requires_grad_(True)
opt = torch.optim.AdamW(m.head.parameters(), lr=0.00008)
teacher = m.head(x).detach().reshape(-1,12,4)
for step in range(150):
    z = m.head(x).reshape(-1,12,4)
    logits = torch.stack([z[:,0,0],z[:,6,1]],1)[mask]
    margin = (logits*(2*target-1)).min().item()
    if margin > 1.5:
        break
    loss = F.binary_cross_entropy_with_logits(logits,target) + (z[~mask]-teacher[~mask]).square().mean()
    old = teacher[~mask, :7, :2]
    loss = loss + 5 * F.relu(old.abs().clamp(max=1) - z[~mask, :7, :2] * old.sign()).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print(step, margin)
out = D / "terminal_keep"
out.mkdir(exist_ok=True)
m.save(str(out / "policy.pt"))
