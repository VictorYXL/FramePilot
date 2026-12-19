"""Compare reviewed actions on recorded inputs, stopping at the first divergence."""
from train_va12_context import WIN, D, BOX
from va_protocol import decode_waypoints
import torch, numpy as np, json, sys

torch._C._set_graph_executor_optimize(False)
rows = []
for stamp in ("171044", "171209", "171332", "171454", "171629"):
    root, = WIN.glob("20261219_" + stamp + "_*")
    for task in json.loads((root / "result.json").read_text())["tasks"]:
        index = task["queue_index"]
        frames = np.load(root / task["input_trace"])
        for step, (frame, plan) in enumerate(zip(frames, task["plans"], strict=True)):
            ops = [p["op"] for p in plan["parts"]] or [plan["op"]]
            if stamp == "171332" and index in (1, 3) and step == 1:
                ops = ["B"]
            if stamp == "171454" and index == 7 and step == 4:
                ops = ["done"]
            rows.append((stamp, index, step, frame, task, ops))
            if ops == ["done"]:
                break

with torch.no_grad():
    for name in sys.argv[1:]:
        model = torch.jit.load(str(D / name / "policy.pt"), map_location="cuda").eval()
        bad = []
        for offset in range(0, len(rows), 32):
            batch = rows[offset:offset+32]
            x = torch.tensor(np.stack([r[3] for r in batch]), device="cuda")
            g = torch.tensor([r[4]["goal_ids"] for r in batch], device="cuda")
            for r, z in zip(batch, model(x.permute(0,3,1,2)[:,None].contiguous(), g).cpu().numpy()):
                pred = decode_waypoints(z)
                ops = [p["op"] for p in pred["parts"]] or [pred["op"]]
                for part in pred["parts"]:
                    if part["op"] == "move":
                        x1,y1,x2,y2 = BOX[r[4]["goal"]["params"]["item_id"]]
                        u,v = part["point"]
                        if not (x1 <= u <= x2 and y1 <= v <= y2):
                            ops.append("miss")
                if ops != r[5]:
                    bad.append((r[:3], r[5], ops))
        print(name, len(rows), bad)
