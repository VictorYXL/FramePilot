"""Action-conditioned replay on discrete recorded snapshots, without any hardware.
The environment jumps to the next recorded phase on a simulated event. No real
pointer dynamics, economy, scrolling or failures are simulated.
"""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from agent.loop_policy import Policy, ActionDecoder
from prepare_loop import OUT
from train_loop import GOALS, DEST


class Replay:
    def __init__(self, r, initial):
        with np.load(OUT / (r["name"] + ".npz")) as z:
            self.frames = z["rgb"][z["idx"][:, -1]]
            t = z["times"]
        a, c, b = r["times"]
        self.seqs = [
            np.argmin(abs(t - v))
            for v in [a - 180000, a + 140000, c - 10000, b - 16000, b + 140000]
        ]
        self.state = initial
        self.i = self.seqs[initial]

    def tap(self, key):
        if (key, self.state) not in [("B", 0), ("LB", 2), ("B", 3)]:
            raise RuntimeError(f"unexpected {key} in phase {self.state}")
        self.state += 1
        self.i = self.seqs[self.state]

    def move(self, x, y):
        if not (212 < x * 960 < 283 and 123 < y * 540 < 168):
            raise RuntimeError("outside evaluation rectangle")
        if self.state == 1:
            self.i = min(self.i + 2, self.seqs[2])
            if self.i == self.seqs[2]:
                self.state = 2
            return False
        if self.state == 0:
            raise RuntimeError("motion before menu")
        return True


def simulate(policy, r, initial, latency_ms=15, feedback_ms=0):
    policy.reset()
    env = Replay(r, initial)
    log = {}
    controller = ActionDecoder(env, log)
    observations = []
    # One action per fresh prediction. Feedback delay models stale display frames.
    from unittest.mock import patch

    clock = [0.0]
    controller.started = 0.0
    with patch("agent.loop_policy.monotonic", lambda: clock[0]):
        try:
            visible = env.i
            pending = []
            for gen in range(64):
                now = gen * latency_ms
                while pending and pending[0][0] <= now:
                    visible = pending.pop(0)[1]
                observations.append(env.frames[visible])
                frames = [
                    observations[max(0, gen - (delay + latency_ms - 1) // latency_ms)]
                    for delay in (180, 120, 60, 0)
                ]
                chunk = policy.predict(frames, GOALS["短炮"])
                clock[0] = (now + latency_ms) / 1000
                previous = env.i
                if controller(chunk[latency_ms // 20], now / 1000, gen):
                    return dict(
                        log,
                        passed=env.state == 4,
                        reason=None if env.state == 4 else "early done",
                    )
                if previous != env.i:
                    pending.append((now + latency_ms + feedback_ms, env.i))
        except RuntimeError as exc:
            return dict(log, passed=False, reason=str(exc))
    return dict(log, passed=False, reason=f"stalled in phase {env.state}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path)
    parser.add_argument(
        "--latency", type=int, default=15, choices=range(1, 200), metavar="MS"
    )
    parser.add_argument("--feedback", type=int, default=0)
    args = parser.parse_args()
    candidate = args.candidate
    report = candidate or OUT
    DEST = candidate or DEST
    policy = Policy(DEST)
    results = []
    for r in json.loads((OUT / "rows.json").read_text()):
        if r["fold"] != "test" or r["items"] != ["短炮"]:
            continue
        for i in range(4):
            result = simulate(policy, r, i, args.latency, args.feedback)
            print(r["name"], i, result["passed"], result.get("reason", ""))
            results.append(dict(name=r["name"], start=i, **result))
    (report / f"direct_{args.latency}_{args.feedback}.json").write_text(
        json.dumps(results, indent=2)
    )
