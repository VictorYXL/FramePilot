"""Build four-Hz causal observation/action windows from two independent partner matches."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
import json
from pathlib import Path

import av
import numpy as np

STEP = 250_000
WINDOW = 8
KEYS = "w a s d left_shift left_ctrl space tab caps_lock b 1 2 3 4 5 q e c x f r g escape".split()
CHANNELS = KEYS + ["mouse:left", "mouse:right", "mouse:middle", "mouse:x1", "mouse:x2"]


def us(clock):
    h, m, s = clock.split(":")
    return round((int(h)*3600 + int(m)*60 + float(s))*1e6)


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def build(package, strategy, output, external):
    meta = json.loads((package / "metadata.json").read_bytes())
    frames = rows(package / "frames.jsonl")
    events = rows(package / "input_events.jsonl")
    times = [r["t_us"] for r in frames]
    et = [e["t_us"] for e in events]
    assert all(a < b for a,b in zip(times,times[1:])) and et == sorted(et)
    segments = meta.get("segments", [])
    if len(segments) > 1:
        raise ValueError("Multiple segment snapshots require separate replay")
    with strategy.open(encoding="utf-8-sig") as f:
        spans = {}
        for start,end,kind,number,*_ in list(csv.reader(f, delimiter="\t"))[1:]:
            if kind not in ("回合", "回合阶段") or not number.isdigit():
                continue
            n = int(number)
            lo,hi = us(start),us(end)
            a,b = spans.get(n,(lo,hi))
            spans[n] = min(a,lo),max(b,hi)
    assert spans and all(spans[n][1] <= spans[m][0] for n,m in zip(sorted(spans),sorted(spans)[1:]))
    gaps = [(a,b) for a,b in zip(times,times[1:]) if b-a > STEP]
    gaps += [(p.get("start_t_us",p.get("t_us_start")),p.get("end_t_us",p.get("t_us_end"))) for p in meta.get("pauses",[])]
    breaks = sorted(b for _,b in gaps)
    state = np.zeros(len(CHANNELS),np.uint8)
    known = np.full_like(state,int(bool(segments)))
    if segments:
        for k in segments[0]["keys_down"] + ["mouse:"+b for b in segments[0]["buttons_down"]]:
            if k in CHANNELS:
                state[CHANNELS.index(k)] = 1
    ignored = Counter()
    def apply(e, down=None, up=None, motion=None):
        typ = e["type"]
        if typ == "mouse_move":
            if motion is not None:
                motion[:2] += [e["dx"],e["dy"]]
        elif typ == "wheel":
            if motion is not None:
                motion[2 + ("horizontal" == e["axis"])] += e["delta"]/120
        elif typ in ("key_down","key_up","mouse_down","mouse_up"):
            key = e["key"] if "key" in e else "mouse:"+e["button"]
            if key not in CHANNELS:
                ignored[key] += 1
                return
            i = CHANNELS.index(key)
            pressed = typ.endswith("down")
            state[i],known[i] = pressed,1
            if down is not None and not e.get("repeat",False):
                (down if pressed else up)[i] = 1
        else:
            raise ValueError(typ)
    i = bi = 0
    def advance(stop, *args):
        nonlocal i,bi
        while i<len(et) and et[i]<stop:
            while bi<len(breaks) and breaks[bi]<=et[i]:
                known.fill(0)
                bi+=1
            apply(events[i], *args)
            i+=1
        while bi<len(breaks) and breaks[bi]<stop:
            known.fill(0)
            bi+=1
    groups = []
    picked = {}
    rect = meta.get("capture_rect",meta["native_resolution"])
    for n,(lo,hi) in sorted(spans.items()):
        group = []
        for t in range(times[0]+lo,times[0]+hi-STEP+1,STEP):
            fi = bisect_right(times,t)-1
            if fi<0 or t+STEP>times[-1] or t-times[fi]>160_000 or any(a<t+STEP and b>times[fi] for a,b in gaps):
                if group:
                    groups.append((n,group))
                    group=[]
                continue
            advance(t)
            down,up = np.zeros_like(state),np.zeros_like(state)
            motion = np.zeros(4,np.float32)
            advance(t+STEP,down,up,motion)
            cursor = [0.,0.,0.]
            # Legacy cursor times are not independently recorded; never use future cursor samples.
            f = frames[fi]
            if f.get("cursor_t_us",t+1)<=t and f.get("cursor_x") is not None and f.get("cursor_y") is not None:
                cursor=[(f["cursor_x"]-rect.get("x",0))/rect["width"],(f["cursor_y"]-rect.get("y",0))/rect["height"],1.]
            group.append((fi,t,state.copy(),known.copy(),down,up,motion,cursor))
            picked[fi] = None
        if group:
            groups.append((n,group))
    with av.open(str(package/"gameplay.mp4")) as container:
        stream=container.streams.video[0]
        stream.codec_context.thread_count=4
        for idx,frame in enumerate(container.decode(stream)):
            if idx not in picked:
                continue
            if abs(round(float(frame.pts*frame.time_base)*1e6)-frames[idx]["pts_us"])>100:
                raise ValueError(f"MP4/frame PTS mismatch at {idx}")
            picked[idx]=np.asarray(frame.reformat(width=192,height=192,format="rgb24",interpolation="AREA").to_ndarray())
    if any(v is None for v in picked.values()):
        raise ValueError("Missing selected video frames")
    records=[]
    for i,(n,group) in enumerate(groups):
        count=len(group)//WINDOW*WINDOW
        if not count:
            continue
        fi,t,state_y,mask,press,release,motion,cursor=map(np.asarray,zip(*group[:count]))
        split="external" if external else ("validation" if n in (5,11,17,23) else "train")
        name=f"{split}_{n:02d}_{i:03d}.npz"
        np.savez(output/name, images=np.stack([picked[k] for k in fi]), frame=fi, t_us=t,
                 held=state_y, known=mask, press=press, release=release, motion=motion,cursor=cursor.astype("float32"))
        records.append(dict(file=name,round=n,split=split,windows=count//WINDOW,session=meta["session_id"]))
    print(meta["session_id"],len(records),"shards",sum(r["windows"] for r in records),"windows",flush=True)
    return records,dict(ignored_key_events=dict(ignored),excluded_gaps=gaps)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("development","external","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    records=[];audit={}
    for package,external in [(args.development,False),(args.external,True)]:
        strategy=(package.parent if external else package)/"战略.tsv"
        result,details=build(package,strategy,args.output,external)
        records.extend(result);audit[result[0]["session"]]=details
    assert len(audit)==2
    (args.output/"manifest.json").write_text(json.dumps(dict(format="match-bc/1",channels=CHANNELS,
        step_us=STEP,window=WINDOW,shards=records,audit=audit),indent=2),encoding="utf-8")
