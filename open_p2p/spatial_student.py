"""Single-image spatial student: learn teacher location, then imitate its action in counts."""
import numpy as np
import time
import torch
from PIL import Image
from torch import nn


def image_tensor(im):
    a = np.array(im.convert("RGB").resize((384,216),Image.Resampling.HAMMING))
    return torch.from_numpy(a).permute(2,0,1)


def network():
    return nn.Sequential(nn.Conv2d(3,24,5,stride=2,padding=2),nn.ReLU(),
                         nn.Conv2d(24,32,3,stride=2,padding=1),nn.ReLU(),
                         nn.Conv2d(32,32,5,padding=2),nn.ReLU(),nn.Conv2d(32,24,5,padding=2),
                         nn.ReLU(),nn.Conv2d(24,3,1))


def locate(out):
    b,_,h,w = out.shape
    score,idx = out[:,0].flatten(1).max(1)
    offsets = out[:,1:].flatten(2)[torch.arange(b,device=out.device),:,idx].clamp(-.5,.5)
    xy = torch.stack((idx%w,idx//w),1)+.5+offsets
    return score.sigmoid(), (xy / xy.new_tensor([w,h])-.5)*xy.new_tensor([1920,1080])


def action(xy,score,cfg):
    if score < cfg["confidence"]:
        return 0,0,False
    err = max(abs(v) for v in xy)
    fire = err <= cfg["fire_radius"]
    dx,dy = (int(np.clip(round(k*v),-cap,cap)) if abs(v)>db and err>cfg["still_radius"] else 0
             for v,k,db,cap in zip(xy,cfg["gain"],cfg["axis_deadband"],cfg.get("count_cap",[np.inf,np.inf])))
    return dx,dy,bool(fire and not dx and not dy)


class TemporalAction:
    def __init__(self,cfg):
        self.cfg = cfg
        self.last_fire = -float("inf")
        self.previous = None

    def decide(self,xy,score,now):
        cfg = self.cfg
        dx,dy,fire = action(xy,score,cfg)
        # Inside the conservative move gates but outside alignment tolerance, an
        # otherwise stationary target can never converge. Confirm on another frame.
        if score >= cfg["confidence"] and not (dx or dy or fire) and self.previous is not None:
            dx,dy = (int(round(k*v*.5)) if abs(v)>cfg["fire_radius"] and v*old>0
                     and abs(old)>cfg["fire_radius"] else 0
                     for k,v,old in zip(cfg["gain"],xy,self.previous))
        self.previous = xy if score >= cfg["confidence"] else None
        if fire and now-self.last_fire < cfg.get("click_interval_s",0):
            fire = False
        if fire:
            self.last_fire = now
        return dx,dy,fire


class SpatialPolicy:
    def __init__(self,path):
        state = torch.load(path,weights_only=True,map_location="cpu")
        self.net = network().cuda().eval()
        self.net.load_state_dict(state["network"])
        self.cfg = state["controller"]
        self.control = TemporalAction(self.cfg)

    @torch.inference_mode()
    def predict(self,history):
        from actions import ActionStep
        im = history[-1]
        if im.size != (1920,1080):
            raise ValueError(f"Spatial student expects 1920x1080 client frames, got {im.size}")
        score,xy = locate(self.net(image_tensor(im)[None].cuda().float()/255))
        confidence, offset = score.item(),xy[0].tolist()
        dx,dy,fire = self.control.decide(offset,confidence,time.monotonic())
        steps = ((ActionStep(10_000,dx=dx,dy=dy),) if dx or dy else
                 (ActionStep(50_000,held_keys=("LB",)),) if fire else ())
        return steps,dict(dx=dx,dy=dy,fire=fire,offset=offset,target_score=confidence)
