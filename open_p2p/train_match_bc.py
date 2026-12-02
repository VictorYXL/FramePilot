"""Fit an offline multi-action policy head on frozen official Open-P2P context features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_bc


def head(width, channels):
    return nn.Sequential(nn.LayerNorm(width),nn.Linear(width,256),nn.GELU(),
                         nn.Linear(256,channels*3+4))


@torch.no_grad()
def context(model, images):
    b,t = images.shape[:2]
    cfg=model.bc_transformer.config
    empty=images.new_zeros((b,t,cfg.n_action_tokens,cfg.embed_dim),dtype=torch.bfloat16)
    text=empty.new_zeros(b,t,1,model._get_text_embedding_dim())
    with torch.autocast("cuda",dtype=torch.bfloat16):
        _,ctx,*_=model.bc_transformer(model._normalize_frames(images),empty,text)
    return ctx.float()


def encode(model, path, batch):
    with np.load(path) as a:
        image=torch.from_numpy(a["images"]).view(-1,8,192,192,3).permute(0,1,4,2,3)
        features=torch.cat([context(model,x.cuda()).cpu() for x in image.split(batch)],0).flatten(0,1)
        cursor=torch.from_numpy(a["cursor"])
        features=torch.cat((features,cursor),-1)
        y=torch.from_numpy(np.concatenate([a[k] for k in ("held","press","release")],axis=1)).float()
        mask=torch.ones_like(y)
        mask[:,:a["known"].shape[-1]]=torch.from_numpy(a["known"])
        motion=torch.asinh(torch.from_numpy(a["motion"]).float()/torch.tensor([10,10,1,1]))
        return features,y,mask,motion


def stack(items):
    return tuple(torch.cat(x).cuda() for x in zip(*items))


def loss(pred, y, mask, motion, pos):
    keys,delta=pred.split((y.shape[1],4),dim=-1)
    act=(F.binary_cross_entropy_with_logits(keys,y,pos_weight=pos,reduction="none")*mask).sum()/mask.sum()
    reg=F.smooth_l1_loss(delta,motion,reduction="none")
    return act+(reg*(1+(motion!=0)*2)).mean()


@torch.no_grad()
def metrics(y,mask,move,pred,mhat,channels):
    def f1(p,t,m):
        tp=(p&t&m).sum().item(); fp=(p&~t&m).sum().item(); fn=(~p&t&m).sum().item()
        return dict(f1=2*tp/max(1,2*tp+fp+fn),positives=tp+fn,predicted=tp+fp)
    n=len(channels); y=y.bool();mask=mask.bool()
    stats={}
    for label,sl in [("held",slice(0,n)),("press",slice(n,n*2)),("release",slice(n*2,n*3)),
                     ("wasd",slice(0,4)),("fire_press",n+channels.index("mouse:left")),("shop_press",n+channels.index("b"))]:
        stats[label]=f1(pred[:,sl],y[:,sl],mask[:,sl])
    for i,name in enumerate(("dx","dy")):
        actual=move[:,i]; active=actual!=0
        stats[name+"_active_direction_accuracy"]=(mhat[active,i].sign()==actual[active].sign()).float().mean().item()
    return stats


@torch.no_grad()
def evaluate(net,data,pos,channels,threshold=0.):
    x,y,mask,motion=data
    pred=net(x)
    n=y.shape[1]
    return {"loss":float(loss(pred,y,mask,motion,pos)),
            **metrics(y,mask,motion,pred[:,:n]>threshold,pred[:,n:],channels)}


def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(42)
    manifest=json.loads((args.data/"manifest.json").read_bytes())
    assert manifest["format"]=="match-bc/1" and manifest["window"]==8
    channels=manifest["channels"]
    model=train_bc.prepare_model().eval().requires_grad_(False)
    shards=manifest["shards"]
    sets={k:[] for k in ("train","validation","external")}
    for i,r in enumerate(shards):
        sets[r["split"]].append(encode(model,args.data/r["file"],args.encode_batch))
        if (i+1)%5==0:
            print(f"encoded {i+1}/{len(shards)}",flush=True)
    del model
    first_round=next(r["round"] for r in shards if r["split"]=="train")
    single=stack([item for r,item in zip((r for r in shards if r["split"]=="train"),sets["train"])
                  if r["round"]==first_round])
    sets={k:stack(rows) for k,rows in sets.items()}
    x,y,mask,motion=sets["train"]
    odds=(mask*(1-y)).sum(0)/(mask*y).sum(0).clamp_min(1)
    pos=odds.clamp(1,32) if args.balance else odds.sqrt().clamp(1,12)
    def fit(net,data,opt):
        idx=torch.randint(len(data[0]),(256,),device="cuda")
        xx,yy,mm,dd=(c[idx] for c in data)
        l=loss(net(xx),yy,mm,dd,pos)
        opt.zero_grad(set_to_none=True);l.backward();opt.step()
    def init():
        net=head(x.shape[1],len(channels)).cuda()
        return net,torch.optim.AdamW(net.parameters(),lr=0.001)
    probe,opt=init()
    pre=evaluate(probe,single,pos,channels)["loss"]
    for _ in range(160):
        fit(probe,single,opt)
    post=evaluate(probe,single,pos,channels)["loss"]
    if not post < pre*.75:
        raise RuntimeError(f"Single-round fit check failed: {pre} -> {post}")
    net,opt=init()
    best=float("inf")
    path=args.output/"match_head.pt"
    history=[]
    for step in range(1,args.steps+1):
        fit(net,sets["train"],opt)
        if step%100==0 or step==args.steps:
            score=evaluate(net,sets["validation"],pos,channels)["loss"]
            history.append([step,score])
            if score<best:
                best=score
                torch.save(dict(format="match-head/1",network=net.state_dict(),width=x.shape[1],
                                channels=channels,step_us=manifest["step_us"],window=8,step=step,
                                base_sha256=train_bc.runtime.CHECKPOINT_SHA256),path)
    cp=torch.load(path,weights_only=True)
    net.load_state_dict(cp["network"])
    threshold=torch.zeros(y.shape[1],device="cuda")
    if args.balance:
        with torch.no_grad():
            scores=net(x)[:,:y.shape[1]]
            for col in range(y.shape[1]):
                valid=mask[:,col].bool()
                positives=int(y[valid,col].sum())
                if positives and valid.any():
                    threshold[col]=torch.quantile(scores[valid,col],1-positives/int(valid.sum()))
                else:
                    threshold[col]=torch.finfo(scores.dtype).max
    cp["action_logit_threshold"]=threshold.cpu()
    cp["motion_decode_scale"]=[10,10,1,1]
    torch.save(cp,path)
    result=dict(single_round_loss=[pre,post],selected_step=cp["step"],validation_curve=history,
                seed=42,balanced=args.balance,base_sha256=cp["base_sha256"],sets={})
    for k,data in sets.items():
        xx,yy,mm,dd=data
        prev=lambda a:F.pad(a.reshape(-1,8,a.shape[-1])[:,:-1],(0,0,1,0)).reshape_as(a)
        result["sets"][k]=dict(decisions=len(xx),model=evaluate(net,data,pos,channels,threshold),
            idle=metrics(yy,mm,dd,torch.zeros_like(yy).bool(),torch.zeros_like(dd),channels),
            repeat_previous_oracle=metrics(yy,mm,dd,prev(yy*mm).bool(),prev(dd),channels))
    (args.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("Selected step",cp["step"],"single round loss",pre,post,"summary:",args.output,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=1200)
    parser.add_argument("--balance",action="store_true",help="Upweight rare actions and match training positive rates")
    parser.add_argument("--encode-batch",type=int,default=4)
    main(parser.parse_args())
