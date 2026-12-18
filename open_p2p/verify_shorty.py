exec(open("repo/open_p2p/test_chunk.py").read().split("for r in json")[0])
hits=0
points=[]
for r in json.loads((a/'rows.json').read_text())[27:]:
 for off in r['offsets']:
    x=torch.tensor(np.load(a/f"{r['name']}_{off}.npz")['rgb'][:1],device='cuda')[None].permute(0,1,4,2,3)
    z=m(x,torch.tensor([g['短炮']],device='cuda'))[0].cpu().numpy()
    u,v=96+z[1:8,2:].sum(0)*[.2,192/540]
    points.append([u,v])
    hits+=int(43<=u<=55 and 44<=v<=60 and np.argwhere(z[:,:2]>.5)[:,1].tolist()==[0,1,0])
print(hits,len(points),np.min(points,0),np.max(points,0))
