"""Budget-matched rehearsal on three contextual delayed-cue tasks."""
import json,time
from pathlib import Path
import torch
from torch import nn
from copy import deepcopy
root=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
def sample(task,n,g):
    bits=torch.randint(2,(n,),generator=g)
    x=torch.randn(n,13,7,generator=g)*.22
    x[:,:,:2]=0
    x[torch.arange(n),0,bits]=1
    x[:,:,2:5]=0
    x[:,:,2+task]=1
    return x,bits^(task%2)
class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(7,16,batch_first=True)
        self.head=nn.Linear(16,2)
    def forward(self,x):
        return self.head(self.gru(x)[0][:,-1])
def study():
    started=time.perf_counter()
    rows=[]
    for seed in (7,17,27):
        generator=torch.Generator().manual_seed(seed+100)
        sets=[sample(t,160,generator) for t in range(3)]
        test=[sample(t,256,torch.Generator().manual_seed(20200+t)) for t in range(3)]
        for arm in ('sequential','reservoir','balanced','lwf','frozen','joint'):
            torch.manual_seed(seed)
            net=Agent()
            rng=torch.Generator().manual_seed(seed+307)
            cache=[]
            seen=0
            matrix=[]
            for task,(x,y) in enumerate(sets):
                old=deepcopy(net).eval()
                if arm=='frozen' and task:net.gru.requires_grad_(False)
                opt=torch.optim.Adam(filter(lambda p:p.requires_grad,net.parameters()),lr=.012)
                for i in range(100):
                    idx=torch.randint(len(y),(32,),generator=rng)
                    xx,yy=x[idx],y[idx]
                    if arm=='joint':
                        poolx=torch.cat([s[0] for s in sets[:task+1]])
                        pooly=torch.cat([s[1] for s in sets[:task+1]])
                        k=torch.randint(len(pooly),(32,),generator=rng)
                        xx,yy=poolx[k],pooly[k]
                    elif cache:
                        ids=torch.randint(len(cache),(16,),generator=rng)
                        xx=torch.cat([xx[:16],torch.stack([cache[k][1] for k in ids])])
                        yy=torch.cat([yy[:16],torch.stack([cache[k][2] for k in ids])])
                    logits=net(xx)
                    loss=nn.functional.cross_entropy(logits,yy)
                    if arm=='lwf' and task:
                        with torch.no_grad():soft=(old(xx)/2).softmax(-1)
                        loss+=4*nn.functional.kl_div((logits/2).log_softmax(-1),soft,reduction='batchmean')
                    opt.zero_grad();loss.backward();opt.step()
                if arm=='reservoir':
                    for xx,yy in zip(x,y):
                        seen+=1
                        item=(task,xx.clone(),yy.clone())
                        if len(cache)<24:cache.append(item)
                        else:
                            k=int(torch.randint(seen,(),generator=rng))
                            if k<24:cache[k]=item
                elif arm=='balanced':
                    # Equal task quotas; keep a uniform within-task subset.
                    quota=24//(task+1)
                    cache=[v for t in range(task) for v in [c for c in cache if c[0]==t][:quota]]
                    cache.extend((task,x[k].clone(),y[k].clone()) for k in torch.randperm(len(y),generator=rng)[:quota])
                with torch.no_grad():matrix.append([float((net(a).argmax(1)==b).float().mean()) for a,b in test])
            rows.append(dict(seed=seed,arm=arm,accuracy_matrix=matrix,final_average=sum(matrix[-1])/3,backward_transfer=sum(matrix[-1][j]-matrix[j][j] for j in range(2))/2,replay_sample_payload_bytes=len(cache)*(7*13*4+8),seconds=time.perf_counter()-started))
            (root/'evidence/continual.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':study()
