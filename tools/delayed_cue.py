import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
root=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
class Cell(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind in ('gru','lstm'):
            self.r=(nn.GRU if kind=='gru' else nn.LSTM)(5,16,batch_first=True)
        else:
            self.input=nn.Linear(5,16)
            self.decay=nn.Parameter(torch.linspace(-1,4,16))
            if kind=='ring':self.blocks=nn.Parameter(torch.randn(4,4,8)*.15)
            if kind=='timescale':self.feedback=nn.Linear(16,16,bias=False)
        self.head=nn.Linear(16,2)
    def forward(self,x):
        if self.kind in ('gru','lstm'):h=self.r(x)[0][:,-1]
        else:
            h=x.new_zeros(len(x),16)
            gates=self.decay.sigmoid()
            for u in self.input(x).unbind(1):
                if self.kind=='ring':
                    blocks=h.reshape(-1,4,4)
                    features=torch.cat([blocks,blocks.roll(1,1)],2)
                    u=u+torch.einsum('bji,jki->bjk',features,self.blocks).flatten(1)
                if self.kind=='timescale':u=u+self.feedback(h)
                h=gates*h+(1-gates)*torch.tanh(u)
        return self.head(h)
def batch(n,delay,g):
    labels=torch.randint(2,(n,),generator=g)
    x=torch.randn(n,delay+1,5,generator=g)*.35
    x[:,:,:2]=0
    x[torch.arange(n),0,labels]=1
    return x,labels
def run():
    rows=[]
    for seed in (7,17,27):
        for kind in ('gru','lstm','diagonal','timescale','ring','register'):
            start=time.perf_counter()
            torch.manual_seed(seed)
            g=torch.Generator().manual_seed(seed+90)
            model=None if kind=='register' else Cell(kind)
            if model is not None:
                opt=torch.optim.Adam(model.parameters(),lr=.009)
                for i in range(120):
                    delay=int(torch.randint(10,31,(),generator=g))
                    x,y=batch(64,delay,g)
                    loss=nn.functional.cross_entropy(model(x),y)
                    opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for delay in (10,30,60,120,240,480):
                    x,y=batch(256,delay,torch.Generator().manual_seed(190000+delay))
                    pred=x[:,0,:2].argmax(1) if model is None else model(x).argmax(1)
                    rows.append(dict(seed=seed,arm=kind,delay=delay,n=256,success=float((y==pred).float().mean()),parameters=sum(v.numel() for v in model.parameters()) if model else 0,elapsed=time.perf_counter()-start))
            (root/'evidence/delayed-cue.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
