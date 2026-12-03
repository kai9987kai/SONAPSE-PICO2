"""Equal-example architecture screen on the same PICO imitation dataset."""
import os,sys,json,time,math
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import torch
from torch import nn
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'baselines/frozen/src'))
from sonapse_pico.data import expert_dataset,rollout
torch.set_num_threads(1)
class Policy(nn.Module):
    def __init__(self,kind,h):
        super().__init__()
        self.kind=kind
        self.cell=nn.Sequential(nn.Linear(55,h),nn.Tanh()) if kind=='MLP' else getattr(nn,kind)(55,h,batch_first=True)
        self.head=nn.Linear(h,4)
    def forward(self,x,state=None):
        if self.kind=='MLP':hs,state=self.cell(x),None
        else:hs,state=self.cell(x,state)
        return self.head(hs),state
def run():
    x,y=map(torch.from_numpy,expert_dataset(range(256)))
    rows=[]
    for kind,h in [('GRU',n) for n in (16,32,64,128,256)]+[('LSTM',64),('RNN',64),('MLP',64),('MLP',391)]:
        torch.manual_seed(7)
        model=Policy(kind,h)
        opt=torch.optim.Adam(model.parameters(),lr=.003)
        start=time.perf_counter()
        for epoch in range(12):
            for ids in torch.randperm(len(y)).split(32):
                logits,_=model(x[ids])
                loss=nn.functional.cross_entropy(logits.flatten(0,1),y[ids].flatten(),ignore_index=-100)
                opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            for p in (0,.05):
                state=None
                def step(obs):
                    nonlocal state
                    logits,state=model(torch.from_numpy(obs)[:,None],state)
                    return logits[:,0].argmax(1).numpy()
                scores=rollout(step,range(1001000,1001064),{'noise':p})
                rows.append(dict(kind=kind,h=h,parameters=sum(w.numel() for w in model.parameters()),noise=p,success=scores['success'].mean(),elapsed=time.perf_counter()-start,n=64))
        (R/'evidence/architecture-screen.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
