"""Pilot: distil clean teacher outputs under paired clean/noisy demonstrations."""
import json,os,sys,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import torch
from torch import nn
from torch.func import functional_call
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'baselines/frozen/src'),str(root/'tools')]
from sonapse_pico.fmt import from_pico,export,fake_quant
from sonapse_pico.models import GRUPolicy
from sonapse_pico.runtime import PicoAgent
from sonapse_pico.data import expert_dataset,rollout
from convert_pico import convert

def run():
    torch.set_num_threads(2)
    start=time.perf_counter()
    teacher,_=from_pico(root/'baselines/frozen/exports/pico-1/model.pico')
    x,y=expert_dataset(range(1024))
    x,y=torch.tensor(x),torch.tensor(y)
    with torch.no_grad():
        soft=torch.cat([(teacher(block)[0]/2).softmax(-1) for block in x.split(32)])
    rows=[]
    for noisy in (False,True):
        torch.manual_seed(7)
        student=GRUPolicy(55,64)
        decoder=nn.Linear(64,25)
        opt=torch.optim.Adam([*student.parameters(),*decoder.parameters()],lr=.003)
        for epoch in range(36):
            for ix in torch.randperm(len(x)).split(32):
                obs=x[ix].clone()
                mask=torch.rand_like(obs[:,:,:50])<.05
                if noisy:obs[:,:,:50]=torch.where(mask,1-obs[:,:,:50],obs[:,:,:50])
                if epoch>=26:
                    params={k:fake_quant(v,4) for k,v in student.named_parameters() if v.ndim==2}
                    logits,h=functional_call(student,params,(obs,))
                else:logits,h=student(obs)
                valid=y[ix]!=-100
                logits=logits[valid]
                bc=nn.functional.cross_entropy(logits,y[ix][valid])
                kd=nn.functional.kl_div((logits/2).log_softmax(-1),soft[ix][valid],reduction='batchmean')*4
                aux=nn.functional.binary_cross_entropy_with_logits(decoder(h[valid]),x[ix][valid][:,:25])
                loss=.5*bc+.5*kd+.2*aux
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(student.parameters(),2);opt.step()
        name=f'gru64-kd-qat-noise{int(noisy)}'
        legacy=root/'baselines/frozen'/f'{name}.pico'
        export(student,str(legacy),bits=4)
        convert(legacy,root/'models'/f'{name}.pico2')
        agent=PicoAgent(legacy)
        import numpy as np
        logits=[]
        agent.reset()
        for obs in x[0,:16].numpy():
            agent.step(obs)
            logits.append(agent.logits[0].copy())
        np.savez(root/'evidence'/f'{name}-parity.npz',obs=x[0,:16].numpy(),logits=logits)
        for p in (0,.01,.02,.05,.10,.15,.20,.30):
            res=rollout(agent.step,range(1001000,1001064),{'noise':p},reset=agent.reset)
            rows.append(dict(model=name,noise=p,n=64,success=res['success'].mean(),by_seed=res['success'].tolist(),elapsed=time.perf_counter()-start))
        (root/'evidence/distillation.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
