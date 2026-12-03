import hashlib,json,os,subprocess,sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.stats import binomtest
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'baselines/frozen/src')]
from pico2.memory import SensorMemory
from sonapse_pico.env import GridWorld
from sonapse_pico.runtime import PicoAgent
def run():
    paths=['research/HYBRID_LOCK.md','tools/confirm_hybrid.py','pico2/memory.py']
    for p in paths:
        committed=subprocess.check_output(['git','show','HEAD:'+p],cwd=root)
        if committed.replace(b'\r\n',b'\n')!=(root/p).read_bytes().replace(b'\r\n',b'\n'):
            raise ValueError('protocol or implementation changed')
    dest=root/'evidence/confirmed-hybrid.json'
    if dest.exists():return
    ref=root/'baselines/frozen'
    pinned='7ccd50b0928092ebb5676b99b68306b6535a6d24'
    files=['src/sonapse_pico/env.py','src/sonapse_pico/runtime.py','exports/pico-1/model.pico']
    for f in files:
        expected=next(line.split()[0] for line in (root/'baselines/reference.sha256').read_text().splitlines() if line.endswith(f))
        assert hashlib.sha256((ref/f).read_bytes()).hexdigest()==expected
    scores=[]
    for noise in (.05,0):
        arms=[]
        for filtered in (False,True):
            envs=[GridWorld(i,noise=noise) for i in range(2800000,2800320)]
            filters=[SensorMemory() for _ in envs]
            agent=PicoAgent(ref/files[-1])
            agent.reset(len(envs))
            for _ in range(60):
                obs=[e.obs() for e in envs]
                if filtered:obs=[f.observe(o) if not e.done else o for f,o,e in zip(filters,obs,envs)]
                for e,a in zip(envs,agent.step(np.stack(obs))):
                    if not e.done:e.step(int(a))
            arms.append(np.array([int(e.success) for e in envs]))
        diff=arms[1]-arms[0]
        win=int((diff>0).sum());loss=int((diff<0).sum())
        ci=np.quantile(np.random.default_rng(932).choice(diff,(20000,len(diff))).mean(1),[.025,.975])
        scores.append(dict(noise=noise,raw=arms[0].tolist(),filtered=arms[1].tolist(),effect=diff.mean(),ci95=ci.tolist(),wins=win,losses=loss,p=binomtest(win,win+loss).pvalue if win+loss else 1))
    dest.write_text(json.dumps(dict(protocol_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),pico_revision=pinned,results=scores),indent=2))
if __name__=='__main__':run()
