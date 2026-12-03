from pathlib import Path
import json,os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'baselines/frozen/src')]
from pico2.gated import GatedMemory
from sonapse_pico.runtime import PicoAgent
from sonapse_pico.env import GridWorld
def run():
    rows=[]
    for p in (0,.01,.02,.05,.10,.15,.20,.30):
        for gated in (False,True):
            agent=PicoAgent(root/'baselines/frozen/exports/pico-1/model.pico')
            envs=[GridWorld(seed,noise=p) for seed in range(1003000,1003128)]
            mem=[GatedMemory() for _ in envs]
            agent.reset(len(envs))
            for t in range(60):
                o=[e.obs() for e in envs]
                if gated:o=[m.observe(v) if not e.done else v for m,v,e in zip(mem,o,envs)]
                for e,a in zip(envs,agent.step(np.stack(o))):
                    if not e.done:e.step(int(a))
            rows.append(dict(noise=p,gated=gated,n=len(envs),success=sum(e.success for e in envs),detected=sum(m.detected for m in mem)))
        (root/'evidence/gated.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
