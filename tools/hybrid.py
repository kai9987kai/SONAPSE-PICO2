from pathlib import Path
import sys,json
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'baselines/frozen/src')]
from pico2.memory import SensorMemory
from sonapse_pico.runtime import PicoAgent
from sonapse_pico.env import GridWorld
from sonapse_pico.experts import MapperExpert

def run():
    rows=[]
    for p in (0,.05,.15):
        for controller in ('PICO1','Mapper'):
            for filtered in (False,True):
                seeds=range(1001000,1001064)
                envs=[GridWorld(s,noise=p) for s in seeds]
                filters=[SensorMemory() for _ in seeds]
                experts=[MapperExpert(seed=s,span=135) for s in seeds]
                net=PicoAgent(root/'baselines/frozen/exports/pico-1/model.pico')
                net.reset(len(envs))
                for t in range(60):
                    obs=[e.obs() for e in envs]
                    if filtered: obs=[f.observe(o) if not e.done else o for f,o,e in zip(filters,obs,envs)]
                    if controller=='PICO1':actions=net.step(np.stack(obs))
                    else:
                        actions=[]
                        for m,o,e in zip(experts,obs,envs):
                            if e.done:actions.append(0);continue
                            m.observe(o)
                            a=m.act()
                            m.commit(a)
                            actions.append(a)
                    for e,a in zip(envs,actions):
                        if not e.done:e.step(int(a))
                rows.append(dict(controller=controller,filtered=filtered,noise=p,success=sum(e.success for e in envs),n=len(envs),by_seed=[int(e.success) for e in envs]))
                (root/'evidence/hybrid.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
