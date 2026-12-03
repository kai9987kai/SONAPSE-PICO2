"""Fixed compact-controller deployment comparison on paired held-out layouts."""
import ctypes as c
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'baselines/frozen/src'))
from sonapse_pico.env import GridWorld
from sonapse_pico.runtime import PicoAgent

def run():
    lock=json.loads((ROOT/'research/COMPACT_LOCK.json').read_text())
    for file,digest in lock['sha256'].items():
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('locked artifact changed: '+file)
    locked=subprocess.check_output(['git','show','HEAD:research/COMPACT_LOCK.json'],cwd=ROOT)
    if json.loads(locked)!=lock:raise RuntimeError('protocol has uncommitted changes')
    lib=c.CDLL(str(ROOT/'runtime/c/pico2.dll'))
    lib.model_buffer.restype=c.c_void_p
    lib.observation.restype=c.POINTER(c.c_float)
    lib.memory_observe.argtypes=[c.POINTER(c.c_float),c.c_int]
    data=(ROOT/lock['candidate']).read_bytes()
    c.memmove(lib.model_buffer(),data,len(data))
    assert lib.load(len(data))==0
    baseline=PicoAgent(ROOT/'baselines/frozen/exports/pico-1/model.pico')
    rows=[]
    for p in (.05,0):
        outcomes=[]
        for arm in ('PICO1','compact','compact-gated'):
            wins=[]
            for seed in range(lock['seed_start'],lock['seed_start']+lock['n']):
                env=GridWorld(seed,noise=p)
                baseline.reset();lib.reset();lib.memory_reset()
                while not env.done:
                    obs=env.obs()
                    if arm=='PICO1':action=int(baseline.step(obs)[0])
                    else:
                        c.memmove(lib.observation(),obs.ctypes.data,obs.nbytes)
                        if arm=='compact-gated':lib.memory_observe(lib.observation(),1)
                        action=lib.step()
                    env.step(action)
                wins.append(int(env.success))
            outcomes.append(np.array(wins))
        d=outcomes[2]-outcomes[0]
        plus=int((d>0).sum());minus=int((d<0).sum())
        ci=np.quantile(np.random.default_rng(991).choice(d,(20000,len(d))).mean(1),[.025,.975])
        rows.append(dict(noise=p,arms=[x.tolist() for x in outcomes],effect=d.mean(),ci95=ci.tolist(),wins=plus,losses=minus,p=binomtest(plus,plus+minus).pvalue if plus+minus else 1))
    output=ROOT/'evidence/compact-confirmation.json'
    output.write_text(json.dumps(dict(protocol_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),results=rows),indent=2))
if __name__=='__main__':run()
