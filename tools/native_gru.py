"""Replay identical sensory histories through original NumPy and deployed GRU."""
import ctypes as c
import json
import sys
import time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'baselines/frozen/src')]
from sonapse_pico.runtime import PicoAgent
from sonapse_pico.env import GridWorld
from pico2.memory import SensorMemory
dll=c.CDLL(str(root/'runtime/c/pico2.dll'))
dll.model_buffer.restype=c.c_void_p
dll.observation.restype=c.POINTER(c.c_float)
dll.logits.restype=c.POINTER(c.c_float)
data=(root/'baselines/frozen/gru256.pico2').read_bytes()
c.memmove(dll.model_buffer(),data,len(data))
assert dll.load(len(data))==0
agent=PicoAgent(root/'baselines/frozen/exports/pico-1/model.pico')
rows=[]
for noise in (0,.05,.15):
    for filtered in (False, True):
        success=[]
        errors=[]
        durations=[]
        mismatches=0
        for seed in range(1001000,1001064):
            env=GridWorld(seed,noise=noise)
            agent.reset()
            dll.reset()
            memory=SensorMemory()
            while not env.done:
                obs=env.obs()
                if filtered:obs=memory.observe(obs)
                expected=agent.step(obs)[0]
                c.memmove(dll.observation(),obs.ctypes.data,obs.nbytes)
                start=time.perf_counter_ns()
                action=dll.step()
                durations.append((time.perf_counter_ns()-start)/1000)
                mismatches+=int(action!=expected)
                errors.append(float(np.max(abs(agent.logits-np.array(dll.logits()[:4])))))
                env.step(action)
            success.append(int(env.success))
        rows.append(dict(noise=noise,filtered=filtered,success=sum(success),by_seed=success,n=64,steps=len(errors),action_mismatches=mismatches,max_logit_error=max(errors),latency_us=dict(zip(['median','p95','p99'],np.percentile(durations,[50,95,99]))),mean_us=np.mean(durations)))
        (root/'evidence/native-gru.json').write_text(json.dumps(rows,indent=2))
