import ctypes as c
import json
import sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'baselines/frozen/src')]
from sonapse_pico.env import GridWorld
from pico2.corruption import Corruption
from pico2.memory import SensorMemory
rt=c.CDLL(str(root/'runtime/c/pico2.dll'))
rt.model_buffer.restype=c.c_void_p
rt.observation.restype=c.POINTER(c.c_float)
records=[]
for name,path in [('PICO1','baselines/frozen/gru256.pico2'),('PICO2','models/pilot-7-64-aux1.pico2')]:
    data=(root/path).read_bytes()
    c.memmove(rt.model_buffer(),data,len(data))
    assert rt.load(len(data))==0
    for scenario,kw in [('ordinary',{}),('larger',dict(size=15,n_res=6,max_steps=90)),('dense',dict(wall_p=.28))]:
        for kind in ('flip','dropout','false_wall','missing_wall','occlusion','delay','burst','failure','correlated'):
            for filtered in (True,False):
                successes=collisions=steps=0
                for seed in range(1002000,1002016):
                    e=GridWorld(seed,**kw)
                    sensor=Corruption(kind,.05,seed+5000000)
                    mem=SensorMemory()
                    rt.reset()
                    while not e.done:
                        obs=sensor.apply(e.obs())
                        if filtered:obs=mem.observe(obs)
                        c.memmove(rt.observation(),obs.ctypes.data,obs.nbytes)
                        pos=e.pos
                        e.step(rt.step())
                        collisions+=int(e.pos==pos)
                        steps+=1
                    successes+=int(e.success)
                records.append(dict(model=name,scenario=scenario,kind=kind,p=.05,filtered=filtered,success=successes,n=16,collisions=collisions,steps=steps))
        (root/'evidence/structured.json').write_text(json.dumps(records,indent=2))
