"""Teacher-forced action accuracy on clean Mapper trajectories with paired corruptions."""
import os,sys,json,ctypes as c
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'baselines/frozen/src'))
from sonapse_pico.data import expert_dataset
from sonapse_pico.runtime import PicoAgent
def run():
    x,y=expert_dataset(range(1004000,1004064))
    lib=c.CDLL(str(R/'runtime/c/pico2.dll'))
    lib.model_buffer.restype=c.c_void_p
    lib.observation.restype=c.POINTER(c.c_float)
    lib.memory_observe.argtypes=[c.POINTER(c.c_float),c.c_int]
    rows=[]
    for p in (0,.01,.02,.05,.1,.15,.2,.3):
        obs=x.copy()
        bits=obs[:,:,:50]
        mask=np.random.default_rng(354).random(bits.shape)<p
        bits[mask]=1-bits[mask]
        for name,model,mode in [('PICO1','baselines/frozen/gru256.pico2',0),('compact','models/gru64-kd-qat-noise0.pico2',0),('compact-gated','models/gru64-kd-qat-noise0.pico2',1),('clipped64','models/pilot-7-64-aux1.pico2',0),('clipped128','models/pilot-7-128-aux1.pico2',0)]:
            data=(R/model).read_bytes()
            c.memmove(lib.model_buffer(),data,len(data))
            assert lib.load(len(data))==0
            correct=total=0
            for seq,labels in zip(obs,y):
                lib.reset();lib.memory_reset()
                for o,label in zip(seq,labels):
                    if label<0:break
                    c.memmove(lib.observation(),o.ctypes.data,o.nbytes)
                    if mode:lib.memory_observe(lib.observation(),1)
                    correct+=int(lib.step()==label);total+=1
            rows.append(dict(name=name,bytes=len(data),noise=p,correct=correct,n=total,action_accuracy=correct/total))
        (R/'evidence/action-accuracy.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
