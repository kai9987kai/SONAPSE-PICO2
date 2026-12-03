"""Corrupt only the 50 binary sensor entries. Preserve proprioception."""
import numpy as np

class Corruption:
    def __init__(self,kind,rate,seed):
        if kind not in ('flip','dropout','false_wall','missing_wall','occlusion','delay','burst','failure','correlated'):
            raise ValueError(kind)
        if not 0<=rate<=1:raise ValueError(rate)
        self.kind,self.p=kind,rate
        self.rng=np.random.default_rng(seed)
        self.previous=None
        self.mask=np.zeros(50,bool)
        self.burst=0
        self.dead=self.rng.random(50)<rate
    def apply(self,observation):
        out=observation.copy()
        bits=out[:50]
        draw=self.rng.random
        p=self.p
        if self.kind=='flip':
            mask=draw(50)<p
            bits[mask]=1-bits[mask]
        if self.kind=='dropout':bits[draw(50)<p]=0
        elif self.kind=='false_wall':bits[:25][draw(25)<p]=1
        elif self.kind=='missing_wall':bits[:25][draw(25)<p]=0
        elif self.kind=='occlusion' and draw()<p:
            col=int(self.rng.integers(4))
            bits.reshape(2,5,5)[:,:,col:col+2]=0
        elif self.kind=='delay' and draw()<p and self.previous is not None:bits[:]=self.previous
        elif self.kind=='burst':
            if not self.burst and draw()<p:self.burst=4
            if self.burst:bits[:]=0;self.burst-=1
        elif self.kind=='failure':bits[self.dead]=0
        elif self.kind=='correlated':
            if self.previous is None or draw()<.2:self.mask=draw(50)<p
            bits[self.mask]=1-bits[self.mask]
        self.previous=observation[:50].copy()
        return out
