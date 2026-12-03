"""Use raw observations until consecutive wall views contradict clean motion."""
import numpy as np
from .memory import SensorMemory

class GatedMemory:
    def __init__(self):
        self.memory=SensorMemory()
        self.last=None
        self.detected=False

    def observe(self,obs):
        wall=obs[:25].reshape(5,5)
        if not self.detected and self.last is not None and obs[50:54].any():
            dy,dx=((-1,0),(1,0),(0,-1),(0,1))[obs[50:54].argmax()]
            if self.last[2+dy,2+dx]:dy=dx=0
            y0,y1=max(0,-dy),min(5,5-dy)
            x0,x1=max(0,-dx),min(5,5-dx)
            prior=self.last[y0+dy:y1+dy,x0+dx:x1+dx]
            self.detected=bool(np.any(wall[y0:y1,x0:x1]!=prior))
        self.last=wall.copy()
        cleaned=self.memory.observe(obs)
        return cleaned if self.detected else obs
