"""Non-privileged egomotion alignment and per-cell evidence accumulation."""
import numpy as np

class SensorMemory:
    def __init__(self):
        self.evidence = np.zeros((2,135,135),np.int8)
        self.pos = (67,67)

    def window(self,pos):
        y,x = pos
        return self.evidence[:,y-2:y+3,x-2:x+3]

    def observe(self,obs):
        signs = (obs[:50].reshape(2,5,5)*2-1).astype(np.int8)
        if obs[50:54].any():
            dy,dx = ((-1,0),(1,0),(0,-1),(0,1))[obs[50:54].argmax()]
            y,x = self.pos
            moved = (y+dy,x+dx)
            # Compare wall evidence under both possible poses after an attempted move.
            def score(pos):
                return int((np.clip(self.window(pos)[0],-3,3)*signs[0]).sum())
            block = int(self.evidence[0,moved[0],moved[1]])
            if score(moved)-score(self.pos)>=max(-5,min(5,block)):
                self.pos=moved
        patch = self.window(self.pos)
        np.clip(patch+signs,-12,12,out=patch)
        patch[0,2,2]=-12
        patch[1,2,2]=-12
        cleaned=obs.copy()
        cleaned[:50]=(patch>0).ravel()
        return cleaned
