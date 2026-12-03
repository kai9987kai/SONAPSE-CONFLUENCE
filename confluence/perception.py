"""Bounded egocentric beliefs. The filter receives sensor frames and previous action only."""
import numpy as np

DIRECTIONS = [(-1,0),(1,0),(0,-1),(0,1)]


def translate(field,dy,dx):
    """A cell at (y+dy,x+dx) before motion is at (y,x) after motion."""
    moved=np.roll(field,(-dy,-dx),axis=(-2,-1))
    if dy==1: moved[..., -1,:]=0
    if dy==-1: moved[...,0,:]=0
    if dx==1: moved[...,:,-1]=0
    if dx==-1: moved[..., :,0]=0
    return moved


class LocalBelief:
    def __init__(self,count):
        self.log_odds=np.zeros((count,2,5,5),dtype=np.float32)

    def step(self,obs):
        current=obs[:,:50].reshape(-1,2,5,5)*2-1
        prev=self.log_odds
        prior=prev.copy()
        for action,(dy,dx) in enumerate(DIRECTIONS):
            ids=np.flatnonzero(obs[:,50+action])
            if not len(ids): continue
            old=prev[ids]
            shifted=translate(old,dy,dx)
            evidence=current[ids,0]
            # Match stable walls under the moved and blocked hypotheses. Use
            # identical overlap for both scores, and the old adjacent wall as a prior.
            mask=(shifted[:,0]!=0)&(old[:,0]!=0)
            difference=((np.sign(shifted[:,0])-np.sign(old[:,0]))*evidence*mask).sum((1,2))
            moved=difference-old[:,0,2+dy,2+dx]>0
            prior[ids]=np.where(moved[:,None,None,None],shifted,old)
        self.log_odds=np.clip(prior+current,-4,4)
        # Every collectible at the current location was consumed on arrival.
        self.log_odds[:,0,2,2]=-4
        self.log_odds[:,1,2,2]=-4
        out=obs.copy()
        filtered=np.where(self.log_odds==0,current>0,self.log_odds>0)
        out[:,:50]=filtered.reshape(-1,50)
        return out
