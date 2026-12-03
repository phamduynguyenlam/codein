"""Shared normalized RMS region geometry and warm-start population sampling."""
from dataclasses import dataclass
import numpy as np
import torch
from solver.population_utils import unique_non_parent_indices

TOLERANCE = 1e-8


@dataclass
class RegionSpec:
    anchor_index: int
    anchor_x: np.ndarray
    radius_bin: int
    radius: float
    lower: np.ndarray
    upper: np.ndarray
    tolerance: float = TOLERANCE

    def distances(self, x):
        x = np.asarray(x, dtype=np.float64)
        width = self.upper-self.lower
        active = width > 0
        if not active.any():
            raise ValueError("Region has no varying decision dimensions.")
        return np.linalg.norm((x[:,active]-self.anchor_x[active])/width[active],axis=1)/np.sqrt(active.sum())

    def contains(self, x):
        return self.distances(x) <= self.radius+self.tolerance

    def repair(self, x):
        x = np.asarray(x,dtype=np.float64).copy()
        active = self.upper > self.lower
        if not active.any():
            raise ValueError("Region has no varying dimensions.")
        width = self.upper[active]-self.lower[active]
        delta = (x[:,active]-self.anchor_x[active])/width
        norm = np.linalg.norm(delta,axis=1,keepdims=True)
        delta *= np.minimum(1.,self.radius*np.sqrt(active.sum())/np.maximum(norm,1e-30))
        x[:,active] = self.anchor_x[active]+delta*width
        x = np.clip(x,self.lower,self.upper)
        if not self.contains(x).all():
            raise ValueError("Region repair failed membership check.")
        return x

    def metadata(self):
        return dict(anchor=self.anchor_index,radius_bin=self.radius_bin,radius=self.radius)


def region_geometry(x, lower, upper, mask, radii):
    """Float64 geometry; returns membership [B,N,R,N] in original archive indices."""
    x=x.double(); lower=lower.double(); upper=upper.double()
    if lower.ndim==1:lower=lower.unsqueeze(0).expand(x.size(0),-1)
    if upper.ndim==1:upper=upper.unsqueeze(0).expand(x.size(0),-1)
    active=upper>lower
    if ((x < lower[:,None]-TOLERANCE) | (x > upper[:,None]+TOLERANCE)).any(-1).masked_fill(~mask,False).any():
        raise ValueError("Region archive contains sources outside global bounds.")
    if not active.any(1).all():raise ValueError("Region archive must have varying decision dimensions.")
    width=(upper-lower).masked_fill(~active,1.)
    z=((x-lower[:,None])/width[:,None]).masked_fill(~active[:,None],0.)
    dist=torch.linalg.vector_norm(z[:,:,None]-z[:,None,:],dim=-1)/active.sum(1).sqrt()[:,None,None]
    earlier=torch.ones(x.size(1),x.size(1),dtype=torch.bool,device=x.device).tril(-1)
    duplicate=((dist<=TOLERANCE)&earlier&mask[:,None,:]).any(-1)
    distinct=mask&~duplicate
    radii=torch.as_tensor(radii,dtype=dist.dtype,device=x.device)
    members=(dist[:,:,None,:]<=radii[None,None,:,None]+TOLERANCE)&distinct[:,None,None,:]
    return members, distinct


def sample_region_sources(region, sources, count, rng, *, exclude=None):
    """SBX/PM proposals followed by region repair; bounded local fallback only."""
    from pymoo.core.problem import Problem
    from pymoo.core.population import Population
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    sources=np.asarray(sources,dtype=float)
    if len(sources)<2 or not region.contains(sources).all():
        raise ValueError("Region sampling needs at least two distinct in-region sources.")
    problem=Problem(n_var=sources.shape[1],n_obj=1,xl=region.lower,xu=region.upper)
    reference=np.asarray(exclude if exclude is not None else np.empty((0,sources.shape[1])),dtype=float)
    selected=np.empty((0,sources.shape[1]))
    for attempt in range(40):
        missing=count-len(selected)
        if missing<=0:return selected,attempt
        n=max(16,2*missing)
        if attempt<20:
            parents=rng.integers(0,len(sources),size=(n,2))
            proposals=SBX().do(problem,Population.new("X",sources),parents=parents,random_state=rng)
            proposal=PM().do(problem,proposals,random_state=rng).get("X")
        else:
            proposal=sources[rng.integers(0,len(sources),size=n)]+rng.normal(size=(n,sources.shape[1]))*(region.upper-region.lower)*region.radius*0.2
        proposal=region.repair(proposal)
        keep=unique_non_parent_indices(proposal,np.vstack((reference,selected)),limit=missing)
        selected=np.vstack((selected,proposal[keep]))
    raise ValueError(f"Cannot sample {count} distinct points in region {region.metadata()}; obtained {len(selected)} after 40 attempts.")
