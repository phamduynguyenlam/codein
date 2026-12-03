import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from agents.parent_policy import ParentPolicy, ParentAction, ParentSelection
from solver.region import RegionSpec, region_geometry


class RegionParentPolicy(ParentPolicy):
    def __init__(self, hidden_dim, radii, pmin):
        super().__init__()
        self.radii=tuple(radii); self.pmin=int(pmin)
        self.radius_embedding=nn.Embedding(len(radii),hidden_dim)
        self.head=nn.Sequential(nn.Linear(3*hidden_dim+3,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,1))

    def distribution(self,h,h_A,budget,mask,x,lower,upper):
        members,distinct=region_geometry(x,lower,upper,mask,self.radii)
        counts=members.sum(-1)
        valid=distinct[:,:,None]&(counts>=self.pmin)
        if not valid.flatten(1).any(1).all():
            raise ValueError(f"Region archive needs at least pmin={self.pmin} distinct in-bounds X sources.")
        b,n,_=h.shape;r=len(self.radii)
        radius=self.radius_embedding.weight[None,None].expand(b,n,-1,-1)
        fraction=(counts/mask.sum(1)[:,None,None]).to(h.dtype).unsqueeze(-1)
        features=torch.cat((h[:,:,None].expand(-1,-1,r,-1),h_A[:,None,None].expand(-1,n,r,-1),radius,fraction,budget[:,None,None].expand(-1,n,r,-1)),dim=-1)
        logits=self.head(features).squeeze(-1).masked_fill(~valid,-torch.inf)
        return Categorical(logits=logits.flatten(1)),members,valid

    def select(self,h,h_A,budget,mask,*,x,lower,upper,decode,**kwargs):
        dist,members,valid=self.distribution(h,h_A,budget,mask,x,lower,upper)
        a=dist.sample() if decode=="sample" else dist.logits.argmax(1)
        centers=a//len(self.radii); bins=a%len(self.radii)
        indices=[];regions=[];diagnostics=[]
        for b in range(len(a)):
            center=int(centers[b]); rb=int(bins[b])
            idx=members[b,center,rb].nonzero().flatten();indices.append(idx)
            lo=lower[b] if lower.ndim==2 else lower;hi=upper[b] if upper.ndim==2 else upper
            region=RegionSpec(center,x[b,center].detach().cpu().double().numpy().copy(),rb,self.radii[rb],lo.detach().cpu().double().numpy().copy(),hi.detach().cpu().double().numpy().copy())
            regions.append(region)
            diagnostics.append(dict(parent="region",**region.metadata(),source_k=len(idx),source_fraction=len(idx)/int(mask[b].sum()),valid_regions=int(valid[b].sum())))
        return ParentSelection(ParentAction("region",center=centers,radius_bin=bins),indices,dist.log_prob(a),dist.entropy(),region=regions,diagnostics=diagnostics)

    def evaluate(self,h,h_A,budget,mask,actions,*,x,lower,upper,**kwargs):
        dist,_,valid=self.distribution(h,h_A,budget,mask,x,lower,upper)
        a=torch.tensor([int(v.center)*len(self.radii)+int(v.radius_bin) for v in actions],device=h.device)
        if not valid.flatten(1).gather(1,a[:,None]).all():raise ValueError("Stored region action is invalid for this state.")
        return dist.log_prob(a),dist.entropy()
