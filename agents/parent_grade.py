import torch
from torch import nn
from torch.distributions import Categorical
from agents.parent_policy import ParentPolicy, ParentAction, ParentSelection


class GradeParentPolicy(ParentPolicy):
    def __init__(self, hidden_dim):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(2*hidden_dim+2,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,6))

    def logits(self,h,h_A,budget):
        return self.head(torch.cat((h_A[:,None].expand_as(h),h,budget[:,None].expand(-1,h.size(1),-1)),dim=-1))

    def select(self,h,h_A,budget,mask,*,counts,decode,**kwargs):
        logits=self.logits(h,h_A,budget)
        distribution=Categorical(logits=logits)
        grades=distribution.sample() if decode=="sample" else logits.argmax(-1)
        log_probs=distribution.log_prob(grades).masked_fill(~mask,0.)
        shuffled=torch.rand_like(logits[...,0]).argsort(1)
        scores=(grades+1).masked_fill(~mask,0).gather(1,shuffled)
        order=scores.argsort(dim=1,descending=True,stable=True)
        indices=[]; diagnostics=[]
        for b,k in enumerate(counts):
            k=int(k)
            if k<1 or k>int(mask[b].sum()):raise ValueError("Invalid grade parent count.")
            idx=shuffled[b].gather(0,order[b,:k]);indices.append(idx)
            cutoff=grades[b,idx[-1]]
            diagnostics.append(dict(parent="grade",source_k=k,source_fraction=k/int(mask[b].sum()),grade_histogram=torch.bincount(grades[b,mask[b]],minlength=6).cpu().tolist(),cutoff_ties=int(((grades[b]==cutoff)&mask[b]).sum())))
        action=ParentAction("grade",grades=grades.masked_fill(~mask,-1)+1)
        return ParentSelection(action,indices,log_probs.sum(1),distribution.entropy().masked_fill(~mask,0.).sum(1),diagnostics=diagnostics)

    def evaluate(self,h,h_A,budget,mask,actions,**kwargs):
        logits=self.logits(h,h_A,budget)
        grades=torch.zeros(mask.shape,dtype=torch.long,device=h.device)
        for b,action in enumerate(actions):
            if action.kind!="grade":raise ValueError("Expected grade action.")
            g=torch.as_tensor(action.grades,device=h.device,dtype=torch.long).reshape(-1)
            grades[b,:len(g)]=g-1
        distribution=Categorical(logits=logits)
        return distribution.log_prob(grades.clamp_min(0)).masked_fill(~mask,0.).sum(1),distribution.entropy().masked_fill(~mask,0.).sum(1)
