"""Pickle-safe actions/results shared by both parent selectors."""
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Any
from torch import nn


@dataclass
class ParentAction:
    kind: str
    grades: Any = None
    center: Any = None
    radius_bin: Any = None

    def detached_row(self, row=0):
        if self.kind == "grade":
            return ParentAction("grade", grades=self.grades[row].detach().cpu().numpy().copy())
        return ParentAction("region", center=int(self.center[row]), radius_bin=int(self.radius_bin[row]))


@dataclass
class ParentSelection:
    action: ParentAction
    indices: Any
    log_prob: Any
    entropy: Any
    value: Any = None
    region: Any = None
    diagnostics: Any = None


@dataclass
class ParentDecision:
    state_before: dict
    action: ParentAction
    parent_indices: Any
    old_log_prob: float
    return_value: float = 0.0



class ParentPolicy(nn.Module, ABC):
    @abstractmethod
    def select(self, h, h_A, budget, mask, **kwargs):
        """Decode one parent action per environment and return ParentSelection."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, h, h_A, budget, mask, actions, **kwargs):
        """Return per-environment log probability and entropy of stored actions."""
        raise NotImplementedError


def make_parent_policy(kind, hidden_dim, radii=None, pmin=None):
    if kind == "grade":
        from agents.parent_grade import GradeParentPolicy
        return GradeParentPolicy(hidden_dim)
    if kind == "region":
        from agents.parent_region import RegionParentPolicy
        return RegionParentPolicy(hidden_dim,radii,pmin)
    raise ValueError(f"Unknown parent mode: {kind}")
