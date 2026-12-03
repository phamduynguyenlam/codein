from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

DEFAULT_REWARD = "hv_cv_round"
REWARD_CHOICES = (DEFAULT_REWARD,)


def normalize_reward(reward: str) -> str:
    name = str(reward).strip().lower()
    if name != DEFAULT_REWARD:
        raise ValueError(f"Only {DEFAULT_REWARD!r} is supported.")
    return name


def pareto_front(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"values must be 2D, got shape={values.shape}")
    if len(values) == 0:
        return values

    keep = NonDominatedSorting().do(values, only_non_dominated_front=True)
    return values[np.asarray(keep, dtype=np.int64)]


def hypervolume(values: np.ndarray, ref_point: np.ndarray) -> float:
    front = pareto_front(values)
    if front.size == 0:
        return 0.0
    return float(HV(ref_point=np.asarray(ref_point, dtype=np.float32))(front))


def feasible_mask(constraints: np.ndarray) -> np.ndarray:
    return (constraints <= 0).all(axis=1)


def update_reward_population(objectives, constraints, capacity):
    """DRL-SAEA UpdateArchive/CalFitness environmental selection.

    Keep at most capacity true observations, deduplicate objective rows, use
    constraint dominance + SPEA2 fitness and lexicographic distance truncation.
    This population is separate from the evaluated-data archive.
    Source: BIMK/PlatEMO, DRL-SAEA/UpdateArchive.m and CalFitness.m.
    """
    f = np.asarray(objectives, dtype=np.float64)
    g = np.asarray(constraints, dtype=np.float64)
    if capacity < 1 or f.ndim != 2 or g.ndim != 2 or len(f) != len(g) or not len(f):
        raise ValueError("Reward population needs aligned nonempty F/G and positive capacity.")
    if not np.isfinite(f).all() or not np.isfinite(g).all():
        raise ValueError("Reward population must contain finite true observations.")
    _, indices = np.unique(f, axis=0, return_index=True)
    f, g = f[indices], g[indices]
    n = len(f)
    if n <= capacity:
        return f.copy(), g.copy()
    cv = np.maximum(g, 0).sum(axis=1)
    dominates = (cv[:, None] < cv[None, :]) | (
        (cv[:, None] == cv[None, :]) & (f[:, None] <= f[None, :]).all(-1)
        & (f[:, None] < f[None, :]).any(-1))
    strength = dominates.sum(axis=1)
    raw = dominates.T @ strength
    distance = cdist(f, f)
    np.fill_diagonal(distance, np.inf)
    kth = np.sort(distance, axis=1)[:, int(np.sqrt(n))-1]
    fitness = raw + 1.0 / (kth + 2.0)
    keep = np.flatnonzero(fitness < 1)
    if len(keep) < capacity:
        keep = np.argsort(fitness, kind="stable")[:capacity]
    while len(keep) > capacity:
        neighbors = np.sort(distance[np.ix_(keep, keep)], axis=1)
        order = np.lexsort(neighbors[:, ::-1].T)
        keep = np.delete(keep, order[0])
    keep = np.sort(keep)  # MATLAB logical indexing retains objective-sorted row order.
    return f[keep].copy(), g[keep].copy()


def compute_env_reward(*, hv_before, hv_after, cv_before, cv_after, return_components=False):
    """Reward once per completed round, both component weights exactly one."""
    values = np.asarray([hv_before, hv_after, cv_before, cv_after], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Round HV/CV must be finite and nonnegative.")
    reward_hv = ((hv_after-hv_before)/hv_before if hv_before > 0
                 else (1.0 if hv_after > 0 else 0.0))
    reward_cv = (cv_before-cv_after)/cv_before if cv_before > 0 else 0.0
    total = float(reward_hv + reward_cv)
    if not np.isfinite(total):
        raise ValueError("Nonfinite round reward.")
    components = dict(reward_hv=float(reward_hv), reward_cv=float(reward_cv),
                      hv_before=float(hv_before), hv_after=float(hv_after),
                      cv_before=float(cv_before), cv_after=float(cv_after))
    return (total, components) if return_components else total


class RoundReward:
    """Bounded population P, frozen normalization/reference, delayed FE reward.

    observe buffers only true evaluations. At the actual end of a round, select
    P_after from P_before plus the batch, compute reward, then start a new round.
    Earlier FE receive zero; an incomplete final round must also be flushed.
    """
    def __init__(self, initial_y, initial_g, ref_point, capacity=None):
        y = np.asarray(initial_y, dtype=np.float64)
        self.initial_fe = len(y)
        self.evaluations = 0
        self.capacity = len(y) if capacity is None else int(capacity)
        self.objective_offset = y.min(axis=0)
        self.objective_scale = np.maximum(np.ptp(y, axis=0), 1e-8)
        self.ref_point = (np.asarray(ref_point, dtype=np.float64)-self.objective_offset)/self.objective_scale
        self.y, self.g = update_reward_population(y, initial_g, self.capacity)
        self.population_before = (self.y.copy(), self.g.copy())
        self.before = self.metrics()
        self.pending_y, self.pending_g = [], []
        self.rounds = []

    def metrics(self):
        feasible = self.y[feasible_mask(self.g)]
        h = 0.0
        if len(feasible):
            normalized = (feasible-self.objective_offset)/self.objective_scale
            nd = NonDominatedSorting().do(normalized, only_non_dominated_front=True)
            h = float(HV(ref_point=self.ref_point)(normalized[nd]))
        return h, float(np.maximum(self.g, 0).sum())

    def observe(self, selected_y, selected_g, *, end_round):
        y, g = np.asarray(selected_y, dtype=float), np.asarray(selected_g, dtype=float)
        if y.shape != (1, self.y.shape[1]) or g.shape != (1, self.g.shape[1]):
            raise ValueError("Round reward expects exactly one true F/G row per FE.")
        if not np.isfinite(y).all() or not np.isfinite(g).all():
            raise ValueError("Round observation must be finite.")
        self.pending_y.append(y.copy()); self.pending_g.append(g.copy())
        self.evaluations += 1
        size = len(self.pending_y)
        if not end_round:
            h, v = self.before
            return 0.0, dict(reward_hv=0.0, reward_cv=0.0, hv_before=h, hv_after=h,
                             cv_before=v, cv_after=v, round_end=False, round_size=size)
        self.y, self.g = update_reward_population(np.vstack([self.y, *self.pending_y]),
                                                 np.vstack([self.g, *self.pending_g]), self.capacity)
        h, v = self.metrics()
        reward, parts = compute_env_reward(hv_before=self.before[0], hv_after=h,
            cv_before=self.before[1], cv_after=v, return_components=True)
        parts.update(round_end=True, round_size=size, population_size=len(self.y),
                     round_end_fe=self.initial_fe+self.evaluations)
        self.rounds.append(parts.copy())
        self.pending_y.clear(); self.pending_g.clear()
        self.population_before = (self.y.copy(), self.g.copy())
        self.before = (h, v)
        return reward, parts

    def metadata(self):
        return dict(capacity=self.capacity, objective_offset=self.objective_offset.tolist(),
                    objective_scale=self.objective_scale.tolist(), reference_point=self.ref_point.tolist(),
                    population_f=self.y.tolist(), population_g=self.g.tolist(), rounds=self.rounds)
