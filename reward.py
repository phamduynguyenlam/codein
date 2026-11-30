from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

DEFAULT_REWARD = "igd_explore"
REWARD_CHOICES = (DEFAULT_REWARD,)
EXPLORATION_BETA = 1.0
IGD_REWARD_WEIGHT = 10.0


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


def compute_env_reward(
    *, previous_archive_x, previous_archive_y, selected_x, selected_y, selected_g,
    constraint_scale, lower_bound, upper_bound, reference_y, objective_offset,
    objective_scale, return_components=False,
):
    """Score one true evaluation against the archive before insertion.

    Reward IGD uses every objective observation, including infeasible and dominated
    points. Reported feasible-only IGD/HV are computed separately by callers.
    """
    eps = 1e-8
    archive_x = np.asarray(previous_archive_x, dtype=np.float64)
    archive_y = np.asarray(previous_archive_y, dtype=np.float64)
    x = np.asarray(selected_x, dtype=np.float64)
    y = np.asarray(selected_y, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if y.ndim == 1:
        y = y[None, :]
    if archive_x.ndim != 2 or archive_y.ndim != 2 or not len(archive_x) or len(archive_x) != len(archive_y):
        raise ValueError("Reward requires a nonempty archive with matching X/Y rows.")
    if x.shape != (1, archive_x.shape[1]) or y.shape != (1, archive_y.shape[1]):
        raise ValueError("Reward requires exactly one evaluated point with archive-compatible dimensions.")
    reference = np.asarray(reference_y, dtype=np.float64)
    if reference.ndim != 2 or not len(reference) or reference.shape[1] != archive_y.shape[1]:
        raise ValueError("Reward requires a nonempty reference front with matching objectives.")
    offset = np.asarray(objective_offset, dtype=np.float64)
    scale = np.asarray(objective_scale, dtype=np.float64)
    if offset.shape != (archive_y.shape[1],) or scale.shape != offset.shape or np.any(scale <= 0):
        raise ValueError("Objective offset/scale must be fixed vectors with positive scales.")
    lower = np.broadcast_to(np.asarray(lower_bound, dtype=np.float64), (archive_x.shape[1],))
    upper = np.broadcast_to(np.asarray(upper_bound, dtype=np.float64), lower.shape)
    if np.any(upper < lower):
        raise ValueError("Decision bounds must be ordered.")
    g = np.asarray(selected_g, dtype=np.float64).reshape(-1)
    constraint_scale = np.asarray(constraint_scale, dtype=np.float64).reshape(-1)
    if g.shape != constraint_scale.shape or np.any(constraint_scale < 0):
        raise ValueError("Constraints and nonnegative fixed scales must have matching lengths.")
    if not all(np.isfinite(v).all() for v in (archive_x, archive_y, x, y, reference, offset, scale, lower, upper, g, constraint_scale)):
        raise ValueError("Reward inputs must be finite.")
    # Do not clip: improvements can extend beyond the initial LHS objective range.
    archive_normalized = (archive_y - offset) / scale
    reference_normalized = (reference - offset) / scale
    y_normalized = (y - offset) / scale
    distances = cKDTree(archive_normalized).query(reference_normalized)[0]
    selected_distances = np.linalg.norm(reference_normalized - y_normalized, axis=1)
    igd_all_before = float(distances.mean())
    igd_all_after = float(np.minimum(distances, selected_distances).mean())
    reward_igd_raw = (igd_all_before - igd_all_after) / max(igd_all_before, eps)
    reward_igd = IGD_REWARD_WEIGHT * reward_igd_raw
    width = upper - lower
    # Fixed dimensions have zero distance in normalized decision space.
    delta = np.divide(x - archive_x, width, out=np.zeros_like(archive_x), where=width > 0)
    novelty = float(np.linalg.norm(delta, axis=1).min() / np.sqrt(archive_x.shape[1]))
    violation = float(np.maximum(g / np.maximum(constraint_scale, eps), 0.0).sum())
    reward_explore = novelty / (1.0 + violation)
    reward = float(reward_igd + EXPLORATION_BETA * reward_explore)
    components = dict(reward_igd_raw=float(reward_igd_raw), reward_igd=float(reward_igd), reward_explore=float(reward_explore),
                      igd_all_before=igd_all_before, igd_all_after=igd_all_after,
                      novelty=novelty, constraint_violation=violation)
    return (reward, components) if return_components else reward
