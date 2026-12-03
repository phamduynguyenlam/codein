import os
import argparse
import json
import copy
import gc
import math
import random
import subprocess
import time
from datetime import datetime
from dataclasses import dataclass
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from agents.codein import ARCHIVE_INPUTS, CodeIn, tensor_policy_state
from agents.parent_policy import ParentDecision
from parent_config import add_parent_arguments, resolve_parent_config, parent_model_kwargs
from solver.solver import DEFAULT_POOL_SOLVER, POOL_SOLVERS, normalize_solver_name, solve
from problem.constraints import evaluate_objectives_and_constraints, initial_constraint_scale
from problem.problem import DAS_PROBLEMS, DEFAULT_TRAIN_DIM, MW_PROBLEMS, get_reference_point, make_problem, reference_front
from scipy.spatial import cKDTree
from lhs import latin_hypercube_sample as _scipy_latin_hypercube_sample
from reward import (
    hypervolume,
    DEFAULT_REWARD,
    EXPLORATION_BETA,
    IGD_REWARD_WEIGHT,
    REWARD_CHOICES,
    compute_env_reward,
    feasible_mask,
    normalize_reward,
)
from surrogate.surrogate import (
    fit_gp_surrogates,
)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def dbg(msg):
    print(f"[DBG {time.strftime('%H:%M:%S')}] pid={os.getpid()} | {msg}", flush=True)


@dataclass
class TrainConfig:
    seed: int = 0
    num_workers: int = 24
    episodes_per_worker: int = 1
    max_fe: int = 300
    init_size: int = 100
    eval_batch_size: int = 5
    batch_size: int = 64
    aux_batch_size: int = 16
    archive_bucket_size: int = 64
    replay_size: int = 50000
    gamma: float = 0.95
    lr: float = 1e-4
    target_soft_tau: float = 1e-3
    train_iters: int = 50
    updates_per_epoch: int = 80
    epsilon_start: float = 0.3
    epsilon_end: float = 0.05
    epsilon_decay_iters: int = 10
    hidden_dim: int = 128
    n_heads: int = 8
    ff_dim: int = 256
    dropout: float = 0.0
    surrogate_model: str = "gp"
    solver: str = DEFAULT_POOL_SOLVER
    saea_steps: int = 15
    offspring_size: int = 40
    reward: str = DEFAULT_REWARD
    reward_beta: float = EXPLORATION_BETA
    reward_igd_weight: float = IGD_REWARD_WEIGHT
    reward_norm: bool = False
    policy_mode: str = "softmax_sample"
    heldout_problem: str = "MW"
    weight_dir: str = "weight"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    rollout_device: str = "cpu"
    surrogate_device: str = "cpu"
    agent_name: str = "codein"
    parent_schema: int = 2
    parent_kind: str = "grade"
    parent_radii: tuple | None = None
    parent_min: int | None = None
    parent_decode: str = "sample"
    parent_decode_train: str = "sample"
    parent_decode_test: str = "greedy"
    region_scope: str = "warmstart"
    num_seeds: int | None = 40
    temperature: float = 0.01
    value_coef: float = 0.5
    offspring_value_coef: float = 0.5
    q_coef: float = 1.0
    prediction_history_steps: int = 40
    cuda_cleanup_before_update: bool = False
    cuda_cleanup_after_update: bool = False


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, transition):
        self.buffer.append(transition)

    def extend(self, transitions):
        self.buffer.extend(transitions)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return list(zip(*batch))

    def __len__(self):
        return len(self.buffer)


def epsilon_by_iter(it, cfg):
    frac = min(1.0, it / cfg.epsilon_decay_iters)
    return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)


def seed_everything(seed: int, *, include_cuda: bool = True) -> None:
    resolved_seed = int(seed)
    random.seed(resolved_seed)
    np.random.seed(resolved_seed % (2**32))
    torch.manual_seed(resolved_seed)
    if include_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(resolved_seed)


def to_tensor(x, device):
    return torch.tensor(x, dtype=torch.float32, device=device)


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _estimate_transition_nbytes(transition) -> int:
    total = 0
    for item in transition:
        if isinstance(item, np.ndarray):
            total += int(item.nbytes)
    return int(total)


def _debug_enabled(cfg_like) -> bool:
    if cfg_like is None:
        return False
    if isinstance(cfg_like, dict):
        return bool(cfg_like.get("debug", False))
    return bool(getattr(cfg_like, "debug", False))


def _process_memory_stats_mb() -> dict[str, float]:
    stats = {
        "rss_mb": float("nan"),
        "vms_mb": float("nan"),
        "uss_mb": float("nan"),
        "avail_mb": float("nan"),
    }
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        mem_info = proc.memory_info()
        stats["rss_mb"] = float(mem_info.rss) / (1024.0 * 1024.0)
        stats["vms_mb"] = float(mem_info.vms) / (1024.0 * 1024.0)
        try:
            full_info = proc.memory_full_info()
            if hasattr(full_info, "uss"):
                stats["uss_mb"] = float(full_info.uss) / (1024.0 * 1024.0)
        except Exception:
            pass
        try:
            stats["avail_mb"] = float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
        except Exception:
            pass
    except Exception:
        pass
    return stats


def _cuda_memory_stats_mb(device_like: str) -> dict[str, float]:
    stats = {
        "alloc_mb": 0.0,
        "reserved_mb": 0.0,
        "peak_alloc_mb": 0.0,
        "peak_reserved_mb": 0.0,
        "free_mb": float("nan"),
        "total_mb": float("nan"),
    }
    if not torch.cuda.is_available():
        return stats
    try:
        device = torch.device(str(device_like))
        if device.type != "cuda":
            return stats
        device_index = torch.cuda.current_device() if device.index is None else int(device.index)
        free_b, total_b = torch.cuda.mem_get_info(device_index)
        stats["alloc_mb"] = float(torch.cuda.memory_allocated(device_index)) / (1024.0 * 1024.0)
        stats["reserved_mb"] = float(torch.cuda.memory_reserved(device_index)) / (1024.0 * 1024.0)
        stats["peak_alloc_mb"] = float(torch.cuda.max_memory_allocated(device_index)) / (1024.0 * 1024.0)
        stats["peak_reserved_mb"] = float(torch.cuda.max_memory_reserved(device_index)) / (1024.0 * 1024.0)
        stats["free_mb"] = float(free_b) / (1024.0 * 1024.0)
        stats["total_mb"] = float(total_b) / (1024.0 * 1024.0)
    except Exception:
        pass
    return stats


def _cleanup_cuda_cache(device_like: str, rounds: int = 3, sleep_sec: float = 1.0) -> dict[str, dict[str, float]]:
    before = _cuda_memory_stats_mb(device_like)
    if not torch.cuda.is_available():
        return {"before": before, "after": before}
    try:
        device = torch.device(str(device_like))
        if device.type != "cuda":
            return {"before": before, "after": before}
    except Exception:
        return {"before": before, "after": before}

    for _ in range(max(1, int(rounds))):
        gc.collect()
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        if float(sleep_sec) > 0:
            time.sleep(float(sleep_sec))
    gc.collect()
    after = _cuda_memory_stats_mb(device_like)
    return {"before": before, "after": after}


def _nvidia_smi_snapshot() -> str:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        output = (result.stdout or "").strip()
        if output:
            return output.replace("\n", " ; ")
        if (result.stderr or "").strip():
            return f"stderr: {result.stderr.strip()}"
        return "no compute processes"
    except Exception as exc:
        return f"unavailable: {exc}"


def clone_state_dict_cpu(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def module_gradient_norm(module):
    terms = [p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]
    return torch.stack(terms).sum().sqrt() if terms else torch.tensor(0.)


def soft_update_target_network(target_model, online_model, tau: float) -> None:
    tau_value = float(tau)
    one_minus_tau = 1.0 - tau_value
    with torch.no_grad():
        online_parameters = dict(online_model.named_parameters())
        for name, target_param in target_model.named_parameters():
            target_param.data.mul_(one_minus_tau).add_(online_parameters[name].data, alpha=tau_value)
        online_buffers = dict(online_model.named_buffers())
        for name, target_buffer in target_model.named_buffers():
            target_buffer.copy_(online_buffers[name])


def resolve_agent_cls(agent_name):
    name = str(agent_name).strip().lower()
    if name == "codein":
        return CodeIn
    raise ValueError(f"Unsupported agent_name: {agent_name}")


def build_agent_init_kwargs(cfg_like, *, epsilon=None):
    get_value = cfg_like.get if isinstance(cfg_like, dict) else lambda key, default=None: getattr(cfg_like, key, default)
    kwargs = {
        "hidden_dim": int(get_value("hidden_dim")),
        "n_heads": int(get_value("n_heads")),
        "ff_dim": int(get_value("ff_dim")),
        "dropout": float(get_value("dropout")),
    }
    kwargs.update(parent_model_kwargs(cfg_like))
    return kwargs


def select_action_from_output(out):
    if "action" in out:
        return int(out["action"].reshape(-1)[0].item())
    ranking = out["ranking"]
    return int(ranking[0, 0].item())


def parse_args(configure_parser=None):
    parser = argparse.ArgumentParser(description="Train CodeIn with surrogate-assisted environments.")
    parser.add_argument("--problem", type=str.upper, choices=("MW", "DAS"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dim", type=int, default=DEFAULT_TRAIN_DIM)
    parser.add_argument("--solver", type=normalize_solver_name, choices=POOL_SOLVERS, default=DEFAULT_POOL_SOLVER)
    parser.add_argument("--init_fe", type=int, default=TrainConfig.init_size)
    parser.add_argument("--max_fe", type=int, default=TrainConfig.max_fe)
    parser.add_argument("--batch", type=int, default=TrainConfig.eval_batch_size, help="Evaluations per candidate pool.")
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--aux_batch_size", type=int, default=TrainConfig.aux_batch_size, help="Microbatch size for parent and offspring critic losses.")
    parser.add_argument("--archive_bucket_size", type=int, default=TrainConfig.archive_bucket_size, help="Archive length bucket width within a sampled CodeIn DDQN minibatch.")
    parser.add_argument("--reward", type=normalize_reward, choices=REWARD_CHOICES, default=DEFAULT_REWARD)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    add_parent_arguments(parser)
    parser.add_argument("--offspring_size", type=int, default=None)
    parser.add_argument("--policy_mode", choices=("softmax_sample", "q_greedy"), default=TrainConfig.policy_mode, help="Select one offspring per evaluation, rescoring the remaining pool each time.")
    parser.add_argument("--temperature", type=float, default=TrainConfig.temperature)
    parser.add_argument("--value_coef", type=float, default=TrainConfig.value_coef)
    parser.add_argument("--q_coef", type=float, default=TrainConfig.q_coef)
    parser.add_argument("--offspring_value_coef", type=float, default=TrainConfig.offspring_value_coef)
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args()
    args.gamma = TrainConfig.gamma
    args.reward_norm = False
    args.surrogate_model = "gp"
    args.updates_per_epoch = None
    args.hidden_dim = None
    args.rollout_device = "cpu"
    args.surrogate_device = "cpu"
    args.agent_name = "codein"
    args.cuda_cleanup_before_update = None
    args.cuda_cleanup_after_update = None
    args.ray = False
    vars(args).update(resolve_parent_config(vars(args), training=True))
    return args

def latin_hypercube_sample(n_samples, dim, lower, upper, seed):
    return _scipy_latin_hypercube_sample(
        n_samples=int(n_samples), dim=int(dim), lower=lower, upper=upper, seed=int(seed)
    )


def build_named_surrogate_from_cfg(cfg_dict, archive_x, archive_y, surrogate_name, existing_surrogate=None):
    del existing_surrogate
    surrogate_name = str(surrogate_name).lower()
    if surrogate_name == "gp":
        return fit_gp_surrogates(
            archive_x=np.asarray(archive_x, dtype=np.float32),
            archive_y=np.asarray(archive_y, dtype=np.float32),
            seed=int(cfg_dict.get("seed", 0)),
            nu=float(cfg_dict.get("gp_nu", 5.0)),
        )

    raise ValueError(f"Unsupported surrogate_model: {surrogate_name}")


def build_surrogate_from_cfg(cfg_dict, archive_x, archive_y, existing_surrogate=None):
    surrogate_name = str(cfg_dict.get("surrogate_model", "gp")).lower()
    return build_named_surrogate_from_cfg(
        cfg_dict,
        archive_x,
        archive_y,
        surrogate_name,
        existing_surrogate=existing_surrogate,
    )


def make_nsga2_problem_adapter(problem, n_obj):
    class _ProblemAdapter:
        def __init__(self):
            self.n_var = int(problem.dim)
            self.n_obj = int(n_obj)
            self.xl = np.full(int(problem.dim), float(problem.lower), dtype=np.float32)
            self.xu = np.full(int(problem.dim), float(problem.upper), dtype=np.float32)

    return _ProblemAdapter()


def generate_offspring_pool(cfg_dict, archive_x, archive_y, nsga2_problem, seed, seed_x=None,
                            constraint_surrogate=None, region=None):
    surrogate = build_named_surrogate_from_cfg(
        cfg_dict,
        archive_x=archive_x,
        archive_y=archive_y,
        surrogate_name="gp",
    )
    solver_name = normalize_solver_name(cfg_dict.get("solver", DEFAULT_POOL_SOLVER))
    solver_kwargs = {"constraint_surrogate": constraint_surrogate} if solver_name in {"nsga2", "nsga3"} else {}
    result = solve(
        solver_name,
        problem=nsga2_problem,
        archive_x=archive_x,
        archive_y=archive_y,
        surrogate=surrogate,
        pop_size=int(cfg_dict.get("offspring_size", TrainConfig.offspring_size)),
        saea_steps=int(cfg_dict.get("saea_steps", TrainConfig.saea_steps)),
        seed=int(seed),
        seed_x=seed_x,
        **({"region": region} if region is not None else {}),
        **solver_kwargs,
    )
    return (
        surrogate,
        np.asarray(result.x, dtype=np.float32),
        np.asarray(result.mean, dtype=np.float32),
        np.asarray(result.std if result.std is not None else surrogate.predict_std(result.x), dtype=np.float32),
        dict(result.info, **({"constraint_mean": np.asarray(result.constraints, dtype=np.float32)} if result.constraints is not None else {})),
    )


def pad_stack_rows(arrays, pad_value=0.0):
    arrays = [np.asarray(arr, dtype=np.float32) for arr in arrays]
    if len(arrays) == 0:
        raise ValueError("arrays must be non-empty.")

    max_ndim = max(arr.ndim for arr in arrays)
    normalized = []
    for arr in arrays:
        if arr.ndim < max_ndim:
            new_shape = arr.shape + (1,) * (max_ndim - arr.ndim)
            arr = arr.reshape(new_shape)
        normalized.append(arr)

    target_shape = tuple(
        max(int(arr.shape[axis]) for arr in normalized)
        for axis in range(max_ndim)
    )

    padded = []
    for arr in normalized:
        if arr.shape == target_shape:
            padded.append(arr)
            continue

        out = np.full(target_shape, pad_value, dtype=np.float32)
        slices = tuple(slice(0, int(size)) for size in arr.shape)
        out[slices] = arr
        padded.append(out)

    return np.stack(padded, axis=0)


def build_row_mask(arrays):
    arrays = [np.asarray(arr) for arr in arrays]
    max_rows = max(int(arr.shape[0]) for arr in arrays)
    mask = np.zeros((len(arrays), max_rows), dtype=bool)
    for i, arr in enumerate(arrays):
        mask[i, : int(arr.shape[0])] = True
    return mask


def prediction_history_kwargs(agent, y_true_history, sigma_true_history):
    if not bool(getattr(agent, "uses_prediction_history", False)):
        return {}
    return {
        "y_true_history": y_true_history,
        "sigma_true_history": sigma_true_history,
    }


def _batch_codein_constraints(states, device, *, include_offspring):
    keys = ["g_true", "constraint_scale", "seed_count"]
    if include_offspring:
        keys.extend(("g_sur_mean", "g_sur_std"))
    out = {
        key: to_tensor(pad_stack_rows([state[key] for state in states]), device)
        for key in keys
    }
    out["constraint_mask"] = torch.as_tensor(
        build_row_mask([state["constraint_scale"] for state in states]), device=device
    )
    return out


def compute_codein_init_losses(agent, decisions, device):
    states = [decision.state_before for decision in decisions]
    returns = [decision.return_value for decision in decisions]
    keys = ("x_true", "y_true", "progress", "lower_bound", "upper_bound")
    inputs = {key: to_tensor(pad_stack_rows([state[key] for state in states]), device) for key in keys}
    inputs.update(_batch_codein_constraints(states, device, include_offspring=False))
    inputs["archive_mask"] = torch.as_tensor(build_row_mask([state["x_true"] for state in states]), device=device)
    log_probs, values, entropy = agent.evaluate_parents(inputs, [d.action for d in decisions])
    agent.last_parent_stats = dict(parent_logp=log_probs.detach().mean(),
        logp_error=(log_probs.detach()-to_tensor([d.old_log_prob for d in decisions],device)).abs().max(),
        parent_entropy=entropy.detach().mean(), advantage_mean=(to_tensor(returns,device)-values).detach().mean(),
        advantage_std=(to_tensor(returns,device)-values).detach().std(unbiased=False))
    returns = to_tensor(returns, device)
    advantage = (returns - values).detach()
    return -(advantage * log_probs).mean(), 0.5 * (values - returns.detach()).square().mean()


def backward_codein_init(agent, decisions, cfg):
    groups = {}
    for decision in decisions:
        groups.setdefault(decision.state_before["y_true"].shape[1], []).append(decision)
    policy_loss, value_loss = 0.0, 0.0
    diagnostics = []
    # Accumulate gradients in small groups instead of retaining every archive attention graph.
    for group in groups.values():
        group = sorted(group, key=lambda sample: len(sample.state_before["x_true"]))
        for start in range(0, len(group), cfg.aux_batch_size):
            chunk = group[start:start + cfg.aux_batch_size]
            init, value = compute_codein_init_losses(agent, chunk, cfg.device)
            weight = len(chunk) / len(decisions)
            diagnostics.append((weight,agent.last_parent_stats.copy()))
            (weight * (init + cfg.value_coef * value)).backward()
            policy_loss = policy_loss + weight * init.detach()
            value_loss = value_loss + weight * value.detach()
    if not decisions:
        return 0.0, 0.0
    mean = sum(weight*stats["advantage_mean"] for weight,stats in diagnostics)
    variance = sum(weight*(stats["advantage_std"]**2+(stats["advantage_mean"]-mean)**2) for weight,stats in diagnostics)
    agent.last_parent_stats = dict(
        parent_logp=sum(weight*stats["parent_logp"] for weight,stats in diagnostics),
        parent_entropy=sum(weight*stats["parent_entropy"] for weight,stats in diagnostics),
        logp_error=torch.stack([stats["logp_error"] for _,stats in diagnostics]).max(),
        advantage_mean=mean, advantage_std=variance.clamp_min(0).sqrt())
    return tuple(torch.stack((policy_loss, value_loss)).cpu().tolist())


def finish_offspring_critic_samples(samples, rewards, gamma):
    if len(samples) != len(rewards):
        raise ValueError("Each offspring critic state must have one evaluation reward.")
    completed = [None] * len(samples)
    discounted = 0.0
    for index in range(len(samples) - 1, -1, -1):
        if index == len(samples) - 1 or samples[index + 1][3] == 0:
            discounted = 0.0
        discounted = float(rewards[index]) + float(gamma) * discounted
        completed[index] = (*samples[index], discounted)
    return completed


def compute_offspring_value_loss(agent, samples, device):
    states, parent_indices, selected_indices, steps, lengths, returns = zip(*samples)
    keys = ("x_true", "y_true", "progress", "lower_bound", "upper_bound")
    inputs = {key: to_tensor(pad_stack_rows([state[key] for state in states]), device) for key in keys}
    inputs.update(_batch_codein_constraints(states, device, include_offspring=False))
    archive_mask = build_row_mask([state["x_true"] for state in states])
    inputs["archive_mask"] = torch.as_tensor(archive_mask, device=device)
    membership = []
    for indices_per_state in (parent_indices, selected_indices):
        mask = np.zeros_like(archive_mask, dtype=bool)
        for row, indices in enumerate(indices_per_state):
            indices = np.asarray(indices, dtype=np.int64)
            if np.any(indices < 0) or np.any(indices >= len(states[row]["x_true"])):
                raise ValueError("Cycle membership must refer to existing archive rows.")
            mask[row, indices] = True
        membership.append(torch.as_tensor(mask, device=device))
    values = agent.offspring_value(
        parent_mask=membership[0], selected_mask=membership[1],
        cycle_step=steps, cycle_length=lengths, **inputs,
    )
    targets = to_tensor(returns, device).detach()
    return 0.5 * (values - targets).square().mean()


def backward_offspring_value(agent, samples, cfg):
    groups = {}
    for sample in samples:
        groups.setdefault(sample[0]["y_true"].shape[1], []).append(sample)
    total_loss = 0.0
    for group in groups.values():
        group = sorted(group, key=lambda sample: len(sample[0]["x_true"]))
        for start in range(0, len(group), cfg.aux_batch_size):
            chunk = group[start:start + cfg.aux_batch_size]
            loss = compute_offspring_value_loss(agent, chunk, cfg.device)
            weight = len(chunk) / len(samples)
            (cfg.offspring_value_coef * weight * loss).backward()
            total_loss = total_loss + weight * loss.detach()
    return float(total_loss.cpu()) if samples else 0.0


def _compute_ddqn_loss_same_objectives(agent, target_agent, batch, cfg):
    (
        x_true,
        y_true,
        y_true_history,
        sigma_true_history,
        x_sur,
        y_sur,
        sigma_sur,
        progress,
        lower_bound,
        upper_bound,
        actions,
        rewards,
        next_x_true,
        next_y_true,
        next_y_true_history,
        next_sigma_true_history,
        next_x_sur,
        next_y_sur,
        next_sigma_sur,
        next_progress,
        dones,
        *codein_states,
    ) = batch

    device = cfg.device
    batch_to_device_started_at = time.perf_counter()
    archive_mask = torch.as_tensor(build_row_mask(x_true), dtype=torch.bool, device=device)
    candidate_mask = torch.as_tensor(build_row_mask(x_sur), dtype=torch.bool, device=device)
    next_archive_mask = torch.as_tensor(build_row_mask(next_x_true), dtype=torch.bool, device=device)
    next_candidate_mask = torch.as_tensor(build_row_mask(next_x_sur), dtype=torch.bool, device=device)

    x_true_pad = pad_stack_rows(x_true)
    y_true_pad = pad_stack_rows(y_true)
    y_true_history_pad = pad_stack_rows(y_true_history)
    sigma_true_history_pad = pad_stack_rows(sigma_true_history)
    x_sur_pad = pad_stack_rows(x_sur)
    y_sur_pad = pad_stack_rows(y_sur)
    sigma_sur_pad = pad_stack_rows(sigma_sur)
    progress_arr = np.asarray(progress).reshape(-1, 1)
    lower_bound_pad = pad_stack_rows(lower_bound)
    upper_bound_pad = pad_stack_rows(upper_bound)

    actions = torch.tensor(actions, dtype=torch.long, device=device)
    rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
    dones = torch.tensor(dones, dtype=torch.float32, device=device)

    next_x_true_pad = pad_stack_rows(next_x_true)
    next_y_true_pad = pad_stack_rows(next_y_true)
    next_y_true_history_pad = pad_stack_rows(next_y_true_history)
    next_sigma_true_history_pad = pad_stack_rows(next_sigma_true_history)
    next_x_sur_pad = pad_stack_rows(next_x_sur)
    next_y_sur_pad = pad_stack_rows(next_y_sur)
    next_sigma_sur_pad = pad_stack_rows(next_sigma_sur)
    next_progress_arr = np.asarray(next_progress).reshape(-1, 1)

    batch_cpu_nbytes = (
        int(x_true_pad.nbytes)
        + int(y_true_pad.nbytes)
        + int(y_true_history_pad.nbytes)
        + int(sigma_true_history_pad.nbytes)
        + int(x_sur_pad.nbytes)
        + int(y_sur_pad.nbytes)
        + int(sigma_sur_pad.nbytes)
        + int(progress_arr.nbytes)
        + int(lower_bound_pad.nbytes)
        + int(upper_bound_pad.nbytes)
        + int(next_x_true_pad.nbytes)
        + int(next_y_true_pad.nbytes)
        + int(next_y_true_history_pad.nbytes)
        + int(next_sigma_true_history_pad.nbytes)
        + int(next_x_sur_pad.nbytes)
        + int(next_y_sur_pad.nbytes)
        + int(next_sigma_sur_pad.nbytes)
        + int(next_progress_arr.nbytes)
        + int(archive_mask.numel())
        + int(candidate_mask.numel())
        + int(next_archive_mask.numel())
        + int(next_candidate_mask.numel())
    )

    x_true = to_tensor(x_true_pad, device)
    y_true = to_tensor(y_true_pad, device)
    y_true_history = to_tensor(y_true_history_pad, device)
    sigma_true_history = to_tensor(sigma_true_history_pad, device)
    x_sur = to_tensor(x_sur_pad, device)
    y_sur = to_tensor(y_sur_pad, device)
    sigma_sur = to_tensor(sigma_sur_pad, device)
    progress = to_tensor(progress_arr, device)
    lower_bound = to_tensor(lower_bound_pad, device)
    upper_bound = to_tensor(upper_bound_pad, device)
    next_x_true = to_tensor(next_x_true_pad, device)
    next_y_true = to_tensor(next_y_true_pad, device)
    next_y_true_history = to_tensor(next_y_true_history_pad, device)
    next_sigma_true_history = to_tensor(next_sigma_true_history_pad, device)
    next_x_sur = to_tensor(next_x_sur_pad, device)
    next_y_sur = to_tensor(next_y_sur_pad, device)
    next_sigma_sur = to_tensor(next_sigma_sur_pad, device)
    next_progress = to_tensor(next_progress_arr, device)
    batch_to_device_sec = time.perf_counter() - batch_to_device_started_at

    batch_gpu_nbytes = (
        _tensor_nbytes(x_true)
        + _tensor_nbytes(y_true)
        + _tensor_nbytes(y_true_history)
        + _tensor_nbytes(sigma_true_history)
        + _tensor_nbytes(x_sur)
        + _tensor_nbytes(y_sur)
        + _tensor_nbytes(sigma_sur)
        + _tensor_nbytes(progress)
        + _tensor_nbytes(lower_bound)
        + _tensor_nbytes(upper_bound)
        + _tensor_nbytes(actions)
        + _tensor_nbytes(rewards)
        + _tensor_nbytes(dones)
        + _tensor_nbytes(next_x_true)
        + _tensor_nbytes(next_y_true)
        + _tensor_nbytes(next_y_true_history)
        + _tensor_nbytes(next_sigma_true_history)
        + _tensor_nbytes(next_x_sur)
        + _tensor_nbytes(next_y_sur)
        + _tensor_nbytes(next_sigma_sur)
        + _tensor_nbytes(next_progress)
        + _tensor_nbytes(archive_mask)
        + _tensor_nbytes(candidate_mask)
        + _tensor_nbytes(next_archive_mask)
        + _tensor_nbytes(next_candidate_mask)
    )

    if codein_states:
        current_kwargs = _batch_codein_constraints(codein_states[0], device, include_offspring=True)
        next_kwargs = _batch_codein_constraints(codein_states[1], device, include_offspring=True)
    else:
        current_kwargs = {
            "decode_type": "q_greedy",
            **prediction_history_kwargs(agent, y_true_history, sigma_true_history),
        }
        next_kwargs = None

    out = agent(
        x_true=x_true,
        y_true=y_true,
        x_sur=x_sur,
        y_sur=y_sur,
        sigma_sur=sigma_sur,
        progress=progress,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        archive_mask=archive_mask,
        candidate_mask=candidate_mask,
        **current_kwargs,
    )

    q_values = out["q_values"]
    q_sa = q_values.gather(1, actions.view(-1, 1)).squeeze(1)

    with torch.no_grad():
        next_q = torch.zeros_like(rewards)
        if next_candidate_mask.size(1):
            next_inputs = dict(
                x_true=next_x_true,
                y_true=next_y_true,
                x_sur=next_x_sur,
                y_sur=next_y_sur,
                sigma_sur=next_sigma_sur,
                progress=next_progress,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                archive_mask=next_archive_mask,
                candidate_mask=next_candidate_mask,
            )
            target_kwargs = next_kwargs if codein_states else prediction_history_kwargs(
                target_agent, next_y_true_history, next_sigma_true_history
            )
            online_kwargs = next_kwargs if codein_states else prediction_history_kwargs(
                agent, next_y_true_history, next_sigma_true_history
            )
            if not codein_states:
                next_inputs["decode_type"] = "q_greedy"
            next_target = target_agent(**next_inputs, **target_kwargs)["q_values"]
            next_online = agent(**next_inputs, **online_kwargs)["q_values"]
            next_actions = next_online.masked_fill(~next_candidate_mask, -torch.inf).argmax(dim=1)
            next_q = next_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
        target = rewards + cfg.gamma * next_q.masked_fill(dones.bool(), 0.0)

    td_error = q_sa - target
    loss = nn.SmoothL1Loss()(q_sa, target.detach())
    metrics = {
        "q_mean": q_sa.detach().mean(),
        "q_std": q_sa.detach().std(unbiased=False) if q_sa.numel() > 1 else 0.0,
        "target_mean": target.detach().mean(),
        "td_error_mean": td_error.detach().mean(),
        "td_error_std": td_error.detach().std(unbiased=False) if td_error.numel() > 1 else 0.0,
        "reward_mean": rewards.mean(),
        "batch_to_device_sec": float(batch_to_device_sec),
        "batch_cpu_mb": float(batch_cpu_nbytes) / (1024.0 * 1024.0),
        "batch_gpu_mb": float(batch_gpu_nbytes) / (1024.0 * 1024.0),
        "archive_rows_mean": float(np.mean([np.asarray(arr).shape[0] for arr in batch[0]])),
        "candidate_rows_mean": float(np.mean([np.asarray(arr).shape[0] for arr in batch[4]])),
        "archive_rows_max": int(max(max(int(archive_mask.shape[1]), int(next_archive_mask.shape[1])), 0)),
        "candidate_rows_max": int(max(max(int(candidate_mask.shape[1]), int(next_candidate_mask.shape[1])), 0)),
    }
    return loss, metrics, len(x_true)


def compute_ddqn_loss(agent, target_agent, batch, cfg):
    (
        x_true,
        y_true,
        y_true_history,
        sigma_true_history,
        x_sur,
        y_sur,
        sigma_sur,
        progress,
        lower_bound,
        upper_bound,
        actions,
        rewards,
        next_x_true,
        next_y_true,
        next_y_true_history,
        next_sigma_true_history,
        next_x_sur,
        next_y_sur,
        next_sigma_sur,
        next_progress,
        dones,
        *codein_states,
    ) = batch

    objective_counts = [int(np.asarray(arr).shape[1]) for arr in y_true]
    groups = {}
    for idx, n_obj in enumerate(objective_counts):
        archive_rows = max(len(x_true[idx]), len(next_x_true[idx]))
        bucket = (archive_rows - 1) // cfg.archive_bucket_size if codein_states else 0
        groups.setdefault((n_obj, bucket), []).append(idx)

    total_count = 0
    total_q_mean = 0.0
    total_q_std = 0.0
    total_target_mean = 0.0
    total_td_error_mean = 0.0
    total_td_error_std = 0.0
    total_r_mean = 0.0
    total_batch_to_device_sec = 0.0
    total_batch_cpu_mb = 0.0
    total_batch_gpu_mb = 0.0
    total_archive_rows_mean = 0.0
    total_candidate_rows_mean = 0.0
    max_archive_rows = 0
    max_candidate_rows = 0
    weighted_loss = None
    group_sizes = []
    group_objectives = []
    objective_metrics = {}

    batch_items = [
        x_true,
        y_true,
        y_true_history,
        sigma_true_history,
        x_sur,
        y_sur,
        sigma_sur,
        progress,
        lower_bound,
        upper_bound,
        actions,
        rewards,
        next_x_true,
        next_y_true,
        next_y_true_history,
        next_sigma_true_history,
        next_x_sur,
        next_y_sur,
        next_sigma_sur,
        next_progress,
        dones,
        *codein_states,
    ]

    for (n_obj, _), indices in groups.items():
        subbatch = []
        for item in batch_items:
            subbatch.append([item[i] for i in indices])

        group_loss, group_metrics, group_count = _compute_ddqn_loss_same_objectives(
            agent=agent,
            target_agent=target_agent,
            batch=tuple(subbatch),
            cfg=cfg,
        )

        total_count += int(group_count)
        group_sizes.append(int(group_count))
        group_objectives.append(int(n_obj))
        objective_metrics.setdefault(n_obj, []).append((group_count, group_metrics))
        total_q_mean += group_metrics["q_mean"] * float(group_count)
        total_target_mean += group_metrics["target_mean"] * float(group_count)
        total_td_error_mean += group_metrics["td_error_mean"] * float(group_count)
        total_r_mean += group_metrics["reward_mean"] * float(group_count)
        total_batch_to_device_sec += float(group_metrics["batch_to_device_sec"])
        total_batch_cpu_mb += float(group_metrics["batch_cpu_mb"])
        total_batch_gpu_mb += float(group_metrics["batch_gpu_mb"])
        total_archive_rows_mean += float(group_metrics["archive_rows_mean"]) * float(group_count)
        total_candidate_rows_mean += float(group_metrics["candidate_rows_mean"]) * float(group_count)
        max_archive_rows = max(int(max_archive_rows), int(group_metrics["archive_rows_max"]))
        max_candidate_rows = max(int(max_candidate_rows), int(group_metrics["candidate_rows_max"]))

        scaled_loss = group_loss * (float(group_count) / float(len(objective_counts)))
        weighted_loss = scaled_loss if weighted_loss is None else (weighted_loss + scaled_loss)

    if weighted_loss is None or total_count <= 0:
        raise ValueError("Failed to build objective-shape groups for DDQN loss.")

    # Combine bucket variances within each objective group before averaging groups.
    # Averaging bucket standard deviations would underreport variation across buckets.
    total_q_std, total_td_error_std = 0.0, 0.0
    for entries in objective_metrics.values():
        count = sum(size for size, _ in entries)
        for mean_key, std_key in (("q_mean", "q_std"), ("td_error_mean", "td_error_std")):
            mean = sum(size * stats[mean_key] for size, stats in entries) / count
            variance = sum(size * (stats[std_key] ** 2 + (stats[mean_key] - mean) ** 2)
                           for size, stats in entries) / count
            std_sum = variance.clamp_min(0.0).sqrt() * count
            if std_key == "q_std":
                total_q_std = total_q_std + std_sum
            else:
                total_td_error_std = total_td_error_std + std_sum
    statistics = torch.stack([torch.as_tensor(value, device=cfg.device) / total_count for value in (
        total_q_mean, total_q_std, total_target_mean, total_td_error_mean, total_td_error_std, total_r_mean,
    )]).detach().cpu().tolist()
    metrics = {
        "q_mean": statistics[0],
        "q_std": statistics[1],
        "target_mean": statistics[2],
        "td_error_mean": statistics[3],
        "td_error_std": statistics[4],
        "reward_mean": statistics[5],
        "batch_to_device_sec": total_batch_to_device_sec,
        "batch_cpu_mb": total_batch_cpu_mb,
        "batch_gpu_mb": total_batch_gpu_mb,
        "archive_rows_mean": total_archive_rows_mean / total_count,
        "candidate_rows_mean": total_candidate_rows_mean / total_count,
        "archive_rows_max": int(max_archive_rows),
        "candidate_rows_max": int(max_candidate_rows),
        "shape_group": len(group_sizes),
        "group_sizes": group_sizes,
        "group_objectives": group_objectives,
        "shape_group_detail": {
            int(n_obj): sum(sz for obj, sz in zip(group_objectives, group_sizes) if obj == n_obj)
            for n_obj in set(group_objectives)
        },
    }
    return weighted_loss, metrics


def build_training_env_specs(problem_name, dim=None):
    heldout = str(problem_name).upper()
    if heldout not in {"MW", "DAS"}:
        raise ValueError("Training --problem must be MW or DAS.")
    benchmarks = DAS_PROBLEMS if heldout == "MW" else MW_PROBLEMS
    train_dim = DEFAULT_TRAIN_DIM if dim is None else int(dim)
    if train_dim < 3:
        raise ValueError("Training requires at least 3 decision variables.")
    return [{"problem_name": name, "dim": train_dim} for name in benchmarks]


def env_key(problem_name, dim):
    return f"{str(problem_name).upper()}-{int(dim)}D"


def effective_surrogate_label(cfg_like) -> str:
    return "gp"


class DiscSAEAEnv:
    def __init__(self, problem_name, dim, seed, cfg_dict, init_policy=None):
        self.problem_name = str(problem_name)
        self.dim = int(dim)
        self.seed = int(seed)
        self.cfg = dict(cfg_dict)
        self.problem = make_problem(self.problem_name, dim=self.dim)
        self.lower_bound = np.full(self.dim, float(self.problem.lower), dtype=np.float32)
        self.upper_bound = np.full(self.dim, float(self.problem.upper), dtype=np.float32)
        self.max_steps = max(1, int(self.cfg["max_fe"]) - int(self.cfg["init_size"]))
        self.eval_batch_size = max(1, int(self.cfg.get("eval_batch_size", TrainConfig.eval_batch_size)))
        self._pool_eval_count = 0
        self.t = 0
        self.archive_x = None
        self.archive_y = None
        self.archive_y_history = None
        self.archive_sigma_history = None
        self.offspring_x = None
        self.offspring_y = None
        self.offspring_sigma = None
        self.offspring_info = {}
        self.ref_point = None
        self.nsga2_problem = None
        self.init_hv = None
        self.surrogate = None
        self._surrogate_dirty = False
        self.init_policy = init_policy

    def _progress(self):
        max_fe = int(self.cfg["max_fe"])
        if self.init_policy is not None:
            return (int(self.cfg["init_size"]) + self.t) / max_fe
        current_fe = min(int(self.cfg["init_size"]) + int(self.t), max_fe - 1)
        return float(current_fe) / float(max_fe)

    def _surrogate_cfg(self):
        cfg_local = dict(self.cfg)
        cfg_local["seed"] = int(self.seed) + int(self.t)
        cfg_local["problem_name"] = str(self.problem_name)
        return cfg_local

    def _fit_surrogate(self):
        self.surrogate = build_surrogate_from_cfg(
            self._surrogate_cfg(),
            archive_x=self.archive_x,
            archive_y=self.archive_y,
        )
        self._surrogate_dirty = False
        return self.surrogate

    def _ensure_surrogate_ready(self):
        if self.surrogate is None or bool(self._surrogate_dirty):
            self._fit_surrogate()
        return self.surrogate

    def _refresh_offspring(self):
        seed_x, region = None, None
        if self.init_policy is not None:
            kind = self.cfg.get("parent_kind", "grade")
            self.seed_count = (min(int(self.cfg.get("num_seeds",40)),len(self.archive_x),int(self.cfg.get("offspring_size",40)))
                               if kind == "grade" else int(self.cfg.get("offspring_size",40)))
            state_before = self._archive_policy_state()
            with torch.no_grad():
                selection = self.init_policy.choose_parents(
                    tensor_policy_state(state_before,self.cfg.get("rollout_device","cpu")),
                    decode=self.cfg.get("parent_decode", "sample"))
            self.parent_indices = selection.indices[0].detach().cpu().numpy().copy()
            self.init_decisions.append((self.t, ParentDecision(state_before, selection.action.detached_row(),
                self.parent_indices.copy(), float(selection.log_prob[0]))))
            self.seed_count = len(self.parent_indices)
            seed_x = self.archive_x[self.parent_indices]
            region = selection.region[0] if selection.region is not None else None
            diagnostics = dict(selection.diagnostics[0], parent_logp=float(selection.log_prob[0]),
                               parent_entropy=float(selection.entropy[0]), step=self.t)
        constraint_surrogate = None
        solver_name = normalize_solver_name(self.cfg.get("solver", DEFAULT_POOL_SOLVER))
        if self.archive_g.shape[1] and (self.init_policy is not None or solver_name in {"nsga2", "nsga3"}):
            constraint_surrogate = build_surrogate_from_cfg(self._surrogate_cfg(), self.archive_x, self.archive_g)
        surrogate, offspring_x, offspring_y, offspring_sigma, offspring_info = generate_offspring_pool(
            self._surrogate_cfg(),
            archive_x=self.archive_x,
            archive_y=self.archive_y,
            nsga2_problem=self.nsga2_problem,
            seed=int(self.seed) + int(self.t),
            seed_x=seed_x,
            constraint_surrogate=constraint_surrogate, region=region,
        )
        if self.init_policy is not None:
            diagnostics.update({k:v for k,v in offspring_info.items() if k != "constraint_mean"})
            self.parent_diagnostics.append(diagnostics)
        self.surrogate = surrogate
        self.offspring_x = np.asarray(offspring_x, dtype=np.float32)
        self.offspring_y = np.asarray(offspring_y, dtype=np.float32)
        self.offspring_sigma = np.asarray(offspring_sigma, dtype=np.float32)
        constraint_mean = offspring_info.pop("constraint_mean", None)
        self.offspring_info = dict(offspring_info)
        if self.init_policy is not None:
            if constraint_surrogate is None:
                self.g_sur_mean = np.empty((len(self.offspring_x), 0), dtype=np.float32)
                self.g_sur_std = self.g_sur_mean.copy()
            else:
                if constraint_mean is not None:
                    self.g_sur_mean = constraint_mean
                    self.g_sur_std = constraint_surrogate.predict_std(self.offspring_x)
                else:
                    self.g_sur_mean, self.g_sur_std = constraint_surrogate.predict_mean_std(self.offspring_x)
            self.cycle_selected_indices = []
            self.cycle_length = min(self.eval_batch_size, self.max_steps - self.t, len(self.offspring_x))
        self._pool_eval_count = 0

    def _remove_offspring_candidate(self, selected_idx: int) -> None:
        n_candidates = int(np.asarray(self.offspring_x).shape[0])
        if self.init_policy is not None:
            self.g_sur_mean = np.delete(self.g_sur_mean, selected_idx, axis=0)
            self.g_sur_std = np.delete(self.g_sur_std, selected_idx, axis=0)
        if n_candidates <= 1:
            self.offspring_x = np.empty((0, self.dim), dtype=np.float32)
            n_obj = int(np.asarray(self.archive_y).shape[1])
            self.offspring_y = np.empty((0, n_obj), dtype=np.float32)
            self.offspring_sigma = np.empty((0, n_obj), dtype=np.float32)
            return
        keep_mask = np.ones(n_candidates, dtype=bool)
        keep_mask[int(selected_idx)] = False
        self.offspring_x = np.asarray(self.offspring_x, dtype=np.float32)[keep_mask]
        self.offspring_y = np.asarray(self.offspring_y, dtype=np.float32)[keep_mask]
        self.offspring_sigma = np.asarray(self.offspring_sigma, dtype=np.float32)[keep_mask]

    def _archive_policy_state(self):
        return {
            "x_true": self.archive_x.copy(),
            "y_true": self.archive_y.copy(),
            "g_true": self.archive_g.copy(),
            "constraint_scale": self.constraint_scale.copy(),
            "seed_count": self.seed_count,
            "progress": np.array([self._progress()], dtype=np.float32),
            "lower_bound": self.lower_bound.copy(),
            "upper_bound": self.upper_bound.copy(),
        }

    def _build_state(self):
        prediction_history = (
            (self.archive_y_history.copy(), self.archive_sigma_history.copy())
            if self.init_policy is None else (np.empty(0, dtype=np.float32),) * 2
        )
        state = {
            "x_true": self.archive_x.copy(),
            "y_true": self.archive_y.copy(),
            "g_true": self.archive_g.copy(),
            "constraint_scale": self.constraint_scale.copy(),
            "y_true_history": prediction_history[0],
            "sigma_true_history": prediction_history[1],
            "x_sur": np.asarray(self.offspring_x, dtype=np.float32).copy(),
            "y_sur": np.asarray(self.offspring_y, dtype=np.float32).copy(),
            "sigma_sur": np.asarray(self.offspring_sigma, dtype=np.float32).copy(),
            "progress": np.array([self._progress()], dtype=np.float32),
            "lower_bound": self.lower_bound.copy(),
            "upper_bound": self.upper_bound.copy(),
            "offspring_info": dict(self.offspring_info),
        }
        if self.init_policy is not None:
            state.update(
                seed_count=self.seed_count, g_sur_mean=self.g_sur_mean.copy(), g_sur_std=self.g_sur_std.copy(),
                parent_indices=self.parent_indices,
                selected_indices=np.asarray(self.cycle_selected_indices, dtype=np.int64),
                cycle_step=len(self.cycle_selected_indices), cycle_length=self.cycle_length,
            )
        return state

    def reset(self):
        self.t = 0
        self.archive_x = latin_hypercube_sample(
            n_samples=int(self.cfg["init_size"]),
            dim=self.dim,
            lower=self.problem.lower,
            upper=self.problem.upper,
            seed=self.seed,
        )
        self.archive_y, self.archive_g = evaluate_objectives_and_constraints(self.problem, self.archive_x)
        self.constraint_scale = initial_constraint_scale(self.archive_g)
        if self.init_policy is None:
            history_steps = int(self.cfg.get("prediction_history_steps", 40))
            self.archive_y_history = np.repeat(self.archive_y[:, None, :], history_steps, axis=1)
            self.archive_sigma_history = np.zeros_like(self.archive_y_history)
        else:
            self.init_decisions = []
            self.parent_diagnostics = []
        self.ref_point = get_reference_point(self.archive_y)
        self.init_hv = self.current_hv()
        self.reward_reference_y = reference_front(self.problem_name, self.dim)
        self.reward_objective_offset = self.archive_y.min(axis=0).astype(np.float64)
        self.reward_objective_scale = np.maximum(np.ptp(self.archive_y.astype(np.float64), axis=0), 1e-8)
        self.nsga2_problem = make_nsga2_problem_adapter(self.problem, int(self.archive_y.shape[1]))
        self._refresh_offspring()
        return self._build_state()

    def step(self, action_idx, state):
        del state
        chosen_idx = int(np.clip(int(action_idx), 0, int(self.offspring_x.shape[0]) - 1))
        chosen_x = self.offspring_x[chosen_idx : chosen_idx + 1]
        chosen_pred = np.asarray(self.offspring_y[chosen_idx : chosen_idx + 1], dtype=np.float32)
        chosen_sigma = np.asarray(self.offspring_sigma[chosen_idx : chosen_idx + 1], dtype=np.float32)
        chosen_y, chosen_g = evaluate_objectives_and_constraints(self.problem, chosen_x)
        reward, reward_parts = compute_env_reward(
            previous_archive_x=self.archive_x,
            previous_archive_y=self.archive_y,
            selected_x=chosen_x,
            selected_y=chosen_y,
            selected_g=chosen_g,
            constraint_scale=self.constraint_scale,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            reference_y=self.reward_reference_y,
            objective_offset=self.reward_objective_offset,
            objective_scale=self.reward_objective_scale,
            return_components=True,
        )
        self.last_reward_components = reward_parts
        self.archive_g = np.vstack((self.archive_g, chosen_g))
        if self.init_policy is None:
            history_steps = self.archive_y_history.shape[1]
            new_y_history = np.repeat(chosen_pred[:, None, :], history_steps, axis=1).astype(np.float32)
            new_sigma_history = np.repeat(chosen_sigma[:, None, :], history_steps, axis=1).astype(np.float32)
            eval_step = min(self.t, history_steps - 1)
            new_y_history[:, eval_step:, :] = chosen_y[:, None, :]
            new_sigma_history[:, eval_step:, :] = 0.0
            self.archive_y_history = np.vstack((self.archive_y_history, new_y_history))
            self.archive_sigma_history = np.vstack((self.archive_sigma_history, new_sigma_history))

        self.archive_x = np.vstack([self.archive_x, chosen_x]).astype(np.float32)
        self.archive_y = np.vstack([self.archive_y, chosen_y]).astype(np.float32)
        if self.init_policy is not None:
            self.cycle_selected_indices.append(len(self.archive_x) - 1)

        self.t += 1
        done = self.t >= self.max_steps
        self._surrogate_dirty = bool(not done)
        if done and self.init_policy is not None:
            self.offspring_x = self.offspring_x[:0]
            self.offspring_y = self.offspring_y[:0]
            self.offspring_sigma = self.offspring_sigma[:0]
            self.g_sur_mean = self.g_sur_mean[:0]
            self.g_sur_std = self.g_sur_std[:0]
        if not done:
            self._pool_eval_count += 1
            should_refresh = (
                int(self._pool_eval_count) >= int(self.eval_batch_size)
                or int(np.asarray(self.offspring_x).shape[0]) <= 1
            )
            if should_refresh:
                self._refresh_offspring()
            else:
                self._remove_offspring_candidate(chosen_idx)
        return self._build_state(), float(reward), bool(done)

    def current_hv(self):
        return hypervolume(self.archive_y[feasible_mask(self.archive_g)], self.ref_point)


def _transition_from_states(state, action, reward, next_state, done):
    transition = (
        state["x_true"],
        state["y_true"],
        state["y_true_history"],
        state["sigma_true_history"],
        state["x_sur"],
        state["y_sur"],
        state["sigma_sur"],
        float(state["progress"][0]),
        state["lower_bound"],
        state["upper_bound"],
        int(action),
        float(reward),
        next_state["x_true"],
        next_state["y_true"],
        next_state["y_true_history"],
        next_state["sigma_true_history"],
        next_state["x_sur"],
        next_state["y_sur"],
        next_state["sigma_sur"],
        float(next_state["progress"][0]),
        float(done),
    )
    if "g_sur_mean" in state:
        keys = ("g_true", "g_sur_mean", "g_sur_std", "constraint_scale", "seed_count")
        transition += ({key: state[key] for key in keys}, {key: next_state[key] for key in keys})
    return transition


def _rollout_storage_metrics(transitions):
    transition_sizes = [int(_estimate_transition_nbytes(item)) for item in transitions]
    archive_rows = [int(np.asarray(item[0]).shape[0]) for item in transitions]
    candidate_rows = [int(np.asarray(item[4]).shape[0]) for item in transitions]
    return {
        "archive_rows_mean": float(np.mean(archive_rows)) if archive_rows else 0.0,
        "archive_rows_max": int(max(archive_rows)) if archive_rows else 0,
        "candidate_rows_mean": float(np.mean(candidate_rows)) if candidate_rows else 0.0,
        "candidate_rows_max": int(max(candidate_rows)) if candidate_rows else 0,
        "transition_bytes_total": int(sum(transition_sizes)),
        "transition_bytes_mean": float(np.mean(transition_sizes)) if transition_sizes else 0.0,
        "transition_bytes_max": int(max(transition_sizes)) if transition_sizes else 0,
    }


def _rollout_episode_impl(state_dict_cpu, cfg_dict, problem_name, dim, seed, epsilon):
    task_started_at = time.perf_counter()
    worker_pid = os.getpid()
    device = str(cfg_dict.get("rollout_device", "cpu"))
    seed_everything(int(seed), include_cuda=str(device).startswith("cuda"))
    agent_name = str(cfg_dict.get("agent_name", "codein")).strip().lower()
    agent_cls = resolve_agent_cls(agent_name)
    agent_init_kwargs = build_agent_init_kwargs(cfg_dict, epsilon=epsilon)
    agent = agent_cls(**agent_init_kwargs)
    agent = agent.to(device)

    if isinstance(agent, CodeIn):
        agent.load_checkpoint_state_dict(state_dict_cpu)
    else:
        agent.load_state_dict(state_dict_cpu)
    agent.eval()
    codein = isinstance(agent, CodeIn)

    env = DiscSAEAEnv(
        problem_name=problem_name,
        dim=int(dim),
        seed=int(seed),
        cfg_dict=cfg_dict,
        init_policy=agent if codein else None,
    )
    state = env.reset()
    total_reward = 0.0
    reward_components = []
    init_hv = float(env.init_hv)
    transitions = []
    offspring_samples = []
    disc_steps = 0

    done = False
    while not done:
        if codein:
            # Share the same archive arrays already retained by the replay transition.
            offspring_samples.append((
                {key: state[key] for key in ARCHIVE_INPUTS},
                state["parent_indices"], state["selected_indices"],
                state["cycle_step"], state["cycle_length"],
            ))
        with torch.no_grad():
            if codein:
                out = agent(**tensor_policy_state(state, device, include_offspring=True))
                action = int(agent.choose_candidate(
                    out, sample=cfg_dict.get("policy_mode", TrainConfig.policy_mode) == "softmax_sample",
                    temperature=float(cfg_dict.get("temperature", TrainConfig.temperature))
                ).item())
            else:
                out = agent(
                    x_true=to_tensor(state["x_true"][None, ...], device),
                    y_true=to_tensor(state["y_true"][None, ...], device),
                    x_sur=to_tensor(state["x_sur"][None, ...], device),
                    y_sur=to_tensor(state["y_sur"][None, ...], device),
                    sigma_sur=to_tensor(state["sigma_sur"][None, ...], device),
                    progress=to_tensor(state["progress"].reshape(1, 1), device),
                    lower_bound=to_tensor(state["lower_bound"][None, ...], device),
                    upper_bound=to_tensor(state["upper_bound"][None, ...], device),
                    decode_type=str(cfg_dict.get("policy_mode", "epsilon_greedy")),
                    epsilon=epsilon,
                    **prediction_history_kwargs(
                        agent,
                        to_tensor(state["y_true_history"][None, ...], device),
                        to_tensor(state["sigma_true_history"][None, ...], device),
                    ),
                )
                action = select_action_from_output(out)
        disc_steps += 1
        next_state, reward, done = env.step(action, state)
        reward_components.append(env.last_reward_components.copy())

        transition = _transition_from_states(state, action, reward, next_state, done)
        transitions.append(transition)

        total_reward += reward
        state = next_state

    init_rollout = []
    offspring_rollout = []
    if codein:
        offspring_rollout = finish_offspring_critic_samples(
            offspring_samples, [transition[11] for transition in transitions],
            cfg_dict.get("gamma", TrainConfig.gamma),
        )
        returns = [0.0] * len(transitions)
        discounted = 0.0
        for i in range(len(transitions) - 1, -1, -1):
            discounted = transitions[i][11] + float(cfg_dict.get("gamma", TrainConfig.gamma)) * discounted
            returns[i] = discounted
        init_rollout = [
            ParentDecision(decision.state_before, decision.action, decision.parent_indices, decision.old_log_prob, returns[step])
            for step, decision in env.init_decisions
        ]
    elif bool(cfg_dict.get("reward_norm", False)):
        transitions = _normalize_episode_transition_rewards(transitions)

    feasible_y = env.archive_y[feasible_mask(env.archive_g)]
    final_igd = None
    if len(feasible_y):
        final_igd = float(cKDTree(feasible_y).query(reference_front(problem_name, dim))[0].mean())
    task_finished_at = time.perf_counter()
    return {
        "transitions": transitions,
        "init_rollout": init_rollout,
        "parent_diagnostics": env.parent_diagnostics if codein else [],
        "offspring_rollout": offspring_rollout,
        "episode_reward": float(total_reward),
        "episode_steps": int(len(transitions)),
        "reward_igd": float(np.mean([part["reward_igd"] for part in reward_components])),
        "reward_explore": float(np.mean([part["reward_explore"] for part in reward_components])),
        "reward_components": reward_components,
        "logging_reward": float(total_reward),
        "logging_steps": int(len(transitions)),
        "env_key": env_key(problem_name, dim),
        "init_hv": init_hv,
        "final_hv": float(env.current_hv()),
        "final_igd": final_igd,
        **_rollout_storage_metrics(transitions),
        "worker_pid": int(worker_pid),
        "disc_steps": int(disc_steps),
        "task_started_at": float(task_started_at),
        "task_finished_at": float(task_finished_at),
        "task_duration_sec": float(task_finished_at - task_started_at),
    }


def rollout_episode_task_local(state_dict_cpu, cfg_dict, problem_name, dim, seed, epsilon):
    return _rollout_episode_impl(
        state_dict_cpu=state_dict_cpu,
        cfg_dict=cfg_dict,
        problem_name=problem_name,
        dim=dim,
        seed=seed,
        epsilon=epsilon,
    )


def summarize_parallel_rollout(results):
    if not results:
        return None
    started = np.asarray([float(r["task_started_at"]) for r in results], dtype=np.float64)
    finished = np.asarray([float(r["task_finished_at"]) for r in results], dtype=np.float64)
    durations = np.asarray([float(r["task_duration_sec"]) for r in results], dtype=np.float64)
    pids = [int(r["worker_pid"]) for r in results]
    disc_steps = int(sum(int(r.get("disc_steps", 0)) for r in results))
    overlap_wall_sec = float(max(finished.max() - started.min(), 0.0))
    sum_task_sec = float(durations.sum())
    parallelism = float(sum_task_sec / max(overlap_wall_sec, 1e-12))
    return {
        "tasks": int(len(results)),
        "unique_pids": int(len(set(pids))),
        "pid_list": sorted(set(pids)),
        "disc_steps": disc_steps,
        "overlap_wall_sec": overlap_wall_sec,
        "sum_task_sec": sum_task_sec,
        "mean_task_sec": float(durations.mean()),
        "min_task_sec": float(durations.min()),
        "max_task_sec": float(durations.max()),
        "parallelism_est": parallelism,
    }


def _prepare_training_run_layout(log_dir: str, log_filename: str) -> tuple[str, str]:
    os.makedirs(log_dir, exist_ok=True)

    run_stem = os.path.splitext(log_filename)[0]
    run_dir = os.path.join(log_dir, run_stem)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir, os.path.join(run_dir, log_filename)


def save_training_checkpoint(
    agent,
    cfg,
    problem_name,
    epoch,
    mean_reward,
    best_reward,
    best_state_dict=None,
):
    os.makedirs(cfg.weight_dir, exist_ok=True)
    reward_tag = f"reward_{normalize_reward(cfg.reward)}"
    hidden_tag = f"h{int(cfg.hidden_dim)}"
    problem_tag = str(problem_name).lower()
    agent_tag = str(getattr(cfg, "agent_log_key", cfg.agent_name)).lower()
    file_prefix = f"{agent_tag}_problem_{problem_tag}_{reward_tag}_{hidden_tag}_p{cfg.parent_kind}"

    if mean_reward > best_reward:
        best_path = os.path.join(cfg.weight_dir, f"{file_prefix}_best_reward.pth")
        state_dict_to_save = best_state_dict if best_state_dict is not None else agent.state_dict()
        torch.save(
            {
                "epoch": int(epoch),
                "problem_name": str(problem_name),
                "reward": normalize_reward(cfg.reward),
                "mean_reward": float(mean_reward),
                "state_dict": state_dict_to_save,
                "config": cfg.__dict__.copy(),
                "offspring_value_coef": cfg.offspring_value_coef,
                "reward_beta": EXPLORATION_BETA,
                "reward_igd_weight": IGD_REWARD_WEIGHT,
            },
            best_path,
        )
        best_reward = float(mean_reward)

    epoch_path = os.path.join(cfg.weight_dir, f"{file_prefix}_epoch_{int(epoch)}.pth")
    torch.save(
        {
            "epoch": int(epoch),
            "problem_name": str(problem_name),
            "reward": normalize_reward(cfg.reward),
            "mean_reward": float(mean_reward),
            "state_dict": agent.state_dict(),
            "config": cfg.__dict__.copy(),
            "offspring_value_coef": cfg.offspring_value_coef,
            "reward_beta": EXPLORATION_BETA,
            "reward_igd_weight": IGD_REWARD_WEIGHT,
        },
        epoch_path,
    )

    return best_reward


def _normalize_episode_transition_rewards(transitions):
    if len(transitions) == 0:
        return transitions

    reward_idx = 11
    rewards = np.asarray([float(transition[reward_idx]) for transition in transitions], dtype=np.float32)
    reward_mean = float(np.mean(rewards))
    reward_std = float(np.std(rewards))
    denom = reward_std if reward_std > 1e-8 else 1.0
    normalized_rewards = (rewards - reward_mean) / denom

    normalized_transitions = []
    for idx, transition in enumerate(transitions):
        transition_list = list(transition)
        transition_list[reward_idx] = float(normalized_rewards[idx])
        normalized_transitions.append(tuple(transition_list))
    return normalized_transitions


def train_codein(
    problem_name="MW",
    dim=None,
    seed=0,
    epoch=None,
    gamma=None,
    reward=DEFAULT_REWARD,
    reward_norm=False,
    surrogate_model="gp",
    solver=DEFAULT_POOL_SOLVER,
    num_workers=None,
    eval_batch_size=TrainConfig.eval_batch_size,
    updates_per_epoch=None,
    hidden_dim=None,
    device=None,
    rollout_device="cpu",
    surrogate_device="cpu",
    use_ray=False,
    agent_name="codein",
    cuda_cleanup_before_update=None,
    cuda_cleanup_after_update=None,
    num_seeds=None,
    temperature=TrainConfig.temperature,
    value_coef=TrainConfig.value_coef,
    q_coef=TrainConfig.q_coef,
    init_fe=None,
    max_fe=None,
    offspring_value_coef=TrainConfig.offspring_value_coef,
    aux_batch_size=TrainConfig.aux_batch_size,
    archive_bucket_size=TrainConfig.archive_bucket_size,
    policy_mode=TrainConfig.policy_mode,
    parent_kind=None, parent_radii=None, parent_min=None, parent_decode=None, offspring_size=None,
):
    cfg = TrainConfig()
    cfg.aux_batch_size = int(aux_batch_size)
    cfg.archive_bucket_size = int(archive_bucket_size)
    if cfg.aux_batch_size < 1 or cfg.archive_bucket_size < 1:
        raise ValueError("aux_batch_size and archive_bucket_size must be positive.")
    if init_fe is not None:
        cfg.init_size = int(init_fe)
    if max_fe is not None:
        cfg.max_fe = int(max_fe)
    if cfg.init_size < 2 or cfg.max_fe <= cfg.init_size:
        raise ValueError("Evaluation budget requires 2 <= init_fe < max_fe.")
    cfg.seed = int(seed)
    if epoch is not None:
        cfg.train_iters = int(epoch)
    if gamma is not None:
        cfg.gamma = float(gamma)
    cfg.reward = normalize_reward(reward)
    cfg.reward_norm = bool(reward_norm)
    cfg.surrogate_model = str(surrogate_model).lower()
    cfg.solver = normalize_solver_name(solver)
    default_cleanup = True
    cfg.cuda_cleanup_before_update = (
        bool(default_cleanup)
        if cuda_cleanup_before_update is None
        else bool(cuda_cleanup_before_update)
    )
    cfg.cuda_cleanup_after_update = (
        bool(default_cleanup)
        if cuda_cleanup_after_update is None
        else bool(cuda_cleanup_after_update)
    )
    cfg.heldout_problem = str(problem_name).upper()
    cfg.eval_batch_size = int(eval_batch_size)
    if updates_per_epoch is not None:
        cfg.updates_per_epoch = int(updates_per_epoch)
    if hidden_dim is not None:
        cfg.hidden_dim = int(hidden_dim)
    if device is not None:
        cfg.device = str(device)
    cfg.rollout_device = str(rollout_device)
    cfg.surrogate_device = str(surrogate_device)
    cfg.agent_name = str(agent_name).lower()
    cfg.__dict__.update(resolve_parent_config(dict(parent_kind=parent_kind, parent_radii=parent_radii,
        parent_min=parent_min, parent_decode=parent_decode, num_seeds=num_seeds,
        offspring_size=offspring_size, solver=cfg.solver), training=True))
    cfg.temperature = float(temperature)
    cfg.value_coef, cfg.q_coef = float(value_coef), float(q_coef)
    cfg.offspring_value_coef = float(offspring_value_coef)
    codein = cfg.agent_name == "codein"
    if codein:
        cfg.policy_mode = str(policy_mode).strip().lower()
        if cfg.policy_mode not in {"softmax_sample", "q_greedy"}:
            raise ValueError("policy_mode must be softmax_sample or q_greedy.")
        cfg.reward_norm = False
        if not math.isfinite(cfg.temperature) or cfg.temperature <= 0:
            raise ValueError("num_seeds must be positive and temperature must be finite and positive.")
        if any(not math.isfinite(coef) or coef < 0 for coef in (cfg.value_coef, cfg.q_coef, cfg.offspring_value_coef)):
            raise ValueError("value_coef, q_coef and offspring_value_coef must be finite and nonnegative.")
        if cfg.updates_per_epoch < 1:
            raise ValueError("CodeIn requires at least one update per rollout epoch.")
    if num_workers is not None:
        cfg.num_workers = int(num_workers)
    if cfg.surrogate_model != "gp":
        raise ValueError(f"Unsupported surrogate_model: {cfg.surrogate_model}. Expected 'gp'.")
    if cfg.solver not in POOL_SOLVERS:
        raise ValueError(f"Unsupported trainer solver: {cfg.solver}. Expected one of {POOL_SOLVERS}.")
    env_specs = build_training_env_specs(cfg.heldout_problem, dim)
    if int(cfg.num_workers) <= 0:
        raise ValueError(f"num_workers must be positive, got {cfg.num_workers}.")
    if int(cfg.train_iters) <= 0:
        raise ValueError(f"epoch must be positive, got {cfg.train_iters}.")
    if int(cfg.eval_batch_size) <= 0:
        raise ValueError(f"batch must be positive, got {cfg.eval_batch_size}.")
    actual_num_workers = min(int(cfg.num_workers), len(env_specs))
    seed_everything(cfg.seed, include_cuda=True)
    cfg_dict = cfg.__dict__.copy()
    os.makedirs("training_logs", exist_ok=True)
    cfg.agent_log_key = str(cfg.agent_name)
    log_dir = os.path.join("training_logs", cfg.agent_log_key)
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_prefix = f"{cfg.agent_log_key}_train_p{cfg.parent_kind}"
    agent_cls = resolve_agent_cls(cfg.agent_name)
    agent = agent_cls(**build_agent_init_kwargs(cfg, epsilon=cfg.epsilon_start)).to(cfg.device)

    target_agent = copy.deepcopy(agent).to(cfg.device)
    if codein:
        # The auxiliary critic has Monte Carlo targets and no target-network copy.
        del target_agent.offspring_critic
    target_agent.eval()

    optimizer = optim.Adam(agent.parameters(), lr=cfg.lr)
    best_reward = -float("inf")
    log_path = os.path.join(
        log_dir,
        f"{log_prefix}_{cfg.heldout_problem.lower()}_set1_{ts}.txt",
    )
    run_dir, log_path = _prepare_training_run_layout(log_dir, os.path.basename(log_path))
    cfg.weight_dir = run_dir
    os.makedirs(cfg.weight_dir, exist_ok=True)
    log_fp = open(log_path, "w", encoding="utf-8", buffering=1)

    def _write_log_file_line(msg: str) -> None:
        log_fp.write(str(msg) + "\n")

    def log(msg):
        print(msg)
        _write_log_file_line(str(msg))

    executor = None
    ray_rollout_remote = None
    ray_mod = None
    if bool(use_ray):
        try:
            import ray as ray_mod  # type: ignore
        except Exception as exc:
            raise ImportError("Ray backend is unavailable.") from exc
        if not ray_mod.is_initialized():
            ray_mod.init(num_cpus=actual_num_workers, ignore_reinit_error=True)
        ray_rollout_remote = ray_mod.remote(num_cpus=1)(rollout_episode_task_local)

    logged_epoch_target = int(cfg.train_iters)

    config_parts = [
        f"parent={cfg.parent_kind}", f"parent_decode={cfg.parent_decode}",
        f"radii={cfg.parent_radii}", f"pmin={cfg.parent_min}", "region_scope=warmstart",
        f"seed={cfg.seed}",
        f"heldout={cfg.heldout_problem}",
        "training_set=1",
        f"envs={len(env_specs)}",
        f"workers={actual_num_workers}",
        f"init_fe={cfg.init_size}",
        f"max_fe={cfg.max_fe}",
        f"reward={cfg.reward}",
        f"reward_beta={EXPLORATION_BETA:g}",
        f"reward_igd_weight={IGD_REWARD_WEIGHT:g}",
        f"reward_norm={int(bool(cfg.reward_norm))}",
        f"agent={cfg.agent_name}",
        f"policy={cfg.policy_mode}",
        f"solver={cfg.solver}",
        f"surrogate={effective_surrogate_label(cfg)}",
        f"hidden_dim={cfg.hidden_dim}",
        f"n_heads={cfg.n_heads}",
        f"ff_dim={cfg.ff_dim}",
        f"dropout={cfg.dropout:g}",
        f"sampling_backend={'ray' if use_ray else 'process_pool'}",
        f"epochs={logged_epoch_target}",
        f"epochs_to_run={cfg.train_iters}",
        f"saea_steps={cfg.saea_steps}",
        f"offspring_size={cfg.offspring_size}",
        f"eval_batch_size={cfg.eval_batch_size}",
        f"updates_per_epoch={cfg.updates_per_epoch}",
        f"train_device={cfg.device}",
        f"rollout_device={cfg.rollout_device}",
        f"surrogate_device={cfg.surrogate_device}",
        "optimizer=Adam",
        f"lr={cfg.lr:g}",
        f"batch_size={cfg.batch_size}",
        f"aux_batch_size={cfg.aux_batch_size}",
        f"archive_bucket_size={cfg.archive_bucket_size}",
        f"replay_size={cfg.replay_size}",
        "replay_reset=each_epoch",
        f"gamma={cfg.gamma:.4f}",
        "target_update=soft",
        f"target_soft_tau={cfg.target_soft_tau:.4f}",
        f"log_path={log_path}",
    ]
    if bool(cfg.cuda_cleanup_before_update):
        config_parts.append(f"cuda_cleanup_before_update={int(bool(cfg.cuda_cleanup_before_update))}")
    if bool(cfg.cuda_cleanup_after_update):
        config_parts.append(f"cuda_cleanup_after_update={int(bool(cfg.cuda_cleanup_after_update))}")
    if codein:
        config_parts.extend([
            f"parents={cfg.num_seeds}", f"temperature={cfg.temperature:g}",
            f"value_coef={cfg.value_coef:g}", f"q_coef={cfg.q_coef:g}",
            f"offspring_value_coef={cfg.offspring_value_coef:g}",
        ])
    training_config_message = (
        f"training | heldout = {cfg.heldout_problem} | set = 1 | "
        f"agent = {cfg.agent_name} | solver = {cfg.solver} | surrogate = {effective_surrogate_label(cfg)} | "
        f"epochs = {logged_epoch_target} | workers = {actual_num_workers}"
    )
    if codein:
        training_config_message += f" | offspring_value_coef = {cfg.offspring_value_coef:g}"
    log(training_config_message)
    log("config | " + " | ".join(config_parts))
    try:
        for it in range(cfg.train_iters):
            epoch = int(it) + 1
            epoch_solver = cfg.solver
            epsilon = epsilon_by_iter(it, cfg)
            replay = ReplayBuffer(cfg.replay_size)
            epoch_cfg_dict = cfg_dict.copy()
            epoch_cfg_dict["solver"] = str(epoch_solver)

            exploration = f"temperature = {cfg.temperature:g}" if codein else f"epsilon = {epsilon:.3f}"
            log(
                f"epoch {epoch}/{logged_epoch_target} | start | "
                f"solver = {epoch_solver} | policy = {cfg.policy_mode} | {exploration}"
            )
            state_cpu = clone_state_dict_cpu(agent)
            pre_update_state_dict = copy.deepcopy(agent.state_dict())
            if not bool(use_ray) and executor is None:
                executor = ProcessPoolExecutor(max_workers=actual_num_workers)
            futures = []
            for env_idx, spec in enumerate(env_specs):
                for ep in range(int(cfg.episodes_per_worker)):
                    seed = int(cfg.seed) + 100000 * epoch + 1000 * env_idx + ep
                    if bool(use_ray):
                        futures.append(
                            ray_rollout_remote.remote(
                                state_dict_cpu=state_cpu,
                                cfg_dict=epoch_cfg_dict,
                                problem_name=spec["problem_name"],
                                dim=int(spec["dim"]),
                                seed=int(seed),
                                epsilon=epsilon,
                            )
                        )
                    else:
                        futures.append(
                            executor.submit(
                                rollout_episode_task_local,
                                state_cpu,
                                epoch_cfg_dict,
                                spec["problem_name"],
                                int(spec["dim"]),
                                int(seed),
                                epsilon,
                            )
                        )
            if len(futures) == 0:
                raise ValueError("No rollout tasks were created.")
            if bool(use_ray):
                results = ray_mod.get(futures)
            else:
                results = []
                for future in futures:
                    results.append(future.result())
            parallel_stats = summarize_parallel_rollout(results)
            if parallel_stats is not None:
                log(
                    f"[Epoch {epoch:04d}] interact parallel | "
                    f"tasks={parallel_stats['tasks']} | "
                    f"unique_pids={parallel_stats['unique_pids']} | "
                    f"pid_list={parallel_stats['pid_list']} | "
                    f"overlap_wall_sec={parallel_stats['overlap_wall_sec']:.3f} | "
                    f"sum_task_sec={parallel_stats['sum_task_sec']:.3f} | "
                    f"mean_task_sec={parallel_stats['mean_task_sec']:.3f} | "
                    f"min_task_sec={parallel_stats['min_task_sec']:.3f} | "
                    f"max_task_sec={parallel_stats['max_task_sec']:.3f} | "
                    f"parallelism_est={parallel_stats['parallelism_est']:.2f}"
                )

            per_env_stats = {}
            replay_payload_bytes = 0
            replay_transition_bytes_mean = []
            replay_transition_bytes_max = []
            replay_archive_rows_mean = []
            replay_archive_rows_max = []
            replay_candidate_rows_mean = []
            replay_candidate_rows_max = []
            for result in results:
                replay.extend(result["transitions"])
                replay_payload_bytes += int(result.get("transition_bytes_total", 0))
                replay_transition_bytes_mean.append(float(result.get("transition_bytes_mean", 0.0)))
                replay_transition_bytes_max.append(int(result.get("transition_bytes_max", 0)))
                replay_archive_rows_mean.append(float(result.get("archive_rows_mean", 0.0)))
                replay_archive_rows_max.append(int(result.get("archive_rows_max", 0)))
                replay_candidate_rows_mean.append(float(result.get("candidate_rows_mean", 0.0)))
                replay_candidate_rows_max.append(int(result.get("candidate_rows_max", 0)))
                bucket = per_env_stats.setdefault(
                    result["env_key"],
                    {
                        "rewards": [],
                        "reward_per_fe": [],
                        "reward_igd": [],
                        "reward_explore": [],
                        "init_hv": [],
                        "final_hv": [],
                        "final_igd": [],
                    },
                )
                ep_reward = float(result.get("logging_reward", result["episode_reward"]))
                ep_steps = max(int(result.get("logging_steps", result.get("episode_steps", 0))), 1)
                bucket["reward_igd"].append(result["reward_igd"])
                bucket["reward_explore"].append(result["reward_explore"])
                bucket["rewards"].append(ep_reward)
                bucket["reward_per_fe"].append(ep_reward / float(ep_steps))
                bucket["init_hv"].append(float(result["init_hv"]))
                bucket["final_hv"].append(float(result["final_hv"]))
                if result["final_igd"] is not None:
                    bucket["final_igd"].append(result["final_igd"])
            with open(os.path.join(run_dir,"parent_pools.jsonl"),"a",encoding="utf-8") as fp:
                for result in results:
                    for diagnostic in result.get("parent_diagnostics", []):
                        fp.write(json.dumps(dict(epoch=epoch,env=result["env_key"],**diagnostic))+"\n")
            per_env_summaries = {}
            for key, stats in sorted(per_env_stats.items()):
                if len(stats["rewards"]) == 0:
                    continue
                per_env_summaries[key] = {
                    "reward_igd": float(np.mean(stats["reward_igd"])),
                    "reward_explore": float(np.mean(stats["reward_explore"])),
                    "mean_reward": float(np.mean(stats["rewards"])),
                    "mean_reward_per_fe": float(np.mean(stats["reward_per_fe"])),
                    "init_hv": float(np.mean(stats["init_hv"])),
                    "final_hv": float(np.mean(stats["final_hv"])),
                }
                igd_values = stats["final_igd"]
                igd_text = f"{np.mean(igd_values):.12f}" if igd_values else "NA"
                log(f"epoch {epoch}/{logged_epoch_target} | {key} | final IGD = {igd_text} | valid = {len(igd_values)}/{len(stats['rewards'])}")
            reward_metric_name = "mean reward/FE"
            mean_ep_reward = float(np.mean([
                value["mean_reward_per_fe"] for value in per_env_summaries.values()
            ])) if per_env_summaries else 0.0
            mean_reward_igd = float(np.mean([v["reward_igd"] for v in per_env_summaries.values()]))
            mean_reward_explore = float(np.mean([v["reward_explore"] for v in per_env_summaries.values()]))
            log(f"epoch {epoch}/{logged_epoch_target} | reward_igd = {mean_reward_igd:.8f} | "
                f"reward_explore = {mean_reward_explore:.8f} | reward_beta = {EXPLORATION_BETA:g} | reward_igd_weight = {IGD_REWARD_WEIGHT:g}")
            if bool(getattr(cfg, "cuda_cleanup_before_update", False)):
                _cleanup_cuda_cache(cfg.device, rounds=3, sleep_sec=1.0)
            update_start_time = time.perf_counter()

            if len(replay) < cfg.batch_size and not codein:
                log(
                    f"epoch {epoch}/{logged_epoch_target} | reward/FE = {mean_ep_reward:.4f} | "
                    f"replay = {len(replay)} | update = skipped"
                )
                if mean_ep_reward > best_reward:
                    log(f"new best {reward_metric_name} at epoch {epoch}: {mean_ep_reward:.4f}")
                best_reward = save_training_checkpoint(
                    agent,
                    cfg,
                    cfg.heldout_problem,
                    epoch,
                    mean_ep_reward,
                    best_reward,
                    best_state_dict=pre_update_state_dict,
                )
                continue

            update_metrics_list = []
            total_minibatch_sample_cpu_sec = 0.0
            total_minibatch_to_gpu_sec = 0.0
            # Recompute the sampled grades under the rollout policy before changing any weights.
            if codein:
                agent.eval()
                decisions = [decision for result in results for decision in result["init_rollout"]]
                offspring_samples = [sample for result in results for sample in result["offspring_rollout"]]
            else:
                agent.train()
            for update_idx in range(int(cfg.updates_per_epoch)):
                minibatch_sample_started_at = time.perf_counter()
                batch = replay.sample(min(cfg.batch_size, len(replay)))
                minibatch_sample_cpu_sec = time.perf_counter() - minibatch_sample_started_at
                loss, ddqn_metrics = compute_ddqn_loss(agent, target_agent, batch, cfg)
                total_minibatch_sample_cpu_sec += float(minibatch_sample_cpu_sec)
                total_minibatch_to_gpu_sec += float(ddqn_metrics.get("batch_to_device_sec", 0.0))

                optimizer.zero_grad()
                if codein:
                    (cfg.q_coef * loss).backward()
                    q_gradient = module_gradient_norm(agent)
                    if update_idx == 0:
                        init_loss, value_loss = backward_codein_init(agent, decisions, cfg)
                        offspring_value_loss = backward_offspring_value(agent, offspring_samples, cfg)
                        diagnostics = dict(agent.last_parent_stats,
                            q_grad_norm=q_gradient,
                            parent_head_grad_norm=module_gradient_norm(agent.parent_policy),
                            init_value_head_grad_norm=module_gradient_norm(agent.critic),
                            offspring_value_head_grad_norm=module_gradient_norm(agent.offspring_critic))
                        names = list(diagnostics)
                        values = torch.stack([diagnostics[key] for key in names]).detach().cpu().tolist()
                        log(f"[Epoch {epoch:04d}] parent diagnostics | " + " | ".join(f"{key}={value:.6g}" for key,value in zip(names,values)))
                        total_loss = (init_loss + cfg.value_coef * value_loss + cfg.q_coef * loss.detach().item()
                                      + cfg.offspring_value_coef * offspring_value_loss)
                        log(f"[Epoch {epoch:04d}] losses | decisions={len(decisions)} | "
                            f"parent_loss={init_loss:.6f} | init_value_loss={value_loss:.6f} | "
                            f"offspring_value_loss={offspring_value_loss:.6f} | q_loss={loss.item():.6f} | "
                            f"offspring_critic_samples={len(offspring_samples)} | total_loss={total_loss:.6f}")
                else:
                    loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0))
                optimizer.step()
                soft_update_target_network(target_agent, agent, cfg.target_soft_tau)

                update_metrics = {
                    "td_loss": float(loss.item()),
                    "grad_norm": float(grad_norm),
                    "q_mean": float(ddqn_metrics["q_mean"]),
                    "q_std": float(ddqn_metrics["q_std"]),
                    "target_mean": float(ddqn_metrics["target_mean"]),
                    "td_error_mean": float(ddqn_metrics["td_error_mean"]),
                    "td_error_std": float(ddqn_metrics["td_error_std"]),
                    "reward_mean": float(ddqn_metrics["reward_mean"]),
                    "batch_cpu_mb": float(ddqn_metrics.get("batch_cpu_mb", 0.0)),
                    "batch_gpu_mb": float(ddqn_metrics.get("batch_gpu_mb", 0.0)),
                    "archive_rows_mean": float(ddqn_metrics.get("archive_rows_mean", 0.0)),
                    "candidate_rows_mean": float(ddqn_metrics.get("candidate_rows_mean", 0.0)),
                    "archive_rows_max": int(ddqn_metrics.get("archive_rows_max", 0)),
                    "candidate_rows_max": int(ddqn_metrics.get("candidate_rows_max", 0)),
                    "shape_group": int(ddqn_metrics["shape_group"]),
                    "group_sizes": list(ddqn_metrics["group_sizes"]),
                    "shape_group_detail": dict(ddqn_metrics.get("shape_group_detail", {})),
                }
                update_metrics_list.append(update_metrics)

            update_elapsed = time.perf_counter() - update_start_time

            mean_update_metrics = {}
            for key in [
                "td_loss",
                "grad_norm",
                "q_mean",
                "q_std",
                "target_mean",
                "td_error_mean",
                "td_error_std",
                "reward_mean",
                "batch_cpu_mb",
                "batch_gpu_mb",
                "archive_rows_mean",
                "candidate_rows_mean",
            ]:
                mean_update_metrics[key] = float(np.mean([m[key] for m in update_metrics_list]))
            mean_update_metrics["archive_rows_max"] = int(max(m["archive_rows_max"] for m in update_metrics_list))
            mean_update_metrics["candidate_rows_max"] = int(max(m["candidate_rows_max"] for m in update_metrics_list))
            mean_update_metrics["shape_group"] = int(round(np.mean([m["shape_group"] for m in update_metrics_list])))
            group_keys = sorted(
                {
                    int(obj)
                    for m in update_metrics_list
                    for obj in m.get("shape_group_detail", {}).keys()
                }
            )
            mean_update_metrics["shape_group_summary"] = {
                int(obj): float(np.mean([m.get("shape_group_detail", {}).get(int(obj), 0) for m in update_metrics_list]))
                for obj in group_keys
            }
            if bool(getattr(cfg, "cuda_cleanup_after_update", False)):
                _cleanup_cuda_cache(cfg.device, rounds=3, sleep_sec=1.0)
            log(
                f"epoch {epoch}/{logged_epoch_target} | reward/FE = {mean_ep_reward:.4f} | "
                f"replay = {len(replay)} | "
                f"lr = {optimizer.param_groups[0]['lr']:.2e} | "
                f"loss = {mean_update_metrics['td_loss']:.6f} | update_sec = {update_elapsed:.2f}"
            )

            if mean_ep_reward > best_reward:
                log(f"new best {reward_metric_name} at epoch {epoch}: {mean_ep_reward:.4f}")
            best_reward = save_training_checkpoint(
                agent,
                cfg,
                cfg.heldout_problem,
                epoch,
                mean_ep_reward,
                best_reward,
                best_state_dict=pre_update_state_dict,
            )

    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if bool(use_ray) and ray_mod is not None and ray_mod.is_initialized():
            ray_mod.shutdown()
        log_fp.close()
    return agent


if __name__ == "__main__":
    args = parse_args()
    train_codein(
        problem_name=args.problem,
        dim=args.dim,
        seed=int(args.seed),
        epoch=args.epoch,
        gamma=args.gamma,
        reward=args.reward,
        reward_norm=bool(args.reward_norm),
        surrogate_model=str(args.surrogate_model),
        solver=str(args.solver),
        num_workers=args.num_workers,
        eval_batch_size=int(args.batch),
        init_fe=args.init_fe,
        max_fe=args.max_fe,
        updates_per_epoch=args.updates_per_epoch,
        hidden_dim=args.hidden_dim,
        device=args.device,
        rollout_device=str(args.rollout_device),
        surrogate_device=str(args.surrogate_device),
        agent_name=str(args.agent_name),
        cuda_cleanup_before_update=args.cuda_cleanup_before_update,
        cuda_cleanup_after_update=args.cuda_cleanup_after_update,
        use_ray=bool(args.ray),
        num_seeds=args.num_seeds,
        parent_kind=args.parent_kind, parent_radii=args.parent_radii, parent_min=args.parent_min,
        parent_decode=args.parent_decode, offspring_size=args.offspring_size,
        temperature=args.temperature,
        policy_mode=args.policy_mode,
        value_coef=args.value_coef,
        q_coef=args.q_coef,
        offspring_value_coef=args.offspring_value_coef,
        aux_batch_size=args.aux_batch_size,
        archive_bucket_size=args.archive_bucket_size,
    )
