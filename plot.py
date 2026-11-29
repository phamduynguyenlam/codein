"""Plot saved optimization results or epoch rewards without rerunning inference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--train", action="store_true", help="Plot HV, IGD and feasible solutions from optimization JSON logs.")
    modes.add_argument("--test", action="store_true", help="Plot undiscounted mean reward/FE by epoch from training text logs.")
    parser.add_argument("--log", nargs="+", type=Path, required=True, help="One or more log files, e.g. one file per seed.")
    parser.add_argument("--output", type=Path, help="Output filename prefix; PDF and PNG are both saved.")
    parser.add_argument("--no_show", action="store_true", help="Save plots without opening a window.")
    return parser.parse_args()


def _name(value):
    return {"codein": "CoDeIn", "disc_af": "DiscAF", "eic_mssaea": "EIC-MSSAEA"}.get(str(value), str(value))


def _load_result(path):
    source = path.with_suffix(".json") if path.suffix.lower() == ".txt" else path
    if not source.is_file():
        raise ValueError(f"{path}: need the companion JSON with metric histories and feasible solutions ({source}).")
    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot read result JSON {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{source}: expected a result JSON object.")
    return source.resolve(), data


def _result_runs(data):
    """Read current multi-seed summaries as well as standalone baseline results."""
    if "runs" in data:
        for entry in data["runs"]:
            seed = entry.get("seed")
            if isinstance(entry.get("primary"), dict):
                yield entry["primary"], seed, data.get("primary_policy", data.get("agent_name", "CoDeIn"))
            for category in ("infill_results", "baseline_results"):
                for name, run in entry.get(category, {}).items():
                    yield run, seed, name
    elif "fe_history" in data:
        yield data, data.get("seed", data.get("config", {}).get("seed")), data.get("method", data.get("policy_name", data.get("agent_name", "CoDeIn")))
    else:
        raise ValueError("JSON has no per-run metric histories.")


def _feasible_points(run, n_obj):
    if "archive_f" in run and "archive_g" in run:
        values = np.asarray(run["archive_f"], dtype=float).reshape(-1, n_obj)
        constraints = np.asarray(run["archive_g"], dtype=float)
        if constraints.size == 0:
            constraints = np.empty((len(values), 0))
        if constraints.ndim != 2 or len(constraints) != len(values):
            raise ValueError("archive_f and archive_g must have matching row counts.")
        return values[(constraints <= 0).all(axis=1) & np.isfinite(values).all(axis=1)]
    if "final_front" in run:
        return np.asarray(run["final_front"], dtype=float).reshape(-1, n_obj)
    raise ValueError("JSON has neither archive_f/archive_g nor a saved feasible final_front.")


def _mean_std(rows):
    values = np.asarray(rows, dtype=float)
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    mean = np.divide(np.where(finite, values, 0).sum(axis=0), count,
                     out=np.full(values.shape[1], np.nan), where=count > 0)
    centered = np.where(finite, values - mean, 0)
    variance = np.divide((centered ** 2).sum(axis=0), count,
                         out=np.full(values.shape[1], np.nan), where=count > 0)
    return mean, np.sqrt(variance), count


def _draw_curve(ax, x, rows, label, color):
    mean, std, count = _mean_std(rows)
    ax.plot(x, mean, label=label, color=color)
    if len(rows) > 1:
        ax.fill_between(x, mean - std, mean + std, where=count > 1, color=color, alpha=0.18)
    return mean, std


def _save_figure(fig, args, tag):
    if args.output:
        # Always append extensions: a prefix may itself contain dots.
        prefix = args.output.with_suffix("") if args.output.suffix.lower() in (".png", ".pdf") else args.output
        prefix = prefix.parent / f"{prefix.name}_{tag}"
        targets = [Path(str(prefix) + ext) for ext in (".png", ".pdf")]
    else:
        stem = args.log[0].stem
        targets = [Path(kind) / tag / f"plot_{stem}.{kind}" for kind in ("png", "pdf")]
    fig.tight_layout()
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=180)
        print(f"Saved {target.resolve()}")


def plot_metrics(paths):
    problems = defaultdict(lambda: defaultdict(list))
    references = {}
    seen_files = set()
    for path in paths:
        source, data = _load_result(path)
        if source in seen_files:
            continue
        seen_files.add(source)
        config = data.get("config", {})
        for run, seed, name in _result_runs(data):
            problem = run.get("problem", data.get("problem", config.get("problem", "problem")))
            dim = run.get("dim", data.get("dim", config.get("dim")))
            tag = f"{problem}-{dim}D" if dim is not None else str(problem)
            reference = run.get("reference_front", data.get("reference_front"))
            if reference is not None and np.asarray(reference).size:
                references[tag] = np.asarray(reference, dtype=float)
            solver = run.get("candidate_solver", config.get("solver"))
            checkpoint = run.get("agent_pth")
            label = _name(name) + (f" / {solver}" if solver else "")
            if checkpoint:
                label += " / " + str(checkpoint).replace("\\", "/").rsplit("/", 1)[-1]
            series = problems[tag][label]
            if seed is not None and any(item["seed"] == seed for item in series):
                raise ValueError(f"{source}: duplicate seed {seed} for {tag}, {label}; supply one result per seed.")
            fe = np.asarray(run["fe_history"], dtype=int)
            if not len(fe) or len(np.unique(fe)) != len(fe):
                raise ValueError(f"{source}: FE history must be nonempty with unique evaluations.")
            metrics = {}
            for metric in ("hv", "igd"):
                values = np.asarray(run[f"{metric}_history"], dtype=float)
                if values.shape != fe.shape:
                    raise ValueError(f"{source}: {metric} history does not match FE history.")
                metrics[metric] = dict(zip(fe.tolist(), values.tolist()))
            n_obj = len(run.get("reference_point", data.get("reference_point", [])))
            if not n_obj:
                reference = references.get(tag)
                n_obj = reference.shape[1] if reference is not None else np.asarray(run.get("archive_f", run.get("final_front"))).shape[1]
            if n_obj not in (2, 3):
                raise ValueError(f"{source}: feasible solution plots require 2 or 3 objectives, got {n_obj}.")
            series.append(dict(seed=seed, fe=set(fe.tolist()), metrics=metrics,
                               points=_feasible_points(run, n_obj), n_obj=n_obj))
    if not problems:
        raise ValueError("No optimization runs found.")
    figures = []
    for tag, series in problems.items():
        n_obj = next(iter(series.values()))[0]["n_obj"]
        fig = plt.figure(figsize=(17, 5.2))
        hv_ax, igd_ax = fig.add_subplot(131), fig.add_subplot(132)
        front_ax = fig.add_subplot(133, projection="3d" if n_obj == 3 else None)
        for i, (label, runs) in enumerate(series.items()):
            color = plt.get_cmap("tab20")(i % 20)
            fe = sorted(set.intersection(*(run["fe"] for run in runs)))
            if not fe:
                plt.close(fig)
                raise ValueError(f"{tag}, {label}: no common FE values across seeds.")
            legend = f"{label} ({len(runs)} seed{'s' if len(runs) != 1 else ''})"
            for ax, metric in ((hv_ax, "hv"), (igd_ax, "igd")):
                rows = [[run["metrics"][metric][x] for x in fe] for run in runs]
                _draw_curve(ax, fe, rows, legend, color)
            points = np.concatenate([run["points"] for run in runs], axis=0)
            if len(points):
                front_ax.scatter(*points.T, s=12, alpha=0.45, color=color, label=legend)
        for ax, title in ((hv_ax, "HV"), (igd_ax, "IGD")):
            ax.set(xlabel="FE", ylabel=title, title=f"{title} mean ? std")
            ax.grid(alpha=0.3)
            ax.legend(fontsize="small")
        reference = references.get(tag)
        if reference is not None:
            front_ax.scatter(*reference.T, color="grey", s=3, alpha=0.35, label="Reference front")
        front_ax.set(xlabel="F1", ylabel="F2", title="Feasible solutions (all seeds)")
        if n_obj == 3:
            front_ax.set_zlabel("F3")
        if front_ax.get_legend_handles_labels()[0]:
            front_ax.legend(fontsize="small")
        fig.suptitle(tag)
        figures.append((tag, fig))
    return figures


def read_epoch_rewards(path):
    text = path.read_text(encoding="utf-8-sig")
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    pattern = rf"^\s*epoch\s+(\d+)\s*/\s*\d+\s*\|\s*reward/FE\s*=\s*({number})(?=\s|\||$)"
    rewards = {int(epoch): float(value) for epoch, value in re.findall(pattern, text, flags=re.MULTILINE | re.IGNORECASE)}
    if not rewards:
        raise ValueError(f"{path}: no epoch reward/FE records. Supply a training text log.")
    # train.py already averages raw rewards over FE, then equally over problems.
    # Discounted returns and critic losses are deliberately not used here.
    fields = {}
    for name in ("heldout", "agent", "solver", "seed"):
        match = re.search(rf"\b{name}\s*=\s*([^|\s]+)", text)
        fields[name] = match.group(1) if match else None
    return rewards, fields


def plot_rewards(paths):
    groups = defaultdict(list)
    for path in dict.fromkeys(path.resolve() for path in paths):
        rewards, fields = read_epoch_rewards(path)
        label = _name(fields["agent"] or "CoDeIn")
        label += "".join(f" / {fields[key]}" for key in ("solver", "heldout") if fields[key])
        if fields["seed"] is not None and any(seed == fields["seed"] for _, seed in groups[label]):
            raise ValueError(f"{path}: duplicate training seed {fields['seed']} for {label}.")
        groups[label].append((rewards, fields["seed"]))
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (label, runs) in enumerate(groups.items()):
        epochs = sorted(set.intersection(*(set(rewards) for rewards, _ in runs)))
        if not epochs:
            plt.close(fig)
            raise ValueError(f"{label}: no common epochs across training seeds.")
        rows = [[rewards[epoch] for epoch in epochs] for rewards, _ in runs]
        _draw_curve(ax, epochs, rows, f"{label} ({len(runs)} run{'s' if len(runs) != 1 else ''})", plt.get_cmap("tab20")(i % 20))
    ax.set(xlabel="Epoch", ylabel="Mean reward / FE", title="Undiscounted reward: mean over FE, then problems")
    ax.grid(alpha=0.3)
    ax.legend()
    return [("reward", fig)]


def main():
    args = parse_args()
    figures = []
    try:
        figures = plot_metrics(args.log) if args.train else plot_rewards(args.log)
        for tag, fig in figures:
            _save_figure(fig, args, tag)
        if not args.no_show:
            plt.show()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise SystemExit(f"plot.py: {exc}") from exc
    finally:
        for _, fig in figures:
            plt.close(fig)


if __name__ == "__main__":
    main()
