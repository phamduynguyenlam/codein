"""Shared parent-selection CLI, checkpoint and decode rules."""
DEFAULT_RADII = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
PARENT_SCHEMA = 2


def add_parent_arguments(parser):
    parser.add_argument("--parent", dest="parent_kind", choices=("grade", "region"), default=None, help="Parent selector; defaults to grade in train, checkpoint mode in test.")
    parser.add_argument("--parents", dest="num_seeds", type=int, default=None, help="Fixed grade parent count, default 40; invalid for region.")
    parser.add_argument("--radii", dest="parent_radii", nargs="+", type=float, default=None, help="Region RMS radii, strictly increasing and ending at 1.")
    parser.add_argument("--pmin", dest="parent_min", type=int, default=None, help="Minimum distinct region sources, default 2.")
    parser.add_argument("--p-mode", dest="parent_decode", choices=("auto", "sample", "greedy"), default=None, help="Parent decoding, independent of offspring policy; train requires sample.")


def resolve_parent_config(values, *, training, checkpoint=None):
    import math
    saved = dict((checkpoint or {}).get("config", {}))
    saved_kind = saved.get("parent_kind", "grade")
    kind = values.get("parent_kind") or (saved_kind if checkpoint is not None else "grade")
    if checkpoint is not None and kind != saved_kind:
        raise ValueError(f"Checkpoint parent={saved_kind}; cannot load it as parent={kind}.")
    if kind not in ("grade", "region"):
        raise ValueError("parent must be grade or region.")
    size = int(values.get("offspring_size") or saved.get("offspring_size", 40))
    if size < 2:
        raise ValueError("offspring_size must be at least 2.")
    if kind == "grade":
        if values.get("parent_radii") is not None or values.get("parent_min") is not None:
            raise ValueError("--radii and --pmin apply only to --parent region.")
        k = values.get("num_seeds")
        k = int(k if k is not None else saved.get("num_seeds", 40))
        if k < 1:
            raise ValueError("--parents must be positive.")
        radii, pmin = None, None
    else:
        if values.get("num_seeds") is not None:
            raise ValueError("--parents applies only to grade; region selects a variable source count.")
        k = None
        radii = tuple(values.get("parent_radii") or saved.get("parent_radii") or DEFAULT_RADII)
        pmin = int(values.get("parent_min") if values.get("parent_min") is not None else saved.get("parent_min", 2))
        if not radii or any(not math.isfinite(r) or r <= 0 or r > 1 for r in radii) or any(a >= b for a,b in zip(radii, radii[1:])) or radii[-1] != 1:
            raise ValueError("radii must be finite, strictly increasing in (0,1], ending at 1.")
        if pmin < 2:
            raise ValueError("pmin must be at least 2.")
        if checkpoint is not None and (radii != tuple(saved.get("parent_radii", ())) or pmin != saved.get("parent_min")):
            raise ValueError("Region radii/pmin must match the checkpoint, including radius values.")
        if values.get("solver", "nsga2") != "nsga2":
            raise ValueError("parent=region currently supports nsga2 only; nsga3 is unsupported.")
    decode = values.get("parent_decode") or "auto"
    if decode == "auto":
        decode = "sample" if training or kind == "region" else "greedy"
    if training and decode != "sample":
        raise ValueError("Training parents requires --p-mode sample for REINFORCE; greedy is inference-only.")
    return dict(parent_schema=PARENT_SCHEMA, parent_kind=kind, num_seeds=k,
                parent_radii=radii, parent_min=pmin, parent_decode=decode,
                parent_decode_train="sample", parent_decode_test="sample" if kind == "region" else "greedy",
                offspring_size=size, region_scope="warmstart")


def parent_model_kwargs(cfg):
    get = cfg.get if isinstance(cfg, dict) else lambda k,d=None:getattr(cfg,k,d)
    return dict(parent_kind=get("parent_kind", "grade"), parent_radii=get("parent_radii"),
                parent_min=get("parent_min"), offspring_size=int(get("offspring_size",40)))
