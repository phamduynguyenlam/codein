import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train as base_trainer


def train_disc_af_ddqn_ray(
    problem_name="MW",
    dim=None,
    seed=0,
    epoch=None,
    gamma=0.99,
    reward=base_trainer.TrainConfig.reward,
    reward_norm=True,
    surrogate_model="gp",
    solver=base_trainer.TrainConfig.solver,
    num_workers=None,
    eval_batch_size=base_trainer.TrainConfig.eval_batch_size,
    updates_per_epoch=None,
    hidden_dim=None,
    device=None,
    rollout_device="cpu",
    surrogate_device="cpu",
    cuda_cleanup_before_update=True,
    cuda_cleanup_after_update=True,
    use_ray=False,
    init_fe=None,
    max_fe=None,
    aux_batch_size=base_trainer.TrainConfig.aux_batch_size,
    archive_bucket_size=base_trainer.TrainConfig.archive_bucket_size,
):
    return base_trainer.train_codein(
        problem_name=problem_name,
        dim=dim,
        seed=seed,
        epoch=epoch,
        gamma=gamma,
        reward=reward,
        reward_norm=reward_norm,
        surrogate_model=surrogate_model,
        solver=solver,
        num_workers=num_workers,
        eval_batch_size=eval_batch_size,
        init_fe=init_fe,
        max_fe=max_fe,
        aux_batch_size=aux_batch_size,
        archive_bucket_size=archive_bucket_size,
        updates_per_epoch=updates_per_epoch,
        hidden_dim=hidden_dim,
        device=device,
        rollout_device=rollout_device,
        surrogate_device=surrogate_device,
        use_ray=use_ray,
        agent_name="disc_af",
        cuda_cleanup_before_update=cuda_cleanup_before_update,
        cuda_cleanup_after_update=cuda_cleanup_after_update,
    )


if __name__ == "__main__":
    args = base_trainer.parse_args()
    train_disc_af_ddqn_ray(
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
        aux_batch_size=args.aux_batch_size,
        archive_bucket_size=args.archive_bucket_size,
        updates_per_epoch=args.updates_per_epoch,
        hidden_dim=args.hidden_dim,
        device=args.device,
        rollout_device=str(args.rollout_device),
        surrogate_device=str(args.surrogate_device),
        cuda_cleanup_before_update=(
            True if args.cuda_cleanup_before_update is None else bool(args.cuda_cleanup_before_update)
        ),
        cuda_cleanup_after_update=(
            True if args.cuda_cleanup_after_update is None else bool(args.cuda_cleanup_after_update)
        ),
        use_ray=bool(args.ray),
    )
