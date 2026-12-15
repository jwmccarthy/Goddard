from argparse import Namespace

import torch


def checkpoint_due(args: Namespace, previous_step: int, step: int) -> bool:
    return (
        step >= args.timesteps
        or previous_step // args.save_every_steps
        < step // args.save_every_steps
    )


def scheduled_gamma(args: Namespace, step: int) -> float:
    if args.gamma_end is None:
        return args.gamma

    fraction = min(step / args.gamma_anneal_steps, 1.0)

    return args.gamma + fraction * (args.gamma_end - args.gamma)


def scheduled_entropy_scale(args: Namespace, step: int) -> float:
    end = args.entropy_coefficient_end

    if end is None:
        return 1.0

    fraction = min(max(step / args.entropy_anneal_steps, 0.0), 1.0)

    return 1.0 + fraction * (end / args.entropy_coefficient - 1.0)


def schedule_learning_rate(
    optimizer: torch.optim.Optimizer,
    args:      Namespace,
    step:      int
) -> None:
    fraction = min(max(step / args.timesteps, 0.0), 1.0)

    optimizer.param_groups[0]["lr"] = args.learning_rate + fraction * (
        args.learning_rate_end - args.learning_rate
    )


def scheduled_discriminator_learning_rate(
    args: Namespace,
    step: int
) -> float:
    start = args.discriminator_learning_rate
    end = getattr(args, "discriminator_learning_rate_end", None)

    if end is None:
        if args.learning_rate > 0:
            end = start * (args.learning_rate_end / args.learning_rate)
        else:
            end = start

    fraction = min(max(step / args.timesteps, 0.0), 1.0)

    return start + fraction * (end - start)


def schedule_discriminator_learning_rate(
    optimizer: torch.optim.Optimizer,
    args:      Namespace,
    step:      int
) -> float:
    rate = scheduled_discriminator_learning_rate(args, step)
    optimizer.param_groups[0]["lr"] = rate

    return rate
