import argparse
import math
from pathlib import Path
from typing import Any

from replays.layout import TEAM_SIZES
from training.checkpoints import read_checkpoint

ENVIRONMENT = {
    "n_sim":                 8192,
    "frameskip":             4,
    "max_ticks":             36_000,
    "no_touch_timeout":      30.0,
    "replay_reset_fraction": 0.5,
    "replay_reset_size":     500_000
}

PPO = {
    "timesteps":                100_000_000,
    "rollout":                  32,
    "minibatch_size":           16_384,
    "update_epochs":            4,
    "learning_rate":            3e-4,
    "learning_rate_end":        1e-5,
    "adam_epsilon":             1e-5,
    "gamma":                    0.995,
    "gae_lambda":               0.98,
    "clip_coefficient":         0.2,
    "entropy_coefficient":      0.01,
    "value_coefficient":        0.5,
    "max_gradient_norm":        0.5,
    "critic_max_gradient_norm": 0.5,
    "policy_hidden_size":       512,
    "policy_layers":            4,
    "critic_hidden_size":       512,
    "critic_layers":            4,
    "normalize_value_loss":     False
}

GAIFO = {
    "timesteps":                250_000_000_000,
    "rollout":                  128,
    "minibatch_size":           65_536,
    "policy_hidden_size":       384,
    "policy_layers":            3,
    "critic_hidden_size":       384,
    "critic_layers":            3,
    "gamma":                    0.99,
    "gamma_end":                0.995,
    "entropy_coefficient_end":  0.01,
    "learning_rate_end":        5e-5,
    "adam_epsilon":             1e-8,
    "critic_max_gradient_norm": 1.0,
    "normalize_value_loss":     True,
    "replay_reset_fraction":    0.9,
    "replay_reset_size":        5_000_000
}

DISCRIMINATOR = {
    "imitation_reward_weight":                 1.0,
    "discriminator_holdout_fraction":          0.1,
    "discriminator_holdout_samples":           8192,
    "discriminator_window_length":             3,
    "discriminator_decision_stride":           4,
    "discriminator_ratio_cap":                 75.0,
    "discriminator_learning_rate":             2e-4,
    "discriminator_learning_rate_end":         1e-4,
    "discriminator_batch_size":                262_144,
    "discriminator_update_microbatch_size":    16_384,
    "discriminator_inference_microbatch_size": 262_144,
    "discriminator_motion_noise_scale":        0.001,
    "discriminator_angular_noise_scale":       math.radians(0.5),
    "discriminator_boost_noise_scale":         0.015,
    "discriminator_mirror":                    True
}

DUEL = {
    "discriminator_heads":               "nested",
    "discriminator_reward":              "forward-kl",
    "discriminator_forward_kl_pooling":  "odds",
    "discriminator_updates":             1,
    "discriminator_target":              False,
    "discriminator_linear_velocity":     False,
    "discriminator_integrate_positions": False
}


def add_options(
    parser:   argparse.ArgumentParser,
    title:    str,
    defaults: dict[str, Any]
) -> None:
    group = parser.add_argument_group(title)

    for name, value in defaults.items():
        flag = "--" + name.replace("_", "-")

        if isinstance(value, bool):
            group.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=value
            )
        else:
            group.add_argument(flag, type=type(value), default=value)


def add_gaifo_arguments(parser: argparse.ArgumentParser) -> None:
    add_options(parser, "GAIfO", DISCRIMINATOR)
    parser.set_defaults(**GAIFO, **DUEL)

    # Accept the original launch command, but only its supported recipe.
    for name, value in DUEL.items():
        flag = name.replace("_", "-")

        if value is False:
            parser.add_argument(
                f"--no-{flag}", dest=name, action="store_false", help=argparse.SUPPRESS
            )
        else:
            parser.add_argument(
                f"--{flag}", type=type(value), choices=(value,), help=argparse.SUPPRESS
            )


def check_resume(
    parser:    argparse.ArgumentParser,
    algorithm: str,
    args:      argparse.Namespace,
    previous:  dict[str, Any]
) -> None:
    fixed = [
        "team_size", "policy_hidden_size", "policy_layers",
        "critic_hidden_size", "critic_layers"
    ]

    if algorithm == "gaifo":
        fixed.extend((
            "discriminator_holdout_fraction", "discriminator_window_length",
            "discriminator_decision_stride", "frameskip"
        ))

        for name, value in DUEL.items():
            if previous.get(name, value) != value:
                parser.error(f"unsupported checkpoint {name.replace('_', '-')}")

        if args.discriminator_holdout_fraction:
            fixed.append("replay_dir")

    for name in fixed:
        if getattr(args, name) != previous[name]:
            parser.error(f"{name.replace('_', '-')} differs on resume")


def parse_arguments(
    algorithm: str,
    argv:      list[str] | None = None
) -> tuple[argparse.Namespace, dict[str, Any] | None]:
    description = (
        "Train the 250B GAIFO duels policy with replays/duels/parsed."
        if algorithm == "gaifo" else "Train PPO with Goddard rewards."
    )
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)

    add_options(parser, "environment", ENVIRONMENT)
    sizes = (1,) if algorithm == "gaifo" else TEAM_SIZES
    parser.add_argument("--team-size", type=int, choices=sizes, default=1)
    parser.add_argument("--replay-dir", type=Path, default=Path("replays/duels/parsed"))

    add_options(parser, "PPO", PPO)
    parser.add_argument("--gamma-end", type=float)
    parser.add_argument("--entropy-coefficient-end", type=float)

    add_options(parser, "runtime", {
        "seed":              1,
        "compile":           True,
        "replay_cache":      True,
        "startup_preflight": True
    })
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--run-name")
    parser.add_argument("--resume", type=Path)

    saving = parser.add_mutually_exclusive_group()
    saving.add_argument("--save-every-steps", type=int)
    saving.add_argument("--save-every-updates", type=int)

    if algorithm == "gaifo":
        add_gaifo_arguments(parser)

    args = parser.parse_args(argv)
    payload = None

    if args.resume:
        payload = read_checkpoint(args.resume)

        if payload["algorithm"] != algorithm:
            parser.error(f"expected a {algorithm} checkpoint")

        previous = payload["config"]
        keys = vars(args).keys() - {"resume", "run_name", "output_dir"}
        defaults = {k: previous[k] for k in keys if previous.get(k) is not None}
        parser.set_defaults(**defaults)
        args = parser.parse_args(argv)
        check_resume(parser, algorithm, args, previous)

    batch_size = args.rollout * args.n_sim * args.team_size * 2

    if args.save_every_updates is not None:
        args.save_every_steps = args.save_every_updates * batch_size
    elif args.save_every_steps is None:
        args.save_every_steps = 100 * batch_size if algorithm == "gaifo" else 100_000_000

    del args.save_every_updates

    if not 0 <= args.replay_reset_fraction <= 1:
        parser.error("replay reset fraction must be in [0, 1]")

    for name, value in vars(args).items():
        if type(value) is int and name != "seed" and value < 1:
            parser.error(f"{name.replace('_', '-')} must be positive")

    if algorithm == "gaifo":
        validate_gaifo(parser, args)

    return args, payload


def validate_gaifo(
    parser: argparse.ArgumentParser,
    args:   argparse.Namespace
) -> None:
    if args.team_size != 1:
        parser.error("GAIfO requires 1v1 replays")

    if args.discriminator_window_length < 2:
        parser.error("discriminator windows need at least two frames")

    if args.discriminator_update_microbatch_size % 2:
        parser.error("discriminator update microbatches must be even")

    if not 0 <= args.discriminator_holdout_fraction < 1:
        parser.error("discriminator holdout fraction must be in [0, 1)")

    if not 0 < args.discriminator_ratio_cap < math.inf:
        parser.error("discriminator ratio cap must be positive and finite")
