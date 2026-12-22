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


def add_interaction_arguments(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(**GAIFO, team_size=2, n_sim=None, replay_dir=None)
    group = parser.add_argument_group("interaction imitation")
    group.add_argument(
        "--base-checkpoint", type=Path,
        help="Initialize the actor, critic and PPO Adam state."
    )
    group.add_argument(
        "--features", choices=("paired", "first", "shuffled", "levels", "raw"),
        default="paired"
    )
    group.add_argument(
        "--encoder-only", action=argparse.BooleanOptionalAction, default=False,
        help="Fit and evaluate the predictor while keeping the policy frozen."
    )
    group.add_argument(
        "--require-predictability", action=argparse.BooleanOptionalAction, default=False,
        help="Delay paired/levels PPO until held-out predictions beat zero and shuffled draws. "
             "By default PPO and the encoder learn together from the first valid rollout."
    )
    add_options(parser, "interaction training", {
        "projection_seed":                 1,
        "projection_width":                32,
        "encoder_learning_rate":           3e-4,
        "encoder_batch_size":              8192,
        "discriminator_batch_size":        16_384,
        "discriminator_holdout_fraction":  0.1,
        "discriminator_holdout_samples":   8192,
        "discriminator_learning_rate":     2e-4,
        "discriminator_learning_rate_end": 1e-4,
        "discriminator_ratio_cap":         75.0
    })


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

    if algorithm == "interaction":
        fixed.extend((
            "features", "projection_width", "projection_seed", "frameskip",
            "replay_dir", "discriminator_holdout_fraction", "n_sim"
        ))

    for name in fixed:
        if getattr(args, name) != previous[name]:
            parser.error(f"{name.replace('_', '-')} differs on resume")


def parse_arguments(
    algorithm: str,
    argv:      list[str] | None = None
) -> tuple[argparse.Namespace, dict[str, Any] | None]:
    description = {
        "gaifo":       "Train the 250B GAIFO duels policy with replays/duels/parsed.",
        "interaction": "Learn interactions from observation in 2v2 or 1v1.",
        "ppo":         "Train PPO with Goddard rewards."
    }[algorithm]
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)

    add_options(parser, "environment", ENVIRONMENT)
    sizes = {"gaifo": (1,), "interaction": (1, 2), "ppo": TEAM_SIZES}[algorithm]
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
    elif algorithm == "interaction":
        add_interaction_arguments(parser)

    args = parser.parse_args(argv)
    payload = None

    if args.resume:
        if getattr(args, "base_checkpoint", None):
            parser.error("choose --resume or --base-checkpoint")

        payload = read_checkpoint(args.resume)

        if payload["algorithm"] != algorithm:
            parser.error(f"expected a {algorithm} checkpoint")

        previous = payload["config"]
        keys = vars(args).keys() - {"resume", "run_name", "output_dir"}
        defaults = {k: previous[k] for k in keys if previous.get(k) is not None}
        parser.set_defaults(**defaults)
        args = parser.parse_args(argv)
        check_resume(parser, algorithm, args, previous)
    elif getattr(args, "base_checkpoint", None):
        payload = read_checkpoint(args.base_checkpoint)
        previous = payload["config"]
        fields = (
            "team_size", "policy_hidden_size", "policy_layers",
            "critic_hidden_size", "critic_layers"
        )
        parser.set_defaults(**{k: previous[k] for k in fields})
        args = parser.parse_args(argv)

        if any(getattr(args, k) != previous[k] for k in fields):
            parser.error("team and network sizes must match the base checkpoint")

    if algorithm == "interaction":
        validate_interaction(parser, args)

    batch_size = args.rollout * args.n_sim * args.team_size * 2

    if args.save_every_updates is not None:
        args.save_every_steps = args.save_every_updates * batch_size
    elif args.save_every_steps is None:
        args.save_every_steps = 100_000_000 if algorithm == "ppo" else 100 * batch_size

    del args.save_every_updates

    if not 0 <= args.replay_reset_fraction <= 1:
        parser.error("replay reset fraction must be in [0, 1]")

    for name, value in vars(args).items():
        if type(value) is int and name not in ("seed", "projection_seed") and value < 1:
            parser.error(f"{name.replace('_', '-')} must be positive")

    if algorithm != "ppo":
        validate_imitation(parser, args)

    return args, payload


def validate_interaction(
    parser: argparse.ArgumentParser,
    args:   argparse.Namespace
) -> None:
    if args.replay_dir is None:
        mode = "duos" if args.team_size == 2 else "duels"
        args.replay_dir = Path("replays") / mode / "parsed"

    if args.n_sim is None:
        args.n_sim = 8192 // args.team_size

    if args.frameskip != 4 or args.rollout < 25:
        parser.error("interactions need frameskip 4 and at least 25 decisions")

    if args.n_sim < 6 or args.team_size not in (1, 2):
        parser.error("interactions need at least six 1v1 or 2v2 arenas")

    if args.encoder_batch_size < 2 * args.team_size:
        parser.error("encoder batch must fit every player in one match")

    if args.encoder_only and args.features == "raw":
        parser.error("the raw control has no encoder")

    if not 0 < args.encoder_learning_rate < math.inf:
        parser.error("encoder learning rate must be positive")


def validate_imitation(
    parser: argparse.ArgumentParser,
    args:   argparse.Namespace
) -> None:
    if not 0 <= args.discriminator_holdout_fraction < 1:
        parser.error("discriminator holdout fraction must be in [0, 1)")

    if not 0 < args.discriminator_ratio_cap < math.inf:
        parser.error("discriminator ratio cap must be positive and finite")

    if not hasattr(args, "discriminator_window_length"):
        return

    if args.team_size != 1:
        parser.error("GAIfO requires 1v1 replays")

    if args.discriminator_window_length < 2:
        parser.error("discriminator windows need at least two frames")

    if args.discriminator_update_microbatch_size % 2:
        parser.error("discriminator update microbatches must be even")
