"""Cheap GPU checks at real batch sizes before replay preparation."""

from __future__ import annotations

import logging
import time
from argparse import Namespace
from typing import TYPE_CHECKING

import torch

from replays.layout import team_scene_size
from training.discriminator import Discriminator
from training.tensors import autocast, require_finite

if TYPE_CHECKING:
    from carl.gymnasium import CARLTorchVectorEnv

    from training.models import Agent


def gpu_preflight(
    args:      Namespace,
    agent:     Agent,
    env:       CARLTorchVectorEnv,
    algorithm: str
) -> None:
    """Verify actor, critic and discriminator forward/backward at real sizes."""

    started = time.perf_counter()
    device = torch.device(env.device)
    devices = [device] if device.type == "cuda" else []
    rollout_steps = env.n_envs * args.rollout
    observation_size = env.single_observation_space.shape[0]
    imitation = algorithm == "gaifo"

    logging.info(
        "GPU preflight: policy/critic forward and backward%s.",
        ", then reward inference" if imitation else ""
    )

    # Dummy forward/backward checks must not perturb the training RNG stream.
    with torch.random.fork_rng(devices=devices):
        count = max(min(args.minibatch_size, rollout_steps), env.n_envs)
        observation = torch.zeros((count, observation_size), device=device)

        with torch.no_grad(), autocast(device, args.bf16):
            logits = agent.actor(observation)
            values = agent.get_value(observation)

            require_finite(logits, "startup actor")
            require_finite(values, "startup critic")

        del logits, values

        try:
            with autocast(device, args.bf16):
                sample = observation[: min(8, count)]
                logits = agent.actor(sample)
                values = agent.get_value(sample)

                loss = logits.float().square().mean()
                loss = loss + values.float().square().mean()

                loss.backward()

            for parameter in agent.parameters():
                if parameter.grad is not None:
                    require_finite(parameter.grad, "startup policy gradient")
        finally:
            agent.zero_grad(set_to_none=True)

        del observation, logits, values

        if imitation:
            model = Discriminator(args, env.n_cars).to(device).eval()

            batch = min(
                args.discriminator_inference_microbatch_size,
                rollout_steps
            )

            logging.info(
                "GPU preflight: %s reward windows per inference batch.",
                f"{batch:,}"
            )

            frame_size = team_scene_size(args.team_size)
            frames = torch.zeros(
                (batch, model.window_length, frame_size),
                device=device
            )

            with torch.no_grad(), autocast(device, args.bf16):
                require_finite(model(frames), "startup discriminator")

            sample = frames[: min(8, batch)]

            with autocast(device, args.bf16):
                loss = model(sample).float().square().mean()
                loss.backward()

            for parameter in model.parameters():
                if parameter.grad is not None:
                    require_finite(
                        parameter.grad, "startup discriminator gradient"
                    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    logging.info(
        "GPU preflight passed in %.1fs; loading replay data.",
        time.perf_counter() - started
    )
