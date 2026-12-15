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


def _require_finite_grads(module: torch.nn.Module, label: str) -> None:
    for parameter in module.parameters():
        if parameter.grad is not None:
            require_finite(parameter.grad, label)


def _preflight_policy(
    agent:            Agent,
    observation_size: int,
    count:            int,
    device:           torch.device,
    bf16:             bool
) -> None:
    observation = torch.zeros((count, observation_size), device=device)

    with torch.no_grad(), autocast(device, bf16):
        logits = agent.actor(observation)
        values = agent.get_value(observation)

        require_finite(logits, "startup actor")
        require_finite(values, "startup critic")

    del logits, values

    try:
        with autocast(device, bf16):
            sample = observation[: min(8, count)]
            loss = agent.actor(sample).float().square().mean()
            loss = loss + agent.get_value(sample).float().square().mean()
            loss.backward()

        _require_finite_grads(agent, "startup policy gradient")
    finally:
        agent.zero_grad(set_to_none=True)


def _preflight_discriminator(
    args:   Namespace,
    n_cars: int,
    batch:  int,
    device: torch.device
) -> None:
    model = Discriminator(args, n_cars).to(device).eval()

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

    _require_finite_grads(model, "startup discriminator gradient")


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
        _preflight_policy(agent, observation_size, count, device, args.bf16)

        if imitation:
            batch = min(
                args.discriminator_inference_microbatch_size,
                rollout_steps
            )
            _preflight_discriminator(args, env.n_cars, batch, device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    logging.info(
        "GPU preflight passed in %.1fs; loading replay data.",
        time.perf_counter() - started
    )
