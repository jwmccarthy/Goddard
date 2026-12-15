from __future__ import annotations

import random
from argparse import Namespace
from typing import Any, Callable

import numpy as np
import torch
from carl.gymnasium import CARLTorchVectorEnv

from training.checkpoints import read_checkpoint
from training.models import Agent
from training.ppo import ppo_loss
from training.ppo_fast import FastCollectPolicy, supports_fast_collect_policy
from training.residual import attach_residual_actor
from training.rollout import Rollout, compute_gae
from training.tensors import compilation_mode, configure_compilation_warnings


def build_env(
    args:           Namespace,
    reward_funcs:   Callable[..., torch.Tensor] | None = None,
    capture_events: bool = False,
    *,
    fast_env:       bool = False
) -> CARLTorchVectorEnv:
    return CARLTorchVectorEnv(
        n_sim=args.n_sim,
        n_blue=args.team_size,
        n_orange=args.team_size,
        seed=args.seed,
        frameskip=args.frameskip,
        max_ticks=args.max_ticks,
        no_touch_timeout_seconds=args.no_touch_timeout,
        normalize=True,
        discrete_actions=True,
        reward_funcs=reward_funcs,
        masked_resets=True,
        defer_episode_reporting=True,
        capture_events=capture_events,
        copy_outputs=not fast_env,
        pack_state=not fast_env,
        transition_obs_done_only=fast_env,
        track_episode_reports=not fast_env
    )


def _configure_residual_actor(
    agent:            Agent,
    observation_size: int,
    args:             Namespace
) -> None:
    if not getattr(args, "residual_policy", False):
        return

    attach_residual_actor(agent, observation_size, vars(args))

    if args.resume:
        return

    payload = read_checkpoint(args.base_checkpoint)
    actor = {
        key.removeprefix("actor."): value
        for key, value in payload["agent"].items()
        if key.startswith("actor.")
    }

    agent.actor.base.load_state_dict(actor, strict=True)
    read_checkpoint.cache_clear()


def prepare(
    args:     Namespace,
    shaping:  bool = False,
    *,
    fast_env: bool = False
) -> tuple[CARLTorchVectorEnv, Agent, torch.optim.Optimizer, Rollout]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CARL training requires CUDA")

    torch.set_float32_matmul_precision("high")

    env = build_env(args, capture_events=shaping, fast_env=fast_env)

    try:
        observation_size = env.single_observation_space.shape[0]
        agent = Agent(
            observation_size,
            env.single_action_space.nvec,
            env.action_codec,
            args.hidden_size,
            args.layers,
            policy_hidden=args.policy_hidden_size,
            policy_layers=args.policy_layers,
            critic_hidden=args.critic_hidden_size,
            critic_layers=args.critic_layers
        )

        _configure_residual_actor(agent, observation_size, args)
        agent = agent.to(env.device)

        optimizer = torch.optim.Adam(
            [
                parameter for parameter in agent.parameters()
                if parameter.requires_grad
            ],
            lr=args.learning_rate,
            eps=args.adam_epsilon,
            fused=True
        )

        rollout = Rollout.allocate(
            args.rollout,
            env.n_envs,
            observation_size,
            len(env.single_action_space.nvec),
            env.device
        )
    except BaseException:
        env.close()

        raise

    return env, agent, optimizer, rollout


def compile_functions(
    agent: Agent,
    args:  Namespace
) -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    use_fast_policy = supports_fast_collect_policy(agent, args)
    policy: Callable[..., Any] = (
        FastCollectPolicy(agent, args)
        if use_fast_policy
        else agent.get_action_and_value
    )
    loss_function = ppo_loss
    gae_function = compute_gae

    if not args.compile:
        return policy, loss_function, gae_function

    configure_compilation_warnings()

    mode = compilation_mode(
        cuda_graphs=args.cuda_graphs,
        autotune=args.compile_autotune
    )

    if not use_fast_policy:
        policy = torch.compile(policy, fullgraph=True, mode=mode)

    loss_function = torch.compile(loss_function, fullgraph=True, mode=mode)
    gae_function = torch.compile(gae_function, fullgraph=True)

    return policy, loss_function, gae_function
