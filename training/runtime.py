import logging
import random
import time
from argparse import Namespace
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import torch
from carl.gymnasium import CARLTorchVectorEnv
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from replays.dataset import replay_paths, split_expert_matches
from rewards import GoddardReward
from training.arguments import parse_arguments
from training.checkpoints import restore, save_checkpoint
from training.discriminator import Discriminator
from training.gaifo import SCENE_SIZE, Imitation
from training.game import GameMetrics
from training.interaction import Interaction
from training.kernels import require_finite
from training.logging import configure_logging, progress_bar, run_directory
from training.models import Agent
from training.ppo import PPO
from training.replay_resets import ReplayResetDataset, ReplayResetProvider
from training.rollout import Rollout, compute_gae, plain_tensor


def build_env(args: Namespace, imitation: bool) -> CARLTorchVectorEnv:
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
        masked_resets=True,
        defer_episode_reporting=True,
        capture_events=not imitation,
        copy_outputs=not imitation,
        pack_state=not imitation,
        transition_obs_done_only=imitation,
        track_episode_reports=False
    )


def preflight(module: nn.Module, inputs: torch.Tensor) -> None:
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        require_finite(module(inputs), "startup forward pass")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = module(inputs[:8]).float().square().mean()

    loss.backward()

    for parameter in module.parameters():
        require_finite(parameter.grad, "startup gradient")

    module.zero_grad(set_to_none=True)


def gpu_preflight(
    args:          Namespace,
    agent:         Agent,
    rollout:       Rollout,
    discriminator: Discriminator | None
) -> None:
    obs = rollout.observations
    steps, agents, width = obs.shape
    count = max(agents, min(args.minibatch_size, steps * agents))
    inputs = obs.new_zeros(count, width)

    preflight(agent.actor, inputs)
    preflight(agent.critic, inputs)

    if discriminator is not None:
        count = min(steps * agents, args.discriminator_inference_microbatch_size)
        frames = obs.new_zeros(count, discriminator.window_length, SCENE_SIZE)
        preflight(discriminator, frames)

    logging.info("GPU preflight passed.")


def replay_resets(
    args:  Namespace,
    env:   CARLTorchVectorEnv,
    paths: list[Path]
) -> ReplayResetProvider | None:
    if not args.replay_reset_fraction:
        return None

    data = ReplayResetDataset(
        paths, args.team_size, args.replay_reset_size, args.seed, args.replay_cache
    )
    logging.info("Replay resets: %s states.", f"{len(data.frames):,}")
    provider = ReplayResetProvider(
        data, env.device, args.replay_reset_fraction, args.seed
    )
    env.reset_state_provider = provider

    return provider


def linear(start: float, end: float | None, fraction: float) -> float:
    return start if end is None else start + fraction * (end - start)


class TrainingRun:

    def __init__(
        self,
        args:      Namespace,
        algorithm: str,
        env:       CARLTorchVectorEnv,
        payload:   dict[str, Any] | None
    ) -> None:
        self.args = args
        self.env = env
        self.algorithm = algorithm
        self.step = payload["step"] if args.resume else 0
        gaifo = algorithm == "gaifo"
        interaction = algorithm == "interaction"
        width = env.single_observation_space.shape[0]
        self.agent = Agent(args, width, env.action_codec).to(env.device)
        self.optimizer = torch.optim.Adam(
            self.agent.parameters(),
            lr=args.learning_rate, eps=args.adam_epsilon, fused=True
        )
        self.rollout = Rollout(
            args.rollout, env.n_envs, width, env.device,
            record_policy=interaction and args.features != "raw"
        )
        self.batch_size = self.rollout.rewards.numel()
        self.game = GameMetrics(args, env.device)
        discriminator = None

        if gaifo:
            discriminator = Discriminator(args.discriminator_window_length).to(env.device)
        elif algorithm == "ppo":
            env.register_reward(GoddardReward(args.n_sim, env.n_cars, env.device))

        if args.startup_preflight:
            gpu_preflight(args, self.agent, self.rollout, discriminator)

        paths, holdout = [], []

        if gaifo or args.replay_reset_fraction or (interaction and not args.encoder_only):
            paths = replay_paths(args.replay_dir, args.team_size)

        if interaction:
            paths, holdout = split_expert_matches(paths, args.discriminator_holdout_fraction)

        self.resets = replay_resets(args, env, paths)
        self.reset_rng = self.resets.generator if self.resets else None

        if args.resume:
            restore(payload, self.agent, self.optimizer, self.reset_rng)
        elif payload:
            self.agent.load_state_dict(payload["agent"])
            self.optimizer.load_state_dict(payload["optimizer"])
            payload = None

        self.imitation = None

        if interaction:
            self.imitation = Interaction(args, self.rollout, paths, holdout, payload)

        self.ppo = PPO(args, self.agent, self.optimizer, self.rollout)
        self.gae = (
            torch.compile(compute_gae, fullgraph=True) if args.compile else compute_gae
        )
        self.discount = torch.empty((), device=env.device)
        self.scale = args.frameskip / 4 if gaifo else 1
        self.observation = plain_tensor(env.reset())

        if discriminator is not None:
            self.imitation = Imitation(args, self.rollout, paths, discriminator, payload)

    def update(self, checkpoint: bool) -> dict[str, float]:
        args = self.args
        fraction = self.step / args.timesteps
        rate = linear(args.learning_rate, args.learning_rate_end, fraction)
        gamma = linear(args.gamma, args.gamma_end, fraction)
        entropy = linear(args.entropy_coefficient, args.entropy_coefficient_end, fraction)
        self.optimizer.param_groups[0]["lr"].fill_(rate)
        self.discount.fill_(gamma ** self.scale)

        self.observation = self.rollout.collect(
            self.env, self.ppo, self.observation, self.game
        )
        metrics = {
            "train/gamma":             gamma,
            "ppo/learning_rate":       rate,
            "ppo/entropy_coefficient": entropy
        }

        if self.imitation:
            metrics.update(self.imitation.update(self.observation, fraction, checkpoint))

        if self.algorithm != "interaction" or self.imitation.policy_enabled:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                next_value = self.agent.get_value(self.observation)

            self.gae(self.rollout, next_value, self.discount, args.gae_lambda ** self.scale)
            metrics.update(self.ppo.update(entropy))
            rewards = self.rollout.rewards[:, :self.rollout.learner_agents]
            metrics["train/reward"] = rewards.mean().item() / args.frameskip

        metrics.update(self.game.finish_rollout())

        if self.resets:
            metrics.update(self.resets.finish_rollout())

        self.step += self.batch_size

        return metrics

    def save(self, directory: Path) -> None:
        extra = self.imitation.state_dict() if self.imitation else {}

        save_checkpoint(
            directory, self.algorithm, self.args, self.agent,
            self.optimizer, self.step, self.reset_rng, **extra
        )

    def run(self) -> None:
        args = self.args
        directory = run_directory(args, self.algorithm)
        purge = self.step * args.frameskip + 1 if args.resume else None
        interval = args.save_every_steps

        with (
            SummaryWriter(directory, purge_step=purge) as writer,
            progress_bar() as progress
        ):
            writer.add_text("configuration", str(vars(args)))
            task = progress.add_task(
                self.algorithm.upper(), total=args.timesteps, completed=self.step, rate=""
            )

            while self.step < args.timesteps:
                started = time.perf_counter()
                end = self.step + self.batch_size
                due = end >= args.timesteps or end // interval > self.step // interval
                metrics = self.update(due)
                rate = self.batch_size / (time.perf_counter() - started)
                metrics["train/ticks_per_second"] = rate * args.frameskip

                if self.algorithm == "interaction":
                    active = self.rollout.learner_agents if self.imitation.policy_enabled else 0
                    metrics["train/ppo_steps_per_second"] = rate * active / self.env.n_envs

                for name, value in metrics.items():
                    writer.add_scalar(name, value, self.step * args.frameskip)

                progress.update(
                    task,
                    completed=min(end, args.timesteps),
                    rate=f"{rate:,.0f} agent-steps/s"
                )

                if due:
                    self.save(directory)


def train(algorithm: str) -> None:
    configure_logging()
    args, payload = parse_arguments(algorithm)

    if not torch.cuda.is_available():
        raise RuntimeError("CARL training requires CUDA")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    with closing(build_env(args, algorithm != "ppo")) as env:
        TrainingRun(args, algorithm, env, payload).run()
