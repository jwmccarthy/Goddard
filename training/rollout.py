from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import torch

from training.kernels import capture_done_obs
from training.tensors import autocast, plain_tensor

if TYPE_CHECKING:
    from carl.gymnasium import CARLTorchVectorEnv

    from training.imitation import TransitionPairs
    from training.models import Agent
    from training.self_play import OpponentPool

Policy = Callable[..., tuple[torch.Tensor | None, ...]]
Diagnostics = Callable[..., None]


@dataclass
class Rollout:

    observations:         torch.Tensor
    actions:              torch.Tensor
    log_probs:            torch.Tensor
    rewards:              torch.Tensor
    dones:                torch.Tensor
    values:               torch.Tensor
    timeout_values:       torch.Tensor
    advantages:           torch.Tensor
    returns:              torch.Tensor
    learner_mask:         torch.Tensor | None = None
    timeout_steps:        list[int] = field(default_factory=list)
    timeout_actors:       list[torch.Tensor] = field(default_factory=list)
    timeout_observations: list[torch.Tensor] = field(default_factory=list)
    done_obs:             torch.Tensor | None = None
    done_flat_idx:        torch.Tensor | None = None
    done_is_trunc:        torch.Tensor | None = None
    done_slot:            torch.Tensor | None = None
    done_count:           torch.Tensor | None = None

    def clear_timeouts(self) -> None:
        self.timeout_steps.clear()
        self.timeout_actors.clear()
        self.timeout_observations.clear()

        if self.done_count is not None:
            self.done_count.zero_()

        if self.done_slot is not None:
            self.done_slot.fill_(-1)

    def record_timeout(
        self,
        step:        int,
        observation: torch.Tensor,
        truncated:   torch.Tensor
    ) -> None:
        if not truncated.any():
            return

        actors = truncated.nonzero().flatten()

        self.timeout_steps.append(step)
        self.timeout_actors.append(actors)
        self.timeout_observations.append(observation[actors].clone())

    @classmethod
    def allocate(
        cls,
        steps:            int,
        agents:           int,
        observation_size: int,
        action_size:      int,
        device:           torch.device,
        *,
        obs_dtype:    torch.dtype = torch.float32,
        action_dtype: torch.dtype = torch.uint8
    ) -> "Rollout":
        shape = (steps, agents)
        done_obs = done_flat_idx = done_is_trunc = done_slot = done_count = None

        if device.type == "cuda":
            cap = min(steps * agents, 65_536)
            done_obs = torch.empty(
                (cap, observation_size),
                dtype=obs_dtype,
                device=device
            )
            done_flat_idx = torch.empty(cap, dtype=torch.int32, device=device)
            done_is_trunc = torch.empty(cap, dtype=torch.bool, device=device)
            done_slot = torch.full(shape, -1, dtype=torch.int32, device=device)
            done_count = torch.zeros(1, dtype=torch.int32, device=device)

        return cls(
            observations=torch.empty(
                (*shape, observation_size),
                dtype=obs_dtype,
                device=device
            ),
            actions=torch.empty(
                (*shape, action_size),
                dtype=action_dtype,
                device=device
            ),
            log_probs=torch.empty(shape, device=device),
            rewards=torch.empty(shape, device=device),
            dones=torch.empty(shape, dtype=torch.bool, device=device),
            values=torch.empty(shape, device=device),
            timeout_values=torch.empty(shape, device=device),
            advantages=torch.empty(shape, device=device),
            returns=torch.empty(shape, device=device),
            done_obs=done_obs,
            done_flat_idx=done_flat_idx,
            done_is_trunc=done_is_trunc,
            done_slot=done_slot,
            done_count=done_count
        )


def _select_step_actions(
    rollout:       Rollout,
    step:          int,
    observation:   torch.Tensor,
    actions:       torch.Tensor,
    policy:        Policy,
    opponent_pool: OpponentPool | None,
    device:        torch.device,
    bf16:          bool
) -> torch.Tensor:
    if opponent_pool is None:
        cached = getattr(policy, "last_int32_actions", None)

        return cached if cached is not None else actions.to(torch.int32)

    rollout.learner_mask[step].copy_(opponent_pool.learner_mask())

    with autocast(device, bf16):
        opponent_pool.apply_actions(observation, rollout.actions[step])

    return rollout.actions[step]


def _record_step_done(
    rollout:           Rollout,
    step:              int,
    final_observation: torch.Tensor,
    done:              torch.Tensor,
    truncated:         torch.Tensor
) -> None:
    if rollout.done_obs is None:
        rollout.record_timeout(step, final_observation, truncated)

        return

    capture_done_obs(
        final_observation,
        done,
        truncated,
        step,
        rollout.done_obs,
        rollout.done_flat_idx,
        rollout.done_is_trunc,
        rollout.done_slot,
        rollout.done_count
    )


def _record_step_transitions(
    transitions:       TransitionPairs | None,
    rollout:           Rollout,
    env:               CARLTorchVectorEnv,
    step:              int,
    next_observation:  torch.Tensor,
    final_observation: torch.Tensor,
    done:              torch.Tensor,
    terminated:        torch.Tensor
) -> None:
    if transitions is None:
        return

    score_delta = transition_score_delta(env)

    if transitions.rollout_backed:
        transitions.record_meta(step, terminated, score_delta)

        return

    prev = rollout.observations[step]

    if prev.dtype != next_observation.dtype:
        prev = prev.to(next_observation.dtype)

    transitions.record(
        step,
        prev,
        next_observation,
        final_observation,
        done,
        terminated,
        score_delta=score_delta
    )


@torch.no_grad()
def collect(
    env:           CARLTorchVectorEnv,
    agent:         Agent,
    policy:        Policy,
    rollout:       Rollout,
    observation:   torch.Tensor,
    args:          Namespace,
    opponent_pool: OpponentPool | None = None,
    transitions:   TransitionPairs | None = None,
    diagnostics:   Diagnostics | None = None
) -> torch.Tensor:
    rollout.timeout_values.zero_()
    rollout.clear_timeouts()

    if transitions is not None and transitions.rollout_backed:
        transitions.carry_history()

    if opponent_pool is None:
        rollout.learner_mask = None
    elif rollout.learner_mask is None:
        rollout.learner_mask = torch.empty_like(rollout.dones)

    for step in range(args.rollout):
        torch.compiler.cudagraph_mark_step_begin()
        rollout.observations[step].copy_(observation)

        with autocast(env.device, args.bf16):
            actions, log_prob, _, values = policy(observation)

        rollout.actions[step].copy_(actions)
        rollout.log_probs[step].copy_(log_prob)
        rollout.values[step].copy_(values)

        step_actions = _select_step_actions(
            rollout,
            step,
            observation,
            actions,
            policy,
            opponent_pool,
            env.device,
            args.bf16
        )

        next_observation, reward, terminated, truncated, info = env.step(
            step_actions
        )
        next_observation = plain_tensor(next_observation)
        final_observation = plain_tensor(info["final_obs"])
        done = terminated | truncated

        if diagnostics is not None:
            diagnostics(
                env.transition_car_touches,
                next_observation,
                final_observation,
                env.events.score_delta,
                env.events.done,
                env.events.truncated,
                env._team_sign
            )

        _record_step_done(rollout, step, final_observation, done, truncated)
        _record_step_transitions(
            transitions,
            rollout,
            env,
            step,
            next_observation,
            final_observation,
            done,
            terminated
        )

        rollout.rewards[step].copy_(reward)
        rollout.dones[step].copy_(done)

        if opponent_pool is not None:
            opponent_pool.resample(
                done.reshape(-1, opponent_pool.n_cars).any(-1)
            )

        observation = next_observation

    if transitions is not None and transitions.rollout_backed:
        transitions.finish_rollout(observation)

    evaluate_timeouts(agent, rollout, env.device, args)

    if getattr(env, "_track_episode_reports", True):
        env.drain_episode_reports()

    return observation


def transition_score_delta(env: CARLTorchVectorEnv) -> torch.Tensor:
    score = env.events.score_delta

    return (score[:, None] * env._team_sign).reshape(-1)


def _collect_timeout_targets(
    rollout: Rollout
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if rollout.done_obs is not None:
        count = int(rollout.done_count.item())

        if not count:
            return None

        if count > len(rollout.done_obs):
            raise RuntimeError(
                f"Done observation capture overflowed ({count} > "
                f"{len(rollout.done_obs)})"
            )

        is_trunc = rollout.done_is_trunc[:count]
        indices = rollout.done_flat_idx[:count][is_trunc].long()

        if not len(indices):
            return None

        return indices, rollout.done_obs[:count][is_trunc]

    if not rollout.timeout_observations:
        return None

    actors_per_step = rollout.rewards.shape[1]
    indices = torch.cat(
        [
            actors + step * actors_per_step
            for step, actors in zip(
                rollout.timeout_steps, rollout.timeout_actors
            )
        ]
    )

    return indices, torch.cat(rollout.timeout_observations)


@torch.no_grad()
def evaluate_timeouts(
    agent:   Agent,
    rollout: Rollout,
    device:  torch.device,
    args:    Namespace
) -> None:
    """Compact once at the rollout boundary and evaluate only true timeouts."""
    targets = _collect_timeout_targets(rollout)

    if targets is None:
        return

    indices, observations = targets
    values = rollout.timeout_values.flatten()

    for start in range(0, len(indices), args.minibatch_size):
        stop = min(start + args.minibatch_size, len(indices))

        with autocast(device, args.bf16):
            result = agent.get_value(observations[start:stop])

        values[indices[start:stop]] = result.to(values.dtype)

    if rollout.done_obs is None:
        rollout.clear_timeouts()


@torch.no_grad()
def compute_gae(
    rollout:    Rollout,
    next_value: torch.Tensor,
    gamma:      float,
    gae_lambda: float
) -> None:
    advantage = torch.zeros_like(next_value)

    for step in reversed(range(rollout.rewards.shape[0])):
        continuing = (~rollout.dones[step]).float()
        reward = rollout.rewards[step] + gamma * rollout.timeout_values[step]
        delta = reward + gamma * continuing * next_value - rollout.values[step]
        advantage = delta + gamma * gae_lambda * continuing * advantage
        rollout.advantages[step].copy_(advantage)
        next_value = rollout.values[step]

    rollout.returns.copy_(rollout.advantages + rollout.values)
