from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
from carl.gymnasium import CARLTorchVectorEnv

from training.kernels import capture_done_obs

if TYPE_CHECKING:
    from training.game import GameMetrics
    from training.ppo import PPO


def plain_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if type(tensor) is torch.Tensor else tensor.as_subclass(torch.Tensor)


class Rollout:

    def __init__(
        self,
        steps:            int,
        agents:           int,
        observation_size: int,
        device:           torch.device,
        record_policy:    bool = False
    ) -> None:
        shape = (steps, agents)
        self.learner_agents = agents
        cap = min(steps * agents, 65_536)
        self.observations = torch.empty((*shape, observation_size), device=device)
        self.actions = torch.empty((*shape, 7), dtype=torch.uint8, device=device)
        self.log_probs = torch.empty(shape, device=device)
        self.rewards = torch.empty(shape, device=device)
        self.dones = torch.empty(shape, dtype=torch.bool, device=device)
        self.terminated = torch.empty_like(self.dones)
        self.values = torch.empty(shape, device=device)
        self.timeout_values = torch.empty(shape, device=device)
        self.advantages = torch.empty(shape, device=device)
        self.returns = torch.empty(shape, device=device)
        self.probabilities = None
        self.action_masks = None

        if record_policy:
            self.probabilities = torch.empty((*shape, 18), dtype=torch.float16, device=device)
            self.action_masks = torch.empty(shape, dtype=torch.uint8, device=device)

        self.done_obs = torch.empty((cap, observation_size), device=device)
        self.done_flat_idx = torch.empty(cap, dtype=torch.int32, device=device)
        self.done_is_trunc = torch.empty(cap, dtype=torch.bool, device=device)
        self.done_slot = torch.empty(shape, dtype=torch.int32, device=device)
        self.done_count = torch.zeros(1, dtype=torch.int32, device=device)
        self.done_size = 0

    def record_done(
        self,
        step:       int,
        final_obs:  torch.Tensor,
        terminated: torch.Tensor,
        truncated:  torch.Tensor
    ) -> None:
        self.terminated[step].copy_(terminated)
        torch.logical_or(terminated, truncated, out=self.dones[step])

        agents, width = final_obs.shape
        capture_done_obs[(agents,)](
            final_obs, self.dones[step], truncated, self.done_obs,
            self.done_flat_idx, self.done_is_trunc, self.done_slot, self.done_count,
            step, agents, width, len(self.done_obs), final_obs.stride(0),
            BLOCK_D=triton.next_power_of_2(width), num_warps=4
        )

    def evaluate_timeouts(self, ppo: PPO) -> None:
        self.done_size = count = int(self.done_count.item())
        self.timeout_values.zero_()

        if count > len(self.done_obs):
            raise RuntimeError(f"done observation buffer overflow ({count})")

        if not count:
            return

        timeouts = self.done_is_trunc[:count]
        indices = self.done_flat_idx[:count][timeouts].long()
        observations = self.done_obs[:count][timeouts]
        values = self.timeout_values.flatten()

        for start in range(0, len(indices), ppo.minibatch_size):
            batch = slice(start, start + ppo.minibatch_size)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                values[indices[batch]] = ppo.agent.get_value(observations[batch])

    @torch.no_grad()
    def collect(
        self,
        env:         CARLTorchVectorEnv,
        ppo:         PPO,
        observation: torch.Tensor,
        game:        GameMetrics
    ) -> torch.Tensor:
        self.done_count.zero_()
        self.done_slot.fill_(-1)

        for step in range(len(self.rewards)):
            self.observations[step].copy_(observation)
            actions, log_probs, values, controls = ppo.sample(observation)
            self.actions[step].copy_(actions)
            self.log_probs[step].copy_(log_probs)
            self.values[step].copy_(values)

            if self.probabilities is not None:
                self.probabilities[step].copy_(ppo.probabilities)
                self.action_masks[step].copy_(ppo.flags[:len(actions)])

            next_obs, reward, terminated, truncated, info = env.step(controls)
            observation = plain_tensor(next_obs)
            final = plain_tensor(info["final_obs"])
            game.record(env.transition_car_touches, observation, final, terminated, truncated)
            self.record_done(step, final, terminated, truncated)
            self.rewards[step].copy_(reward)

        self.evaluate_timeouts(ppo)

        return observation


@torch.no_grad()
def compute_gae(
    rollout:    Rollout,
    next_value: torch.Tensor,
    gamma:      torch.Tensor,
    gae_lambda: float
) -> None:
    advantage = torch.zeros_like(next_value)

    for step in reversed(range(len(rollout.rewards))):
        continuing = (~rollout.dones[step]).float()
        reward = rollout.rewards[step] + gamma * rollout.timeout_values[step]
        delta = reward + gamma * continuing * next_value - rollout.values[step]
        advantage = delta + gamma * gae_lambda * continuing * advantage
        rollout.advantages[step].copy_(advantage)
        next_value = rollout.values[step]

    rollout.returns.copy_(rollout.advantages + rollout.values)
