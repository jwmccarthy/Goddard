import logging
import math
from argparse import Namespace
from pathlib import Path
from typing import Any

import torch
import triton
from torch.nn import functional as F

from replays.dataset import ExpertDataset, split_expert_matches
from replays.layout import BALL_SIZE, CAR_SIZE, team_scene_size
from replays.results import winning_perspectives
from training.disc_fast import DiscriminatorEngine, pack_weights
from training.discriminator import Discriminator
from training.kernels import gather_rollout_windows, require_finite
from training.rollout import Rollout

SCENE_SIZE = team_scene_size(1)
DEMO = slice(BALL_SIZE + 17, SCENE_SIZE, CAR_SIZE)


class Windows:

    def __init__(self, rollout: Rollout, stride: int, length: int) -> None:
        self.rollout = rollout
        self.stride = stride
        self.length = length
        self.span = stride * (length - 1)
        agents = rollout.observations.shape[1]
        self.prefix = rollout.observations.new_full(
            (self.span - 1, agents, SCENE_SIZE), float("nan")
        )
        self.prefix_dones = rollout.dones.new_zeros(self.prefix.shape[:2])

    def finish(self, observation: torch.Tensor) -> torch.Tensor:
        rollout = self.rollout
        self.last = observation[:, :SCENE_SIZE].contiguous()
        boundaries = torch.cat((self.prefix_dones, rollout.dones))
        self.counts = F.pad(boundaries.cumsum(0, dtype=torch.int32), (0, 0, 1, 0))

        # A demo or respawn changes the car's identity within the window.
        obs = rollout.observations
        history = torch.cat((self.prefix[..., DEMO], obs[..., DEMO]))
        successor = torch.cat((obs[1:, :, DEMO], self.last[None, :, DEMO]))
        slot = rollout.done_slot
        final = rollout.done_obs[:, DEMO][slot.clamp_min(0)]
        demo = torch.where((slot >= 0)[..., None], final, successor) > 0.5
        live = ~rollout.terminated
        end = self.counts[self.span - 1:-1]

        for offset in range(0, self.span, self.stride):
            batch = slice(offset, offset + len(live))
            previous = history[batch]
            same = (self.counts[batch] == end) & ~torch.isnan(previous[..., 0])
            changed = ((previous > 0.5) != demo).any(-1)
            live &= ~(same & changed)

        return live.flatten()

    def pairs(self, indices: torch.Tensor) -> torch.Tensor:
        rollout = self.rollout
        frames = self.prefix.new_empty(len(indices), self.length, SCENE_SIZE)

        gather_rollout_windows[(len(indices),)](
            self.prefix, rollout.observations, self.last,
            rollout.done_obs, rollout.done_slot, self.counts, indices, frames,
            *rollout.observations.shape, len(self.prefix), self.stride,
            WINDOW=self.length, SCENE=SCENE_SIZE,
            BLOCK_S=triton.next_power_of_2(SCENE_SIZE), num_warps=2
        )

        return frames

    def carry(self) -> None:
        size = len(self.prefix)

        if not size:
            return

        scenes = self.rollout.observations[..., :SCENE_SIZE]
        dones = self.rollout.dones

        if size > len(scenes):
            scenes = torch.cat((self.prefix, scenes))
            dones = torch.cat((self.prefix_dones, dones))

        self.prefix.copy_(scenes[-size:])
        self.prefix_dones.copy_(dones[-size:])


def forward_kl_rewards(
    logits: torch.Tensor,
    cap:    float
) -> tuple[torch.Tensor, torch.Tensor]:
    limit = math.log(cap)
    odds = logits.float().clamp_max(limit).exp().clamp_max(cap)

    return (odds - 1).mean(-1), logits > limit


class Imitation:

    def __init__(
        self,
        args:    Namespace,
        rollout: Rollout,
        paths:   list[Path],
        model:   Discriminator,
        payload: dict[str, Any] | None
    ) -> None:
        self.args = args
        device = rollout.observations.device
        stride = args.discriminator_decision_stride
        length = model.window_length
        self.windows = Windows(rollout, stride, length)

        fraction = args.discriminator_holdout_fraction
        train, holdout = split_expert_matches(winning_perspectives(paths), fraction)
        spacing = args.frameskip * stride
        self.experts = ExpertDataset(
            train, device, spacing, length, args.seed, args.replay_cache
        )
        logging.info("Expert windows: %s.", f"{len(self.experts.ends):,}")
        self.holdout = None

        if fraction:
            self.holdout = ExpertDataset(
                holdout, device, spacing, length, args.seed + 1, args.replay_cache,
                frame_limit=max(100_000, args.discriminator_holdout_samples * 16)
            )

        self.model = model
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=args.discriminator_learning_rate, fused=True
        )

        if payload:
            model.load_state_dict(payload["discriminator"])
            self.optimizer.load_state_dict(payload["discriminator_optimizer"])
            self.experts.load_state_dict(payload["imitation_state"]["experts"])

        self.engine = DiscriminatorEngine(args, model, self.optimizer)

    def state_dict(self) -> dict[str, Any]:
        return {
            "discriminator":           self.model.state_dict(),
            "discriminator_optimizer": self.optimizer.state_dict(),
            "imitation_state":         {"experts": self.experts.state_dict()}
        }

    def train(self, indices: torch.Tensor) -> float:
        if not len(indices):
            return 0.0

        order = indices[torch.randperm(len(indices), device=indices.device)]
        batches = order.split(self.args.discriminator_batch_size)
        total = torch.zeros((), device=indices.device)
        self.engine.found_inf.zero_()

        for batch in batches:
            generated = self.windows.pairs(batch)
            expert = self.experts.sample(len(batch))
            total += self.engine.step(generated, expert)

        if self.engine.found_inf.item():
            raise FloatingPointError("non-finite discriminator loss/gradients")

        return (total / len(batches)).item()

    def score(self, live: torch.Tensor) -> dict[str, float]:
        args = self.args
        weights = pack_weights(self.model)
        rewards = self.windows.rollout.rewards.flatten()
        size = args.discriminator_inference_microbatch_size
        raw_sum = rewards.new_zeros(())
        capped = rewards.new_zeros(())
        count = live.sum().clamp_min(1)

        for start in range(0, len(rewards), size):
            stop = min(start + size, len(rewards))
            indices = torch.arange(start, stop, device=rewards.device)
            logits = self.engine.score(self.windows.pairs(indices), weights)
            values, over = forward_kl_rewards(logits, args.discriminator_ratio_cap)
            valid = live[start:stop]
            raw = values.masked_fill(~valid, 0)
            rewards[start:stop].copy_(raw)
            raw_sum += raw.sum()
            capped += (over & valid[:, None]).sum()

        rewards.sub_(live * (raw_sum / count)).mul_(args.imitation_reward_weight)
        require_finite(rewards, "GAIfO rewards")

        return {
            "gaifo/raw_reward":      (raw_sum / (len(rewards) * args.frameskip)).item(),
            "gaifo/capped_fraction": (capped / (count * len(self.model.names))).item()
        }

    @torch.no_grad()
    def update(
        self,
        observation: torch.Tensor,
        fraction:    float,
        checkpoint:  bool
    ) -> dict[str, float]:
        start = self.args.discriminator_learning_rate
        rate = start + fraction * (self.args.discriminator_learning_rate_end - start)
        self.optimizer.param_groups[0]["lr"].fill_(rate)

        live = self.windows.finish(observation)
        indices = live.nonzero().flatten()
        metrics = {
            "gaifo/learning_rate": rate,
            "gaifo/loss":          self.train(indices)
        }
        metrics.update(self.score(live))

        if checkpoint and self.holdout is not None and len(indices):
            metrics.update(self.holdout_metrics(indices))

        self.windows.carry()

        return metrics

    def holdout_metrics(self, indices: torch.Tensor) -> dict[str, float]:
        count = min(len(indices), self.args.discriminator_holdout_samples)
        selection = torch.arange(count, device=indices.device) * len(indices) // count
        generated = self.windows.pairs(indices[selection])
        self.holdout.generator.manual_seed(self.args.seed + 1)
        expert = self.holdout.sample(count).float()
        expert.masked_fill_(torch.isnan(generated[..., :1]), float("nan"))
        pairs = torch.cat((generated, expert))
        size = self.args.discriminator_inference_microbatch_size

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = torch.cat([self.model(batch).float() for batch in pairs.split(size)])

        metrics = {"gaifo/holdout/samples_per_class": float(count)}

        for index, name in enumerate(self.model.names):
            prefix = f"gaifo/holdout/online/{name}"
            gen, exp = logits[:, index].chunk(2)
            gen_acc = (gen < 0).float().mean()
            exp_acc = (exp >= 0).float().mean()
            metrics[f"{prefix}/generated_accuracy"] = gen_acc.item()
            metrics[f"{prefix}/expert_accuracy"] = exp_acc.item()
            metrics[f"{prefix}/balanced_accuracy"] = ((gen_acc + exp_acc) / 2).item()
            metrics[f"{prefix}/generated_logit"] = gen.mean().item()
            metrics[f"{prefix}/expert_logit"] = exp.mean().item()

        return metrics
