from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from replays.dataset import ExpertDataset
from replays.layout import BALL_SIZE, CAR_SIZE, team_scene_size
from training.discriminator import (
    add_motion_noise,
    balanced_pair_batch,
    mirror_scene_pairs,
    polyak_update,
    score_discriminator_logits,
)
from training.kernels import gather_rollout_windows
from training.tensors import (
    autocast,
    compilation_mode,
    configure_compilation_warnings,
    require_finite,
)

if TYPE_CHECKING:
    from training.rollout import Rollout


def demo_transition_mask(pairs: torch.Tensor, n_cars: int) -> torch.Tensor:
    """True for windows where any car's demo state changes across live frames."""
    live = ~torch.isnan(pairs[..., 0])
    end = BALL_SIZE + n_cars * CAR_SIZE
    cars = pairs[..., BALL_SIZE:end].unflatten(-1, (n_cars, CAR_SIZE))
    demoed = cars[..., 17] > 0.5
    has_demo = (demoed & live[..., None]).any(1)
    has_alive = ((~demoed) & live[..., None]).any(1)

    return (has_demo & has_alive).any(-1)


def strided_pairs(
    frames:       torch.Tensor,
    reset_counts: torch.Tensor,
    successors:   torch.Tensor,
    offsets:      torch.Tensor,
    span:         int,
    indices:      torch.Tensor
) -> torch.Tensor:
    actors = successors.shape[1]
    step, actor = indices // actors, indices % actors

    end = step + span
    frame_steps = step[:, None] + offsets
    counts = reset_counts[end - 1, actor]

    crossed_reset = (
        reset_counts[frame_steps, actor[:, None]] != counts[:, None]
    )

    previous = frames[frame_steps, actor[:, None]].masked_fill(
        crossed_reset[..., None],
        float("nan")
    )

    return torch.cat((previous, successors[step, actor][:, None]), 1)


class TransitionPairs:
    """Strided frame windows with reset-aware history across rollouts."""

    def __init__(
        self,
        observation:   torch.Tensor,
        steps:         int,
        scene_size:    int,
        stride:        int,
        window_length: int = 2,
        *,
        mask_demo_transitions: bool = False,
        n_cars:                int | None = None,
        compile:               bool = False,
        autotune:              bool = False,
        rollout:               Rollout | None = None
    ) -> None:
        self.scene_size = scene_size
        self.stride = stride
        self.window_length = window_length
        self.span = stride * (window_length - 1)
        self.n_cars = (
            n_cars
            if n_cars is not None
            else (scene_size - BALL_SIZE) // CAR_SIZE
        )
        self.mask_demo_transitions = bool(mask_demo_transitions)

        self.rollout_backed = (
            rollout is not None
            and observation.device.type == "cuda"
            and rollout.done_obs is not None
        )
        self._rollout = rollout if self.rollout_backed else None

        if self.rollout_backed:
            assert rollout is not None
            obs_dtype = rollout.observations.dtype
            self.scenes = rollout.observations[:, :, :scene_size]
            self.successors = None
            self.dones = rollout.dones
            self.last_scene = torch.empty(
                (len(observation), scene_size),
                dtype=obs_dtype,
                device=observation.device
            )
            prefix_dtype = obs_dtype
        else:
            self.scenes = observation.new_empty(
                (steps, len(observation), scene_size)
            )
            self.successors = torch.empty_like(self.scenes)
            self.dones = torch.zeros(
                self.scenes.shape[:2],
                dtype=torch.bool,
                device=observation.device
            )
            self.last_scene = None
            prefix_dtype = observation.dtype

        self.terminated = torch.zeros_like(self.dones)
        self.score_deltas = observation.new_zeros(self.dones.shape)

        self.prefix = torch.full(
            (self.span - 1, len(observation), scene_size),
            float("nan"),
            dtype=prefix_dtype,
            device=observation.device
        )

        self.prefix_dones = torch.zeros(
            self.prefix.shape[:2],
            dtype=torch.bool,
            device=observation.device
        )

        self.offsets = torch.arange(
            0, self.span, stride, device=observation.device
        )

        self.started = False
        self.frames = self.reset_counts = None
        self.gather = strided_pairs

        if compile and not self.rollout_backed:
            self.gather = torch.compile(
                strided_pairs,
                fullgraph=True,
                mode=compilation_mode(cuda_graphs=False, autotune=autotune),
                dynamic=True
            )

    @classmethod
    def from_args(
        cls,
        args:        Namespace,
        observation: torch.Tensor,
        *,
        rollout:     Rollout | None = None
    ) -> TransitionPairs:
        mask_demos = bool(
            getattr(args, "discriminator_mask_demo_transitions", False)
        )
        return cls(
            observation,
            args.rollout,
            team_scene_size(args.team_size),
            args.discriminator_decision_stride,
            args.discriminator_window_length,
            mask_demo_transitions=mask_demos,
            n_cars=args.team_size * 2,
            compile=args.compile,
            autotune=args.compile_autotune,
            rollout=rollout
        )

    def carry_history(self) -> None:
        self.frames = self.reset_counts = None

        if not self.started or not len(self.prefix):
            self.started = True

            return

        if len(self.prefix) <= len(self.scenes):
            self.prefix.copy_(self.scenes[-len(self.prefix) :])
            self.prefix_dones.copy_(self.dones[-len(self.prefix) :])

            return

        history = torch.cat((self.prefix, self.scenes))
        self.prefix.copy_(history[-len(self.prefix) :])
        self.prefix_dones.copy_(
            torch.cat((self.prefix_dones, self.dones))[-len(self.prefix) :]
        )

    def record_meta(
        self,
        step:        int,
        terminated:  torch.Tensor,
        score_delta: torch.Tensor
    ) -> None:
        self.terminated[step].copy_(terminated)
        self.score_deltas[step].copy_(score_delta)

    def finish_rollout(self, observation: torch.Tensor) -> None:
        assert self.last_scene is not None
        self.last_scene.copy_(observation[:, : self.scene_size])

    def record(
        self,
        step:              int,
        observation:       torch.Tensor,
        next_observation:  torch.Tensor,
        final_observation: torch.Tensor,
        done:              torch.Tensor,
        terminated:        torch.Tensor,
        score_delta:       torch.Tensor
    ) -> None:
        if step == 0:
            self.carry_history()

        self.scenes[step].copy_(observation[:, : self.scene_size])

        self.successors[step].copy_(
            torch.where(
                done[:, None],
                final_observation[:, : self.scene_size],
                next_observation[:, : self.scene_size]
            )
        )

        self.dones[step].copy_(done)
        self.terminated[step].copy_(terminated)
        self.score_deltas[step].copy_(score_delta)

    def ensure_reset_counts(self) -> torch.Tensor:
        if self.reset_counts is None:
            boundaries = torch.cat((self.prefix_dones, self.dones))
            self.reset_counts = F.pad(
                boundaries.to(torch.int32).cumsum(0, dtype=torch.int32),
                (0, 0, 1, 0)
            )

        return self.reset_counts

    def _demo_history_rollout(
        self,
        demo_cols: list[int],
        steps:     int,
        agents:    int
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        assert self._rollout is not None
        assert self.last_scene is not None
        assert self._rollout.done_obs is not None
        assert self._rollout.done_slot is not None

        obs = self._rollout.observations
        hist_demo = torch.cat(
            (self.prefix[:, :, demo_cols] > 0.5, obs[:, :, demo_cols] > 0.5),
            0
        )
        hist_valid = torch.cat(
            (~torch.isnan(self.prefix[:, :, 0]), ~torch.isnan(obs[:, :, 0])),
            0
        )
        next_demo = torch.cat(
            (
                obs[1:, :, demo_cols] > 0.5,
                self.last_scene[None, :, demo_cols] > 0.5
            ),
            0
        )

        slot = self._rollout.done_slot.view(steps, agents)
        done_demo = (
            self._rollout.done_obs[slot.clamp_min(0)][..., demo_cols] > 0.5
        )
        succ_demo = torch.where((slot >= 0)[..., None], done_demo, next_demo)
        succ_valid = torch.ones(
            (steps, agents), dtype=torch.bool, device=obs.device
        )

        return (
            hist_demo,
            hist_valid,
            succ_demo,
            succ_valid,
            self.ensure_reset_counts()
        )

    def _demo_history_buffered(
        self,
        demo_cols: list[int]
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        assert self.successors is not None

        if self.frames is None:
            self.frames = torch.cat((self.prefix, self.scenes))
            boundaries = torch.cat((self.prefix_dones, self.dones))
            self.reset_counts = F.pad(
                boundaries.long().cumsum(0), (0, 0, 1, 0)
            )

        assert self.reset_counts is not None

        return (
            self.frames[:, :, demo_cols] > 0.5,
            ~torch.isnan(self.frames[:, :, 0]),
            self.successors[:, :, demo_cols] > 0.5,
            ~torch.isnan(self.successors[:, :, 0]),
            self.reset_counts
        )

    def demo_transitions(self) -> torch.Tensor:
        """Per-(step, actor) mask of windows crossing any car's demo boundary."""
        steps, agents = self.dones.shape
        demo_cols = [
            BALL_SIZE + 17 + car * CAR_SIZE for car in range(self.n_cars)
        ]

        if self.rollout_backed:
            hist_demo, hist_valid, succ_demo, succ_valid, reset_counts = (
                self._demo_history_rollout(demo_cols, steps, agents)
            )
        else:
            hist_demo, hist_valid, succ_demo, succ_valid, reset_counts = (
                self._demo_history_buffered(demo_cols)
            )

        first_idx = torch.arange(steps, device=hist_demo.device)
        end_count = reset_counts[first_idx + self.span - 1]

        has_demo = succ_demo & succ_valid[..., None]
        has_alive = (~succ_demo) & succ_valid[..., None]

        for offset in range(0, self.span, self.stride):
            t = first_idx + offset
            same = (reset_counts[t] == end_count) & hist_valid[t]
            demo = hist_demo[t]
            has_demo = has_demo | (demo & same[..., None])
            has_alive = has_alive | ((~demo) & same[..., None])

        return (has_demo & has_alive).any(-1)

    def pairs(self, indices: torch.Tensor) -> torch.Tensor:
        if self.rollout_backed:
            assert self._rollout is not None
            assert self.last_scene is not None
            assert self._rollout.done_obs is not None
            assert self._rollout.done_slot is not None

            return gather_rollout_windows(
                self.prefix,
                self._rollout.observations,
                self.last_scene,
                self._rollout.done_obs,
                self._rollout.done_slot,
                self.ensure_reset_counts(),
                self.stride,
                self.window_length,
                indices,
                self.scene_size
            )

        if self.frames is None:
            self.frames = torch.cat((self.prefix, self.scenes))
            boundaries = torch.cat((self.prefix_dones, self.dones))

            self.reset_counts = F.pad(
                boundaries.long().cumsum(0), (0, 0, 1, 0)
            )

        return self.gather(
            self.frames,
            self.reset_counts,
            self.successors,
            self.offsets,
            self.span,
            indices
        )


def generated_training_indices(
    rollout: Rollout,
    scenes:  TransitionPairs
) -> torch.Tensor:
    # CARL kickoffs are immediately controllable, including stationary poses.
    valid = ~scenes.terminated

    if getattr(scenes, "mask_demo_transitions", False):
        valid &= ~scenes.demo_transitions()

    if rollout.learner_mask is not None:
        valid &= rollout.learner_mask

    return valid.flatten().nonzero().flatten()


def discriminator_loss(
    discriminator: nn.Module,
    pairs:         torch.Tensor,
    labels:        torch.Tensor,
    amp:           bool
) -> torch.Tensor:
    objective = F.mse_loss if amp else F.binary_cross_entropy_with_logits
    logits = discriminator(pairs).float()

    labels = labels[:, None].expand_as(logits)

    return objective(logits, labels) * (1 if amp else 2)


def gathered_discriminator_loss(
    discriminator: nn.Module,
    pairs:         torch.Tensor,
    labels:        torch.Tensor,
    indices:       torch.Tensor,
    amp:           bool
) -> torch.Tensor:
    """Gather inside the compiled forward so indexing fuses with loss work."""

    return discriminator_loss(
        discriminator, pairs[indices], labels[indices], amp
    )


def discriminator_batch(
    generated:     torch.Tensor,
    expert:        torch.Tensor,
    n_cars:        int,
    noise_scale:   float,
    angular_scale: float,
    mirror:        bool,
    amp:           bool,
    boost_scale:   float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = add_motion_noise(
        balanced_pair_batch(generated, expert),
        n_cars,
        noise_scale,
        angular_scale,
        boost_scale
    )

    if mirror:
        pairs = mirror_scene_pairs(pairs, n_cars)

    count = len(generated)
    labels = torch.cat((pairs.new_zeros(count), pairs.new_ones(count)))

    if amp:
        labels = 2 * labels - 1

    return pairs, labels


class DiscriminatorFunctions(NamedTuple):

    loss:         Callable
    reward_model: nn.Module
    batch:        Callable = discriminator_batch
    noise:        Callable = add_motion_noise


def compile_discriminator_functions(
    discriminator: nn.Module,
    target:        nn.Module | None,
    args:          Namespace
) -> DiscriminatorFunctions:
    reward_model = target if target is not None else discriminator

    if not args.compile:
        return DiscriminatorFunctions(
            gathered_discriminator_loss, reward_model
        )

    configure_compilation_warnings()

    autotune = args.compile_autotune

    # Outputs here must survive later calls (backward tensors across
    # accumulation microbatches, batches across sampling), so no CUDA graphs.
    def compiled(function: Callable) -> Callable:
        return torch.compile(
            function,
            fullgraph=True,
            mode=compilation_mode(cuda_graphs=False, autotune=autotune),
            dynamic=True
        )

    return DiscriminatorFunctions(
        compiled(gathered_discriminator_loss),
        torch.compile(
            reward_model,
            fullgraph=True,
            mode=compilation_mode(
                cuda_graphs=args.cuda_graphs,
                autotune=autotune
            ),
            dynamic=True
        ),
        compiled(discriminator_batch),
        compiled(add_motion_noise)
    )


def train_discriminator_batch(
    discriminator: nn.Module,
    optimizer:     torch.optim.Optimizer,
    generated:     torch.Tensor,
    expert:        torch.Tensor,
    args:          Namespace,
    target:        nn.Module | None,
    loss_function: Callable,
    batch:         Callable = discriminator_batch
) -> torch.Tensor:
    count = len(generated)

    pairs, labels = batch(
        generated,
        expert,
        args.team_size * 2,
        args.discriminator_motion_noise_scale,
        args.discriminator_angular_noise_scale,
        args.discriminator_mirror,
        args.discriminator_amp_reward,
        getattr(args, "discriminator_boost_noise_scale", 0.0)
    )

    optimizer.zero_grad(set_to_none=True)

    total = pairs.new_zeros(())
    microbatch = args.discriminator_update_microbatch_size

    for start in range(0, count, microbatch):
        stop = min(start + microbatch, count)

        indices = torch.cat(
            (
                torch.arange(start, stop, device=pairs.device),
                torch.arange(count + start, count + stop, device=pairs.device)
            )
        )

        with autocast(pairs.device, args.bf16):
            torch.compiler.cudagraph_mark_step_begin()

            loss = loss_function(
                discriminator,
                pairs,
                labels,
                indices,
                args.discriminator_amp_reward
            )

            loss = loss * ((stop - start) / count)

        loss.backward()

        total += loss.detach()

    norm = nn.utils.clip_grad_norm_(
        discriminator.parameters(),
        args.max_gradient_norm,
        error_if_nonfinite=False
    )

    require_finite(torch.stack((total, norm)), "discriminator loss/gradients")

    optimizer.step()

    if target is not None:
        polyak_update(target, discriminator, args.discriminator_target_tau)

    return total


def discriminator_batches(
    indices: torch.Tensor,
    args:    Namespace
) -> Iterator[torch.Tensor]:
    for _ in range(args.discriminator_updates):
        order = indices[
            torch.randperm(len(indices), device=indices.device)
        ]

        yield from order.split(args.discriminator_batch_size)


def update_discriminator(
    discriminator: nn.Module,
    optimizer:     torch.optim.Optimizer,
    experts:       ExpertDataset,
    scenes:        TransitionPairs,
    train:         torch.Tensor,
    args:          Namespace,
    target:        nn.Module | None,
    loss_function: Callable,
    batch:         Callable = discriminator_batch
) -> dict[str, float]:
    total = torch.zeros((), device=train.device)
    updates = 0

    for indices in discriminator_batches(train, args):
        if not len(indices):
            continue

        total += train_discriminator_batch(
            discriminator,
            optimizer,
            scenes.pairs(indices),
            experts.sample(len(indices)),
            args,
            target,
            loss_function,
            batch
        )

        updates += 1

    return {"discriminator/train_loss": (total / max(updates, 1)).item()}


@torch.no_grad()
def score_imitation_rewards(
    scenes:      TransitionPairs,
    rollout:     Rollout,
    args:        Namespace,
    eval_logits: Callable[[torch.Tensor], torch.Tensor]
) -> dict[str, float]:
    """Accumulate discriminator imitation rewards, zero-centering, and metrics."""
    rewards = rollout.rewards.flatten()

    if args.gameplay_reward_weight:
        rewards.mul_(args.gameplay_reward_weight)
    else:
        rewards.zero_()

    reward_sum = rewards.new_zeros(())
    raw_reward_sum = rewards.new_zeros(())
    capped = rewards.new_zeros(())
    live_ratios = rewards.new_zeros(())

    size = args.discriminator_inference_microbatch_size
    n_cars = args.team_size * 2
    uses_ratio_cap = args.discriminator_forward_kl_reward or getattr(
        args, "discriminator_hellinger_reward", False
    )
    live_all = (
        torch.empty(len(rewards), dtype=torch.bool, device=rewards.device)
        if uses_ratio_cap else None
    )
    live_count = rewards.new_zeros(())
    terminated = scenes.terminated.flatten()

    for start in range(0, len(rewards), size):
        stop = min(start + size, len(rewards))
        indices = torch.arange(start, stop, device=rewards.device)
        generated = scenes.pairs(indices)

        logits = eval_logits(generated)
        values, over_cap = score_discriminator_logits(logits, args)
        live = ~terminated[start:stop]

        if getattr(scenes, "mask_demo_transitions", False):
            live = live & ~demo_transition_mask(generated, n_cars)

        if live_all is not None:
            live_all[start:stop] = live
            live_count += live.sum()

        raw = values.masked_fill(~live, 0)
        imitation = raw * args.imitation_reward_weight

        rewards[start:stop] += imitation
        reward_sum += imitation.sum()
        raw_reward_sum += raw.sum()

        if over_cap is not None:
            capped += (over_cap & live[:, None]).sum()
            live_ratios += live.sum() * over_cap.shape[-1]

    if live_all is not None:
        # Adaptively zero-center ratio-capped rewards (Hellinger & forward-KL)
        # across live rollout frames so E[R] = 0 with no negative tail bias.
        mean_raw = raw_reward_sum / live_count.clamp_min(1)
        shift = mean_raw * args.imitation_reward_weight
        rewards.sub_(live_all.to(rewards.dtype) * shift)
        reward_sum = reward_sum - live_count * shift

    goal_weight = rewards.new_tensor(args.goal_reward_weight)
    rollout.rewards.add_(scenes.score_deltas * goal_weight)
    require_finite(rollout.rewards, "GAIfO rewards")

    ticks = len(rewards) * args.frameskip
    metrics = {
        "imitation/reward_per_tick":     (reward_sum / ticks).item(),
        "imitation/raw_reward_per_tick": (raw_reward_sum / ticks).item(),
        "imitation/reward_weight":       args.imitation_reward_weight,
        "imitation/goal_weight":         goal_weight.item()
    }

    if uses_ratio_cap:
        fraction = capped / live_ratios.clamp_min(1)
        metrics["imitation/ratio_capped_fraction"] = fraction.item()

    return metrics


@torch.no_grad()
def imitation_rewards(
    reward_model: nn.Module,
    scenes:       TransitionPairs,
    rollout:      Rollout,
    args:         Namespace,
    noise:        Callable = add_motion_noise
) -> dict[str, float]:
    n_cars = args.team_size * 2
    motion = args.discriminator_motion_noise_scale
    angular = args.discriminator_angular_noise_scale
    boost = getattr(args, "discriminator_boost_noise_scale", 0.0)
    device = rollout.rewards.device

    def eval_logits(generated: torch.Tensor) -> torch.Tensor:
        pairs = noise(generated, n_cars, motion, angular, boost)

        with autocast(device, args.bf16):
            torch.compiler.cudagraph_mark_step_begin()

            return reward_model(pairs)

    return score_imitation_rewards(scenes, rollout, args, eval_logits)
