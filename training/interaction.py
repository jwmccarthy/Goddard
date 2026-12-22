from __future__ import annotations

import logging
from argparse import Namespace
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from replays.dataset import ExpertDataset
from training.gaifo import forward_kl_rewards
from training.interaction_fast import Classifier, Encoder, Fit, Scorer
from training.interaction_targets import CLIP, Projections, Scenes
from training.kernels import require_finite
from training.rollout import Rollout


def partitions(arenas: int, cars: int) -> tuple[int, int, int]:
    # Keep all perspectives of a match together for the lifetime of the run.
    validation = max(2, arenas // 32)
    discriminator = max(1, arenas // 32)
    encoder = max(2, arenas // 16)
    test = arenas - validation
    train = test - encoder

    return (train - discriminator) * cars, train * cars, test * cars


def deltas(
    predictions: torch.Tensor,
    targets:     torch.Tensor,
    width:       int,
    cars:        int
) -> torch.Tensor:
    improvement = predictions * (2 * targets - predictions)
    single = improvement[:, :width].sum()

    if improvement.shape[1] == width:
        return single[None]

    same = improvement[:, width:2 * width].sum()
    cross = improvement[:, 2 * width:(1 + cars) * width].sum()
    return torch.stack((single, same, cross))


class Predictor:

    def __init__(
        self,
        args:    Namespace,
        scenes:  Scenes,
        state:   dict[str, Any] | None
    ) -> None:
        self.scenes = scenes
        self.shuffled = args.features == "shuffled"
        device = scenes.device
        self.projections = Projections(args).to(device)
        self.model = Encoder(scenes.width, self.projections.outputs).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=args.encoder_learning_rate, fused=True
        )
        self.calibrated = False

        if state:
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.projections.load_state_dict(state["projections"])
            self.calibrated = state["calibrated"]

        self.fit = Fit(self.model, self.optimizer, self.objective, args.max_gradient_norm)
        self.optimizer.param_groups[0]["lr"].fill_(args.encoder_learning_rate)
        self.size = args.encoder_batch_size // scenes.cars
        self.anchors = torch.zeros((self.size, 2), dtype=torch.long, device=device)
        self.other = self.anchors.new_zeros(self.size) if self.shuffled else None
        self.rows = torch.arange(self.size * scenes.cars, device=device)
        self.count = self.rows.new_zeros(())

    def state_dict(self) -> dict[str, Any]:
        return {
            "model":       self.model.state_dict(),
            "optimizer":   self.optimizer.state_dict(),
            "projections": self.projections.state_dict(),
            "calibrated":  self.calibrated
        }

    def calibrate(self, anchors: torch.Tensor, other: torch.Tensor | None) -> None:
        p = self.projections
        total = torch.zeros_like(p.mean)
        squares = torch.zeros_like(p.mean)

        for start in range(0, len(anchors), self.size):
            batch = slice(start, start + self.size)
            later = other[batch] if other is not None else None
            _, targets = p.targets(self.scenes, anchors[batch], later)
            total.add_(targets.sum(0))
            squares.add_(targets.square().sum(0))

        count = len(anchors) * self.scenes.cars
        p.mean.copy_(total / count)
        p.scale.copy_((squares / count - p.mean.square()).clamp_min_(1e-10).sqrt_())
        self.calibrated = True

    def objective(self) -> torch.Tensor:
        p = self.projections

        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            ends, targets = p.targets(self.scenes, self.anchors, self.other)
            histories = self.scenes.frames[ends - self.scenes.history[:, None]]
            targets = (targets - p.mean) / p.scale

        loss = (self.model(histories).float() - targets).square().mean(1)
        return loss.masked_fill(self.rows >= self.count, 0).sum() / self.count

    def train(self, anchors: torch.Tensor) -> dict[str, float]:
        other = None

        if self.shuffled:
            anchors, other = self.scenes.shuffle(anchors)

        if not len(anchors):
            return {}

        if not self.calibrated:
            self.calibrate(anchors, other)

        order = torch.randperm(len(anchors), device=anchors.device)
        total = torch.zeros_like(self.fit.loss)

        for batch in order.split(self.size):
            n = len(batch)
            self.anchors[:n].copy_(anchors[batch])
            self.count.fill_(n * self.scenes.cars)

            if self.shuffled:
                self.other[:n].copy_(other[batch])

            total.add_(self.fit.step(), alpha=n)

        self.fit.check("interaction encoder")
        return {
            "encoder/mse":     (total / len(anchors)).item(),
            "encoder/samples": len(anchors) * self.scenes.cars
        }

    def evaluate(self, anchors: torch.Tensor) -> dict[str, float]:
        if not self.calibrated:
            return {}

        p = self.projections
        scenes = self.scenes
        other = None

        if p.mode != "first":
            anchors, other = scenes.shuffle(anchors)

        if not len(anchors):
            return {}

        totals = torch.zeros(5, device=scenes.device)
        size = max(self.size, 32_768 // scenes.cars)

        for start in range(0, len(anchors), size):
            batch = slice(start, start + size)
            ends, real = p.targets(scenes, anchors[batch])
            histories = scenes.frames[ends - scenes.history[:, None]]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = self.model.predict(histories).float() * p.scale + p.mean

            delta = deltas(prediction, real, p.width, p.cars)
            totals[:len(delta)] += delta

            if other is not None:
                _, shuffled = p.targets(scenes, anchors[batch], other[batch])
                totals[3:] += deltas(prediction, shuffled, p.width, p.cars)[1:]

        require_finite(totals, "held-out prediction deltas")
        names = ["first"]

        if other is not None:
            names.extend(("self", "cross", "shuffled_self", "shuffled_cross"))

        means = totals / (len(anchors) * p.cars)
        return {f"delta/{k}": v for k, v in zip(names, means.tolist())}


def predictable(metrics: dict[str, float]) -> bool:
    if "delta/shuffled_cross" not in metrics:
        return False

    pairs = metrics["delta/self"] + metrics["delta/cross"]
    control = metrics["delta/shuffled_self"] + metrics["delta/shuffled_cross"]
    return pairs > max(0., control)


class Interaction:

    def __init__(
        self,
        args:    Namespace,
        rollout: Rollout,
        paths:   list[Path],
        holdout: list[Path],
        payload: dict[str, Any] | None
    ) -> None:
        self.args = args
        self.scenes = scenes = Scenes(rollout, args.team_size)
        self.learners, self.train_start, self.test_start = partitions(args.n_sim, scenes.cars)
        rollout.learner_agents = self.learners
        self.gated = args.require_predictability and args.features in ("paired", "levels")
        self.passed = False
        self.policy_enabled = False
        self.policy_steps = 0
        self.predictor = self.scorer = None
        device = scenes.device
        inputs = CLIP * scenes.width

        if args.features != "raw":
            state = payload["predictor"] if payload else None
            self.predictor = Predictor(args, scenes, state)
            inputs = 3 * self.predictor.projections.outputs

        self.model = Classifier(inputs).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=args.discriminator_learning_rate, fused=True
        )
        self.experts = self.holdout = None

        if not args.encoder_only:
            self.experts = ExpertDataset(
                paths, device, args.frameskip, CLIP, args.seed, args.replay_cache,
                team_size=args.team_size
            )
            logging.info("Expert windows: %s.", f"{len(self.experts.ends):,}")

            if args.discriminator_holdout_fraction:
                self.holdout = ExpertDataset(
                    holdout, device, args.frameskip, CLIP, args.seed + 1, args.replay_cache,
                    frame_limit=max(100_000, args.discriminator_holdout_samples * CLIP),
                    team_size=args.team_size
                )

        if payload:
            self.model.load_state_dict(payload["discriminator"])
            self.optimizer.load_state_dict(payload["discriminator_optimizer"])
            self.passed = payload["predictable"]
            self.policy_steps = payload["policy_steps"]

            if self.experts is not None and payload["experts"] is not None:
                self.experts.load_state_dict(payload["experts"])

        if self.predictor and not args.encoder_only:
            self.scorer = Scorer(scenes, self.predictor.model, self.model)

        if self.gated and not self.passed and not args.encoder_only:
            logging.info("Policy frozen until held-out pairs beat zero and shuffled draws.")

        self.fit = Fit(self.model, self.optimizer, self.objective, args.max_gradient_norm)
        capacity = (self.train_start - self.learners) * scenes.steps
        self.size = min(args.discriminator_batch_size, capacity)
        self.clips = scenes.frames.new_zeros(2, self.size, CLIP, scenes.width)
        labels = torch.arange(2, device=device, dtype=torch.float32)
        self.labels = labels[:, None].expand(-1, self.size)
        self.rows = torch.arange(self.size, device=device)
        self.count = self.rows.new_zeros(())

    def state_dict(self) -> dict[str, Any]:
        return {
            "predictor":               self.predictor.state_dict() if self.predictor else None,
            "discriminator":           self.model.state_dict(),
            "discriminator_optimizer": self.optimizer.state_dict(),
            "experts":                 self.experts.state_dict() if self.experts else None,
            "predictable":             self.passed,
            "policy_steps":            self.policy_steps
        }

    @torch.no_grad()
    def features(self, clips: torch.Tensor) -> torch.Tensor:
        if self.predictor is None:
            return clips.flatten(1)

        return self.predictor.model.predict(clips, clips=True).view(len(clips), -1)

    def objective(self) -> torch.Tensor:
        inputs = self.features(self.clips.flatten(0, 1))
        logits = self.model(inputs).float().view_as(self.labels)
        loss = F.binary_cross_entropy_with_logits(logits, self.labels, reduction="none")
        return loss.masked_fill(self.rows >= self.count, 0).sum() / (2 * self.count)

    def train(self, indices: torch.Tensor) -> float:
        total = torch.zeros_like(self.fit.loss)
        order = indices[torch.randperm(len(indices), device=indices.device)]

        for batch in order.split(self.size):
            n = len(batch)
            self.count.fill_(n)
            self.clips[0, :n].copy_(self.scenes.clips(batch))
            self.clips[1, :n].copy_(self.experts.sample(n))
            total.add_(self.fit.step(), alpha=n)

        self.fit.check("interaction discriminator")
        return (total / len(indices)).item()

    def classify(self, clips: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(self.features(clips)).float().flatten()

    def score(self) -> dict[str, float]:
        scenes = self.scenes
        valid = scenes.valid[:, :self.learners]
        rewards = scenes.rollout.rewards
        rewards.zero_()

        if self.scorer:
            logits = self.scorer.score()
        else:
            logits = torch.zeros_like(valid, dtype=torch.float32)
            indices = scenes.indices(0, self.learners)

            for batch in indices.split(self.size):
                if len(batch):
                    logits[batch // scenes.agents, batch % scenes.agents] = self.classify(
                        scenes.clips(batch)
                    )

        raw, over = forward_kl_rewards(logits[..., None], self.args.discriminator_ratio_cap)
        count = valid.sum().clamp_min(1)
        mean = raw.masked_fill(~valid, 0).sum() / count
        rewards[:, :self.learners].copy_((raw - mean).masked_fill_(~valid, 0))
        require_finite(rewards, "interaction rewards")

        return {
            "interaction/raw_reward":      mean.item(),
            "interaction/capped_fraction": ((over.squeeze(-1) & valid).sum() / count).item(),
            "interaction/valid_fraction":  valid.float().mean().item()
        }

    def holdout_metrics(self) -> dict[str, float]:
        indices = self.scenes.indices(self.test_start, self.scenes.agents)
        n = min(len(indices), self.args.discriminator_holdout_samples)

        if not n:
            return {}

        selection = torch.arange(n, device=indices.device) * len(indices) // n
        generated = self.scenes.clips(indices[selection])
        self.holdout.generator.manual_seed(self.args.seed + 1)
        expert = self.holdout.sample(n)
        gen, exp = self.classify(torch.cat((generated, expert))).chunk(2)
        accuracy = ((gen < 0).float().mean() + (exp >= 0).float().mean()) / 2

        return {
            "interaction/holdout/accuracy":        accuracy.item(),
            "interaction/holdout/generated_logit": gen.mean().item(),
            "interaction/holdout/expert_logit":    exp.mean().item()
        }

    @torch.no_grad()
    def update(
        self,
        observation: torch.Tensor,
        fraction:    float,
        checkpoint:  bool
    ) -> dict[str, float]:
        scenes = self.scenes
        scenes.finish(observation)
        metrics = {}

        if self.predictor:
            train = scenes.anchors(self.train_start, self.test_start)
            test = scenes.anchors(self.test_start, scenes.agents)
            metrics.update(self.predictor.train(train))
            metrics.update(self.predictor.evaluate(test))
            if not self.passed and predictable(metrics):
                self.passed = True

                if self.gated and not self.args.encoder_only:
                    logging.info("Held-out pair check passed. Starting PPO.")

        ready = not self.gated or self.passed
        trained = self.predictor is None or self.predictor.calibrated
        self.policy_enabled = ready and trained and not self.args.encoder_only

        if self.policy_enabled:
            indices = scenes.indices(self.learners, self.train_start)
            live = scenes.valid[:, :self.learners]
            self.policy_enabled = bool(len(indices)) and bool(live.any())

        if self.policy_enabled:
            start = self.args.discriminator_learning_rate
            rate = start + fraction * (self.args.discriminator_learning_rate_end - start)
            self.optimizer.param_groups[0]["lr"].fill_(rate)
            metrics["interaction/learning_rate"] = rate
            metrics["interaction/loss"] = self.train(indices)
            metrics.update(self.score())
            self.policy_steps += self.learners * scenes.steps

            if checkpoint and self.holdout is not None:
                metrics.update(self.holdout_metrics())

        metrics["interaction/policy_enabled"] = float(self.policy_enabled)
        metrics["interaction/predictable"] = float(self.passed)
        metrics["interaction/policy_steps"] = self.policy_steps
        scenes.carry()
        return metrics
