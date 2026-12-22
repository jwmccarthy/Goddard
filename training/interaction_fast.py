from __future__ import annotations

from collections.abc import Callable

import torch
import triton
from torch import nn
from torch.nn import functional as F
from triton import language as tl

from training.interaction_targets import CLIP, HISTORY, STRIDE, Scenes
from training.kernels import adam_step, capture_cuda_graph, prepare_optimizer

HIDDEN = 256


@triton.jit
def _gru_step(
    inputs, previous, weights, bias, output, rows,
    CLIPS: tl.constexpr, H: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = m[:, None] < rows
    offset = m[:, None] * H + n[None, :]
    r = tl.full((BM, BN), 0., tl.float32)
    z = tl.full((BM, BN), 0., tl.float32)
    g = tl.full((BM, BN), 0., tl.float32)

    if previous is not None:
        for start in range(0, H, BK):
            k = start + tl.arange(0, BK)
            h = tl.load(previous + m[:, None] * H + k[None, :], mask, other=0.)
            w = weights + k[:, None] + n[None, :] * H
            r = tl.dot(h, tl.load(w), r)
            z = tl.dot(h, tl.load(w + H * H), z)
            g = tl.dot(h, tl.load(w + 2 * H * H), g)

    row = m // 3 * 16 + m % 3 * 4 if CLIPS else m
    x = inputs + row[:, None] * (3 * H) + n[None, :]
    r += tl.load(bias + n)[None, :] + tl.load(x, mask, other=0.).to(tl.float32)
    z += tl.load(bias + H + n)[None, :] + tl.load(x + H, mask, other=0.).to(tl.float32)
    g += tl.load(bias + 2 * H + n)[None, :]
    g = tl.load(x + 2 * H, mask, other=0.).to(tl.float32) + tl.sigmoid(r) * g
    candidate = 2. * tl.sigmoid(2. * g) - 1.
    old = 0.

    if previous is not None:
        old = tl.load(previous + offset, mask, other=0.).to(tl.float32)

    tl.store(output + offset, candidate + tl.sigmoid(z) * (old - candidate), mask)


@triton.jit
def _terminal_inputs(inputs, slots, final, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(slots + row)

    if slot >= 0:
        col = tl.arange(0, 1024)
        x = tl.load(final + slot * WIDTH + col, col < WIDTH)
        tl.store(inputs + row * WIDTH + col, x, col < WIDTH)


class Encoder(nn.Module):

    def __init__(self, scene: int, outputs: int) -> None:
        super().__init__()
        self.embedding = nn.Linear(scene, 64)
        self.gru = nn.GRUCell(64, HIDDEN)
        self.head = nn.Linear(HIDDEN, outputs)

    def forward(self, histories: torch.Tensor) -> torch.Tensor:
        inputs = F.gelu(self.embedding(histories))
        hidden = inputs.new_zeros(inputs.shape[1], HIDDEN)

        for step in inputs.unbind():
            hidden = self.gru(step, hidden)

        return self.head(hidden)

    def project(self, frames: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.embedding(frames))
        return F.linear(x, self.gru.weight_ih, self.gru.bias_ih)

    def predict(
        self,
        frames: torch.Tensor,
        slots:  torch.Tensor | None = None,
        final:  torch.Tensor | None = None,
        *,
        clips:  bool = False
    ) -> torch.Tensor:
        # Project each distinct frame once. Clips need three starts, rollouts every start.
        stride = 1 if clips else frames.shape[1]
        rows = len(frames) * 3 if clips else (len(frames) - HISTORY + 1) * stride
        gates = self.project(frames.flatten(0, 1))
        weight = self.gru.weight_hh.bfloat16()
        hidden = None
        buffers = [gates.new_empty(rows, HIDDEN) for _ in range(2)]

        for step in range(HISTORY):
            if slots is not None and step == HISTORY - 1:
                # Only the successor uses final_obs; other histories need the reset frame.
                _terminal_inputs[(slots.numel(),)](
                    gates[(CLIP - 1) * stride:], slots, final, 3 * HIDDEN
                )

            out = buffers[step % 2]
            _gru_step[(triton.cdiv(rows, 64), HIDDEN // 128)](
                gates[step * stride:], hidden, weight, self.gru.bias_hh, out, rows,
                clips, HIDDEN, BM=64, BN=128, BK=32, num_warps=8, num_stages=3
            )
            hidden = out

        return self.head(hidden)


class Classifier(nn.Sequential):

    def __init__(self, inputs: int) -> None:
        # A full-width temporal convolution has just one output position.
        super().__init__(nn.Linear(inputs, 128), nn.GELU(), nn.Linear(128, 1))


class Fit:

    def __init__(
        self,
        model:     nn.Module,
        optimizer: torch.optim.Adam,
        objective: Callable[[], torch.Tensor],
        max_norm:  float
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.objective = objective
        self.max_norm = max_norm
        self.found_inf = prepare_optimizer(optimizer)
        self.loss = torch.zeros_like(self.found_inf)
        self.graph = None

    @torch.enable_grad()
    def _update(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = self.objective()

        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
        adam_step(self.optimizer, self.found_inf, loss, norm)
        self.loss.copy_(loss.detach())

    def step(self) -> torch.Tensor:
        if self.graph is None:
            self.graph = capture_cuda_graph(self.loss.device, self._update, self.found_inf)

        self.graph.replay()
        return self.loss

    def check(self, name: str) -> None:
        if self.found_inf.item():
            raise FloatingPointError(f"non-finite {name} loss/gradients")


class Scorer:

    def __init__(
        self,
        scenes:  Scenes,
        encoder: Encoder,
        model:   Classifier
    ) -> None:
        self.encoder = encoder
        self.model = model
        self.scenes = scenes
        rollout = scenes.rollout
        self.chunk = min(rollout.learner_agents, max(1, 131_072 // scenes.steps))
        self.frames = scenes.frames.new_zeros(
            len(scenes.timeline), self.chunk, scenes.width
        )
        self.slots = rollout.done_slot.new_full((scenes.steps, self.chunk), -1)
        self.final = torch.empty(
            (len(rollout.done_obs), 3 * HIDDEN), dtype=torch.bfloat16, device=scenes.device
        )
        self.logits = rollout.rewards.new_empty(scenes.steps, self.chunk)
        self.graph = None

    def _score(self) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictions = self.encoder.predict(self.frames, self.slots, self.final)
            predictions = predictions.view(-1, self.chunk, predictions.shape[-1])
            windows = torch.cat([
                predictions[i:i + self.scenes.steps] for i in (0, STRIDE, 2 * STRIDE)
            ], -1)
            self.logits.copy_(self.model(windows).squeeze(-1))

    @torch.no_grad()
    def score(self) -> torch.Tensor:
        rollout = self.scenes.rollout
        count = rollout.done_size

        if count:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                frames = self.scenes.frames[self.scenes.final:self.scenes.final + count]
                self.final[:count].copy_(self.encoder.project(frames))

        if self.graph is None:
            self.graph = capture_cuda_graph(self.scenes.device, self._score)

        logits = torch.empty_like(rollout.rewards[:, :rollout.learner_agents])

        for start in range(0, rollout.learner_agents, self.chunk):
            n = min(rollout.learner_agents - start, self.chunk)
            batch = slice(start, start + n)
            self.frames[:, :n].copy_(self.scenes.timeline[:, batch])
            self.slots[:, :n].copy_(rollout.done_slot[:, batch])
            self.graph.replay()
            logits[:, batch].copy_(self.logits[:, :n])

        return logits
