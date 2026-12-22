from argparse import Namespace

import carl
import torch
from torch import nn
from torch.nn import functional as F

from replays.layout import team_scene_size
from training.rollout import Rollout

HISTORY = 8
STRIDE = 4
CLIP = HISTORY + 2 * STRIDE
LAG = 9
HORIZON = 2 * LAG
PREFIX = CLIP - 2


class Scenes:

    def __init__(self, rollout: Rollout, team_size: int) -> None:
        self.rollout = rollout
        self.cars = team_size * 2
        self.width = team_scene_size(team_size)
        self.steps, self.agents = rollout.rewards.shape
        self.device = rollout.observations.device
        self.final = (self.steps + CLIP - 1) * self.agents
        self.frames = torch.zeros(
            (self.final + len(rollout.done_obs), self.width),
            dtype=torch.float16, device=self.device
        )
        self.timeline = self.frames[:self.final].view(-1, self.agents, self.width)
        self.boundaries = rollout.dones.new_ones(PREFIX, self.agents)
        self.history = torch.arange(HISTORY - 1, -1, -1, device=self.device) * self.agents
        self.offsets = torch.arange(CLIP, device=self.device) * self.agents

    def finish(self, observation: torch.Tensor) -> None:
        rollout = self.rollout
        self.timeline[PREFIX:-1].copy_(rollout.observations[..., :self.width])
        self.timeline[-1].copy_(observation[:, :self.width])
        count = rollout.done_size
        final = self.frames[self.final:self.final + count]
        final.copy_(rollout.done_obs[:count, :self.width])
        boundaries = torch.cat((self.boundaries, rollout.dones))
        self.counts = F.pad(boundaries.cumsum(0, dtype=torch.int32), (0, 0, 1, 0))
        self.valid = self.counts[PREFIX:-1] == self.counts[:self.steps]

    def carry(self) -> None:
        self.timeline[:PREFIX].copy_(self.timeline[-PREFIX - 1:-1])
        self.boundaries.copy_(self.rollout.dones[-PREFIX:])

    def successor(self, flat: torch.Tensor) -> torch.Tensor:
        slot = self.rollout.done_slot.flatten()[flat]
        return torch.where(slot >= 0, self.final + slot, flat + (CLIP - 1) * self.agents)

    def clips(self, flat: torch.Tensor) -> torch.Tensor:
        indices = flat[:, None] + self.offsets
        indices[:, -1] = self.successor(flat)
        return self.frames[indices]

    def indices(self, start: int, stop: int) -> torch.Tensor:
        step, column = self.valid[:, start:stop].nonzero(as_tuple=True)
        return step * self.agents + column + start

    def anchors(self, start: int, stop: int) -> torch.Tensor:
        # The final 17 draws are lookahead from the same frozen behavior policy.
        count = self.steps + 1 - HORIZON
        columns = slice(start, stop, self.cars)
        history = self.counts[PREFIX:PREFIX + count, columns]
        previous = PREFIX - HISTORY + 1
        valid = history == self.counts[previous:previous + count, columns]
        done = self.rollout.dones[:, columns].unfold(0, HORIZON, 1)
        first = done.to(torch.uint8).argmax(-1)
        first = torch.where(done.any(-1), first, HORIZON - 1)
        t = torch.arange(count, device=self.device)[:, None]
        i = torch.arange(start, stop, self.cars, device=self.device)
        flat = t * self.agents + i
        end = flat + first * self.agents
        terminal = self.rollout.terminated.flatten()[end]
        valid &= terminal | (first == HORIZON - 1)

        return torch.stack((flat, end), -1)[valid]

    def shuffle(self, anchors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Swap draws between disjoint sets of arenas, matched by ball distance.
        flat, end = anchors.unbind(-1)
        live = flat + LAG * self.agents <= end
        even = (flat % self.agents // self.cars) % 2 == 0
        frames = self.frames[flat + PREFIX * self.agents]
        distance = (frames[:, :3] - frames[:, 9:12]).float().norm(dim=-1)
        a = (live & even).nonzero().flatten()
        b = (live & ~even).nonzero().flatten()
        n = min(len(a), len(b))

        if not n:
            return anchors[:0], flat[:0]

        if len(a) > n:
            a = a[torch.randperm(len(a), device=self.device)[:n]]
        if len(b) > n:
            b = b[torch.randperm(len(b), device=self.device)[:n]]

        a = a[distance[a].argsort()]
        b = b[distance[b].argsort()]
        missing = (~live).nonzero().flatten()

        return anchors[torch.cat((a, b, missing))], flat[torch.cat((b, a, missing))]


def directions(
    inputs:     int,
    width:      int,
    coordinate: int,
    rng:        torch.Generator
) -> torch.Tensor:
    matrix = F.normalize(torch.randn(inputs, width, generator=rng), dim=0)
    matrix[:, 0] = 0
    matrix[coordinate, 0] = 1

    return matrix


class Projections(nn.Module):

    def __init__(self, args: Namespace) -> None:
        super().__init__()
        self.width = width = args.projection_width
        self.mode = args.features
        self.cars = cars = args.team_size * 2
        scene = team_scene_size(args.team_size)
        rng = torch.Generator().manual_seed(args.projection_seed)
        self.register_buffer("u", directions(18, width, carl.ACTION_BOOST_LOGIT, rng))
        self.register_buffer("v", directions(18, width, carl.ACTION_JUMP_LOGIT, rng))
        self.register_buffer("outcome", directions(scene, 32, 4, rng))
        self.register_buffer("w", directions(32, width, 0, rng))
        self.register_buffer("heads", torch.tensor([0, 3, 6, 9, 11, 13, 16]))
        self.register_buffer("players", torch.arange(cars))
        order = [[0, 1], [1, 0]] if cars == 2 else [
            [0, 1, 2, 3], [1, 0, 2, 3], [2, 3, 0, 1], [3, 2, 0, 1]
        ]
        self.register_buffer("order", torch.tensor(order))
        self.outputs = width if self.mode == "first" else (1 + cars) * width
        self.outputs += 32 if self.mode == "levels" else 0
        self.register_buffer("mean", torch.zeros(self.outputs))
        self.register_buffer("scale", torch.ones(self.outputs))

    def center(self, rollout: Rollout, flat: torch.Tensor) -> torch.Tensor:
        actions = rollout.actions.view(-1, 7)[flat].long() + self.heads
        centered = -rollout.probabilities.view(-1, 18)[flat].float()
        ones = torch.ones_like(actions, dtype=torch.float32)
        return centered.scatter_add_(-1, actions, ones)

    def targets(
        self,
        scenes:  Scenes,
        anchors: torch.Tensor,
        other:   torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat, end = anchors.unbind(-1)
        first = flat[:, None] + self.players
        final = scenes.successor(end[:, None] + self.players)
        y = scenes.frames[final].float() @ self.outcome
        single = (self.center(scenes.rollout, first) @ self.u) * (y @ self.w)
        history = first + PREFIX * scenes.agents

        if self.mode == "first":
            return history.flatten(), single.flatten(0, 1)

        lag = LAG * scenes.agents
        later = flat if other is None else other
        second = self.center(scenes.rollout, later[:, None] + self.players + lag) @ self.v
        second.masked_fill_((flat + lag > end)[:, None, None], 0)

        pairs = single[:, :, None, :] * second[:, self.order]
        targets = torch.cat((single, pairs.flatten(2)), -1)

        if self.mode == "levels":
            targets = torch.cat((targets, y), -1)

        return history.flatten(), targets.flatten(0, 1)
