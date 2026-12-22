import math
from argparse import Namespace

import carl
import torch
import triton
from triton import language as tl

from rewards.goddard import AERIAL_HEIGHT, GOAL_HEIGHT

WINDOW = 8
EGO_Z = tl.constexpr(carl.OBS_BALL + carl.OBS_POS + 2)
GROUND = tl.constexpr(carl.OBS_EGO_ON_GROUND_INDEX)
Z_SCALE = tl.constexpr(carl.OBS_POSITION_SCALE[2])
AERIAL = tl.constexpr(AERIAL_HEIGHT)
CROSSBAR = tl.constexpr(GOAL_HEIGHT)


@triton.jit
def _record_game(
    touches, obs, final, terminated, truncated,
    since_touch, progress, pending, counts,
    arenas, width, timeout_steps,
    CARS: tl.constexpr, SLOTS: tl.constexpr, STEPS: tl.constexpr, BLOCK: tl.constexpr
):
    sim = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    car = tl.arange(0, SLOTS)
    valid = sim < arenas
    mask = valid[:, None] & (car[None, :] < CARS)
    actor = sim[:, None] * CARS + car[None, :]
    goal = tl.load(terminated + sim * CARS, valid, other=0) != 0
    trunc = tl.load(truncated + sim * CARS, valid, other=0) != 0
    done = goal | trunc

    touch = tl.load(touches + actor, mask, other=0) != 0
    any_touch = tl.max(touch.to(tl.int32), axis=1) != 0
    age = tl.load(since_touch + sim, valid, other=0) + 1
    age = tl.where(any_touch, 0, age)
    timeout = trunc & (age >= timeout_steps)
    tl.store(since_touch + sim, tl.where(done, 0, age), valid)
    tl.atomic_add(counts, tl.sum(goal.to(tl.int32)))
    tl.atomic_add(counts + 1, tl.sum(done.to(tl.int32)))
    tl.atomic_add(counts + 2, tl.sum(timeout.to(tl.int32)))

    if STEPS == 0:
        return

    step = tl.load(progress + sim, valid, other=0) + 1
    complete = valid & (step == STEPS)
    clear = done | complete
    seen = touch | (tl.load(pending + actor, mask, other=0) != 0)
    tl.store(progress + sim, tl.where(clear, 0, step), valid)
    tl.store(pending + actor, seen & ~clear[:, None], mask)

    # Count each car once per eight ticks, using its height at the window end.
    contact = seen & complete[:, None]
    state = tl.where(done[:, None], final + actor * width, obs + actor * width)
    z = tl.load(state + EGO_Z, contact, other=0.) * Z_SCALE
    grounded = tl.load(state + GROUND, contact, other=0.) > 0.5
    aerial = contact & ~grounded & (z > AERIAL)
    tl.atomic_add(counts + 3, tl.sum(complete.to(tl.int32)))
    tl.atomic_add(counts + 4, tl.sum(contact.to(tl.int32)))
    tl.atomic_add(counts + 5, tl.sum(aerial.to(tl.int32)))
    tl.atomic_add(counts + 6, tl.sum((aerial & (z > CROSSBAR)).to(tl.int32)))


class GameMetrics:

    def __init__(self, args: Namespace, device: torch.device) -> None:
        self.cars = args.team_size * 2
        self.frameskip = args.frameskip
        self.steps = WINDOW // args.frameskip if WINDOW % args.frameskip == 0 else 0
        timeout_ticks = args.no_touch_timeout * carl.PHYS_TICKS_PER_SECOND
        self.timeout = math.ceil(timeout_ticks / args.frameskip)
        self.since_touch = torch.zeros(args.n_sim, dtype=torch.int32, device=device)
        self.progress = torch.zeros_like(self.since_touch)
        self.pending = torch.zeros(
            (args.n_sim, self.cars), dtype=torch.bool, device=device
        )
        self.counts = torch.zeros(7, dtype=torch.int32, device=device)
        self.ticks = 0

    def record(
        self,
        touches:    torch.Tensor,
        obs:        torch.Tensor,
        final:      torch.Tensor,
        terminated: torch.Tensor,
        truncated:  torch.Tensor
    ) -> None:
        _record_game[(triton.cdiv(len(touches), 128),)](
            touches, obs, final, terminated, truncated,
            self.since_touch, self.progress, self.pending, self.counts,
            len(touches), obs.stride(0), self.timeout,
            self.cars, triton.next_power_of_2(self.cars), self.steps, BLOCK=128
        )
        self.ticks += touches.numel() * self.frameskip

    def finish_rollout(self) -> dict[str, float]:
        goals, episodes, timeouts, windows, touches, aerial, high = self.counts.tolist()
        metrics = {
            "game/goals_per_1000_ticks": goals * (self.cars // 2) * 1000 / self.ticks
        }

        if windows:
            scale = 1000 / (windows * self.cars * WINDOW)
            metrics.update({
                "game/touches_per_1000_ticks":             touches * scale,
                "game/aerial_touches_per_1000_ticks":      aerial * scale,
                "game/low_aerial_touches_per_1000_ticks":  (aerial - high) * scale,
                "game/high_aerial_touches_per_1000_ticks": high * scale
            })

        if episodes:
            metrics["game/timeout_fraction"] = timeouts / episodes

        self.counts.zero_()
        self.ticks = 0
        return metrics
