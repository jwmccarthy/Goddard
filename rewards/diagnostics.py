from __future__ import annotations

import carl
import torch
from carl.gymnasium.state import StepContext

from rewards.goddard import GoddardReward
from training.kernels import record_diagnostics_fused

TOUCH_WINDOW_TICKS = 8
CROSSBAR_HEIGHT = 642.775


class GameplayDiagnostics:
    """Goddard rewards and the gameplay counters shown in training logs."""

    def __init__(
        self,
        n_sim:                  int,
        n_cars:                 int,
        device:                 torch.device,
        frameskip:              int,
        no_touch_timeout_steps: int = 0,
        shaping:                bool = False
    ) -> None:
        self.n_cars = n_cars
        self.frameskip = frameskip
        self.no_touch_timeout_steps = no_touch_timeout_steps

        self._z_index = int(carl.OBS_BALL + carl.OBS_POS + 2)
        self._ground_index = int(carl.OBS_EGO_ON_GROUND_INDEX)
        self._z_scale = float(carl.OBS_POSITION_SCALE[2])

        self.reward = GoddardReward(n_sim, n_cars, device) if shaping else None
        self.touch_steps = torch.zeros(n_sim, dtype=torch.long, device=device)
        self.fixed_touch_windows = frameskip in (1, 2, 4, 8)
        self.window_ticks = torch.zeros(
            n_sim, dtype=torch.long, device=device
        )
        self.window_touches = torch.zeros(
            (n_sim, n_cars), dtype=torch.bool, device=device
        )

        count_names = (
            "steps",
            "touches",
            "aerial_touches",
            "touch_windows",
            "low_aerial_touches",
            "high_aerial_touches",
            "goals_for",
            "episodes",
            "timeouts"
        )

        self._counts_vec = torch.zeros(len(count_names), device=device)
        self.counts = {
            name: self._counts_vec[index]
            for index, name in enumerate(count_names)
        }

    @torch.no_grad()
    def __call__(self, context: StepContext) -> torch.Tensor:
        current = context.current
        self.record_step(
            current.car_ball_touches,
            current.car_position[..., 2],
            current.car_on_ground,
            context.events.score_delta,
            context.events.done,
            context.events.truncated,
            current.team_sign
        )

        if self.reward is None:
            return torch.zeros(
                current.car_ball_touches.shape,
                dtype=torch.float32,
                device=current.car_ball_touches.device
            )

        return self.reward(context)

    @torch.no_grad()
    def record_from_observations(
        self,
        touches:           torch.Tensor,
        next_observation:  torch.Tensor,
        final_observation: torch.Tensor,
        score_delta:       torch.Tensor,
        done:              torch.Tensor,
        truncated:         torch.Tensor,
        team_sign:         torch.Tensor
    ) -> None:
        if (
            touches.is_cuda
            and next_observation.is_contiguous()
            and final_observation.is_contiguous()
        ):
            record_diagnostics_fused(
                touches,
                next_observation,
                final_observation,
                score_delta,
                done,
                truncated,
                team_sign,
                self.touch_steps,
                self.window_ticks,
                self.window_touches,
                self._counts_vec,
                self.frameskip,
                self.no_touch_timeout_steps,
                self._z_index,
                self._ground_index,
                self._z_scale,
                self.fixed_touch_windows
            )

            return

        obs = next_observation.view(-1, self.n_cars, next_observation.shape[-1])
        final = final_observation.view(
            -1, self.n_cars, final_observation.shape[-1]
        )
        sim_done = done[:, None]

        car_z = torch.where(
            sim_done, final[..., self._z_index], obs[..., self._z_index]
        ) * self._z_scale

        car_on_ground = (
            torch.where(
                sim_done,
                final[..., self._ground_index],
                obs[..., self._ground_index]
            )
            > 0.5
        )

        self.record_step(
            touches, car_z, car_on_ground, score_delta,
            done, truncated, team_sign
        )

    @torch.no_grad()
    def record_step(
        self,
        touches:       torch.Tensor,
        car_z:         torch.Tensor,
        car_on_ground: torch.Tensor,
        score_delta:   torch.Tensor,
        done:          torch.Tensor,
        truncated:     torch.Tensor,
        team_sign:     torch.Tensor
    ) -> None:
        aerial = ~car_on_ground & car_z.gt(182.5)
        score = score_delta[:, None] * team_sign

        self.touch_steps.add_(1)
        self.touch_steps.masked_fill_(touches.any(-1), 0)

        timeout = truncated & (self.touch_steps >= self.no_touch_timeout_steps)

        self.touch_steps.masked_fill_(done, 0)
        self.counts["steps"] += touches.numel()

        self._track_touch_windows(touches, car_z, aerial, done)

        self.counts["goals_for"] += (score > 0).sum()
        self.counts["episodes"] += done.sum() * self.n_cars
        self.counts["timeouts"] += timeout.sum() * self.n_cars

    def _track_touch_windows(
        self,
        touches: torch.Tensor,
        car_z:   torch.Tensor,
        aerial:  torch.Tensor,
        done:    torch.Tensor
    ) -> None:
        """Count touches per fixed window."""
        if not self.fixed_touch_windows:
            return

        self.window_ticks.add_(self.frameskip)
        self.window_touches.logical_or_(touches)

        complete = self.window_ticks == TOUCH_WINDOW_TICKS
        contacted = self.window_touches & complete[:, None]

        self.counts["touch_windows"] += complete.sum() * self.n_cars
        self.counts["touches"] += contacted.sum()

        # Match FS8: contact anywhere in the window, aerial at its end.
        aerial_contact = contacted & aerial
        high = car_z.gt(CROSSBAR_HEIGHT)

        self.counts["aerial_touches"] += aerial_contact.sum()
        self.counts["low_aerial_touches"] += (
            aerial_contact & ~high
        ).sum()
        self.counts["high_aerial_touches"] += (
            aerial_contact & high
        ).sum()

        # Count complete terminal windows using the final state. Discard
        # incomplete ones so contacts never leak into a new episode.
        clear = complete | done

        self.window_ticks.masked_fill_(clear, 0)
        self.window_touches.masked_fill_(clear[:, None], False)

    def diagnostic_metrics(self) -> dict[str, float]:
        metrics = {}
        steps = self.counts["steps"].item()

        if steps:
            ticks = steps * self.frameskip

            metrics["gameplay/goals_for_per_1000_ticks"] = (
                self.counts["goals_for"].item() * 1000 / ticks
            )

        windows = self.counts["touch_windows"].item()

        if windows:
            ticks = windows * TOUCH_WINDOW_TICKS

            for name in (
                "touches", "aerial_touches",
                "low_aerial_touches", "high_aerial_touches"
            ):
                metrics[f"gameplay/{name}_per_1000_ticks"] = (
                    self.counts[name].item() * 1000 / ticks
                )

        episodes = self.counts["episodes"].item()

        if episodes:
            metrics["gameplay/timeout_fraction"] = (
                self.counts["timeouts"].item() / episodes
            )

        # Pending contact windows span reporting/rollout boundaries.
        for value in self.counts.values():
            value.zero_()

        return metrics
