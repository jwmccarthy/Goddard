import json
import math
from pathlib import Path

import numpy as np
import torch
from carl.gymnasium import CARLBall, CARLCars, CARLResetState
from carl.gymnasium.torch import _forward_up_to_quat

from replays import layout
from replays.cache import ReplayTensorCache
from replays.dataset import stationary_kickoff_frames

PRE_GOAL_MARGIN_SECONDS = 0.5
_NEGATED_XY_COLS = (0, 1, 3, 4, 6, 7, 9, 10, 12, 13)


def replay_key(path: Path) -> tuple[Path, tuple[str, ...]]:
    parts = path.stem.split("-", 2)

    return (path.parent, tuple(parts[1:]) if len(parts) == 3 else (path.stem,))


def replay_reset_stop(path: Path, count: int) -> int:
    metadata = path.with_suffix(".json")
    values = json.loads(metadata.read_text())
    frameskip = values["frameskip"]

    goal_ended = bool(values.get("goal_terminal")) or (
        values.get("goal_outcome") in ("scored", "conceded")
    )

    if not goal_ended:
        return count

    margin = math.ceil(PRE_GOAL_MARGIN_SECONDS * 120 / frameskip)

    return max(0, count - 1 - margin)


def _match_counterpart_internals(
    other:     np.ndarray,
    cars:      np.ndarray,
    team_size: int,
    start:     int,
    internal:  np.ndarray
) -> None:
    count = len(cars)
    ego = other[:count, layout.BALL_SIZE : layout.BALL_SIZE + layout.CAR_SIZE]
    other_internal = other[:count, start : start + layout.INTERNAL_SIZE]

    for actor in range(1, team_size * 2):
        expected = cars[:, actor].copy()

        if actor >= team_size:
            expected[:, _NEGATED_XY_COLS] *= -1

        matches = np.isclose(expected, ego, rtol=1e-4, atol=1e-4).all(-1)
        internal[matches, actor] = other_internal[matches]


def replay_internal_states(
    rows:         np.ndarray,
    scenes:       np.ndarray,
    team_size:    int,
    counterparts: list[Path]
) -> np.ndarray:
    n_cars = team_size * 2
    cars = scenes[:, layout.BALL_SIZE :].reshape(
        len(scenes), n_cars, layout.CAR_SIZE
    )

    internal = np.zeros(
        (len(scenes), n_cars, layout.INTERNAL_SIZE), dtype=np.float32
    )
    start = layout.team_observation_size(team_size)

    for scene_field, internal_field in ((16, 0), (19, 7), (18, 8), (20, 17)):
        internal[..., internal_field] = cars[..., scene_field]

    internal[:, 0] = rows[: len(scenes), start : start + layout.INTERNAL_SIZE]

    for path in counterparts:
        other = np.load(path, mmap_mode="r", allow_pickle=False)

        if other.shape != rows.shape:
            continue

        _match_counterpart_internals(other, cars, team_size, start, internal)

    return internal


def replay_eligibility(
    path:     Path,
    rows:     np.ndarray,
    scene:    np.ndarray,
    internal: np.ndarray,
    n_cars:   int
) -> np.ndarray:
    cars = scene[:, layout.BALL_SIZE :].reshape(-1, n_cars, layout.CAR_SIZE)

    forward = cars[..., 9:12]
    up = cars[..., 12:15]
    forward_valid = (np.square(forward).sum(-1) >= 1e-8).all(-1)
    right = np.cross(up, forward)
    right_valid = (np.square(right).sum(-1) >= 1e-8).all(-1)

    eligible = (
        (rows[:, -2:] <= 0.5).all(-1)
        & np.isfinite(scene).all(-1)
        & np.isfinite(internal).all(axis=(1, 2))
        & forward_valid
        & right_valid
        & ~stationary_kickoff_frames(scene, n_cars)
    )

    eligible[replay_reset_stop(path, len(rows)):] = False

    return eligible


def _reset_cache(
    paths:      list[Path],
    team_size:  int,
    max_states: int,
    seed:       int
) -> ReplayTensorCache:
    root = Path(__file__).resolve().parent.parent
    sources = tuple(
        root / name
        for name in (
            "training/replay_resets.py",
            "replays/layout.py",
            "replays/dataset.py"
        )
    )
    recipe = {
        "team_size":  team_size,
        "max_states": max_states,
        "seed":       seed
    }

    return ReplayTensorCache("resets", paths, recipe, sources)


def _sample_reset_reservoir(
    paths:      list[Path],
    team_size:  int,
    max_states: int,
    seed:       int
) -> tuple[np.ndarray, np.ndarray]:
    n_cars = layout.team_car_count(team_size)
    scene_size = layout.team_scene_size(team_size)
    groups: dict[tuple[Path, tuple[str, ...]], list[Path]] = {}

    for path in paths:
        groups.setdefault(replay_key(path), []).append(path)

    rng = np.random.default_rng(seed)
    frames = np.empty((max_states, scene_size), dtype=np.float32)
    internals = np.empty(
        (max_states, n_cars, layout.INTERNAL_SIZE), dtype=np.float32
    )
    size, seen = 0, 0

    for path in paths:
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
        scene = np.array(rows[:, :scene_size], dtype=np.float32)
        counterparts = [
            other for other in groups[replay_key(path)] if other != path
        ]

        internal = replay_internal_states(
            rows, scene, team_size, counterparts
        )
        eligible = replay_eligibility(path, rows, scene, internal, n_cars)
        candidates = np.flatnonzero(eligible)
        count = len(candidates)

        if not count:
            continue

        next_size = min(max_states, seen + count)
        take = int(rng.hypergeometric(count, seen, next_size))

        if take:
            # Only replace old samples once the reservoir fills.
            replace = size - (next_size - take)
            replaced = rng.choice(size, replace, replace=False)
            appended = np.arange(size, next_size)
            slots = np.concatenate((replaced, appended))

            indices = rng.choice(candidates, take, replace=False)
            frames[slots] = scene[indices]
            internals[slots] = internal[indices]

        size, seen = next_size, seen + count

    return frames[:size], internals[:size]


class ReplayResetDataset:

    def __init__(
        self,
        paths:      list[Path],
        team_size:  int,
        max_states: int,
        seed:       int,
        cache:      bool
    ) -> None:
        self.n_cars = layout.team_car_count(team_size)
        store = _reset_cache(paths, team_size, max_states, seed) if cache else None
        data = store.load() if store is not None else None

        if data is None:
            frames, internals = _sample_reset_reservoir(
                paths, team_size, max_states, seed
            )

            if not len(frames):
                raise ValueError("no eligible replay reset states")

            data = {
                "frames":          torch.from_numpy(frames),
                "internal_states": torch.from_numpy(internals)
            }

            if store is not None:
                store.save(data)

        self.frames = data["frames"]
        self.internal_states = data["internal_states"]


class ReplayResetProvider:

    def __init__(
        self,
        dataset:  ReplayResetDataset,
        device:   torch.device,
        fraction: float,
        seed:     int
    ) -> None:
        self.dataset = dataset
        self.fraction = fraction
        self.device = device
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.counts = torch.zeros(2, dtype=torch.int64, device=self.device)
        self._rollouts = 0
        self._bank_size = min(65_536, len(dataset.frames))
        self._bank_rng = np.random.default_rng(seed + 104729)
        self._populate_bank()

    @torch.no_grad()
    def _populate_bank(self) -> None:
        scene = self.dataset.frames
        internal = self.dataset.internal_states

        if self._bank_size < len(scene):
            indices = self._bank_rng.integers(0, len(scene), size=self._bank_size)
            scene = scene[indices]
            internal = internal[indices]

        scene = scene.to(self.device, non_blocking=True)
        internal = internal.to(self.device, non_blocking=True)
        n_cars = self.dataset.n_cars
        cars_raw = scene[:, layout.BALL_SIZE :].reshape(
            -1, n_cars, layout.CAR_SIZE
        )

        typed = CARLResetState(
            simulation_indices=None,
            reset_mask=None,
            ball=CARLBall.from_tensor(scene[:, : layout.BALL_SIZE]),
            cars=CARLCars.from_tensor(cars_raw, n_cars),
            car_internal_state=internal,
            normalized=True
        )

        ball, cars = typed.physical()
        rotation = _forward_up_to_quat(
            cars.forward, cars.up, validate=False
        ).contiguous()

        self._bank = {
            "ball_position":         ball.position.contiguous(),
            "ball_velocity":         ball.velocity.contiguous(),
            "ball_angular_velocity": ball.angular_velocity.contiguous(),
            "car_position":          cars.position.contiguous(),
            "car_rotation":          rotation,
            "car_velocity":          cars.velocity.contiguous(),
            "car_angular_velocity":  cars.angular_velocity.contiguous(),
            "car_demoed":            cars.demoed.contiguous(),
            "car_boost":             cars.boost.contiguous(),
            "car_internal_state":    internal.contiguous()
        }

    @torch.no_grad()
    def __call__(
        self, reset_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        chance = torch.rand(
            reset_mask.shape,
            device=reset_mask.device,
            generator=self.generator
        )

        selected = reset_mask & (chance < self.fraction)
        self.counts[0] += selected.sum()
        self.counts[1] += reset_mask.sum()

        indices = torch.randint(
            self._bank_size,
            reset_mask.shape,
            device=reset_mask.device,
            generator=self.generator
        )

        return {
            **self._bank,
            "reset_mask":     selected,
            "source_indices": indices
        }

    def finish_rollout(self) -> dict[str, float]:
        selected, total = self.counts.cpu().tolist()
        self.counts.zero_()
        self._rollouts += 1

        if self._rollouts % 16 == 0 and self._bank_size < len(self.dataset.frames):
            self._populate_bank()

        if not total:
            return {}

        return {"game/replay_reset_fraction": selected / total}
