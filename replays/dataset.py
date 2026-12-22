import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from replays import layout
from replays.cache import ReplayTensorCache
from replays.confidence import load_confidence
from replays.quality import motion_discontinuities
from replays.reconstruction import SUPPORTED_VERSIONS


def split_expert_matches(
    paths:    list[Path],
    fraction: float
) -> tuple[list[Path], list[Path]]:
    """Reserve whole matches, including all players and periods, by hash."""
    train, holdout = [], []

    for path in paths:
        parts = path.stem.split("-", 2)
        identity = parts[2] if len(parts) == 3 else path.stem

        digest = hashlib.sha256(identity.encode()).digest()
        value = int.from_bytes(digest[:8], "big") / 2**64

        (holdout if value < fraction else train).append(path)

    return train, holdout


def replay_paths(directory: Path, team_size: int) -> list[Path]:
    if (directory / "parsed").is_dir():
        directory = directory / "parsed"

    width = layout.team_replay_row_size(team_size)
    paths = []

    for path in sorted(directory.rglob("*.npy")):
        rows = np.load(path, mmap_mode="r", allow_pickle=False)

        if rows.ndim == 2 and rows.shape[1] == width and len(rows):
            paths.append(path)

    if not paths:
        raise ValueError(f"no parsed {team_size}v{team_size} replays in {directory}")

    return paths


def stationary_kickoff_frames(scene: np.ndarray, n_cars: int) -> np.ndarray:
    position_scale = np.array(layout.POSITION_SCALE)
    ball_position = scene[..., :3] * position_scale
    ball_spawn = np.array([0.0, 0.0, 92.75])

    ball_still = (
        (abs(ball_position - ball_spawn) <= 5).all(-1)
        & ((scene[..., 3:6] ** 2).sum(-1) <= (1 / 6000) ** 2)
        & ((scene[..., 6:9] ** 2).sum(-1) <= (0.05 / 6) ** 2)
    )

    end = layout.BALL_SIZE + n_cars * layout.CAR_SIZE

    cars = scene[..., layout.BALL_SIZE : end].reshape(
        *scene.shape[:-1], n_cars, layout.CAR_SIZE
    )

    positions = cars[..., :3] * position_scale
    spawns = np.array([[2048.0, 2560.0], [256.0, 3840.0], [0.0, 4608.0]])
    at_spawn = (abs(abs(positions[..., None, :2]) - spawns) <= 5)
    at_spawn = at_spawn.all(-1).any(-1)

    cars_still = (
        at_spawn
        & (abs(positions[..., 2] - 17) <= 5)
        & ((cars[..., 3:6] ** 2).sum(-1) <= (10 / 2300) ** 2)
        & ((cars[..., 6:9] ** 2).sum(-1) <= (0.05 / 5.5) ** 2)
    )

    return ball_still & cars_still.all(-1)


def replay_pairs(
    path:          Path,
    stride:        int,
    limit:         int | None,
    window_length: int,
    team_size:     int = 1
) -> tuple[np.ndarray, np.ndarray] | None:
    rows = np.load(path, mmap_mode="r", allow_pickle=False)

    metadata = path.with_suffix(".json")
    meta = json.loads(metadata.read_text())

    if meta["frameskip"] != layout.PARSED_FRAMESKIP:
        raise ValueError(f"parsed replay cadence differs: {path}")

    count = min(len(rows), limit) if limit is not None else len(rows)
    span = stride * (window_length - 1)

    if count <= span:
        return None

    n_cars = layout.team_car_count(team_size)
    scene_size = layout.team_scene_size(team_size)
    scene = np.array(rows[:count, :scene_size], dtype=np.float32)

    demoed = (scene[:, layout.BALL_SIZE + 17::layout.CAR_SIZE] > 0.5).any(-1)
    affected = demoed | np.concatenate(([False], demoed[:-1]))

    discontinuity = rows[:count, -1] > 0.5

    if affected.any():
        # Existing replay files may flag frozen demo physics as bad motion.
        checked = motion_discontinuities(
            rows[:count, :-1], n_cars, layout.PARSED_FRAMESKIP
        )

        discontinuity &= ~affected | checked

    bad = ~np.isfinite(scene).all(-1) | (rows[:count, -2] > 0.5)
    bad |= discontinuity
    bad |= stationary_kickoff_frames(scene, n_cars)

    version = meta["reconstruction"]["version"]

    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported replay reconstruction: {path}")

    quality = load_confidence(path, len(rows), n_cars, version)
    bad |= quality["unsafe"][:count].any(1)

    if meta["goal_terminal"] and count == len(rows):
        bad[-1] = True

    candidates = np.arange(span, count)
    cumulative = np.concatenate(([0], np.cumsum(bad)))
    valid = cumulative[candidates + 1] == cumulative[candidates - span]

    return (scene, candidates[valid]) if valid.any() else None


def _expert_cache(paths: list[Path], recipe: dict) -> ReplayTensorCache:
    root = Path(__file__).parent
    sources = tuple(
        root / name
        for name in (
            "dataset.py",
            "layout.py",
            "confidence.py",
            "quality.py",
            "results.py",
            "reconstruction.py",
            "timing.py",
            "utils.py"
        )
    )

    return ReplayTensorCache("expert", paths, recipe, sources)


class ExpertDataset:

    def __init__(
        self,
        paths:         list[Path],
        device:        torch.device,
        frameskip:     int,
        window_length: int,
        seed:          int,
        cache:         bool,
        frame_limit:   int | None = None,
        team_size:     int = 1
    ) -> None:
        if frameskip < 1 or frameskip % layout.PARSED_FRAMESKIP:
            raise ValueError("discriminator spacing must match replay cadence")

        self.stride = frameskip // layout.PARSED_FRAMESKIP
        self.team_size = team_size
        self.window_length = window_length
        self.span = self.stride * (window_length - 1)

        if not paths:
            raise ValueError("no won points in expert replay split")

        if frame_limit is not None:
            np.random.default_rng(seed).shuffle(paths)

        recipe = {
            "team_size":     team_size,
            "frameskip":     frameskip,
            "frame_limit":   frame_limit,
            "seed":          seed,
            "window_length": window_length
        }
        store = _expert_cache(paths, recipe) if cache else None
        data = store.load() if store is not None else None

        if data is None:
            chunks, ends = self.load_pairs(paths, frame_limit)

            if not chunks:
                raise ValueError("no valid discriminator windows in expert replay split")

            data = {
                "frames": torch.from_numpy(np.concatenate(chunks)),
                "ends":   torch.from_numpy(np.concatenate(ends))
            }

            if store is not None:
                store.save(data)

        end_dtype = torch.int32 if len(data["frames"]) < 2**31 else torch.int64

        self.frames = data["frames"].to(device=device, dtype=torch.float16)
        self.ends = data["ends"].to(device=device, dtype=end_dtype)
        self.offsets = torch.arange(
            -self.span, 1, self.stride, dtype=end_dtype, device=device
        )
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def load_pairs(
        self,
        paths:       list[Path],
        frame_limit: int | None
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        chunks, ends = [], []
        offset = 0

        for path in paths:
            remaining = frame_limit - offset if frame_limit is not None else None

            if remaining is not None and remaining <= self.span:
                break

            result = replay_pairs(
                path, self.stride, remaining, self.window_length, self.team_size
            )

            if result is None:
                continue

            scene, candidates = result

            chunks.append(scene)
            ends.append(candidates + offset)
            offset += len(scene)

        return chunks, ends

    def sample(self, count: int) -> torch.Tensor:
        choices = torch.randint(
            len(self.ends),
            (count,),
            device=self.frames.device,
            generator=self.generator
        )

        ends = self.ends[choices]
        indices = ends[:, None] + self.offsets

        return self.frames[indices]

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"train_rng": self.generator.get_state()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.generator.set_state(state["train_rng"])
