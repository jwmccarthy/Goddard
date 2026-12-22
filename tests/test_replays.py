import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from replays import layout
from replays.cache import ReplayTensorCache
from replays.dataset import replay_paths, split_expert_matches
from replays.reconstruction import (
    ANGULAR,
    POSITION,
    QUATERNION,
    VELOCITY,
    NativeTrack,
    refresh_relative_fields,
)
from replays.results import infer_goal_outcome, winning_perspectives
from replays.timing import (
    GRAVITY,
    Status,
    estimate_timing,
    joint_track_clock,
    shared_frame_clock,
)
from training.replay_resets import ReplayResetDataset, ReplayResetProvider


def native_frame(position, velocity):
    count = len(position)
    quaternion = np.tile([1., 0., 0., 0.], (count, 1))
    angular = np.zeros((count, 3))
    values = np.column_stack([position, velocity, angular, quaternion])
    frame = pd.DataFrame(values, columns=POSITION + VELOCITY + ANGULAR + QUATERNION)

    frame["is_sleeping"] = 0

    return frame


class NativeTimingTests(unittest.TestCase):
    def test_variable_native_cadence_recovers_known_physics_time(self):
        rng = np.random.default_rng(67)
        durations = rng.integers(2, 9, 80)
        elapsed = np.r_[0, np.cumsum(durations)] / 120
        velocity = [900, -300, 1000] + elapsed[:, None] * GRAVITY
        position = np.array([0, 0, 500]) + elapsed[:, None] * [900, -300, 1000]
        position += 0.5 * GRAVITY * elapsed[:, None] * (elapsed[:, None] + 1 / 120)
        recorded = np.arange(len(elapsed)) * 4.

        fit = estimate_timing(recorded, position, velocity, ball=True, boundary=np.zeros(80, bool))

        np.testing.assert_array_equal(fit.ticks, durations)

        self.assertTrue(fit.accepted.all())

    def test_demo_respawn_never_interpolates_between_lifetimes(self):
        frame = native_frame(
            [[100., 0, 17], [104., 0, 17], [np.nan] * 3, [5000., 0, 17]],
            [[120., 0, 0], [120., 0, 0], [np.nan] * 3, [0., 0, 0]]
        )
        track = NativeTrack.from_frame(frame, np.arange(4) * 4., np.zeros(4, bool), ball=False)
        sampled = track.sample(np.array([6., 8., 10., 12.]))

        np.testing.assert_array_equal(sampled.available, [True, False, False, True])

        self.assertEqual(sampled.position[0, 0], 104)
        self.assertEqual(sampled.position[-1, 0], 5000)
        self.assertFalse(((sampled.position[:, 0] > 104) & (sampled.position[:, 0] < 5000)).any())
        self.assertTrue(sampled.unsafe.all())

    def test_airborne_car_impulse_recovers_physics_timing_with_gravity(self):
        # Airborne car undergoing an instantaneous dodge impulse mid-interval
        # under gravity (-650 uu/s^2) on a jittered recorded clock.
        rng = np.random.default_rng(11)
        durations = rng.integers(3, 8, size=18).astype(float)
        durations[9] = 8.0
        p0 = np.array([0.0, 0.0, 900.0])
        v0 = np.array([500.0, 200.0, 400.0])
        positions = [p0.copy()]
        velocities = [v0.copy()]
        pos, vel = p0.copy(), v0.copy()

        for index, ticks in enumerate(durations):
            for tick in range(int(ticks)):
                if index == 9 and tick == 4:
                    vel = vel + np.array([450.0, -300.0, 120.0])
                vel = vel + GRAVITY / 120.0
                pos = pos + vel / 120.0
            positions.append(pos.copy())
            velocities.append(vel.copy())

        positions = np.asarray(positions)
        velocities = np.asarray(velocities)
        true_ticks = np.r_[0.0, np.cumsum(durations)]
        jitter = rng.uniform(-1.5, 1.5, size=len(true_ticks))
        jitter[[0, -1]] = 0.0
        recorded = true_ticks + jitter

        fit = estimate_timing(
            recorded,
            positions,
            velocities,
            ball=False,
            boundary=np.zeros(len(durations), dtype=bool)
        )

        np.testing.assert_array_equal(fit.ticks, durations)
        self.assertTrue(fit.accepted.all())
        self.assertTrue(bool(fit.status[9] & Status.IMPULSE))

        # NativeTrack sampling during the impulse interval must include gravity,
        # not hold velocity flat at zero gravity.
        frame = native_frame(positions, velocities)
        track = NativeTrack.from_frame(
            frame, recorded, np.zeros(len(positions), dtype=bool), ball=False
        )
        start = track.clock[9]
        sampled = track.sample(np.array([start + 0.5, start + 2.5]))
        self.assertFalse(bool(sampled.status[0] & Status.FALLBACK))
        dz_vel = sampled.velocity[1, 2] - sampled.velocity[0, 2]
        self.assertAlmostEqual(dz_vel, -650.0 * (2.0 / 120.0), places=2)

    def test_joint_period_clock_recovers_shared_ticks_and_rescues_low_motion(self):
        rng = np.random.default_rng(19)
        durations = rng.integers(3, 7, size=40).astype(float)
        true_ticks = np.r_[0.0, np.cumsum(durations)]
        jitter = rng.uniform(-1.5, 1.5, size=len(true_ticks))
        jitter[[0, -1]] = 0.0
        recorded = true_ticks + jitter

        # Entity 0 (ball): fast ballistic motion across the entire period.
        elapsed = true_ticks / 120.0
        b_v0 = np.array([1100.0, -400.0, 900.0])
        b_vel = b_v0 + elapsed[:, None] * GRAVITY
        b_pos = (
            np.array([0.0, 0.0, 500.0])
            + elapsed[:, None] * b_v0
            + 0.5 * GRAVITY * elapsed[:, None] * (elapsed[:, None] + 1.0 / 120.0)
        )
        b_fit = estimate_timing(
            recorded, b_pos, b_vel, ball=True, boundary=np.zeros(len(durations), bool)
        )
        self.assertTrue(b_fit.accepted.all())

        # Entity 1 (car): slow (< 200 uu/s -> LOW_MOTION) on intervals 15..25, fast elsewhere.
        c_pos = np.zeros((len(true_ticks), 3))
        c_vel = np.zeros((len(true_ticks), 3))
        pos = np.array([-1000.0, 200.0, 17.0])
        vel = np.array([900.0, 300.0, 0.0])
        c_pos[0], c_vel[0] = pos, vel
        for i, dt in enumerate(durations):
            if 15 <= i < 25:
                vel = np.array([80.0, 40.0, 0.0])
            elif i == 25:
                vel = np.array([1000.0, -200.0, 0.0])
            for _ in range(int(dt)):
                pos = pos + vel / 120.0
            c_pos[i + 1], c_vel[i + 1] = pos, vel

        # Mark step 15 (braking) and 25 (acceleration) as boundary; 16..24 are LOW_MOTION.
        boundary = np.zeros(len(durations), bool)
        boundary[[15, 25]] = True
        c_fit = estimate_timing(recorded, c_pos, c_vel, ball=False, boundary=boundary)
        self.assertTrue(((c_fit.status[16:25] & Status.LOW_MOTION) != 0).all())
        self.assertFalse(c_fit.accepted[16:25].any())

        ref = shared_frame_clock(
            recorded, [(recorded, b_fit, True), (recorded, c_fit, False)]
        )
        # Shared clock recovers exact true tick spacing across all 40 intervals.
        np.testing.assert_allclose(np.diff(ref), durations, atol=0.05)

        clk, status, conf = joint_track_clock(
            recorded,
            c_fit,
            ref,
            boundary,
            np.ones(len(recorded), bool),
            c_pos,
            c_vel
        )
        self.assertTrue((np.diff(clk) > 0).all())
        # LOW_MOTION intervals 16..24 are rescued cleanly via shared clock!
        self.assertTrue(((status[16:25] & Status.ESTIMATED) != 0).all())
        self.assertTrue(((status[16:25] & Status.JOINT_TIMING) != 0).all())
        self.assertTrue((conf[16:25] >= 0.85).all())
        np.testing.assert_allclose(np.diff(clk[16:26]), durations[16:25], atol=1e-6)
        # Fast runs keep exact integer durations with zero cosine-taper warping.
        np.testing.assert_allclose(np.diff(clk[:16]), durations[:15], atol=1e-6)
        np.testing.assert_allclose(np.diff(clk[26:]), durations[26:], atol=1e-6)


class ReconstructionIntegrationTests(unittest.TestCase):
    def test_relative_fields_for_all_supported_team_sizes(self):
        for team in layout.TEAM_SIZES:
            cars = 2 * team
            rows = np.zeros((3, layout.team_replay_row_size(team)), dtype=np.float32)
            rows[:, :6] = [0.2, 0.1, 0.3, 0.1, 0.2, 0.3]

            for car in range(cars):
                start = 9 + 21 * car
                rows[:, start:start + 6] = [car * 0.1, 0, 0.1, car * 0.2, 0, 0]

            refresh_relative_fields(rows, cars)

            offset = 9 + 21 * cars + 68

            np.testing.assert_allclose(rows[:, offset:offset + 3], (rows[:, :3] - rows[:, 9:12]) / 2)

            self.assertTrue(np.isfinite(rows).all())


def write_clip(path: Path, y: float, velocity: float) -> Path:
    rows = np.zeros((4, layout.team_replay_row_size(1)), dtype=np.float32)
    rows[-1, 1] = y / layout.POSITION_SCALE[1]
    rows[-1, 2] = 200.0 / layout.POSITION_SCALE[2]
    rows[-1, 4] = velocity / layout.BALL_VELOCITY_SCALE
    np.save(path, rows)
    path.with_suffix(".json").write_text(json.dumps({"goal_outcome": None}))

    return path


class ReplayResultTests(unittest.TestCase):
    def test_holdout_reserves_whole_matches(self):
        paths = [
            Path(f"{player}-{period}-match{match}.npy")
            for match in range(100)
            for player in ("blue", "orange")
            for period in (1, 2)
        ]
        train, holdout = split_expert_matches(paths, 0.1)

        self.assertTrue(train)
        self.assertTrue(holdout)
        self.assertEqual((train, holdout), split_expert_matches(paths, 0.1))
        train_ids = {path.stem.split("-", 2)[2] for path in train}
        holdout_ids = {path.stem.split("-", 2)[2] for path in holdout}
        self.assertFalse(train_ids & holdout_ids)

    def test_winning_perspectives_selects_only_won_points(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scored_won_match = root / "blue-0-match1.npy"
            scored_lost_match = root / "orange-1-match1.npy"
            conceded_won_match = root / "blue-1-match1.npy"
            no_goal = root / "blue-2-match1.npy"
            untagged = root / "guest-0-legacy.npy"
            paths = [
                conceded_won_match,
                no_goal,
                scored_lost_match,
                scored_won_match,
                untagged
            ]

            metadata = {
                scored_won_match:   {"ego_won": True,  "goal_outcome": "scored"},
                scored_lost_match:  {"ego_won": False, "goal_outcome": "scored"},
                conceded_won_match: {"ego_won": True,  "goal_outcome": "conceded"},
                no_goal:            {"ego_won": True,  "goal_outcome": None},
            }
            for path, meta in metadata.items():
                path.with_suffix(".json").write_text(json.dumps(meta))

            self.assertCountEqual(
                winning_perspectives(paths), [scored_won_match, scored_lost_match]
            )

    def test_infer_goal_outcome_recovers_clipped_goal_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scored = write_clip(root / "a-0-m.npy", 5160.0, 1200.0)
            scored_fast = write_clip(root / "a-1-m.npy", 5020.0, 2500.0)
            conceded = write_clip(root / "b-0-m.npy", -5160.0, -1200.0)
            midfield = write_clip(root / "a-2-m.npy", 1000.0, 1500.0)

            self.assertEqual(infer_goal_outcome(scored), "scored")
            self.assertEqual(infer_goal_outcome(scored_fast), "scored")
            self.assertEqual(infer_goal_outcome(conceded), "conceded")
            self.assertIsNone(infer_goal_outcome(midfield))
            self.assertEqual(
                winning_perspectives([scored, scored_fast, conceded, midfield]),
                sorted([scored, scored_fast])
            )


class ReplayResetTests(unittest.TestCase):
    def test_reset_recovers_opponent_state_and_skips_pre_goal_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = {"frameskip": 4, "goal_terminal": True}
            start = layout.team_observation_size(1)

            for ego in range(2):
                rows = np.zeros((20, layout.team_replay_row_size(1)), np.float32)
                rows[:, 0] = np.arange(len(rows)) / 100
                cars = rows[:, 9:51].reshape(len(rows), 2, 21)
                cars[..., 0] = [0.2, -0.2]
                cars[..., 9] = [1, -1]
                cars[..., 14] = 1
                rows[:, start + 1] = (ego + 1) / 10
                path = root / f"{ego}-0-match.npy"
                np.save(path, rows)
                path.with_suffix(".json").write_text(json.dumps(metadata))

            paths = replay_paths(root, 1)
            data = ReplayResetDataset(paths, 1, 100, seed=1, cache=False)

        self.assertEqual(len(data.frames), 8)
        self.assertLess(data.frames[:, 0].max(), 0.04)
        expected = torch.tensor([0.1, 0.2]).expand(8, -1)
        torch.testing.assert_close(data.internal_states[..., 1].sort(-1).values, expected)

        provider = ReplayResetProvider(data, torch.device("cpu"), fraction=1, seed=1)
        mask = torch.tensor([True, False, True])
        state = provider(mask)
        torch.testing.assert_close(state["reset_mask"], mask)
        self.assertTrue((state["source_indices"] < len(data.frames)).all())


class ReplayCacheTests(unittest.TestCase):
    def test_round_trip_corruption_and_invalidation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data_file = root / "sample.npy"
            data_file.write_bytes(b"original")

            source_file = root / "source.py"
            source_file.write_text("value = 1\n")
            cache_dir = root / "xdg"

            with patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache_dir)}):
                store = ReplayTensorCache(
                    "expert", [data_file], {"seed": 1}, (source_file,)
                )
                self.assertIsNone(store.load())

                payload = {"frames": torch.arange(6, dtype=torch.float32)}
                store.save(payload)

                loaded = store.load()
                self.assertIsNotNone(loaded)
                torch.testing.assert_close(loaded["frames"], payload["frames"])

                store.path.write_bytes(b"corrupt")
                self.assertIsNone(store.load())

                changed_recipe = ReplayTensorCache(
                    "expert", [data_file], {"seed": 2}, (source_file,)
                )
                self.assertNotEqual(changed_recipe.path, store.path)

                source_file.write_text("value = 2\n")
                changed_source = ReplayTensorCache(
                    "expert", [data_file], {"seed": 1}, (source_file,)
                )
                self.assertNotEqual(changed_source.path, store.path)


if __name__ == "__main__":
    unittest.main()
