import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from replays import layout
from replays.confidence import load_confidence, write_confidence
from replays.dataset import ExpertDataset, replay_pairs
from replays.quality import repair_frozen, resample, sample_boost
from replays.reconstruction import (
    ANGULAR,
    POSITION,
    QUATERNION,
    VELOCITY,
    VERSION,
    NativeTrack,
    geometry_divergence,
    refresh_relative_fields,
)
from replays.results import (
    infer_goal_outcome,
    winning_perspectives,
    winning_team,
)
from replays.timing import (
    GRAVITY,
    Status,
    estimate_timing,
    joint_track_clock,
    shared_frame_clock,
)
from training.replay_resets import replay_eligibility, replay_reset_bounds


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

    def test_sample_boost_preserves_pickups_and_interpolates_drain(self):
        ticks = np.array([0.0, 4.0, 8.0, 12.0, 16.0])
        # Smooth drain 0.50 -> 0.40, big pad pickup 0.40 -> 1.00, drain 1.00 -> 0.90,
        # small pad pickup 0.90 -> 1.00.
        values = np.array([0.50, 0.40, 1.00, 0.90, 1.00])
        target = np.array([2.0, 5.0, 7.0, 10.0, 13.0, 15.0])
        out = sample_boost(ticks, values, target)

        self.assertAlmostEqual(out[0], 0.45, places=6)
        self.assertAlmostEqual(out[1], 0.40, places=6)
        self.assertAlmostEqual(out[2], 1.00, places=6)
        self.assertAlmostEqual(out[3], 0.95, places=6)
        self.assertAlmostEqual(out[4], 0.90, places=6)
        self.assertAlmostEqual(out[5], 1.00, places=6)

        # Resample end-to-end never creates smeared intermediate boost values.
        width = layout.team_replay_row_size(1) - 1
        rows = np.zeros((3, width), dtype=np.float32)
        rows[:, 9 + 9] = 1.0
        rows[:, 9 + 14] = 1.0
        rows[:, 30 + 9] = 1.0
        rows[:, 30 + 14] = 1.0
        rows[:, 9 + 15] = [0.0, 1.0, 1.0]
        resampled = resample(np.array([0.0, 8.0, 16.0]), rows, 4)
        boost = resampled[:, 9 + 15]
        self.assertTrue(np.all((boost < 1e-4) | (boost > 1.0 - 1e-4)))

    def test_repair_frozen_interpolates_frozen_velocity(self):
        width = layout.team_replay_row_size(1) - 1
        ticks = np.array([0.0, 4.0, 8.0, 12.0])
        rows = np.zeros((4, width), dtype=np.float32)
        # Car moving with accelerating velocity; frame 1 is a stale repeat of frame 0.
        rows[:, 9:12] = [[0.0, 0.0, 0.01], [0.0, 0.0, 0.01], [0.2, 0.0, 0.01], [0.5, 0.0, 0.01]]
        rows[:, 12:15] = [[0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.6, 0.0, 0.0], [0.8, 0.0, 0.0]]
        rows[:, 18] = 1.0
        rows[:, 23] = 1.0

        repair_frozen(rows, ticks, 9, layout.CAR_VELOCITY_SCALE, layout.CAR_ANGULAR_SCALE)

        self.assertAlmostEqual(rows[1, 9], 0.1, places=5)
        self.assertAlmostEqual(rows[1, 12], 0.4, places=5)

    def test_geometry_divergence_preserves_close_flight_and_guards_distortion(self):
        # Frame 0: close air dribble (180 uu) with 5 uu diff -> preserved (False).
        # Frame 1: close contact (180 uu) distorted by 50 uu -> guarded (True).
        # Frame 2: far apart (1200 uu) distorted by 50 uu -> not guarded (False).
        before = np.array([
            [[0.0, 0.0, 500.0], [180.0, 0.0, 500.0]],
            [[0.0, 0.0, 500.0], [180.0, 0.0, 500.0]],
            [[0.0, 0.0, 500.0], [1200.0, 0.0, 500.0]]
        ])
        after = np.array([
            [[0.0, 0.0, 500.0], [185.0, 0.0, 500.0]],
            [[0.0, 0.0, 500.0], [230.0, 0.0, 500.0]],
            [[0.0, 0.0, 500.0], [1250.0, 0.0, 500.0]]
        ])
        available = np.ones((3, 2), dtype=bool)
        diverged = geometry_divergence(before, after, available, available)
        np.testing.assert_array_equal(diverged, [False, True, False])

    def test_confidence_supports_v1_and_v2_and_rejects_unknown(self):
        with TemporaryDirectory() as directory:
            state = Path(directory) / "sample.npy"
            np.save(state, np.zeros((3, 4), dtype=np.float32))
            quality = {
                "row_ticks":    np.array([0.0, 4.0, 8.0]),
                "entity_ids":   np.array(["ball", "a", "b"]),
                "status":       np.zeros((3, 3), dtype=np.uint16),
                "confidence":   np.ones((3, 3), dtype=np.float32),
                "source_ticks": np.repeat(np.array([[0.0], [4.0], [8.0]]), 3, axis=1),
                "unsafe":       np.zeros((3, 3), dtype=bool),
                "fresh_counts": np.array([3, 3, 3]),
                "native_rows":  np.asarray(3)
            }
            for ver in ("native-v1", "native-v2", VERSION):
                write_confidence(state, quality, version=ver)
                loaded = load_confidence(state, 3, 2, ver)
                self.assertEqual(loaded["status"].shape, (3, 3))

            write_confidence(state, quality, version="native-v99")
            with self.assertRaisesRegex(ValueError, "unsupported"):
                load_confidence(state, 3, 2)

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


class ReplayResultTests(unittest.TestCase):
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

            expected = sorted([scored_won_match, scored_lost_match])
            self.assertEqual(winning_perspectives(paths, root), expected)
            self.assertEqual(
                winning_perspectives(paths, root, unknown=True),
                sorted(expected + [untagged])
            )

    def test_infer_goal_outcome_recovers_clipped_goal_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            width = layout.team_replay_row_size(1)

            def write_clip(name: str, by: float, bvy: float) -> Path:
                path = root / name
                rows = np.zeros((4, width), dtype=np.float32)
                rows[-1, 1] = by / layout.POSITION_SCALE[1]
                rows[-1, 2] = 200.0 / layout.POSITION_SCALE[2]
                rows[-1, 4] = bvy / layout.BALL_VELOCITY_SCALE
                np.save(path, rows)
                path.with_suffix(".json").write_text(
                    json.dumps({"ego_won": False, "goal_outcome": None})
                )
                return path

            scored = write_clip("a-0-m.npy", 5160.0, 1200.0)
            scored_fast = write_clip("a-1-m.npy", 5020.0, 2500.0)
            conceded = write_clip("b-0-m.npy", -5160.0, -1200.0)
            midfield = write_clip("a-2-m.npy", 1000.0, 1500.0)

            self.assertEqual(infer_goal_outcome(scored), "scored")
            self.assertEqual(infer_goal_outcome(scored_fast), "scored")
            self.assertEqual(infer_goal_outcome(conceded), "conceded")
            self.assertIsNone(infer_goal_outcome(midfield))
            self.assertEqual(
                winning_perspectives([scored, scored_fast, conceded, midfield], root),
                sorted([scored, scored_fast])
            )

    def test_winner_scores_and_unknown_results(self):
        for scores, winner in (((3, 1), 0), ((1, 3), 1), ((1, 1), None)):
            metadata = {"game": {
                "team_0_score": scores[0],
                "team_1_score": scores[1]
            }}

            self.assertEqual(winning_team(metadata), winner)

        self.assertIsNone(winning_team({}))
        self.assertIsNone(winning_team({"game": {
            "team_0_score": True,
            "team_1_score": 0
        }}))

    def test_replay_reset_bounds_and_stationary_kickoff_exclusion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            width = layout.team_replay_row_size(1)
            scene_size = layout.team_scene_size(1)
            count = 50
            rows = np.zeros((count, width), dtype=np.float32)

            # Row 0: stationary kickoff (ball at spawn, both cars at diagonal spawns).
            rows[0, 2] = 92.75 / layout.POSITION_SCALE[2]
            rows[0, 9:12] = np.array([-2048.0, -2560.0, 17.0]) / layout.POSITION_SCALE
            rows[0, 18] = 1.0
            rows[0, 23] = 1.0
            rows[0, 30:33] = np.array([2048.0, 2560.0, 17.0]) / layout.POSITION_SCALE
            rows[0, 39] = -1.0
            rows[0, 44] = 1.0

            # Rows 1+: active kickoff / gameplay (cars moving immediately).
            for i in range(1, count):
                rows[i, 0] = 0.05 + 0.005 * i
                rows[i, 2] = 0.2
                rows[i, 9:12] = np.array([-1900.0 + 40.0 * i, -2400.0 + 40.0 * i, 17.0]) / layout.POSITION_SCALE
                rows[i, 12] = 0.3
                rows[i, 18] = 1.0
                rows[i, 23] = 1.0
                rows[i, 30:33] = np.array([1900.0 - 40.0 * i, 2400.0 - 40.0 * i, 17.0]) / layout.POSITION_SCALE
                rows[i, 33] = -0.3
                rows[i, 39] = -1.0
                rows[i, 44] = 1.0

            goal_path = root / "blue-0-goal.npy"
            np.save(goal_path, rows)
            goal_path.with_suffix(".json").write_text(json.dumps({
                "frameskip":     layout.PARSED_FRAMESKIP,
                "goal_terminal": False,
                "goal_outcome":  "scored"
            }))

            nogoal_path = root / "blue-1-nogoal.npy"
            np.save(nogoal_path, rows)
            nogoal_path.with_suffix(".json").write_text(json.dumps({
                "frameskip":     layout.PARSED_FRAMESKIP,
                "goal_terminal": False,
                "goal_outcome":  None
            }))

            # 0.5s at frameskip=4 -> 15 rows -> stop = 50 - 1 - 15 = 34.
            self.assertEqual(replay_reset_bounds(goal_path, count), (0, 34))
            self.assertEqual(replay_reset_bounds(nogoal_path, count), (0, 50))

            scene = rows[:, :scene_size]
            internal = np.zeros((count, 2, layout.INTERNAL_SIZE), dtype=np.float32)

            elig_goal = replay_eligibility(goal_path, rows, scene, internal, 2)
            self.assertFalse(elig_goal[0])
            self.assertTrue(elig_goal[1:34].all())
            self.assertFalse(elig_goal[34:].any())

            elig_nogoal = replay_eligibility(nogoal_path, rows, scene, internal, 2)
            self.assertFalse(elig_nogoal[0])
            self.assertTrue(elig_nogoal[1:].all())


class ExpertDatasetContextTests(unittest.TestCase):
    def _write_synthetic_replay(self, directory: Path, count: int = 40) -> tuple[Path, dict]:
        path = directory / "blue-0-match1.npy"
        width = layout.team_replay_row_size(1)
        rows = np.zeros((count, width), dtype=np.float32)

        # Distinct finite ball & car positions (avoiding stationary kickoff poses).
        for i in range(count):
            rows[i, 0] = 0.2 + 0.01 * i
            rows[i, 2] = 0.3
            rows[i, 9] = -0.3 + 0.01 * i
            rows[i, 11] = 0.05
            rows[i, 18] = 1.0
            rows[i, 23] = 1.0
            rows[i, 30] = 0.4 - 0.01 * i
            rows[i, 32] = 0.05
            rows[i, 39] = -1.0
            rows[i, 44] = 1.0

        np.save(path, rows)

        path.with_suffix(".json").write_text(json.dumps({
            "frameskip":      layout.PARSED_FRAMESKIP,
            "team_size":      1,
            "goal_terminal":  False,
            "goal_outcome":   "scored",
            "ego_won":        True,
            "reconstruction": {"version": VERSION}
        }))

        quality = {
            "row_ticks":    np.arange(count, dtype=np.float32) * 4.0,
            "entity_ids":   np.array(["ball", "a", "b"]),
            "status":       np.zeros((count, 3), dtype=np.uint16),
            "confidence":   np.ones((count, 3), dtype=np.float32),
            "source_ticks": np.repeat(
                (np.arange(count, dtype=np.float32) * 4.0)[:, None], 3, axis=1
            ),
            "unsafe":       np.zeros((count, 3), dtype=bool),
            "fresh_counts": np.full(count, 3, dtype=np.int32),
            "native_rows":  np.asarray(count)
        }

        write_confidence(path, quality, version=VERSION)

        return path, quality

    def test_replay_pairs_unsafe_filtering_and_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path, quality = self._write_synthetic_replay(root, count=40)

            base = replay_pairs(path, 1, stride=4, limit=None, window_length=3)
            self.assertIsNotNone(base)
            _, base_ends = base
            np.testing.assert_array_equal(base_ends, np.arange(8, 40))

            # Mark row 20 unsafe: excludes ends 20..28 (since [e-8..e] contains 20).
            quality["unsafe"][20, 0] = True
            write_confidence(path, quality, version=VERSION)
            filtered = replay_pairs(path, 1, stride=4, limit=None, window_length=3)
            self.assertIsNotNone(filtered)
            _, filtered_ends = filtered
            expected = np.concatenate((np.arange(8, 20), np.arange(29, 40)))
            np.testing.assert_array_equal(filtered_ends, expected)

            # Dataset samples exact [e-8, e-4, e] windows and reloads cleanly from cache.
            ds_first = ExpertDataset(
                root, 1, "cpu", frameskip=16, window_length=3, cache=True
            )
            batch = ds_first.sample(16)
            self.assertEqual(batch.shape, (16, 3, layout.team_scene_size(1)))
            bx = batch[:, :, 0]
            np.testing.assert_allclose(bx[:, 1] - bx[:, 0], 0.04, atol=1e-5)
            np.testing.assert_allclose(bx[:, 2] - bx[:, 1], 0.04, atol=1e-5)

            ds_second = ExpertDataset(
                root, 1, "cpu", frameskip=16, window_length=3, cache=True
            )
            self.assertEqual(len(ds_second.ends), len(ds_first.ends))


if __name__ == "__main__":
    unittest.main()
