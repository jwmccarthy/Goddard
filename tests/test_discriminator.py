import argparse
import unittest
from pathlib import Path

import torch

from gaifo import add_gaifo_arguments, resolve_gaifo_defaults
from replays import layout
from replays.dataset import split_expert_matches
from training.arguments import add_ppo_arguments
from training.discriminator import (
    BALL_VELOCITY_SCALE,
    CAR_VELOCITY_SCALE,
    POSITION_SCALE,
    TICK_RATE,
    WINDOW_WEIGHT_SUFFIX,
    Discriminator,
    adapt_window_state,
    args_rewards,
    check_discriminator_state,
    integrate_positions,
    mirror_scene_pairs,
)
from training.imitation import (
    TransitionPairs,
    demo_transition_mask,
    generated_training_indices,
    imitation_rewards,
)
from training.rollout import Rollout

TICKS = 16
N_CARS = 2
SIZE = 9 + 21 * N_CARS


def configuration(*options):
    parser = argparse.ArgumentParser()
    add_ppo_arguments(parser)
    add_gaifo_arguments(parser)
    args = parser.parse_args(list(options))

    resolve_gaifo_defaults(args)

    return args


def trajectories(batch=3, window=4, trailing=5):
    """Constant-acceleration motion in normalized units."""
    torch.manual_seed(0)
    frames = torch.randn(batch, window, SIZE + trailing, dtype=torch.float64)

    for car in range(N_CARS):
        frames[..., 9 + 21 * car + 17] = 0

    dt = TICKS / TICK_RATE
    t = torch.arange(window, dtype=torch.float64) * dt
    pos_scale = torch.tensor(POSITION_SCALE, dtype=torch.float64)

    entities = [(0, BALL_VELOCITY_SCALE)] + [
        (9 + 21 * c, CAR_VELOCITY_SCALE) for c in range(N_CARS)
    ]

    for start, vel_norm in entities:
        p0 = torch.randn(batch, 1, 3, dtype=torch.float64)
        v0 = torch.randn(batch, 1, 3, dtype=torch.float64) * 0.3
        a = torch.randn(batch, 1, 3, dtype=torch.float64) * 0.2
        tt = t[None, :, None]

        vel = v0 * vel_norm + a * vel_norm * tt
        pos = p0 * pos_scale + v0 * vel_norm * tt + a * vel_norm * tt ** 2 / 2

        frames[..., start:start + 3] = pos / pos_scale
        frames[..., start + 3:start + 6] = vel / vel_norm

    return frames


class ResumeCompatibilityTests(unittest.TestCase):
    def test_missing_and_unexpected_keys_rejected(self):
        module = Discriminator(configuration(), 2)
        saved = dict(module.state_dict())
        extra = {**saved, "unexpected.weight": torch.zeros(1)}
        missing = dict(saved)

        missing.pop(next(iter(missing)))

        for state in (extra, missing):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                check_discriminator_state(state, module)


class WindowTransferTests(unittest.TestCase):
    def models(self, old, new):
        torch.manual_seed(0)

        source = Discriminator(
            configuration(f"--discriminator-window-length={old}"), 2
        )
        destination = Discriminator(
            configuration(f"--discriminator-window-length={new}"), 2
        )

        return source, destination

    def _check_window_transfer(self, old, new):
        source, destination = self.models(old, new)
        saved = source.state_dict()
        state, reshaped = adapt_window_state(saved, destination, old)

        destination.load_state_dict(state)

        self.assertEqual(
            reshaped,
            {
                f"heads.{i}.{WINDOW_WEIGHT_SUFFIX}"
                for i in range(len(destination.heads))
            }
        )

        for key, value in saved.items():
            if key not in reshaped:
                torch.testing.assert_close(state[key], value)

        frame = destination.frame_width
        shared = min(old, new) - 1

        for key in reshaped:
            before = saved[key].unflatten(1, (old, frame))
            after = state[key].unflatten(1, (new, frame))

            # Anchor frame, then most recent frames, then zeros.
            torch.testing.assert_close(after[:, 0], before[:, 0])
            torch.testing.assert_close(
                after[:, new - shared:], before[:, old - shared:]
            )
            self.assertEqual(
                after[:, 1:new - shared].abs().sum().item(), 0
            )

    def test_layers_carry_and_frame_blocks_align(self):
        for old, new in ((2, 5), (3, 9), (5, 3), (9, 2)):
            with self.subTest(old=old, new=new):
                self._check_window_transfer(old, new)


class DiscriminatorMirrorTests(unittest.TestCase):
    def _check_mirror_team(self, team_size, reflection):
        n_cars = 2 * team_size
        frames = torch.randn(3, 5, layout.team_scene_size(team_size))
        frames[0, :2] = float("nan")

        original = frames.clone()
        mask = torch.tensor([True, False, True])
        mirrored = mirror_scene_pairs(frames, n_cars, mask)

        torch.testing.assert_close(frames, original, equal_nan=True)
        torch.testing.assert_close(mirrored[1], frames[1])
        self.assertTrue(torch.isnan(mirrored[0, :2]).all())

        for start in (0, *(9 + 21 * i for i in range(n_cars))):
            for offset in ((0, 3) if start == 0 else (0, 3, 9, 12)):
                source = frames[mask, :, start + offset:start + offset + 3]
                actual = mirrored[mask, :, start + offset:start + offset + 3]

                torch.testing.assert_close(
                    actual, source @ reflection, equal_nan=True
                )

            # Angular velocity is axial: reflected cross products
            # acquire the extra determinant sign of a reflection.
            source = frames[mask, :, start + 6:start + 9]
            actual = mirrored[mask, :, start + 6:start + 9]

            torch.testing.assert_close(
                actual, -source @ reflection, equal_nan=True
            )

            if not start:
                continue

            torch.testing.assert_close(
                mirrored[..., start + 15:start + 21],
                frames[..., start + 15:start + 21],
                equal_nan=True
            )

        torch.testing.assert_close(
            mirror_scene_pairs(mirrored, n_cars, mask),
            original,
            equal_nan=True
        )

    def test_window_reflection_physics_padding_and_involution(self):
        reflection = torch.diag(torch.tensor([-1., 1., 1.]))

        for team_size in layout.TEAM_SIZES:
            with self.subTest(team_size=team_size):
                self._check_mirror_team(team_size, reflection)


class IntegratePositionsTests(unittest.TestCase):
    def test_constant_acceleration_unchanged(self):
        frames = trajectories()
        result = integrate_positions(frames, N_CARS, TICKS)

        torch.testing.assert_close(result, frames)


class ForwardKLRewardTests(unittest.TestCase):
    def test_probability_pooling_saturated_heads(self):
        args = configuration(
            "--discriminator-reward=forward-kl",
            "--discriminator-forward-kl-pooling=probability",
            "--discriminator-ratio-cap=4"
        )
        logits = torch.tensor([
            [1000., 1000., -1000.],
            [1000., 1000., 1000.],
            [-1000., -1000., -1000.]
        ], dtype=torch.bfloat16)

        torch.testing.assert_close(
            args_rewards(logits, args), torch.tensor([1., 3., -1.])
        )

    def test_ratio_rewards_adaptive_zero_centering_preserves_diffs_and_masks(self):
        steps, agents = 6, 4
        rows = torch.zeros(steps + 1, agents, SIZE, dtype=torch.float32)
        for s in range(steps + 1):
            for a in range(agents):
                rows[s, a, 0] = float(s * agents + a)
            for start in (9, 30):
                rows[s, :, start + 9] = 1.0
                rows[s, :, start + 14] = 1.0
        # Actor 3 transitions into demo on the final step.
        rows[steps, 3, 9 + 17] = 1.0

        terminated = torch.zeros(steps, agents, dtype=torch.bool)
        terminated[2, 1] = True
        terminated[5, 0] = True
        score_deltas = torch.zeros(steps, agents, dtype=torch.float32)
        score_deltas[5, 0] = 1.0
        score_deltas[3, 2] = -1.0

        scenes = TransitionPairs(
            rows[0],
            steps,
            SIZE,
            stride=1,
            window_length=3,
            mask_demo_transitions=True,
            n_cars=2
        )
        rollout = Rollout.allocate(steps, agents, 144, 7, torch.device("cpu"))
        for s in range(steps):
            scenes.record(
                s,
                rows[s],
                rows[s + 1],
                rows[s + 1],
                terminated[s],
                terminated[s],
                score_deltas[s]
            )

        # Deterministic per-frame skewed logits (including a high ratio outlier
        # that gets capped under forward-KL) so raw mean != 0.
        class SkewedDisc(torch.nn.Module):
            def forward(self, x):
                key = x[:, -1, 0]
                base = -1.2 + 0.12 * (key % 7.0)
                base = torch.where(key == 4.0, torch.full_like(base, 5.0), base)
                return torch.stack((base, base - 0.3, base + 0.2), dim=-1)

        gameplay = torch.linspace(0.1, 1.2, steps * agents).view(steps, agents)
        live = (~terminated) & (~scenes.demo_transitions())
        self.assertTrue((~live).any() and live.any())
        all_idx = torch.arange(steps * agents)
        raw_logits = SkewedDisc()(scenes.pairs(all_idx))

        for reward_mode in ("hellinger", "forward-kl"):
            with self.subTest(reward=reward_mode):
                scenes.terminated.copy_(terminated)
                args = configuration(
                    "--team-size=1",
                    "--no-compile",
                    "--no-bf16",
                    "--discriminator-window-length=3",
                    "--discriminator-decision-stride=1",
                    f"--discriminator-reward={reward_mode}",
                    "--discriminator-ratio-cap=10",
                    "--discriminator-inference-microbatch-size=7",
                    "--discriminator-motion-noise-scale=0",
                    "--discriminator-angular-noise-scale=0",
                    "--discriminator-boost-noise-scale=0"
                )
                args.imitation_reward_weight = 1.5
                args.gameplay_reward_weight = 0.25
                args.goal_reward_weight = 2.0

                rollout.rewards.copy_(gameplay)
                metrics = imitation_rewards(SkewedDisc(), scenes, rollout, args)

                # Separate imitation contribution from gameplay and goal components.
                imitation_only = (
                    rollout.rewards
                    - gameplay * args.gameplay_reward_weight
                    - score_deltas * args.goal_reward_weight
                )

                # Terminated and demo-transition frames receive exactly 0 imitation reward.
                torch.testing.assert_close(
                    imitation_only[~live],
                    torch.zeros_like(imitation_only[~live]),
                    atol=1e-6,
                    rtol=0
                )
                # Live imitation rewards have exact 0 mean while raw_reward remains uncentered.
                self.assertAlmostEqual(imitation_only[live].mean().item(), 0.0, places=5)
                self.assertAlmostEqual(metrics["imitation/reward_per_tick"], 0.0, places=5)
                self.assertGreater(abs(metrics["imitation/raw_reward_per_tick"]), 0.01)

                # Pairwise differences between live frames match uncentered weighted reward.
                raw_vals = args_rewards(raw_logits, args).view(steps, agents)
                expected_live = (
                    (raw_vals[live] - raw_vals[live].mean())
                    * args.imitation_reward_weight
                )
                torch.testing.assert_close(
                    imitation_only[live], expected_live, atol=1e-5, rtol=0
                )

                # All-terminated rollout stays finite with zero reward and zero metrics.
                scenes.terminated.fill_(True)
                rollout.rewards.zero_()
                zero_metrics = imitation_rewards(SkewedDisc(), scenes, rollout, args)
                self.assertTrue(torch.isfinite(rollout.rewards).all())
                self.assertAlmostEqual(zero_metrics["imitation/reward_per_tick"], 0.0, places=6)
                self.assertAlmostEqual(zero_metrics["imitation/raw_reward_per_tick"], 0.0, places=6)


class HoldoutTests(unittest.TestCase):
    def test_all_perspectives_and_periods_stay_in_one_split(self):
        paths = [
            Path(f"{player}-{period}-match{match}.npy")
            for match in range(100)
            for player in ("blue", "orange")
            for period in (1, 2)
        ]
        train, holdout = split_expert_matches(paths, .2)

        self.assertTrue(train)
        self.assertTrue(holdout)

        train_ids = {path.stem.split("-", 2)[2] for path in train}
        holdout_ids = {path.stem.split("-", 2)[2] for path in holdout}

        self.assertFalse(train_ids & holdout_ids)
        self.assertEqual((train, holdout), split_expert_matches(paths, .2))


class DemoTransitionMaskTests(unittest.TestCase):
    def test_excludes_demo_and_respawn_transitions_only(self):
        steps, agents = 8, 6
        rows = torch.zeros(steps + 1, agents, SIZE, dtype=torch.float32)
        for start in (9, 30):
            rows[:, :, start + 9] = 1.0
            rows[:, :, start + 14] = 1.0
        # Actor 0: all alive (kept)
        # Actor 1: all demoed (kept)
        rows[:, 1, 9 + 17] = 1.0
        # Actor 2: ego alive -> demo at step 7 (transition -> masked)
        rows[7:, 2, 9 + 17] = 1.0
        # Actor 3: ego demo -> respawn at step 7 (transition -> masked)
        rows[:7, 3, 9 + 17] = 1.0
        # Actor 4: peer alive -> demo at step 7 (transition -> masked)
        rows[7:, 4, 30 + 17] = 1.0
        # Actor 5: reset at step 5, then all alive on steps 6..8 (padded -> kept)
        done = torch.zeros(steps, agents, dtype=torch.bool)
        done[5, 5] = True

        scenes = TransitionPairs(
            rows[0],
            steps,
            SIZE,
            stride=2,
            window_length=3,
            mask_demo_transitions=True,
            n_cars=2
        )
        rollout = Rollout.allocate(steps, agents, 144, 7, torch.device("cpu"))
        for s in range(steps):
            scenes.record(
                s,
                rows[s],
                rows[s + 1],
                rows[s + 1],
                done[s],
                torch.zeros(agents, dtype=torch.bool),
                torch.zeros(agents)
            )

        # At step=7 (window frames [3, 5, 7] + successor=8 => frames [4, 6, 8]):
        trans = scenes.demo_transitions()
        expected_step7 = torch.tensor([False, False, True, True, True, False])
        torch.testing.assert_close(trans[7], expected_step7)

        step7_indices = 7 * agents + torch.arange(agents)
        pairs7 = scenes.pairs(step7_indices)
        torch.testing.assert_close(demo_transition_mask(pairs7, 2), expected_step7)

        train_idx = set(generated_training_indices(rollout, scenes).tolist())
        for actor, is_trans in enumerate(expected_step7.tolist()):
            flat = 7 * agents + actor
            self.assertEqual(flat in train_idx, not is_trans)

        # Verify imitation_rewards zeroes rewards on demo-transition windows.
        args = configuration(
            "--team-size=1",
            "--no-compile",
            "--no-bf16",
            "--discriminator-window-length=3",
            "--discriminator-decision-stride=2",
            "--discriminator-reward=logit",
            "--discriminator-motion-noise-scale=0",
            "--discriminator-angular-noise-scale=0",
            "--discriminator-boost-noise-scale=0"
        )
        args.imitation_reward_weight = 1.0
        args.gameplay_reward_weight = 0.0
        args.goal_reward_weight = 0.0

        class ConstantDisc(torch.nn.Module):
            def forward(self, x):
                return torch.full((len(x), 3), 2.5, device=x.device)

        rollout.rewards.zero_()
        imitation_rewards(ConstantDisc(), scenes, rollout, args)
        for actor, is_trans in enumerate(expected_step7.tolist()):
            if is_trans:
                self.assertEqual(rollout.rewards[7, actor].item(), 0.0)
            else:
                self.assertAlmostEqual(rollout.rewards[7, actor].item(), 2.5, places=5)


if __name__ == "__main__":
    unittest.main()
