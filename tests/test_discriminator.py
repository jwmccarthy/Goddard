import argparse
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from gaifo import (
    add_gaifo_arguments,
    check_imitation_arguments,
    parse_arguments,
    resolve_gaifo_defaults,
)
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
    add_motion_noise,
    args_rewards,
    check_discriminator_state,
    discriminator_rewards,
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
    def test_resume_preserves_head_layout(self):
        for heads in ("nested", "nested-no-ego", "global"):
            with self.subTest(heads=heads):
                args = configuration(
                    "--team-size=1", f"--discriminator-heads={heads}",
                    "--discriminator-integrate-positions"
                )
                weights = Discriminator(args, 2).state_dict()
                payload = {"config": vars(args).copy(), "discriminator": weights}
                with (
                    patch("gaifo.read_checkpoint", return_value=payload),
                    patch("gaifo.replay_paths", return_value=(1, [])),
                    patch("sys.argv", ["gaifo.py", "--resume=checkpoint.pt"])
                ):
                    resumed = parse_arguments()
                self.assertEqual(resumed.discriminator_heads, heads)
                self.assertTrue(resumed.discriminator_integrate_positions)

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

    def test_layers_carry_and_frame_blocks_align(self):
        for old, new in ((2, 5), (3, 9), (5, 3), (9, 2)):
            with self.subTest(old=old, new=new):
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

                for key in reshaped:
                    before = saved[key].unflatten(1, (old, frame))
                    after = state[key].unflatten(1, (new, frame))
                    shared = min(old, new) - 1

                    # Anchor frame, then most recent frames, then zeros.
                    torch.testing.assert_close(after[:, 0], before[:, 0])
                    torch.testing.assert_close(
                        after[:, new - shared:], before[:, old - shared:]
                    )
                    self.assertEqual(
                        after[:, 1:new - shared].abs().sum().item(), 0
                    )


class DiscriminatorMirrorTests(unittest.TestCase):
    def test_window_reflection_physics_padding_and_involution(self):
        reflection = torch.diag(torch.tensor([-1., 1., 1.]))

        for team_size in layout.TEAM_SIZES:
            with self.subTest(team_size=team_size):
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

                        torch.testing.assert_close(actual, source @ reflection, equal_nan=True)

                    # Angular velocity is axial: reflected cross products
                    # acquire the extra determinant sign of a reflection.
                    source = frames[mask, :, start + 6:start + 9]
                    actual = mirrored[mask, :, start + 6:start + 9]

                    torch.testing.assert_close(actual, -source @ reflection, equal_nan=True)

                    if not start:
                        continue

                    torch.testing.assert_close(
                        mirrored[..., start + 15:start + 21],
                        frames[..., start + 15:start + 21], equal_nan=True
                    )

                torch.testing.assert_close(
                    mirror_scene_pairs(mirrored, n_cars, mask),
                    original, equal_nan=True
                )


class IntegratePositionsTests(unittest.TestCase):
    def test_constant_acceleration_unchanged(self):
        frames = trajectories()
        result = integrate_positions(frames, N_CARS, TICKS)

        torch.testing.assert_close(result, frames)


class ForwardKLRewardTests(unittest.TestCase):
    def test_default_averages_individually_capped_odds(self):
        logits = torch.tensor([
            [0.0, 2.0, -2.0, 0.0],
            [1.0, 3.0, 1.0, 3.0],
            [5.0, -5.0, 0.0, 0.0]
        ])

        uncapped = discriminator_rewards(
            logits,
            discriminator_forward_kl_reward=True,
            discriminator_ratio_cap=1000.0
        )

        torch.testing.assert_close(uncapped, logits.exp().mean(-1) - 1.0)

        cap = 4.0
        capped = discriminator_rewards(
            logits,
            discriminator_forward_kl_reward=True,
            discriminator_ratio_cap=cap
        )

        expected_capped = logits.exp().clamp_max(cap).mean(-1) - 1.0
        torch.testing.assert_close(capped, expected_capped)
        args = configuration(
            "--discriminator-reward=forward-kl", "--discriminator-ratio-cap=4"
        )
        torch.testing.assert_close(args_rewards(logits, args), expected_capped)

    def test_pooling_disagreeing_heads(self):
        logits = torch.tensor([[9., 1.], [2., 2.]]).log()
        for pooling, expected in (
            ("logit", 2.0),
            ("probability", 4/3),
            ("odds", 4.0)
        ):
            with self.subTest(pooling=pooling):
                args = configuration(
                    "--discriminator-reward=forward-kl",
                    f"--discriminator-forward-kl-pooling={pooling}"
                )
                torch.testing.assert_close(
                    args_rewards(logits, args), torch.tensor([expected, 1.0])
                )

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

    def test_logit_reward_averages_raw_logits(self):
        args = configuration("--discriminator-reward=logit")
        logits = torch.tensor([[1.0, -3.0, 2.0, 4.0], [-2.0, 0.0, -1.0, -1.0]])

        self.assertTrue(args.discriminator_logit_reward)
        torch.testing.assert_close(
            args_rewards(logits, args),
            torch.tensor([1.0, -1.0])
        )

    def test_hellinger_is_default_and_matches_formula(self):
        fresh = configuration()
        self.assertEqual(fresh.discriminator_reward, "hellinger")
        self.assertTrue(fresh.discriminator_hellinger_reward)

        logits = torch.tensor([
            [0.0, 2.0, -2.0],
            [1.0, 3.0, 1.0],
            [10.0, -10.0, 0.0]
        ])
        uncapped = discriminator_rewards(
            logits,
            discriminator_hellinger_reward=True,
            discriminator_ratio_cap=1e6
        )
        torch.testing.assert_close(
            uncapped, 2.0 * ((0.5 * logits).exp().mean(-1) - 1.0)
        )

        args = configuration("--discriminator-ratio-cap=4")
        expected_capped = 2.0 * (
            (0.5 * logits).exp().clamp_max(2.0).mean(-1) - 1.0
        )
        torch.testing.assert_close(args_rewards(logits, args), expected_capped)

        # Extreme logits stay finite and bounded below at -2.0.
        extreme = torch.tensor([[1000.0, 1000.0], [-1000.0, -1000.0]], dtype=torch.bfloat16)
        torch.testing.assert_close(
            args_rewards(extreme, args), torch.tensor([2.0, -2.0])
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

    def test_global_only_discriminator_head(self):
        for team_size in (1, 2, 3):
            with self.subTest(team_size=team_size):
                n_cars = 2 * team_size
                args = configuration(
                    f"--team-size={team_size}",
                    "--discriminator-heads=global",
                    "--discriminator-window-length=3"
                )
                disc = Discriminator(args, n_cars)
                self.assertEqual(disc.names, ("global",))
                self.assertEqual(len(disc.heads), 1)
                self.assertEqual(disc.heads[0].scope, "global")
                scene_size = 9 + 21 * n_cars
                frames = torch.randn(5, 3, scene_size)
                for car in range(n_cars):
                    frames[:, :, 9 + car * 21 + 17] = 0.0
                out = disc(frames)
                self.assertEqual(out.shape, (5, 1))
                self.assertTrue(torch.isfinite(out).all())
                rew = args_rewards(out, args)
                self.assertEqual(rew.shape, (5,))
                self.assertTrue(torch.isfinite(rew).all())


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


class BoostNoiseTests(unittest.TestCase):
    def test_boost_noise_perturbs_only_live_non_demoed_boost(self):
        torch.manual_seed(0)
        pairs = torch.zeros(256, 3, SIZE, dtype=torch.float32)
        pairs[:, :, 24] = 0.5
        pairs[:, :, 45] = 0.75
        # Padding frame on row 0, demoed car 1 on row 1.
        pairs[0, 0, :] = float("nan")
        pairs[1, :, 9 + 21 + 17] = 1.0

        noisy = add_motion_noise(pairs, N_CARS, 0.0, 0.0, boost_scale=0.015)

        self.assertTrue(torch.isnan(noisy[0, 0]).all())
        torch.testing.assert_close(noisy[1, :, 45], pairs[1, :, 45])
        # Non-boost columns remain untouched.
        mask = torch.ones(SIZE, dtype=torch.bool)
        mask[[24, 45]] = False
        torch.testing.assert_close(noisy[2:, :, mask], pairs[2:, :, mask])
        # Empirical noise scale on live non-demoed boost matches boost_scale.
        diff = noisy[2:, :, 24] - pairs[2:, :, 24]
        self.assertGreater(diff.std().item(), 0.011)
        self.assertLess(diff.std().item(), 0.019)

    def test_boost_noise_defaults_and_resume_override(self):
        fresh = configuration()
        self.assertAlmostEqual(fresh.discriminator_boost_noise_scale, 0.015)
        self.assertFalse(fresh.discriminator_round_boost)

        old = configuration(
            "--team-size=1",
            "--discriminator-boost-noise-scale=0.0",
            "--discriminator-round-boost"
        )
        payload = {
            "config": vars(old).copy(),
            "discriminator": Discriminator(old, 2).state_dict()
        }

        with (
            patch("gaifo.read_checkpoint", return_value=payload),
            patch("gaifo.replay_paths", return_value=(1, [])),
            patch(
                "sys.argv",
                [
                    "gaifo.py",
                    "--resume=checkpoint.pt",
                    "--discriminator-boost-noise-scale=0.015",
                    "--no-discriminator-round-boost"
                ]
            )
        ):
            overridden = parse_arguments()
        self.assertAlmostEqual(
            overridden.discriminator_boost_noise_scale, 0.015
        )
        self.assertFalse(overridden.discriminator_round_boost)


class CarAngularVelocityTests(unittest.TestCase):
    def _perturb_car_spin(self, frames: torch.Tensor) -> torch.Tensor:
        perturbed = frames.clone()
        for car in range(N_CARS):
            start = 9 + 21 * car
            perturbed[..., start + 6 : start + 9] = (
                perturbed[..., start + 6 : start + 9] + 5.0
            )
        return perturbed

    def test_hidden_by_default_across_head_layouts(self):
        torch.manual_seed(0)
        frames = torch.randn(4, 3, SIZE, dtype=torch.float32)
        for car in range(N_CARS):
            frames[..., 9 + 21 * car + 17] = 0.0
        perturbed = self._perturb_car_spin(frames)

        fresh = configuration("--discriminator-window-length=3")
        self.assertFalse(fresh.discriminator_car_angular_velocity)

        for heads in ("nested", "nested-no-ego", "global"):
            with self.subTest(heads=heads):
                args = configuration(
                    "--discriminator-window-length=3",
                    f"--discriminator-heads={heads}"
                )
                disc = Discriminator(args, N_CARS).eval()
                torch.testing.assert_close(disc(frames), disc(perturbed))

        # Restoring the flag makes car angular velocity observable again.
        exposed_args = configuration(
            "--discriminator-window-length=3",
            "--discriminator-car-angular-velocity"
        )
        exposed = Discriminator(exposed_args, N_CARS).eval()
        diff = (exposed(frames) - exposed(perturbed)).abs().max().item()
        self.assertGreater(diff, 1e-4)


class LinearVelocityTests(unittest.TestCase):
    def _perturb_linear_velocity(self, frames: torch.Tensor) -> torch.Tensor:
        perturbed = frames.clone()
        perturbed[..., 3:6] = perturbed[..., 3:6] + 3.0
        for car in range(N_CARS):
            start = 9 + 21 * car
            perturbed[..., start + 3 : start + 6] = (
                perturbed[..., start + 3 : start + 6] + 3.0
            )
        return perturbed

    def test_linear_velocity_hidden_by_default_across_head_layouts(self):
        torch.manual_seed(0)
        frames = torch.randn(4, 3, SIZE, dtype=torch.float32)
        for car in range(N_CARS):
            frames[..., 9 + 21 * car + 17] = 0.0
        perturbed = self._perturb_linear_velocity(frames)

        fresh = configuration("--discriminator-window-length=3")
        self.assertFalse(fresh.discriminator_linear_velocity)

        for heads in ("nested", "nested-no-ego", "global"):
            with self.subTest(heads=heads):
                args = configuration(
                    "--discriminator-window-length=3",
                    f"--discriminator-heads={heads}"
                )
                disc = Discriminator(args, N_CARS).eval()
                torch.testing.assert_close(disc(frames), disc(perturbed))

        exposed_args = configuration(
            "--discriminator-window-length=3",
            "--discriminator-linear-velocity"
        )
        exposed = Discriminator(exposed_args, N_CARS).eval()
        diff = (exposed(frames) - exposed(perturbed)).abs().max().item()
        self.assertGreater(diff, 1e-4)


class DiscriminatorLearningRateScheduleTests(unittest.TestCase):
    def test_follows_policy_schedule_and_allows_explicit_end(self):
        from training.schedules import (
            schedule_discriminator_learning_rate,
            schedule_learning_rate,
            scheduled_discriminator_learning_rate,
        )

        args = configuration(
            "--team-size=1",
            "--timesteps=1000",
            "--learning-rate=3e-4",
            "--learning-rate-end=5e-5",
            "--discriminator-learning-rate=3e-4"
        )
        p1 = torch.nn.Parameter(torch.zeros(2))
        p2 = torch.nn.Parameter(torch.zeros(2))
        pol_opt = torch.optim.Adam([p1], lr=args.learning_rate)
        disc_opt = torch.optim.Adam([p2], lr=args.discriminator_learning_rate)

        for step in (0, 250, 500, 1000, 1500):
            schedule_learning_rate(pol_opt, args, step)
            lr = schedule_discriminator_learning_rate(disc_opt, args, step)
            self.assertAlmostEqual(lr, pol_opt.param_groups[0]["lr"], places=10)
            self.assertAlmostEqual(disc_opt.param_groups[0]["lr"], lr, places=10)

        # Proportional scaling when discriminator_learning_rate != learning_rate.
        scaled = configuration(
            "--team-size=1",
            "--timesteps=1000",
            "--learning-rate=3e-4",
            "--learning-rate-end=6e-5",
            "--discriminator-learning-rate=1.5e-4"
        )
        self.assertAlmostEqual(scheduled_discriminator_learning_rate(scaled, 0), 1.5e-4)
        self.assertAlmostEqual(scheduled_discriminator_learning_rate(scaled, 500), 9.0e-5)
        self.assertAlmostEqual(scheduled_discriminator_learning_rate(scaled, 1000), 3.0e-5)

        # Explicit end overrides proportional schedule.
        explicit = configuration(
            "--team-size=1",
            "--timesteps=1000",
            "--discriminator-learning-rate=3e-4",
            "--discriminator-learning-rate-end=1.5e-4"
        )
        lr = schedule_discriminator_learning_rate(disc_opt, explicit, 1000)
        self.assertAlmostEqual(lr, 1.5e-4)
        self.assertAlmostEqual(disc_opt.param_groups[0]["lr"], 1.5e-4)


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

    def test_default_enabled(self):
        fresh = configuration()
        self.assertTrue(fresh.discriminator_mask_demo_transitions)


class DownsideSofteningTests(unittest.TestCase):
    def test_defaults_validation_and_resume_override(self):
        fresh = configuration()
        self.assertEqual(fresh.discriminator_downside_scale, 1.0)

        for bad in ("-0.1", "1.5"):
            parser = argparse.ArgumentParser()
            add_ppo_arguments(parser)
            add_gaifo_arguments(parser)
            args = parser.parse_args([f"--discriminator-downside-scale={bad}"])
            with self.assertRaises(SystemExit):
                check_imitation_arguments(parser, args)

        for unsupported in ("softplus", "amp", "log"):
            parser = argparse.ArgumentParser()
            add_ppo_arguments(parser)
            add_gaifo_arguments(parser)
            args = parser.parse_args([
                f"--discriminator-reward={unsupported}",
                "--discriminator-downside-scale=0.5"
            ])
            with self.assertRaises(SystemExit):
                check_imitation_arguments(parser, args)

        old = configuration("--team-size=1", "--discriminator-reward=forward-kl")
        payload = {
            "config": vars(old).copy(),
            "discriminator": Discriminator(old, 2).state_dict()
        }
        with (
            patch("gaifo.read_checkpoint", return_value=payload),
            patch("gaifo.replay_paths", return_value=(1, [])),
            patch(
                "sys.argv",
                [
                    "gaifo.py",
                    "--resume=checkpoint.pt",
                    "--discriminator-downside-scale=0.4"
                ]
            )
        ):
            overridden = parse_arguments()
        self.assertAlmostEqual(overridden.discriminator_downside_scale, 0.4)

    def test_scales_negative_side_only_across_supported_rewards(self):
        logits = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.5],
            [-1.0, -2.0, -3.0],
            [1.2, -1.5, -0.5]
        ])

        # Forward-KL odds pooling: per-head negative scaling protects positive heads.
        fkl_raw = (logits.exp().clamp_max(15.0) - 1.0)
        for scale in (1.0, 0.5, 0.0):
            args = configuration(
                "--discriminator-reward=forward-kl",
                "--discriminator-ratio-cap=15",
                f"--discriminator-downside-scale={scale}"
            )
            expected = torch.where(fkl_raw < 0, fkl_raw * scale, fkl_raw).mean(-1)
            actual = args_rewards(logits, args)
            torch.testing.assert_close(actual, expected)
            self.assertAlmostEqual(actual[0].item(), 0.0, places=6)

        # Positive-only row is untouched; all-negative row scales exactly by 0.5.
        fkl_1 = args_rewards(
            logits,
            configuration("--discriminator-reward=forward-kl", "--discriminator-ratio-cap=15")
        )
        fkl_half = args_rewards(
            logits,
            configuration(
                "--discriminator-reward=forward-kl",
                "--discriminator-ratio-cap=15",
                "--discriminator-downside-scale=0.5"
            )
        )
        torch.testing.assert_close(fkl_half[1], fkl_1[1])
        torch.testing.assert_close(fkl_half[2], 0.5 * fkl_1[2])
        self.assertGreater(fkl_half[3].item(), fkl_1[3].item())

        # Forward-KL logit & probability pooling also soften negative side cleanly.
        for pooling in ("logit", "probability"):
            args_1 = configuration(
                "--discriminator-reward=forward-kl",
                f"--discriminator-forward-kl-pooling={pooling}"
            )
            args_half = configuration(
                "--discriminator-reward=forward-kl",
                f"--discriminator-forward-kl-pooling={pooling}",
                "--discriminator-downside-scale=0.5"
            )
            r1 = args_rewards(logits, args_1)
            rh = args_rewards(logits, args_half)
            torch.testing.assert_close(rh[1], r1[1])
            torch.testing.assert_close(rh[2], 0.5 * r1[2])

        # Hellinger reward.
        hel_raw = 2.0 * ((0.5 * logits).exp().clamp_max(10.0 ** 0.5) - 1.0)
        for scale in (1.0, 0.5, 0.0):
            args = configuration(
                "--discriminator-reward=hellinger",
                "--discriminator-ratio-cap=10",
                f"--discriminator-downside-scale={scale}"
            )
            expected = torch.where(hel_raw < 0, hel_raw * scale, hel_raw).mean(-1)
            torch.testing.assert_close(args_rewards(logits, args), expected)

        # Logit reward.
        args_logit = configuration(
            "--discriminator-reward=logit",
            "--discriminator-downside-scale=0.25"
        )
        expected_logit = torch.where(logits < 0, logits * 0.25, logits).mean(-1)
        torch.testing.assert_close(args_rewards(logits, args_logit), expected_logit)

    def test_imitation_rewards_zero_centered_with_downside_softening(self):
        steps, agents = 5, 4
        rows = torch.zeros(steps + 1, agents, SIZE, dtype=torch.float32)
        for s in range(steps + 1):
            for a in range(agents):
                rows[s, a, 0] = float(s * agents + a)
            for start in (9, 30):
                rows[s, :, start + 9] = 1.0
                rows[s, :, start + 14] = 1.0

        done = torch.zeros(steps, agents, dtype=torch.bool)
        done[2, 1] = True
        scenes = TransitionPairs(rows[0], steps, SIZE, stride=1, window_length=3, n_cars=2)
        rollout = Rollout.allocate(steps, agents, 144, 7, torch.device("cpu"))
        for s in range(steps):
            scenes.record(s, rows[s], rows[s + 1], rows[s + 1], done[s], done[s], torch.zeros(agents))

        class MixedDisc(torch.nn.Module):
            def forward(self, x):
                key = x[:, -1, 0]
                base = torch.where(
                    key % 5.0 == 0.0,
                    torch.full_like(key, 1.5),
                    torch.where(key % 2.0 == 0.0, torch.full_like(key, -2.5), torch.full_like(key, -0.3))
                )
                return torch.stack((base, base - 0.2, base + 0.1), dim=-1)

        all_logits = MixedDisc()(scenes.pairs(torch.arange(steps * agents)))
        live = ~done

        for reward_mode in ("forward-kl", "hellinger"):
            with self.subTest(reward=reward_mode):
                args = configuration(
                    "--team-size=1",
                    "--no-compile",
                    "--no-bf16",
                    "--discriminator-window-length=3",
                    "--discriminator-decision-stride=1",
                    f"--discriminator-reward={reward_mode}",
                    "--discriminator-ratio-cap=15",
                    "--discriminator-downside-scale=0.5",
                    "--discriminator-motion-noise-scale=0",
                    "--discriminator-angular-noise-scale=0",
                    "--discriminator-boost-noise-scale=0"
                )
                args.imitation_reward_weight = 1.0
                rollout.rewards.zero_()
                metrics = imitation_rewards(MixedDisc(), scenes, rollout, args)
                self.assertAlmostEqual(rollout.rewards[live].mean().item(), 0.0, places=5)
                self.assertAlmostEqual(metrics["imitation/reward_per_tick"], 0.0, places=5)
                torch.testing.assert_close(rollout.rewards[~live], torch.zeros_like(rollout.rewards[~live]))
                raw = args_rewards(all_logits, args).view(steps, agents)
                torch.testing.assert_close(
                    rollout.rewards[live], raw[live] - raw[live].mean(), atol=1e-5, rtol=0
                )


if __name__ == "__main__":
    unittest.main()
