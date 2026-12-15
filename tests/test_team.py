import argparse
import json
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from gaifo import add_gaifo_arguments, resolve_gaifo_defaults
from replays import layout
from training.arguments import add_ppo_arguments
from training.discriminator import Discriminator
from training.imitation import (
    TransitionPairs,
    generated_training_indices,
    imitation_rewards,
)
from training.models import Agent
from training.ppo import ppo_loss, update_ppo
from training.replay_resets import ReplayResetDataset, ReplayResetProvider
from training.rollout import (
    Rollout,
    collect,
    compute_gae,
    evaluate_timeouts,
)


def arguments(team_size=2, *options):
    parser = argparse.ArgumentParser()
    add_ppo_arguments(parser)
    add_gaifo_arguments(parser)
    args = parser.parse_args([
        "--team-size", str(team_size), "--no-compile", "--no-bf16",
        "--hidden-size", "16", "--layers", "1", "--n-sim", "2",
        "--discriminator-hidden-size", "16", "--discriminator-embedding-size", "8",
        "--rollout", "4", "--minibatch-size", "16", "--update-epochs", "1",
        "--discriminator-update-microbatch-size", "3",
        "--discriminator-motion-noise-scale", "0",
        "--discriminator-angular-noise-scale", "0", *options
    ])

    resolve_gaifo_defaults(args)

    return args


def scenes(n_cars=4, count=6, length=2):
    generator = torch.Generator().manual_seed(13)
    frames = torch.randn(count, length, 9 + 21 * n_cars, generator=generator)
    cars = frames[..., 9:].unflatten(-1, (n_cars, 21))
    cars[..., 15:] = 0
    cars[..., 15] = 0.5

    return frames


def write_replays(directory, team_size, count=260):
    """Every car's ego-first export of one period."""
    directory.mkdir(parents=True, exist_ok=True)
    n_cars = 2 * team_size
    ball = np.zeros((count, 9), dtype=np.float32)
    ball[:, 0] = 0.1 + np.arange(count) * 1e-4
    ball[:, 2] = 0.3
    cars = np.zeros((count, n_cars, 21), dtype=np.float32)
    cars[..., 0] = np.arange(n_cars) * 0.1 + 0.2
    cars[..., 1] = -0.3
    cars[..., 2] = 0.01
    cars[..., 9] = cars[..., 14] = cars[..., 16] = 1
    cars[..., 15] = 0.5

    for ego in range(n_cars):
        side = ego // team_size
        order = [ego] + [i for i in range(n_cars) if i != ego and i // team_size == side]
        order += [i for i in range(n_cars) if i // team_size != side]
        own_ball, own_cars = ball.copy(), cars[:, order].copy()

        if side:
            for start in (0, 3, 6):
                own_ball[:, start:start + 2] *= -1

            for start in (0, 3, 6, 9, 12):
                own_cars[..., start:start + 2] *= -1

        rows = np.zeros((count, layout.team_replay_row_size(team_size)), dtype=np.float32)
        rows[:, :9] = own_ball
        rows[:, 9:layout.team_scene_size(team_size)] = own_cars.reshape(count, -1)

        internal = layout.team_observation_size(team_size)

        rows[:, internal] = 1
        rows[:, internal + 1] = (ego + 1) * 0.1

        path = directory / f"{ego}-0-match.npy"

        np.save(path, rows)

        metadata = {
            "ego_won":        side == 0,
            "goal_outcome":   "scored" if side == 0 else "conceded",
            "frameskip":      layout.PARSED_FRAMESKIP,
            "goal_terminal":  False,
            "reconstruction": {"version": "legacy"}
        }

        path.with_suffix(".json").write_text(json.dumps(metadata))


class ReplayFormatTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        self.root = Path(temporary.name)

        write_replays(self.root / "parsed", 2)

    def test_resets_restore_every_cars_internal_state(self):
        data = ReplayResetDataset(self.root, 2, "cpu", max_states=8)
        expected = torch.tensor([0.1, 0.2, 0.3, 0.4]).expand(8, -1)

        torch.testing.assert_close(data.internal_states[..., 1].sort(-1).values, expected)

        provider = ReplayResetProvider(data, fraction=1)
        state = provider(torch.tensor([True, False, True]))

        self.assertEqual(state.car_internal_state.shape, (3, 4, layout.INTERNAL_SIZE))
        torch.testing.assert_close(state.reset_mask, torch.tensor([True, False, True]))


class DiscriminatorScopeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

        self.args = arguments()
        self.model = Discriminator(self.args, 4)
        self.frames = scenes()

    def test_nested_no_ego_keeps_the_remaining_nested_scores(self):
        for team_size in layout.TEAM_SIZES:
            with self.subTest(team_size=team_size):
                n_cars = 2 * team_size
                nested = Discriminator(arguments(team_size), n_cars)
                args = arguments(team_size, "--discriminator-heads=nested-no-ego")
                model = Discriminator(args, n_cars)
                self.assertEqual(model.names, nested.names[1:])

                model.heads.load_state_dict(nested.heads[1:].state_dict())
                frames = scenes(n_cars)
                torch.testing.assert_close(model(frames), nested(frames)[:, 1:], rtol=0, atol=0)

    def test_information_boundaries(self):
        expected = self.model(self.frames)

        self.assertEqual(
            self.model.names,
            ("ego", "ego-ball", "ego-ball-teammates", "global")
        )
        self.assertEqual(expected.shape, (6, 4))

        # Ball perturbation affects every head except ego.
        changed_ball = self.frames.clone()
        changed_ball[..., :6] += 2
        actual_ball = self.model(changed_ball)

        torch.testing.assert_close(actual_ball[:, 0], expected[:, 0], rtol=0, atol=0)
        for head in (1, 2, 3):
            self.assertFalse(torch.equal(actual_ball[:, head], expected[:, head]))

        # Teammate perturbation affects ego-ball-teammates and global only.
        changed_ally = self.frames.clone()
        changed_ally[..., 9 + 21 * 1 : 9 + 21 * 1 + 16] += 2
        actual_ally = self.model(changed_ally)

        for head in (0, 1):
            torch.testing.assert_close(actual_ally[:, head], expected[:, head], rtol=0, atol=0)
        for head in (2, 3):
            self.assertFalse(torch.equal(actual_ally[:, head], expected[:, head]))

        # Opponent perturbations affect global only.
        for car in (2, 3):
            changed_opp = self.frames.clone()
            changed_opp[..., 9 + 21 * car : 9 + 21 * car + 16] += 2
            actual_opp = self.model(changed_opp)

            for head in (0, 1, 2):
                torch.testing.assert_close(actual_opp[:, head], expected[:, head], rtol=0, atol=0)
            self.assertFalse(torch.equal(actual_opp[:, 3], expected[:, 3]))

    def test_duels_omits_teammates_head_and_trios_is_teammate_symmetric(self):
        duels = Discriminator(arguments(1), 2)
        self.assertEqual(duels.names, ("ego", "ego-ball", "global"))

        duel_frames = scenes(n_cars=2)
        duel_expected = duels(duel_frames)
        self.assertEqual(duel_expected.shape, (6, 3))

        changed_opp = duel_frames.clone()
        changed_opp[..., 9 + 21 : 9 + 21 + 16] += 2
        duel_actual = duels(changed_opp)

        for head in (0, 1):
            torch.testing.assert_close(duel_actual[:, head], duel_expected[:, head], rtol=0, atol=0)
        self.assertFalse(torch.equal(duel_actual[:, 2], duel_expected[:, 2]))

        trios = Discriminator(self.args, 6)
        self.assertEqual(
            trios.names,
            ("ego", "ego-ball", "ego-ball-teammates", "global")
        )

        trios_frames = scenes(n_cars=6)
        trios_expected = trios(trios_frames)
        swapped = trios_frames.clone()
        car1 = slice(9 + 21 * 1, 9 + 21 * 2)
        car2 = slice(9 + 21 * 2, 9 + 21 * 3)
        swapped[..., car1], swapped[..., car2] = (
            trios_frames[..., car2].clone(),
            trios_frames[..., car1].clone()
        )

        torch.testing.assert_close(trios(swapped), trios_expected, rtol=1e-5, atol=1e-5)


class Codec:
    def mask(self, observations):
        return torch.ones((*observations.shape[:-1], 18), dtype=torch.bool)


class CarEnvironment:
    """CPU collector fixture."""
    device = torch.device("cpu")
    n_cars = 4

    def __init__(self, frames):
        self.observation = frames
        self.actions = []
        self.steps = 0
        self._team_sign = torch.tensor([1., 1., -1., -1.])
        self.events = SimpleNamespace(score_delta=torch.zeros(2))

    def step(self, actions):
        self.actions.append(actions.clone())
        self.steps += 1
        self.observation = self.observation + .001

        done = torch.zeros(8, dtype=torch.bool)

        if self.steps == 2:
            done[:4] = True

        self.events.score_delta[:] = torch.tensor([1., 0.]) if self.steps == 2 else 0

        return self.observation, torch.zeros(8), done, torch.zeros_like(done), {"final_obs": self.observation}

    def drain_episode_reports(self):
        return []


class PerCarTrainingTests(unittest.TestCase):
    def test_four_car_collection_rewards_gae_and_ppo(self):
        args = arguments()

        frames = scenes(count=8)[:, 0]
        env = CarEnvironment(frames)
        agent = Agent(93, (3, 3, 3, 2, 2, 3, 2), Codec(), 16, 1)
        rollout = Rollout.allocate(4, 8, 93, 7, torch.device("cpu"))
        transitions = TransitionPairs(frames, 4, 93, stride=1)

        next_obs = collect(
            env,
            agent,
            agent.get_action_and_value,
            rollout,
            frames,
            args,
            transitions=transitions
        )

        self.assertEqual(rollout.actions.shape, (4, 8, 7))
        self.assertTrue(all(action.shape == (8, 7) for action in env.actions))
        self.assertEqual(len(generated_training_indices(rollout, transitions)), 28)

        torch.testing.assert_close(transitions.score_deltas[1], torch.tensor([1., 1., -1., -1., 0., 0., 0., 0.]))

        model = Discriminator(args, 4)
        args.discriminator_forward_kl_reward = True
        args.discriminator_ratio_cap = 1e-4
        metrics = imitation_rewards(model, transitions, rollout, args)

        self.assertEqual(metrics["imitation/ratio_capped_fraction"], 1.0)
        self.assertTrue(torch.isfinite(rollout.rewards).all())

        compute_gae(rollout, agent.get_value(next_obs).detach(), .99, .95)

        optimizer = torch.optim.Adam(agent.parameters(), lr=.001)
        before = next(agent.actor.parameters()).detach().clone()

        update_ppo(agent, optimizer, ppo_loss, rollout, args)

        self.assertFalse(torch.equal(before, next(agent.actor.parameters())))

    def test_sparse_timeouts_evaluate_only_truncated_actors(self):
        args = arguments()
        agent = Agent(93, (3, 3, 3, 2, 2, 3, 2), Codec(), 16, 1)
        rollout = Rollout.allocate(4, 8, 93, 7, torch.device("cpu"))
        rollout.timeout_values.zero_()

        obs0 = scenes(count=8)[:, 0]
        obs2 = scenes(count=8)[:, 1]
        mask0 = torch.tensor([False, True, False, False, False, False, True, False])
        mask2 = torch.tensor([True, False, False, False, False, False, False, False])

        rollout.record_timeout(0, obs0, mask0)
        rollout.record_timeout(1, obs0, torch.zeros(8, dtype=torch.bool))
        rollout.record_timeout(2, obs2, mask2)

        self.assertEqual(rollout.timeout_steps, [0, 2])

        evaluate_timeouts(agent, rollout, torch.device("cpu"), args)

        self.assertEqual(rollout.timeout_observations, [])

        with torch.no_grad():
            expected = torch.zeros(4, 8)
            expected[0, mask0] = agent.get_value(obs0[mask0])
            expected[2, mask2] = agent.get_value(obs2[mask2])

        torch.testing.assert_close(rollout.timeout_values, expected)


class ConstantDiscriminator(nn.Module):
    def forward(self, frames):
        return frames.new_full((len(frames), 2), math.log(2))


class FixedScenes:
    def __init__(self, steps):
        self.terminated = torch.zeros(steps, 1, dtype=torch.bool)
        self.score_deltas = torch.zeros(steps, 1)
        self.score_deltas[-1] = 1

    def pairs(self, indices):
        return torch.zeros(len(indices), 2, 1)


def rewards(frameskip, weight):
    steps = 16 // frameskip
    rollout = Namespace(rewards=torch.zeros(steps, 1), learner_mask=None)
    args = Namespace(
        gameplay_reward_weight=0.0,
        imitation_reward_weight=weight,
        discriminator_inference_microbatch_size=16,
        team_size=1,
        discriminator_motion_noise_scale=0.0,
        discriminator_angular_noise_scale=0.0,
        bf16=False,
        discriminator_amp_reward=False,
        discriminator_log_reward=False,
        discriminator_logit_reward=False,
        discriminator_forward_kl_reward=True,
        discriminator_ratio_cap=10.0,
        goal_reward_weight=100.0,
        frameskip=frameskip
    )

    metrics = imitation_rewards(
        ConstantDiscriminator(), FixedScenes(steps), rollout, args
    )

    return rollout.rewards, metrics


class MixedHeadDiscriminator(nn.Module):
    def forward(self, frames):
        row = frames.new_tensor([5.0, -5.0, 0.0, 0.0])

        return row.expand(len(frames), -1)


class ImitationRewardScaleTests(unittest.TestCase):
    def test_equal_simulated_time_and_unscaled_goal_event(self):
        four, metrics_four = rewards(4, .5)
        eight, metrics_eight = rewards(8, 1.)

        # Forward-KL is adaptively zero-centered across live frames, so a
        # constant discriminator adds 0 net imitation reward while leaving the
        # unscaled goal event (100) and uncentered raw_reward_per_tick intact.
        torch.testing.assert_close(four.sum(), torch.tensor(100.))
        torch.testing.assert_close(eight.sum(), torch.tensor(100.))

        self.assertAlmostEqual(metrics_four["imitation/reward_per_tick"], 0.)
        self.assertAlmostEqual(metrics_eight["imitation/reward_per_tick"], 0.)
        self.assertAlmostEqual(metrics_four["imitation/raw_reward_per_tick"], .25)
        self.assertAlmostEqual(metrics_eight["imitation/raw_reward_per_tick"], .125)
        self.assertEqual(metrics_four["imitation/goal_weight"], 100.)

    def test_ratio_cap_tracks_selected_pooling(self):
        rollout = Namespace(rewards=torch.zeros(2, 1), learner_mask=None)
        args = Namespace(
            gameplay_reward_weight=0.0,
            imitation_reward_weight=1.0,
            discriminator_inference_microbatch_size=16,
            team_size=2,
            discriminator_motion_noise_scale=0.0,
            discriminator_angular_noise_scale=0.0,
            bf16=False,
            discriminator_amp_reward=False,
            discriminator_log_reward=False,
            discriminator_logit_reward=False,
            discriminator_forward_kl_reward=True,
            discriminator_ratio_cap=4.0,
            goal_reward_weight=0.0,
            frameskip=4
        )

        # With the default, disagreeing heads clip independently. A terminated
        # row contributes neither reward nor a cap sample; the single live row
        # is zero-centered while raw_reward_per_tick retains the capped mean.
        scenes = FixedScenes(2)
        scenes.terminated[-1] = True
        metrics = imitation_rewards(MixedHeadDiscriminator(), scenes, rollout, args)
        expected = (4 + math.exp(-5) + 1 + 1) / 4 - 1
        torch.testing.assert_close(rollout.rewards, torch.zeros(2, 1))
        self.assertAlmostEqual(metrics["imitation/raw_reward_per_tick"], expected / 8, places=6)
        self.assertEqual(metrics["imitation/ratio_capped_fraction"], .25)

        for pooling in ("logit", "probability"):
            with self.subTest(pooling=pooling):
                args.discriminator_forward_kl_pooling = pooling
                metrics = imitation_rewards(MixedHeadDiscriminator(), scenes, rollout, args)
                torch.testing.assert_close(rollout.rewards, torch.zeros(2, 1))
                self.assertAlmostEqual(metrics["imitation/raw_reward_per_tick"], 0.0, places=6)
                self.assertEqual(metrics["imitation/ratio_capped_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
