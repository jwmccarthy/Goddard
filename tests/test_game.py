import unittest
from argparse import Namespace

import carl
import torch

from training.game import GameMetrics


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class GameMetricTests(unittest.TestCase):
    def test_contact_windows_span_rollouts_but_not_resets(self):
        args = Namespace(n_sim=3, team_size=2, frameskip=4, no_touch_timeout=8 / 120)
        game = GameMetrics(args, torch.device("cuda"))
        obs = torch.zeros((12, 198), device="cuda")
        final = torch.zeros_like(obs)
        touches = torch.zeros((3, 4), dtype=torch.bool, device="cuda")
        goal = torch.zeros(12, dtype=torch.bool, device="cuda")
        trunc = torch.zeros_like(goal)

        touches[0, :3] = True
        touches[1, 0] = True
        goal[4:8] = True
        game.record(touches, obs, final, goal, trunc)
        first = game.finish_rollout()
        self.assertNotIn("game/touches_per_1000_ticks", first)
        self.assertAlmostEqual(first["game/goals_per_1000_ticks"], 2000 / 48)
        self.assertEqual(first["game/timeout_fraction"], 0)

        touches.zero_()
        touches[0, 0] = True
        goal.zero_()
        goal[:4] = True
        trunc[8:] = True
        final[:3, carl.OBS_BALL + 2] = torch.tensor([0.4, 0.2, 0.4], device="cuda")
        final[2, carl.OBS_EGO_ON_GROUND_INDEX] = 1
        game.record(touches, obs, final, goal, trunc)
        second = game.finish_rollout()
        self.assertEqual(second["game/timeout_fraction"], 0.5)
        self.assertEqual(second["game/touches_per_1000_ticks"], 3000 / 64)
        self.assertEqual(second["game/aerial_touches_per_1000_ticks"], 2000 / 64)
        self.assertEqual(second["game/low_aerial_touches_per_1000_ticks"], 1000 / 64)
        self.assertEqual(second["game/high_aerial_touches_per_1000_ticks"], 1000 / 64)

        game.record(touches.zero_(), obs, final, goal.zero_(), trunc.zero_())
        third = game.finish_rollout()
        self.assertEqual(third["game/touches_per_1000_ticks"], 0)
        self.assertNotIn("game/timeout_fraction", third)

    def test_rates_match_across_team_sizes_and_frameskips(self):
        for size, skip in ((1, 8), (2, 2), (3, 1)):
            args = Namespace(n_sim=129, team_size=size, frameskip=skip, no_touch_timeout=30)
            game = GameMetrics(args, torch.device("cuda"))
            agents = args.n_sim * 2 * size
            touches = torch.ones((args.n_sim, 2 * size), dtype=torch.bool, device="cuda")
            obs = torch.zeros((agents, 198), device="cuda")
            done = torch.zeros(agents, dtype=torch.bool, device="cuda")

            for _ in range(8 // skip - 1):
                game.record(touches, obs, obs, done, done)

            game.record(touches, obs, obs, ~done, done)
            metrics = game.finish_rollout()
            self.assertEqual(metrics["game/touches_per_1000_ticks"], 125)
            self.assertEqual(metrics["game/goals_per_1000_ticks"], 62.5)
