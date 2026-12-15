import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from training.models import Agent
from vis.__main__ import parse_arguments


class PlaybackSamplingTests(unittest.TestCase):
    def test_optional_sample_temperature(self):
        checkpoint = "latest.pt"
        cases = (
            ([checkpoint], 0.0),
            ([checkpoint, "--sample"], 1.0),
            (["--sample", checkpoint], 1.0),
            ([checkpoint, "--sample", "0.7"], 0.7),
            (["--sample", "2", checkpoint], 2.0),
            ([checkpoint, "--sample=0"], 0.0),
        )
        for argv, expected in cases:
            with self.subTest(argv=argv), patch("sys.argv", ["vis", *argv]):
                args = parse_arguments()
                self.assertEqual(args.checkpoint, Path(checkpoint))
                self.assertEqual(args.sample, expected)

        for value in ("-1", "nan", "inf", "bad"):
            with (
                self.subTest(value=value),
                patch("sys.argv", ["vis", checkpoint, f"--sample={value}"]),
                patch("sys.stderr", new_callable=io.StringIO),
                self.assertRaises(SystemExit)
            ):
                parse_arguments()

    def test_temperature_scales_each_head_and_preserves_action_masks(self):
        observations = torch.tensor([[-4., -2., 20., -2., -3.]]).repeat(128, 1)
        codec = SimpleNamespace(mask=lambda obs: obs < 10)
        agent = Agent(5, (3, 2), codec, hidden_size=4, layers=1)
        agent.actor = nn.Identity()

        for temperature in (0.5, 1.0, 2.0):
            with self.subTest(temperature=temperature):
                torch.manual_seed(19)
                expected = agent.sample_action_logits(
                    observations / temperature, observations
                )[0]
                torch.manual_seed(19)
                actual = agent.get_action(observations, temperature=temperature)
                torch.testing.assert_close(actual, expected)

        greedy = torch.tensor([1, 0]).expand(len(observations), -1)
        for temperature in (0.0, 1e-20):
            actual = agent.get_action(observations, temperature=temperature)
            torch.testing.assert_close(actual, greedy)

        hot = agent.get_action(observations, temperature=1e100)
        self.assertTrue((hot < 2).all())  # No masked or padded actions.
