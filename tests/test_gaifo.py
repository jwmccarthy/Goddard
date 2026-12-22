import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from training.arguments import parse_arguments
from training.disc_fast import DiscriminatorEngine, pack_weights
from training.discriminator import Discriminator
from training.gaifo import Windows, forward_kl_rewards
from training.rollout import Rollout


class RecipeTests(unittest.TestCase):
    def test_250b_launch(self):
        args, _ = parse_arguments("gaifo", [])
        batch = args.n_sim * 2 * args.rollout
        epochs = args.update_epochs
        steps = -(-args.timesteps // batch) * batch

        self.assertEqual(steps, 250_001_489_920)
        self.assertEqual(args.save_every_steps, 209_715_200)
        self.assertEqual(steps * epochs // args.minibatch_size, 15_258_880)
        self.assertEqual(steps // args.discriminator_batch_size, 953_680)
        self.assertEqual((args.gamma, args.gamma_end), (0.99, 0.995))
        self.assertEqual((args.policy_hidden_size, args.policy_layers), (384, 3))
        self.assertEqual((args.critic_hidden_size, args.critic_layers), (384, 3))
        self.assertEqual((args.replay_reset_fraction, args.replay_reset_size), (0.9, 5_000_000))
        self.assertEqual(args.discriminator_window_length, 3)
        self.assertEqual(args.discriminator_decision_stride, 4)
        self.assertEqual(args.discriminator_ratio_cap, 75)
        self.assertFalse(args.discriminator_target)
        self.assertTrue(args.normalize_value_loss)

    def test_resume_preserves_recipe_and_honors_explicit_overrides(self):
        args, _ = parse_arguments("gaifo", ["--n-sim", "16", "--gamma", "0.97"])

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"algorithm": "gaifo", "config": vars(args)}, path)
            resumed, _ = parse_arguments("gaifo", [
                "--resume", str(path), "--save-every-updates", "2",
                "--learning-rate", "0.0001"
            ])

        self.assertEqual(resumed.gamma, 0.97)
        self.assertEqual(resumed.learning_rate, 1e-4)
        self.assertEqual(resumed.save_every_steps, 2 * 16 * 2 * 128)

    def test_odds_are_capped_before_pooling(self):
        logits = torch.tensor([[0., 1000., -1000.], [0., 0., 0.]])
        rewards, capped = forward_kl_rewards(logits, 75)

        torch.testing.assert_close(rewards, torch.tensor([73 / 3, 0.]))
        self.assertEqual(capped.nonzero().tolist(), [[0, 1]])

    def test_nested_head_inputs(self):
        torch.manual_seed(13)
        model = Discriminator(3)
        scenes = torch.randn(5, 3, 51)
        scenes[..., 26::21] = 0
        scenes[:, 0] = float("nan")
        initial = model(scenes)

        scenes[:, 1:, 30:33] += 1
        opponent = model(scenes)
        torch.testing.assert_close(opponent[:, :2], initial[:, :2])
        self.assertFalse(torch.equal(opponent[:, 2], initial[:, 2]))

        scenes[:, 1:, :3] += 1
        ball = model(scenes)
        torch.testing.assert_close(ball[:, 0], initial[:, 0])
        self.assertFalse(torch.equal(ball[:, 1], initial[:, 1]))

        for offset in (0, 9, 30):
            scenes[..., offset + 3:offset + 9] += 10

        torch.testing.assert_close(model(scenes), ball)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class GAIFOTests(unittest.TestCase):
    def test_strided_history_resets_timeouts_and_demolitions(self):
        device = torch.device("cuda")
        rollout = Rollout(6, 3, 144, device)
        windows = Windows(rollout, stride=4, length=3)
        observations = torch.zeros((13, 3, 144), device=device)
        observations[..., 0] = torch.arange(13, device=device)[:, None]
        observations[4:9, 1, 47] = 1
        final = torch.zeros_like(observations[0])
        final[:, 0] = 99

        for start in (0, 6):
            rollout.done_count.zero_()
            rollout.done_slot.fill_(-1)
            rollout.observations.copy_(observations[start:start + 6])

            for step in range(6):
                terminal = torch.tensor([False, False, start + step == 5], device=device)
                timeout = torch.tensor([start + step == 7, False, False], device=device)
                rollout.record_done(step, final, terminal, timeout)

            live = windows.finish(observations[start + 6]).view(6, 3)
            indices = torch.arange(18, device=device)
            scenes = windows.pairs(indices).view(6, 3, 3, 51)
            frames = scenes[..., 0].cpu()

            if start == 0:
                self.assertTrue(frames[0, 0, :2].isnan().all())
                self.assertFalse(live[-1, 2])
                self.assertTrue(live[2, 1])
                self.assertFalse(live[3, 1])
            else:
                self.assertEqual(frames[1, 0].tolist(), [0, 4, 99])
                self.assertTrue(live[1, 0])
                self.assertTrue(frames[2, 0, :2].isnan().all())
                self.assertTrue(frames[0, 2, :2].isnan().all())
                self.assertFalse(live[2, 1])
                self.assertEqual(frames[-1, 2, 1:].tolist(), [8, 12])

            windows.carry()

    def test_discriminator_matches_autograd_on_full_and_partial_batches(self):
        torch.manual_seed(31)
        args, _ = parse_arguments("gaifo", [
            "--discriminator-batch-size", "4096",
            "--discriminator-update-microbatch-size", "2048",
            "--discriminator-inference-microbatch-size", "4096",
            "--discriminator-motion-noise-scale", "0",
            "--discriminator-angular-noise-scale", "0",
            "--discriminator-boost-noise-scale", "0",
            "--no-discriminator-mirror"
        ])
        model = Discriminator(3).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
        engine = DiscriminatorEngine(args, model, optimizer)
        params = tuple(model.parameters())

        for step, count in enumerate((4096, 3101, 411, 4096), 1):
            generated = torch.randn(count, 3, 51, device="cuda") * 0.5
            expert = torch.randn_like(generated) * 0.5 + 0.15
            generated[::3, 0] = float("nan")
            masked = expert.masked_fill(generated[..., :1].isnan(), float("nan"))
            logits = model(torch.cat((generated, masked)))
            score = engine.score(generated, pack_weights(model))
            torch.testing.assert_close(score, logits[:count], atol=0.002, rtol=0.01)

            labels = torch.zeros_like(logits)
            labels[count:] = 1
            loss = 2 * F.binary_cross_entropy_with_logits(logits, labels)
            reference = torch.autograd.grad(loss, params)
            actual = engine.step(generated, expert)
            torch.testing.assert_close(loss, actual, atol=0.001, rtol=0.001)
            self.assertEqual(optimizer.state[params[0]]["step"], step)

            gradients = torch.cat([p.grad.flatten() for p in params])
            expected = torch.cat([g.flatten() for g in reference])
            self.assertGreater(F.cosine_similarity(gradients, expected, dim=0), 0.995)
