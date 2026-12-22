import copy
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from training.arguments import parse_arguments
from training.interaction import (
    Interaction,
    Predictor,
    deltas,
    partitions,
    predictable,
)
from training.interaction_fast import Classifier, Encoder, Scorer
from training.interaction_targets import Projections, Scenes
from training.rollout import Rollout


def collection(device: str = "cpu") -> Rollout:
    rollout = Rollout(40, 32, 198, torch.device(device), record_policy=True)
    rollout.observations.zero_()
    rollout.dones.zero_()
    rollout.terminated.zero_()
    rollout.done_slot.fill_(-1)
    rollout.actions.zero_()
    rollout.probabilities.zero_()
    rollout.probabilities[..., [0, 3, 6, 9, 11, 13, 16]] = 1

    return rollout


class TargetTests(unittest.TestCase):
    def setUp(self):
        args, _ = parse_arguments("interaction", [])
        self.p = Projections(args)
        self.r = collection()
        self.scenes = Scenes(self.r, 2)

    def finish(self):
        self.scenes.finish(torch.zeros_like(self.r.observations[0]))

    def test_linked_and_additive_examples(self):
        r = self.r
        r.probabilities[7, :, 11:13] = torch.tensor([0.4, 0.6])
        r.probabilities[16, :, 16:18] = torch.tensor([0.75, 0.25])
        r.actions[7, :, 4] = torch.tensor([1, 1, 0, 0]).repeat_interleave(8)
        r.actions[16, :, 6] = torch.tensor([1, 0, 1, 0]).repeat_interleave(8)
        linked = torch.tensor([0.8, 0.2, 0.1, 0.1])
        additive = torch.tensor([0.62, 0.26, 0.37, 0.01])
        outcomes = torch.stack((linked, additive), 1).flatten()
        r.observations[25, :, 4] = outcomes.repeat_interleave(4)
        self.finish()
        anchors = self.scenes.anchors(0, 32)
        ends, targets = self.p.targets(self.scenes, anchors[:8])
        self.assertEqual(targets.shape, (32, 160))
        self.assertEqual(ends[0].item(), (14 + 7) * 32)
        self.assertAlmostEqual(targets[0, 32].item(), 0.24, places=3)
        weights = torch.tensor([0.15, 0.45, 0.10, 0.30])[:, None, None]
        average = (targets[::4, ::32].view(4, 2, 5) * weights).sum(0)
        expected = torch.tensor([[0.06] + [0.027] * 4, [0.06] + [0.] * 4])
        torch.testing.assert_close(average, expected, atol=0.0001, rtol=0)

    def test_later_probabilities_and_player_order(self):
        r = self.r
        r.observations[25, :4, 4] = 1
        r.probabilities[7, :4, 11:13] = 0.5
        r.actions[7, :4, 4] = 1
        r.actions[16, :4, 6] = 1
        q = torch.tensor([0.125, 0.25, 0.5, 0.75])
        r.probabilities[16, :4, 16:18] = torch.stack((1 - q, q), 1)
        self.finish()
        _, targets = self.p.targets(self.scenes, self.scenes.anchors(0, 4)[:1])
        expected = (1 - q) * 0.5
        torch.testing.assert_close(targets[1, 32::32], expected[[1, 0, 2, 3]])
        torch.testing.assert_close(targets[3, 32::32], expected[[3, 2, 0, 1]])

    def test_absorbing_terminal_and_censored_timeout(self):
        r = self.r
        r.dones[13, :8] = True
        r.terminated[13, :4] = True
        r.done_slot[13, :8] = torch.arange(8, dtype=torch.int32)
        r.done_size = 8
        r.done_obs[:8].fill_(0.5)
        r.observations[14:].fill_(-1)
        r.probabilities[7, :4, 11:13] = 0.5
        r.actions[7, :4, 4] = 1
        r.probabilities[16, :4, 16:18] = 0.5
        self.finish()
        anchors = self.scenes.anchors(0, 8)
        _, targets = self.p.targets(self.scenes, anchors[:1])
        self.assertEqual(anchors[0].tolist(), [7 * 32, 13 * 32])
        self.assertEqual(targets[0, 0].item(), 0.25)
        self.assertFalse(targets[:, 32:].any())
        self.assertFalse((anchors[:, 0] == 7 * 32 + 4).any())
        self.assertEqual(anchors[-1, 0].item(), 22 * 32 + 4)

    def test_full_windows_carry_but_do_not_cross_resets(self):
        r = self.r
        r.observations[..., 0] = torch.arange(40)[:, None]
        r.dones[30, :4] = True
        r.done_slot[30, :4] = torch.arange(4, dtype=torch.int32)
        r.done_size = 4
        r.done_obs[:4].fill_(-1)
        self.finish()
        valid = self.scenes.valid[:, 0].nonzero().flatten().tolist()
        self.assertEqual(valid, list(range(14, 31)))
        first, last = self.scenes.clips(torch.tensor([14, 30]) * 32)
        torch.testing.assert_close(first[:, 0].float(), torch.arange(16).float())
        self.assertEqual(last[-1, 0], -1)
        self.scenes.carry()
        r.observations[..., 0] += 40
        r.dones.zero_()
        r.done_slot.fill_(-1)
        self.finish()
        self.assertEqual(self.scenes.valid[:, 0].nonzero()[0], 5)
        clip = self.scenes.clips(torch.tensor([4]))[0, :, 0]
        torch.testing.assert_close(clip.float(), torch.arange(26, 42).float())

    def test_independent_shuffle_and_prediction_gate(self):
        self.r.observations.normal_()
        self.finish()
        anchors = self.scenes.anchors(0, 32)
        anchors, other = self.scenes.shuffle(anchors)
        torch.testing.assert_close(other.sort().values, anchors[:, 0].sort().values)
        self.assertTrue(((other % 32 // 4) != (anchors[:, 0] % 32 // 4)).all())
        predictions = torch.tensor([[0., 2., -1., 1., 0.]])
        targets = torch.tensor([[1., 2., 0., 1., 2.]])
        delta = deltas(predictions, targets, 1, 4)
        torch.testing.assert_close(delta, torch.tensor([0., 4., 0.]))
        metrics = {
            "delta/self":           4.,
            "delta/cross":          0.,
            "delta/shuffled_self":  1.,
            "delta/shuffled_cross": 0.
        }
        self.assertTrue(predictable(metrics))
        metrics["delta/cross"] = -3.
        self.assertFalse(predictable(metrics))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class InteractionTests(unittest.TestCase):
    def test_balanced_bce_freezes_encoder_and_centers_only_valid_rewards(self):
        torch.manual_seed(17)
        r = collection("cuda")
        r.observations.normal_()
        args, _ = parse_arguments("interaction", [
            "--n-sim", "8", "--rollout", "40", "--discriminator-holdout-fraction", "0"
        ])

        with patch("training.interaction.ExpertDataset"):
            run = Interaction(args, r, [], [], None)

        run.scenes.finish(torch.randn_like(r.observations[0]))
        indices = run.scenes.indices(run.learners, run.train_start)
        generated = run.scenes.clips(indices)
        expert = torch.randn_like(generated) + 1
        run.experts.sample.return_value = expert
        encoder = run.predictor.model
        clips = torch.cat((generated, expert))
        windows = [clips[:, i:i + 8].transpose(0, 1).float() for i in (0, 4, 8)]

        with torch.no_grad():
            inputs = torch.cat([encoder(h) for h in windows], 1)

        model = copy.deepcopy(run.model)
        logits = model(inputs).flatten()
        labels = torch.zeros_like(logits)
        labels[len(indices):] = 1
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        grads = torch.autograd.grad(loss, model.parameters())
        actual = run.train(indices)
        self.assertAlmostEqual(actual, loss.item(), places=3)
        self.assertTrue(all(not p.grad.any() for p in encoder.parameters()))
        reference = torch.cat([g.flatten() for g in grads])
        captured = torch.cat([p.grad.flatten() for p in run.model.parameters()])
        self.assertGreater(F.cosine_similarity(captured, reference, dim=0), 0.999)

        run.score()
        self.assertFalse(r.rewards[:, run.learners:].any())
        self.assertFalse(r.rewards[~run.scenes.valid].any())
        self.assertGreater(r.rewards.std(), 0)
        self.assertAlmostEqual(r.rewards.mean().item(), 0, places=6)

    @torch.no_grad()
    def test_fused_sliding_gru_matches_independent_windows(self):
        torch.manual_seed(51)
        r = collection("cuda")
        r.learner_agents = 20
        r.observations.normal_()
        r.done_size = 4
        r.done_slot[18, :4] = torch.arange(4, device="cuda", dtype=torch.int32)
        r.dones[18, :4] = True
        r.done_obs[:4].normal_()
        scenes = Scenes(r, 2)
        scenes.finish(torch.randn_like(r.observations[0]))
        encoder = Encoder(93, 160).cuda()
        model = Classifier(480).cuda()
        scorer = Scorer(scenes, encoder, model)
        indices = scenes.indices(0, 20)
        clips = scenes.clips(indices)
        actual = scorer.score()[scenes.valid[:, :20]]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            histories = [clips[:, i:i + 8].transpose(0, 1) for i in (0, 4, 8)]
            reference = torch.cat([encoder(h) for h in histories], 1)
            fused = encoder.predict(clips, clips=True).view(len(indices), -1)
            expected = model(fused).float().flatten()

        torch.testing.assert_close(fused, reference, atol=0.003, rtol=0.01)
        torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.01)

    @torch.no_grad()
    def test_graphed_encoder_training_and_fixed_statistics(self):
        args, _ = parse_arguments("interaction", ["--encoder-batch-size", "64"])
        r = collection("cuda")
        r.observations.normal_()
        r.probabilities[..., 11:13] = 0.5
        r.probabilities[..., 16:18] = 0.5
        scenes = Scenes(r, 2)
        scenes.finish(torch.randn_like(r.observations[0]))
        predictor = Predictor(args, scenes, None)
        anchors = scenes.anchors(0, 20)
        predictor.train(anchors)
        before = predictor.projections.scale.clone()
        predictor.train(anchors[:10])
        state = predictor.optimizer.state_dict()
        self.assertEqual(state["state"][0]["step"], 6)
        self.assertTrue(torch.equal(before, predictor.projections.scale))
        self.assertTrue(predictor.model.gru.weight_hh.grad.abs().max() > 0)
        self.assertEqual(partitions(4096, 4), (14336, 14848, 15872))
