import copy
import unittest

import carl
import torch
from carl.gymnasium.action import CARLActionCodec
from torch.distributions import Categorical
from torch.nn import functional as F

from training.arguments import parse_arguments
from training.models import Agent
from training.ppo import PPO
from training.rollout import Rollout, compute_gae


class AdvantageTests(unittest.TestCase):
    def test_timeout_bootstraps_without_leaking_the_next_episode(self):
        rollout = Rollout(3, 2, 144, torch.device("cpu"))
        rollout.rewards.fill_(1)
        rollout.values.zero_()
        rollout.dones.zero_()
        rollout.dones[1] = True
        rollout.timeout_values.zero_()
        rollout.timeout_values[1, 0] = 4

        compute_gae(rollout, torch.tensor([8., 8.]), torch.tensor(0.5), 1.0)

        expected = torch.tensor([[2.5, 1.5], [3., 1.], [5., 5.]])
        torch.testing.assert_close(rollout.returns, expected)
        torch.testing.assert_close(rollout.advantages, expected)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PPOTests(unittest.TestCase):
    def prepare(self, steps: int, record_policy: bool = False) -> None:
        torch.manual_seed(47)
        args, _ = parse_arguments("gaifo", [
            "--minibatch-size", "2048", "--update-epochs", "1"
        ])
        self.codec = CARLActionCodec(previous_controls=False)
        self.agent = Agent(args, 144, self.codec).cuda()
        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=3e-4, fused=True)
        self.rollout = Rollout(steps, 1024, 144, torch.device("cuda"), record_policy)
        self.ppo = PPO(args, self.agent, self.optimizer, self.rollout)
        obs = self.rollout.observations.normal_(std=0.5)
        obs[..., carl.OBS_EGO_ON_GROUND_INDEX] = torch.rand_like(obs[..., 0]) > 0.3
        obs[..., carl.OBS_EGO_FLIP_INDEX] = torch.rand_like(obs[..., 0]) > 0.4
        obs[..., carl.OBS_EGO_BOOST_INDEX].clamp_min_(0)

        for step, observations in enumerate(obs):
            actions, log_probs, values, _ = self.ppo.sample(observations)
            self.rollout.actions[step].copy_(actions)
            self.rollout.log_probs[step].copy_(log_probs)
            self.rollout.values[step].copy_(values)

        self.rollout.advantages.normal_(std=2)
        self.rollout.returns.copy_(self.rollout.values + self.rollout.advantages)

    def test_masked_sampling_matches_carl(self):
        self.prepare(1, record_policy=True)
        obs = self.rollout.observations[0]
        actions, log_probs, values, controls = self.ppo.sample(obs)
        torch.testing.assert_close(actions.int(), controls)
        self.assertFalse(torch.equal(actions, self.rollout.actions[0]))

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.agent.actor(obs).float()
            reference = self.agent.get_value(obs)

        logits.masked_fill_(~self.codec.mask(obs), -torch.inf)
        heads = logits.split(tuple(carl.ACTION_NVECS), -1)
        expected = sum(
            Categorical(logits=head).log_prob(action)
            for head, action in zip(heads, actions.long().unbind(-1))
        )
        torch.testing.assert_close(log_probs, expected, atol=0.005, rtol=0)
        torch.testing.assert_close(values, reference, atol=0.005, rtol=0)
        probabilities = torch.cat([h.softmax(-1) for h in heads], -1)
        actual = self.ppo.probabilities.float()
        torch.testing.assert_close(actual, probabilities, atol=0.001, rtol=0)
        self.assertTrue((actual[~self.codec.mask(obs)] == 0).all())

    def test_only_reward_arenas_reach_ppo(self):
        self.prepare(4)
        self.rollout.learner_agents = 512
        self.rollout.returns[:, 512:] = torch.nan
        self.rollout.advantages[:, 512:] = torch.nan
        stats = self.ppo.update(0.01)
        expected = self.rollout.returns[:, :512].mean()
        self.assertAlmostEqual(stats["critic/return_mean"], expected.item(), places=5)
        self.assertEqual(self.optimizer.state_dict()["state"][0]["step"], 1)

    def test_clipped_update_matches_autograd(self):
        self.prepare(2)
        rollout = self.rollout
        rollout.log_probs[:, ::3] += 0.4
        rollout.log_probs[:, 1::3] -= 0.4
        obs = rollout.observations.flatten(0, 1)
        actions = rollout.actions.flatten(0, 1).long()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.agent.actor(obs).float()
            values = self.agent.get_value(obs)

        logits = logits.masked_fill(~self.codec.mask(obs), -torch.inf)
        heads = [Categorical(logits=h) for h in logits.split(tuple(carl.ACTION_NVECS), -1)]
        log_prob = sum(h.log_prob(a) for h, a in zip(heads, actions.unbind(-1)))
        entropy = sum(h.entropy() for h in heads).mean()
        ratio = (log_prob - rollout.log_probs.flatten()).exp()
        adv = rollout.advantages.flatten()
        adv = (adv - adv.mean()) / adv.std(unbiased=False)
        policy = torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2)).mean()
        returns = rollout.returns.flatten()
        critic = 0.5 * F.mse_loss(values, returns) / returns.var(unbiased=False)
        params = list(self.agent.parameters())
        reference = torch.autograd.grad(policy - 0.01 * entropy + 0.5 * critic, params)

        metrics = self.ppo.update(0.01)
        self.assertAlmostEqual(metrics["ppo/policy_loss"], policy.item(), places=4)
        self.assertAlmostEqual(metrics["ppo/value_loss"], critic.item(), places=3)

        for param, grad in zip(params, reference):
            cosine = F.cosine_similarity(param.grad.flatten(), grad.flatten(), dim=0)
            self.assertGreater(cosine, 0.99)

    def test_partial_minibatch_and_latched_nonfinite_gradients(self):
        self.prepare(5)
        metrics = self.ppo.update(0.01)
        self.assertTrue(torch.isfinite(torch.tensor(list(metrics.values()))).all())
        self.assertEqual(self.optimizer.state_dict()["state"][0]["step"], 3)

        weights = copy.deepcopy(self.agent.state_dict())
        moments = copy.deepcopy(self.optimizer.state_dict())
        self.rollout.advantages.fill_(float("nan"))

        with self.assertRaises(FloatingPointError):
            self.ppo.update(0.01)

        torch.testing.assert_close(self.agent.state_dict(), weights, rtol=0, atol=0)
        torch.testing.assert_close(self.optimizer.state_dict(), moments, rtol=0, atol=0)
