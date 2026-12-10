import copy
import unittest
from types import SimpleNamespace

import torch

from rewards.diagnostics import GameplayDiagnostics
from training.disc_fast import (
    FastDuelDiscriminatorEngine,
    supports_fast_discriminator,
)
from training.discriminator import Discriminator
from training.imitation import (
    TransitionPairs,
    discriminator_loss,
    imitation_rewards,
)
from training.kernels import capture_done_obs
from training.models import Agent
from training.ppo import ppo_loss, prepare_ppo_batch, update_ppo
from training.ppo_fast import (
    FastCollectPolicy,
    FastPPOUpdateEngine,
    supports_fast_collect_policy,
    supports_fast_ppo,
)
from training.rollout import Rollout


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class FastEnginesCudaTests(unittest.TestCase):
    def test_fused_diagnostics_exact_parity(self) -> None:
        torch.manual_seed(11)
        device = torch.device("cuda")
        n_sim, n_cars, obs_dim = 512, 2, 144

        ref = GameplayDiagnostics(
            n_sim, n_cars, device, frameskip=4, no_touch_timeout_steps=8
        )
        fast = GameplayDiagnostics(
            n_sim, n_cars, device, frameskip=4, no_touch_timeout_steps=8
        )
        team_sign = torch.tensor([1, -1], device=device, dtype=torch.int32)

        for _ in range(20):
            touches = torch.rand(n_sim, n_cars, device=device) < 0.08
            next_obs = torch.randn(n_sim * n_cars, obs_dim, device=device) * 0.5
            fin_obs = torch.randn(n_sim * n_cars, obs_dim, device=device) * 0.5
            next_obs[:, ref._ground_index] = (
                torch.rand(n_sim * n_cars, device=device) > 0.4
            ).float()
            fin_obs[:, ref._ground_index] = (
                torch.rand(n_sim * n_cars, device=device) > 0.4
            ).float()
            done = torch.rand(n_sim, device=device) < 0.05
            trunc = done & (torch.rand(n_sim, device=device) < 0.5)
            score_delta = torch.randint(
                -1, 2, (n_sim,), device=device, dtype=torch.int32
            )

            obs_v = next_obs.view(-1, n_cars, obs_dim)
            fin_v = fin_obs.view(-1, n_cars, obs_dim)
            car_z = (
                torch.where(
                    done[:, None],
                    fin_v[..., ref._z_index],
                    obs_v[..., ref._z_index]
                )
                * ref._z_scale
            )
            car_g = (
                torch.where(
                    done[:, None],
                    fin_v[..., ref._ground_index],
                    obs_v[..., ref._ground_index]
                )
                > 0.5
            )
            ref.record_step(
                touches, car_z, car_g, score_delta, done, trunc, team_sign
            )
            fast.record_from_observations(
                touches, next_obs, fin_obs, score_delta, done, trunc, team_sign
            )

        for key in ref.counts:
            self.assertEqual(ref.counts[key].item(), fast.counts[key].item())
        torch.testing.assert_close(ref.touch_steps, fast.touch_steps)
        torch.testing.assert_close(ref.window_ticks, fast.window_ticks)
        torch.testing.assert_close(ref.window_touches, fast.window_touches)

    def test_rollout_backed_transition_pairs_exact_parity(self) -> None:
        torch.manual_seed(23)
        device = torch.device("cuda")
        steps, agents, obs_dim, scene_size = 16, 32, 144, 51
        obs0 = torch.randn(agents, obs_dim, device=device)

        rollout = Rollout.allocate(steps, agents, obs_dim, 7, device)
        legacy = TransitionPairs(
            obs0, steps, scene_size, stride=4, window_length=3
        )
        backed = TransitionPairs(
            obs0, steps, scene_size, stride=4, window_length=3, rollout=rollout
        )
        self.assertTrue(backed.rollout_backed)

        obs = obs0
        for _ in range(3):
            rollout.clear_timeouts()
            backed.carry_history()
            for step in range(steps):
                rollout.observations[step].copy_(obs)
                next_obs = torch.randn(agents, obs_dim, device=device)
                fin_obs = torch.randn(agents, obs_dim, device=device)
                term = torch.rand(agents, device=device) < 0.05
                trunc = (~term) & (torch.rand(agents, device=device) < 0.05)
                done = term | trunc
                delta = torch.zeros(agents, device=device)

                legacy.record(step, obs, next_obs, fin_obs, done, term, delta)
                capture_done_obs(
                    fin_obs,
                    done,
                    trunc,
                    step,
                    rollout.done_obs,
                    rollout.done_flat_idx,
                    rollout.done_is_trunc,
                    rollout.done_slot,
                    rollout.done_count
                )
                rollout.dones[step].copy_(done)
                backed.record_meta(step, term, delta)
                obs = next_obs

            backed.finish_rollout(obs)
            idx = torch.randperm(steps * agents, device=device)[:256]
            torch.testing.assert_close(
                backed.pairs(idx),
                legacy.pairs(idx),
                rtol=0,
                atol=0,
                equal_nan=True
            )

    def test_fast_discriminator_train_and_reward_parity(self) -> None:
        torch.manual_seed(31)
        device = torch.device("cuda")
        args = SimpleNamespace(
            bf16=True,
            cuda_graphs=True,
            team_size=1,
            frameskip=4,
            discriminator_hidden_size=128,
            discriminator_embedding_size=64,
            discriminator_layers=1,
            discriminator_window_length=3,
            discriminator_decision_stride=4,
            discriminator_integrate_positions=True,
            discriminator_boost=True,
            discriminator_round_boost=True,
            discriminator_amp_reward=False,
            discriminator_log_reward=False,
            discriminator_forward_kl_reward=True,
            discriminator_ratio_cap=100.0,
            discriminator_mirror=False,
            discriminator_motion_noise_scale=0.0,
            discriminator_angular_noise_scale=0.0,
            discriminator_batch_size=8192,
            discriminator_inference_microbatch_size=8192,
            discriminator_updates=1,
            discriminator_target_tau=1.0,
            max_gradient_norm=100.0,
            imitation_reward_weight=1.0,
            gameplay_reward_weight=0.0,
            goal_reward_weight=0.0
        )
        disc_ref = Discriminator(args, 2).to(device)
        disc_fast = copy.deepcopy(disc_ref)
        opt_ref = torch.optim.Adam(disc_ref.parameters(), lr=1e-4, fused=True)
        opt_fast = torch.optim.Adam(disc_fast.parameters(), lr=1e-4, fused=True)
        self.assertTrue(supports_fast_discriminator(disc_fast, args))

        eng = FastDuelDiscriminatorEngine(disc_fast, opt_fast, None, args)
        eng._prepare_optimizer()

        # Partial batch exercises both chunk graph and remainder path
        count = 5000
        gen = torch.randn(count, 3, 51, device=device) * 0.5
        exp = torch.randn(count, 3, 51, device=device) * 0.5 + 0.15
        gen[:100, 0] = float("nan")
        exp[:100, 0] = float("nan")
        gen[100:200, :, 26] = 1.0
        gen[200:300, :, 47] = 1.0
        pairs = torch.cat((gen, exp), 0)
        labels = torch.cat((
            torch.zeros(count, device=device),
            torch.ones(count, device=device)
        ))

        opt_ref.zero_grad(set_to_none=True)
        ref_loss = discriminator_loss(disc_ref, pairs, labels, False)
        ref_loss.backward()
        ref_grads = {
            k: p.grad.clone() for k, p in disc_ref.named_parameters()
        }

        fast_loss = eng._run_partial_batch(gen, exp, mirror=False).item()
        self.assertLess(abs(ref_loss.item() - fast_loss), 5e-3)
        for name, param in disc_fast.named_parameters():
            diff = (param.grad - ref_grads[name]).abs().max().item()
            self.assertLess(diff, 2e-2, msg=f"grad mismatch on {name}: {diff}")

        # Verify score_rewards parity against reference imitation_rewards
        steps, agents, obs_dim, scene_size = 8, 64, 144, 51
        obs = torch.randn(steps, agents, obs_dim, device=device) * 0.5
        rollout_ref = Rollout.allocate(steps, agents, obs_dim, 7, device)
        rollout_fast = Rollout.allocate(steps, agents, obs_dim, 7, device)
        rollout_ref.observations.copy_(obs)
        rollout_fast.observations.copy_(obs)
        rollout_ref.dones.zero_()
        rollout_fast.dones.zero_()
        rollout_ref.rewards.zero_()
        rollout_fast.rewards.zero_()

        scenes = TransitionPairs(
            obs[0], steps, scene_size, stride=4, window_length=3,
            rollout=rollout_fast
        )
        scenes.carry_history()
        scenes.finish_rollout(obs[-1])

        disc_fast.load_state_dict(disc_ref.state_dict())
        m_ref = imitation_rewards(disc_ref, scenes, rollout_ref, args)
        m_fast = eng.score_rewards(scenes, rollout_fast)
        torch.testing.assert_close(
            rollout_fast.rewards, rollout_ref.rewards, rtol=1e-2, atol=2e-2
        )
        self.assertLess(
            abs(
                m_ref["imitation/reward_per_tick"]
                - m_fast["imitation/reward_per_tick"]
            ),
            1e-3
        )

    def test_fast_collect_policy_and_ppo_bf16(self) -> None:
        import carl
        from carl.gymnasium.action import CARLActionCodec

        torch.manual_seed(47)
        device = torch.device("cuda")
        obs_dim = 144
        codec = CARLActionCodec(previous_controls=False)
        nvec = tuple(int(n) for n in carl.ACTION_NVECS)
        base_agent = Agent(
            obs_dim,
            nvec,
            codec,
            policy_hidden=384,
            policy_layers=3,
            critic_hidden=384,
            critic_layers=3
        ).to(device)

        steps, agents = 16, 1024
        rollout = Rollout.allocate(steps, agents, obs_dim, 7, device)
        obs = torch.randn(steps * agents, obs_dim, device=device) * 0.5
        obs[:, carl.OBS_EGO_ON_GROUND_INDEX] = (
            torch.rand(len(obs), device=device) > 0.3
        ).float()
        obs[:, carl.OBS_EGO_BOOST_INDEX] = torch.where(
            torch.rand(len(obs), device=device) > 0.2,
            torch.rand(len(obs), device=device),
            0.0
        )
        obs[:, carl.OBS_EGO_FLIP_INDEX] = (
            torch.rand(len(obs), device=device) > 0.4
        ).float()
        obs[:, carl.OBS_EGO_DODGE_TIME_INDEX] = (
            torch.rand(len(obs), device=device) * 0.05
        )
        rollout.observations.copy_(obs.view(steps, agents, obs_dim))

        args = SimpleNamespace(
            bf16=True,
            cuda_graphs=True,
            compile=False,
            minibatch_size=4096,
            update_epochs=1,
            clip_coefficient=0.2,
            entropy_coefficient=0.01,
            entropy_coefficient_end=None,
            entropy_anneal_steps=None,
            timesteps=1_000_000,
            value_coefficient=0.5,
            normalize_value_loss=False,
            max_gradient_norm=0.5,
            critic_max_gradient_norm=None
        )
        self.assertTrue(supports_fast_collect_policy(base_agent, args))

        policy = FastCollectPolicy(base_agent, args)
        act_u8, lp_fast, _, val_fast = policy(obs[:agents])
        act1 = act_u8.clone()
        lp1 = lp_fast.clone()
        val1 = val_fast.clone()
        act2, _, _, _ = policy(obs[:agents])
        self.assertFalse(torch.equal(act1, act2))
        mask = codec.mask(obs[:agents])
        self.assertFalse(
            ((act1[:, 3] == 1) & (~mask[:, carl.ACTION_POWERSLIDE_LOGIT])).any()
        )
        self.assertFalse(
            ((act1[:, 4] == 1) & (~mask[:, carl.ACTION_BOOST_LOGIT])).any()
        )
        self.assertFalse(
            ((act1[:, 6] == 1) & (~mask[:, carl.ACTION_JUMP_LOGIT])).any()
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, lp_ref, _, val_ref = base_agent.get_action_and_value(
                obs[:agents], act1.long()
            )
        self.assertLess((lp1 - lp_ref).abs().max().item(), 5e-3)
        self.assertLess((val1 - val_ref).abs().max().item(), 5e-3)

        with torch.no_grad():
            acts, lps, _, vals = base_agent.get_action_and_value(obs)
        rollout.actions.copy_(acts.to(torch.uint8).view(steps, agents, 7))
        rollout.log_probs.copy_(lps.view(steps, agents))
        rollout.values.copy_(vals.view(steps, agents))
        adv = torch.randn(steps, agents, device=device) * 2.0
        rollout.advantages.copy_(adv)
        rollout.returns.copy_(rollout.values + adv)

        with torch.no_grad():
            for p in base_agent.parameters():
                p.add_(torch.randn_like(p) * 0.01)

        agent = copy.deepcopy(base_agent)
        opt = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5, fused=True)
        self.assertTrue(supports_fast_ppo(agent, opt, ppo_loss, args))

        metrics = update_ppo(agent, opt, ppo_loss, rollout, args)
        for key in (
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_fraction"
        ):
            self.assertTrue(torch.isfinite(torch.tensor(metrics[key])))

        # Verify non-finite latching preserves weights & optimizer state
        weights_before = copy.deepcopy(agent.state_dict())
        opt_before = copy.deepcopy(opt.state_dict())
        bad_returns = torch.full_like(rollout.returns, float("nan"))
        with self.assertRaises(FloatingPointError):
            eng = opt._goddard_fast_ppo
            assert isinstance(eng, FastPPOUpdateEngine)
            batch = prepare_ppo_batch(rollout, args)
            bad_tensors = list(batch.tensors)
            bad_tensors[4] = bad_returns.flatten()
            batch.tensors = tuple(bad_tensors)
            eng.update(batch)
        for k, v in weights_before.items():
            torch.testing.assert_close(agent.state_dict()[k], v, rtol=0, atol=0)
        self.assertEqual(
            opt.state_dict()["state"][0]["step"].item(),
            opt_before["state"][0]["step"].item()
        )


if __name__ == "__main__":
    unittest.main()
