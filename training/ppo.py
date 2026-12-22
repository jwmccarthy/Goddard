from __future__ import annotations

from argparse import Namespace

import carl
import torch
import triton
from carl.gymnasium.action import CARLActionCodec
from torch import nn
from triton import language as tl

from training.kernels import (
    adam_step,
    capture_cuda_graph,
    mm_f32,
    prepare_optimizer,
    require_finite,
    uniform4,
)
from training.models import Agent
from training.rollout import Rollout

GEMM_CONFIGS = [
    triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_stages=3, num_warps=4),
    triton.Config({"BM": 128, "BN": 64,  "BK": 32}, num_stages=4, num_warps=4),
    triton.Config({"BM": 64,  "BN": 128, "BK": 32}, num_stages=4, num_warps=4),
    triton.Config({"BM": 128, "BN": 128, "BK": 64}, num_stages=3, num_warps=8),
    triton.Config({"BM": 64,  "BN": 128, "BK": 64}, num_stages=3, num_warps=4),
]

HEADS = tl.constexpr((0, 3, 6, 9, 11, 13, 16, 18))


def _resolve_codec_columns(
    codec:   CARLActionCodec,
    obs_dim: int
) -> tuple[int, int, int, int, float]:
    return (
        int(carl.OBS_EGO_ON_GROUND_INDEX) % obs_dim,
        int(carl.OBS_EGO_BOOST_INDEX) % obs_dim,
        int(carl.OBS_EGO_FLIP_INDEX - codec._controls_size) % obs_dim,
        int(carl.OBS_EGO_DODGE_TIME_INDEX - codec._controls_size) % obs_dim,
        float(carl.PHYS_DT)
    )


@triton.jit
def _gather_obs_and_masks_kernel(
    batch_ptr,
    all_obs_ptr,
    out_obs_ptr,
    out_mask_ptr,
    M,
    obs_stride,
    obs_dim:        tl.constexpr,
    on_ground_col:  tl.constexpr,
    boost_col:      tl.constexpr,
    flip_col:       tl.constexpr,
    dodge_time_col: tl.constexpr,
    phys_dt:        tl.constexpr,
    USE_BATCH:      tl.constexpr,
    BM:             tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M

    idx = (
        tl.load(batch_ptr + rm, mask=mask_m, other=0).to(tl.int64)
        if USE_BATCH
        else rm.to(tl.int64)
    )
    row_base = idx * obs_stride

    for d0 in tl.static_range(0, obs_dim, 128):
        rd = d0 + tl.arange(0, 128)
        md = rd < obs_dim
        vals = tl.load(
            all_obs_ptr + row_base[:, None] + rd[None, :],
            mask=mask_m[:, None] & md[None, :],
            other=0.0
        )
        tl.store(
            out_obs_ptr + rm[:, None] * obs_dim + rd[None, :],
            vals.to(tl.bfloat16),
            mask=mask_m[:, None] & md[None, :]
        )

    row = all_obs_ptr + row_base
    on_ground = tl.load(row + on_ground_col, mask=mask_m, other=0.0) != 0.0
    has_boost = tl.load(row + boost_col, mask=mask_m, other=0.0) > 0.0
    flip_avail = tl.load(row + flip_col, mask=mask_m, other=0.0) != 0.0
    dodge_time = tl.load(row + dodge_time_col, mask=mask_m, other=0.0)
    jump_avail = on_ground | (flip_avail & (dodge_time > phys_dt))

    flags = (
        on_ground.to(tl.uint8)
        | (has_boost.to(tl.uint8) << 1)
        | (jump_avail.to(tl.uint8) << 2)
    )
    tl.store(out_mask_ptr + rm, flags, mask=mask_m)


@triton.jit
def _gather_ppo_scalars_kernel(
    batch_ptr,
    all_act_ptr, all_lp_ptr, all_adv_ptr, all_ret_ptr,
    out_act_ptr, out_lp_ptr, out_adv_ptr, out_ret_ptr,
    M, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    idx = tl.load(batch_ptr + rm, mask=mask_m, other=0).to(tl.int64)

    lp = tl.load(all_lp_ptr + idx, mask=mask_m, other=0.0)
    adv = tl.load(all_adv_ptr + idx, mask=mask_m, other=0.0)
    ret = tl.load(all_ret_ptr + idx, mask=mask_m, other=0.0)
    tl.store(out_lp_ptr + rm, lp, mask=mask_m)
    tl.store(out_adv_ptr + rm, adv, mask=mask_m)
    tl.store(out_ret_ptr + rm, ret, mask=mask_m)

    for h in tl.static_range(7):
        a = tl.load(all_act_ptr + idx * 7 + h, mask=mask_m, other=0)
        tl.store(out_act_ptr + rm * 7 + h, a, mask=mask_m)


@triton.jit
def _linear_tile(
    x_ptr, w_ptr, M, N, K, stride_k, stride_n,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid = tl.program_id(0)
    group = 8 * tl.cdiv(N, BN)
    first = pid // group * 8
    size = min(tl.cdiv(M, BM) - first, 8)
    pid_m = first + pid % size
    pid_n = pid % group // size
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[None, :] * stride_n + rk[:, None] * stride_k

    for k in range(0, K, BK):
        km = (k + rk) < K
        x = tl.load(x_ptrs, mask=(rm[:, None] < M) & km[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=(rn[None, :] < N) & km[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK * stride_k

    offsets = rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)

    return acc, rn, offsets, mask


@triton.autotune(configs=GEMM_CONFIGS, key=["N", "K"])
@triton.jit
def _linear_relu(
    x_ptr, w_ptr, bias_ptr, out_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    acc, cols, offsets, mask = _linear_tile(x_ptr, w_ptr, M, N, K, 1, K, BM, BN, BK)
    bias = tl.load(bias_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
    tl.store(out_ptr + offsets, tl.maximum(acc + bias[None, :], 0.0), mask=mask)


@triton.autotune(configs=GEMM_CONFIGS[:4], key=["N", "K"], reset_to_zero=["db_ptr"])
@triton.jit
def _linear_relu_backward(
    dz_ptr, w_ptr, hidden_ptr, out_ptr, db_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    acc, cols, offsets, mask = _linear_tile(dz_ptr, w_ptr, M, N, K, N, 1, BM, BN, BK)
    hidden = tl.load(hidden_ptr + offsets, mask=mask, other=0.0)
    out = tl.where(hidden > 0.0, acc, 0.0)
    tl.atomic_add(db_ptr + cols, tl.sum(out, axis=0), mask=cols < N)
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def _critic_head_fwd_bwd_kernel(
    h_ptr, w_ptr, b_ptr, ret_ptr, inv_vscale2_ptr,
    dz_prev_ptr, dw_last_ptr, db_last_ptr, db_prev_ptr,
    loss_ptr, vloss_ptr, M, inv_m, vf_coef,
    H: tl.constexpr, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M

    val = tl.zeros((BM,), dtype=tl.float32)
    for k0 in tl.static_range(0, H, 128):
        rk = k0 + tl.arange(0, 128)
        mk = rk < H
        h = tl.load(
            h_ptr + rm[:, None] * H + rk[None, :],
            mask=mask_m[:, None] & mk[None, :],
            other=0.0
        ).to(tl.float32)
        w = tl.load(w_ptr + rk, mask=mk, other=0.0).to(tl.float32)
        val += tl.sum(h * w[None, :], axis=1)

    val += tl.load(b_ptr).to(tl.float32)
    ret = tl.load(ret_ptr + rm, mask=mask_m, other=0.0).to(tl.float32)
    inv_vs2 = tl.load(inv_vscale2_ptr).to(tl.float32)

    diff = val - ret
    vloss_row = tl.where(mask_m, 0.5 * diff * diff * inv_vs2, 0.0)
    d_val = tl.where(mask_m, vf_coef * diff * inv_vs2, 0.0)

    vloss_sum = tl.sum(vloss_row, axis=0) * inv_m
    tl.atomic_add(vloss_ptr, vloss_sum)
    tl.atomic_add(loss_ptr, vf_coef * vloss_sum)
    tl.atomic_add(db_last_ptr, tl.sum(d_val, axis=0))

    for k0 in tl.static_range(0, H, 128):
        rk = k0 + tl.arange(0, 128)
        mk = rk < H
        h = tl.load(
            h_ptr + rm[:, None] * H + rk[None, :],
            mask=mask_m[:, None] & mk[None, :],
            other=0.0
        ).to(tl.float32)
        w = tl.load(w_ptr + rk, mask=mk, other=0.0).to(tl.float32)

        tl.atomic_add(dw_last_ptr + rk, tl.sum(d_val[:, None] * h, axis=0), mask=mk)
        dz = tl.where(h > 0.0, d_val[:, None] * w[None, :], 0.0)
        tl.atomic_add(db_prev_ptr + rk, tl.sum(dz, axis=0), mask=mk)
        tl.store(
            dz_prev_ptr + rm[:, None] * H + rk[None, :],
            dz.to(tl.bfloat16),
            mask=mask_m[:, None] & mk[None, :]
        )


@triton.jit
def _action_head(logits_ptr, bias_ptr, base, flags, mask, head: tl.constexpr):
    start: tl.constexpr = HEADS[head]
    stop: tl.constexpr = HEADS[head + 1]
    logits = ()

    for col in tl.static_range(start, stop):
        value = tl.load(logits_ptr + base + col, mask=mask, other=0.0)
        value += tl.load(bias_ptr + col)

        if col == 10:
            value = tl.where((flags & 1) != 0, value, -1e9)
        if col == 12:
            value = tl.where((flags & 2) != 0, value, -1e9)
        if col == 17:
            value = tl.where((flags & 4) != 0, value, -1e9)

        logits += (value,)

    maximum = logits[0]

    for i in tl.static_range(1, len(logits)):
        maximum = tl.maximum(maximum, logits[i])

    exp = ()
    total = 0.0

    for i in tl.static_range(len(logits)):
        p = tl.exp(logits[i] - maximum)
        exp += (p,)
        total += p

    return logits, maximum + tl.log(total), exp, 1.0 / total


@triton.jit
def _actor_ppo_loss_grad_kernel(
    logits_ptr, bias_ptr, mask_flags_ptr, actions_ptr,
    old_lp_ptr, adv_ptr, ent_coef_ptr,
    dlogits_ptr, db_last_ptr, loss_ptr, metrics_ptr,
    M, inv_m, clip_coef, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask = rm < M
    flags = tl.load(mask_flags_ptr + rm, mask=mask, other=0)
    base = rm * 18
    ec = tl.load(ent_coef_ptr)
    log_prob = 0.0
    entropy = 0.0
    gradients = ()

    for head in tl.static_range(7):
        logits, lse, exp, inv = _action_head(
            logits_ptr, bias_ptr, base, flags, mask, head
        )
        action = tl.load(actions_ptr + rm * 7 + head, mask=mask, other=0)
        head_entropy = 0.0
        selected = logits[0]

        for i in tl.static_range(len(logits)):
            head_entropy -= exp[i] * inv * (logits[i] - lse)
            selected = tl.where(action == i, logits[i], selected)

        log_prob += selected - lse
        entropy += head_entropy

        for i in tl.static_range(len(logits)):
            p = exp[i] * inv
            dlp = (action == i).to(tl.float32) - p
            bonus = ec * p * (logits[i] - lse + head_entropy)
            gradients += ((dlp, bonus),)

    old_lp = tl.load(old_lp_ptr + rm, mask=mask, other=0.0)
    adv = tl.load(adv_ptr + rm, mask=mask, other=0.0)
    log_ratio = log_prob - old_lp
    ratio = tl.exp(log_ratio)
    lo, hi = 1.0 - clip_coef, 1.0 + clip_coef
    clipped = tl.minimum(tl.maximum(ratio, lo), hi)
    loss = tl.maximum(-adv * ratio, -adv * clipped)
    unclipped = tl.where(adv >= 0.0, ratio <= hi, ratio >= lo)
    g_lp = tl.where(unclipped, -adv * ratio, 0.0)

    kl = (ratio - 1.0) - log_ratio
    clip_frac = (tl.abs(ratio - 1.0) > clip_coef).to(tl.float32)
    policy_loss = tl.sum(tl.where(mask, loss, 0.0), axis=0) * inv_m
    mean_entropy = tl.sum(tl.where(mask, entropy, 0.0), axis=0) * inv_m
    tl.atomic_add(loss_ptr, policy_loss - ec * mean_entropy)
    tl.atomic_add(metrics_ptr + 0, policy_loss)
    tl.atomic_add(metrics_ptr + 2, mean_entropy)
    tl.atomic_add(metrics_ptr + 3, tl.sum(tl.where(mask, kl, 0.0), axis=0) * inv_m)
    tl.atomic_add(metrics_ptr + 4, tl.sum(tl.where(mask, clip_frac, 0.0), axis=0) * inv_m)

    for col in tl.static_range(18):
        dlp, bonus = gradients[col]
        grad = tl.where(mask, g_lp * dlp + bonus, 0.0)
        tl.store(dlogits_ptr + base + col, grad.to(tl.bfloat16), mask=mask)
        tl.atomic_add(db_last_ptr + col, tl.sum(grad, axis=0))


@triton.jit
def _sample_masked_actions_kernel(
    logits_ptr, bias_ptr, mask_flags_ptr, rng_step_ptr,
    out_u8_ptr, out_i32_ptr, out_lp_ptr, probability_ptr,
    M, seed, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask = rm < M
    flags = tl.load(mask_flags_ptr + rm, mask=mask, other=0)
    offset = (tl.load(rng_step_ptr) * M + rm) * 5
    noise = ()

    for block in tl.static_range(5):
        uniforms = uniform4(seed, offset + block)

        for i in tl.static_range(4):
            noise += (-tl.log(-tl.log(uniforms[i])),)

    log_prob = 0.0

    for head in tl.static_range(7):
        logits, lse, exp, inv = _action_head(
            logits_ptr, bias_ptr, rm * 18, flags, mask, head
        )

        if probability_ptr is not None:
            for col in tl.static_range(len(logits)):
                dest = probability_ptr + rm * 18 + HEADS[head] + col
                tl.store(dest, exp[col] * inv, mask=mask)

        action = tl.zeros((BM,), tl.int32)
        selected = logits[0]
        best = selected + noise[HEADS[head]]

        for i in tl.static_range(1, len(logits)):
            score = logits[i] + noise[HEADS[head] + i]
            action = tl.where(score > best, i, action)
            selected = tl.where(score > best, logits[i], selected)
            best = tl.maximum(score, best)

        log_prob += selected - lse
        tl.store(out_u8_ptr + rm * 7 + head, action.to(tl.uint8), mask=mask)
        tl.store(out_i32_ptr + rm * 7 + head, action, mask=mask)

    tl.store(out_lp_ptr + rm, log_prob, mask=mask)


def _mlp_forward(
    x:       torch.Tensor,
    weights: list[torch.Tensor],
    biases:  list[torch.Tensor],
    hidden:  list[torch.Tensor],
    rows:    int
) -> torch.Tensor:
    for weight, bias, buffer in zip(weights, biases, hidden):
        out = buffer[:rows]
        width, inputs = weight.shape

        _linear_relu[
            lambda meta: (
                triton.cdiv(rows, meta["BM"]) * triton.cdiv(width, meta["BN"]),
            )
        ](x, weight, bias, out, rows, width, inputs)
        x = out

    return x


def _mlp_backward(
    dz:      torch.Tensor,
    x:       torch.Tensor,
    layers:  list[nn.Linear],
    weights: list[torch.Tensor],
    hidden:  list[torch.Tensor],
    dz_a:    torch.Tensor,
    dz_b:    torch.Tensor
) -> None:
    rows = len(dz)

    for i in range(len(hidden), 0, -1):
        h = hidden[i - 1][:rows]
        layers[i].weight.grad.add_(mm_f32(dz.t(), h))

        width = h.shape[1]
        out = dz_b[:h.numel()].view_as(h)

        _linear_relu_backward[
            lambda meta: (
                triton.cdiv(rows, meta["BM"]) * triton.cdiv(width, meta["BN"]),
            )
        ](dz, weights[i], h, out, layers[i - 1].bias.grad, rows, width, dz.shape[1])
        dz = out
        dz_a, dz_b = dz_b, dz_a

    layers[0].weight.grad.add_(mm_f32(dz.t(), x[:rows]))


def weights(layers: list[nn.Linear]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    return (
        [layer.weight.detach().bfloat16() for layer in layers],
        [layer.bias.detach().bfloat16() for layer in layers]
    )


def value_statistics(rollout: Rollout) -> dict[str, torch.Tensor]:
    values = rollout.values[:, :rollout.learner_agents]
    returns = rollout.returns[:, :rollout.learner_agents]
    error = values - returns
    variance = returns.var(unbiased=False)
    explained = 1 - error.var(unbiased=False) / variance.clamp_min(1e-8)

    return {
        "ppo/explained_variance": torch.where(variance > 1e-8, explained, 0.0),
        "critic/return_mean":     returns.mean(),
        "critic/return_std":      variance.sqrt(),
        "critic/prediction_mean": values.mean(),
        "critic/prediction_std":  values.std(unbiased=False),
        "critic/bias":            error.mean(),
        "critic/rmse":            error.square().mean().sqrt()
    }


class PPO:

    def __init__(
        self,
        args:      Namespace,
        agent:     Agent,
        optimizer: torch.optim.Adam,
        rollout:   Rollout
    ) -> None:
        self.args = args
        self.agent = agent
        self.optimizer = optimizer
        self.rollout = rollout
        self.device = device = rollout.observations.device
        self.actor = list(agent.actor[::2])
        self.critic = list(agent.critic[::2])
        self.found_inf = prepare_optimizer(optimizer)
        self.sample_graph = self.update_graph = None

        steps, agents, width = rollout.observations.shape
        self.columns = _resolve_codec_columns(agent.action_codec, width)
        self.minibatch_size = m = min(args.minibatch_size, steps * rollout.learner_agents)
        self.chunk_size = m // 2 if m >= 65_536 and m % 2 == 0 else m
        rows = max(agents, self.chunk_size)

        self.seed = int(torch.randint(1, 2**31 - 1, ()).item())
        self.rng_step = torch.zeros((), dtype=torch.int32, device=device)
        self.obs = torch.empty((agents, width), device=device)
        self.actions = torch.empty((agents, 7), dtype=torch.uint8, device=device)
        self.probabilities = None

        if rollout.probabilities is not None:
            self.probabilities = torch.empty_like(rollout.probabilities[0])

        self.controls = torch.empty((agents, 7), dtype=torch.int32, device=device)
        self.log_probs = torch.empty(agents, device=device)
        self.values = torch.empty((agents, 1), device=device)

        self.x = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
        self.flags = torch.empty(rows, dtype=torch.uint8, device=device)
        self.logits = torch.empty((rows, 18), device=device)
        self.actor_h = [
            self.x.new_empty(rows, args.policy_hidden_size) for _ in range(args.policy_layers)
        ]
        self.critic_h = [
            self.x.new_empty(rows, args.critic_hidden_size) for _ in range(args.critic_layers)
        ]

        hidden = max(args.policy_hidden_size, args.critic_hidden_size)
        self.dz_a = self.x.new_empty(self.chunk_size * hidden)
        self.dz_b = torch.empty_like(self.dz_a)
        self.dlogits = self.x.new_empty(self.chunk_size, 18)
        self.indices = torch.arange(m, device=device)
        self.batch_actions = self.actions.new_empty(m, 7)
        self.old_log_probs = torch.empty(m, device=device)
        self.advantages = torch.empty(m, device=device)
        self.returns = torch.empty(m, device=device)
        self.entropy = torch.empty((), device=device)
        self.inv_scale = torch.ones((), device=device)
        self.loss = torch.zeros((), device=device)
        self.metrics = torch.zeros(5, device=device)
        self.total = torch.zeros(5, device=device)

    def _gather(self, observations: torch.Tensor, indices: torch.Tensor | None) -> None:
        n = len(observations) if indices is None else len(indices)

        _gather_obs_and_masks_kernel[(triton.cdiv(n, 32),)](
            self.indices if indices is None else indices,
            observations, self.x, self.flags, n, observations.stride(0),
            observations.shape[1], *self.columns,
            USE_BATCH=indices is not None, BM=32, num_warps=4
        )

    def _sample(self) -> None:
        n = len(self.obs)
        self._gather(self.obs, None)
        aw, ab = weights(self.actor)
        actor = _mlp_forward(self.x, aw, ab, self.actor_h, n)
        torch.mm(actor, aw[-1].t(), out_dtype=torch.float32, out=self.logits[:n])

        self.rng_step.add_(1)
        _sample_masked_actions_kernel[(triton.cdiv(n, 128),)](
            self.logits, ab[-1].float(), self.flags, self.rng_step,
            self.actions, self.controls, self.log_probs, self.probabilities,
            n, self.seed, BM=128, num_warps=4
        )

        cw, cb = weights(self.critic)
        critic = _mlp_forward(self.x, cw, cb, self.critic_h, n)
        torch.mm(critic, cw[-1].t(), out_dtype=torch.float32, out=self.values)
        self.values.add_(cb[-1].float())

    @torch.no_grad()
    def sample(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.obs.copy_(observation)

        if self.sample_graph is None:
            self.sample_graph = capture_cuda_graph(self.device, self._sample)

        self.sample_graph.replay()

        return self.actions, self.log_probs, self.values.squeeze(-1), self.controls

    def _critic_backward(
        self,
        weights: list[torch.Tensor],
        biases:  list[torch.Tensor],
        returns: torch.Tensor,
        scale:   float
    ) -> None:
        n = len(returns)
        hidden = _mlp_forward(self.x, weights, biases, self.critic_h, n)
        output = self.critic[-1]
        dz = self.dz_a[:hidden.numel()].view_as(hidden)

        _critic_head_fwd_bwd_kernel[(triton.cdiv(n, 32),)](
            hidden, weights[-1], biases[-1], returns, self.inv_scale,
            dz, output.weight.grad.view(-1), output.bias.grad, self.critic[-2].bias.grad,
            self.loss, self.metrics[1:2],
            n, scale, self.args.value_coefficient,
            H=hidden.shape[1], BM=32, num_warps=4
        )
        _mlp_backward(
            dz, self.x, self.critic, weights, self.critic_h[:-1], self.dz_a, self.dz_b
        )

    def _actor_backward(
        self,
        weights:    list[torch.Tensor],
        biases:     list[torch.Tensor],
        batch:      slice,
        advantages: torch.Tensor,
        scale:      float
    ) -> None:
        n = len(advantages)
        hidden = _mlp_forward(self.x, weights, biases, self.actor_h, n)
        output = self.actor[-1]
        logits = self.logits[:n]
        dlogits = self.dlogits[:n]
        torch.mm(hidden, weights[-1].t(), out_dtype=torch.float32, out=logits)

        _actor_ppo_loss_grad_kernel[(triton.cdiv(n, 128),)](
            logits, biases[-1].float(), self.flags, self.batch_actions[batch],
            self.old_log_probs[batch], advantages, self.entropy, dlogits,
            output.bias.grad, self.loss, self.metrics,
            n, scale, self.args.clip_coefficient, BM=128, num_warps=4
        )

        _mlp_backward(
            dlogits, self.x, self.actor, weights, self.actor_h, self.dz_a, self.dz_b
        )

    def _minibatch(self, indices: torch.Tensor) -> None:
        rollout = self.rollout
        n = len(indices)
        advantages = self.advantages[:n]

        _gather_ppo_scalars_kernel[(triton.cdiv(n, 256),)](
            indices, rollout.actions, rollout.log_probs, rollout.advantages, rollout.returns,
            self.batch_actions, self.old_log_probs, advantages, self.returns,
            n, BM=256, num_warps=4
        )

        centered = advantages - advantages.mean()
        normalized = centered / centered.square().mean().sqrt().clamp_min(1e-8)
        grads = [p.grad for p in self.agent.parameters()]
        torch._foreach_zero_(grads)
        self.loss.zero_()
        self.metrics.zero_()

        actor = weights(self.actor)
        critic = weights(self.critic)

        for start in range(0, n, self.chunk_size):
            batch = slice(start, min(start + self.chunk_size, n))
            self._gather(rollout.observations.flatten(0, 1), indices[batch])
            self._critic_backward(*critic, self.returns[batch], 1 / n)
            self._actor_backward(*actor, batch, normalized[batch], 1 / n)

        torch._foreach_mul_(grads, 1 / n)
        actor_norm = nn.utils.clip_grad_norm_(
            self.agent.actor.parameters(), self.args.max_gradient_norm
        )
        critic_norm = nn.utils.clip_grad_norm_(
            self.agent.critic.parameters(), self.args.critic_max_gradient_norm
        )

        adam_step(self.optimizer, self.found_inf, self.loss, actor_norm, critic_norm)
        self.total.add_(self.metrics)

    @torch.no_grad()
    def update(self, entropy: float) -> dict[str, float]:
        stats = value_statistics(self.rollout)
        values = torch.stack(tuple(stats.values()))
        require_finite(values, "critic diagnostics")

        self.entropy.fill_(entropy)

        if self.args.normalize_value_loss:
            scale = stats["critic/return_std"].clamp_min(1)
            self.inv_scale.copy_(scale.square().reciprocal())

        if self.update_graph is None:
            self.update_graph = capture_cuda_graph(
                self.device, lambda: self._minibatch(self.indices), self.found_inf
            )

        self.found_inf.zero_()
        self.total.zero_()
        updates = 0
        steps, agents = self.rollout.rewards.shape
        learners = self.rollout.learner_agents
        count = steps * learners

        for _ in range(self.args.update_epochs):
            order = torch.randperm(count, device=self.device)

            if learners != agents:
                order += (order // learners) * (agents - learners)

            for batch in order.split(self.minibatch_size):
                updates += 1

                if len(batch) < self.minibatch_size:
                    self._minibatch(batch)
                    continue

                self.indices.copy_(batch)
                self.update_graph.replay()

        if self.found_inf.item():
            raise FloatingPointError("non-finite PPO loss/gradients")

        names = (
            "ppo/policy_loss", "ppo/value_loss", "ppo/entropy",
            "ppo/kl", "ppo/clip_fraction", *stats
        )
        metrics = torch.cat((self.total / updates, values))

        return dict(zip(names, metrics.tolist()))
