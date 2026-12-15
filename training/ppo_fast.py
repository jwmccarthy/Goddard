"""Fused Triton BF16 MLP, rollout policy, loss, and CUDA-Graph PPO engine."""

from __future__ import annotations

from argparse import Namespace
from typing import TYPE_CHECKING

import carl
import torch
import triton
from carl.gymnasium.action import CARLActionCodec
from torch import nn
from triton import language as tl

from training.kernels import (
    capture_cuda_graph,
    mm_f32,
    prepare_capturable_optimizer,
    uniform4,
)
from training.models import Agent
from training.ppo import (
    PPOBatch,
    clip_actor_critic_gradients,
    ppo_loss,
    ppo_metrics,
)

if TYPE_CHECKING:
    from collections.abc import Callable


GEMM_FWD_CONFIGS = [
    triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BM": 128, "BN": 64, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BM": 64, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
]

GEMM_BWD_CONFIGS = GEMM_FWD_CONFIGS[:4]


def _extract_relu_mlp_layers(module: nn.Module) -> list[nn.Linear] | None:
    if not isinstance(module, nn.Sequential):
        return None

    children = list(module.children())

    if len(children) < 3 or len(children) % 2 == 0:
        return None

    if not all(isinstance(child, nn.ReLU) for child in children[1::2]):
        return None

    linears = children[0::2]
    valid = all(
        isinstance(layer, nn.Linear)
        and layer.bias is not None
        and layer.weight.requires_grad
        and layer.bias.requires_grad
        for layer in linears
    )

    return linears if valid else None


def _supports_fast_agent_arch(agent: nn.Module, args: Namespace) -> bool:
    if not args.bf16 or not isinstance(agent, Agent):
        return False

    if not isinstance(agent.action_codec, CARLActionCodec):
        return False

    if agent.action_sizes != tuple(int(n) for n in carl.ACTION_NVECS):
        return False

    actor_layers = _extract_relu_mlp_layers(agent.actor)
    critic_layers = _extract_relu_mlp_layers(agent.critic)

    if actor_layers is None or critic_layers is None:
        return False

    if (
        actor_layers[-1].out_features != 18
        or critic_layers[-1].out_features != 1
    ):
        return False

    params = list(agent.parameters())
    devices = {p.device for p in params}

    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        return False

    return all(p.dtype == torch.float32 for p in params)


def supports_fast_collect_policy(agent: nn.Module, args: Namespace) -> bool:
    return _supports_fast_agent_arch(agent, args)


def supports_fast_ppo(
    agent:         nn.Module,
    optimizer:     torch.optim.Optimizer,
    loss_function: Callable[..., object],
    args:          Namespace
) -> bool:
    orig_loss = getattr(
        loss_function, "_torchdynamo_orig_callable", loss_function
    )

    if orig_loss is not ppo_loss or not _supports_fast_agent_arch(agent, args):
        return False

    groups = optimizer.param_groups

    if (
        type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW)
        or not all(group.get("fused", False) for group in groups)
        or hasattr(optimizer, "found_inf")
        or hasattr(optimizer, "grad_scale")
    ):
        return False

    params = list(agent.parameters())
    opt_params = [p for group in groups for p in group["params"]]

    return len(opt_params) == len(params) and set(opt_params) == set(params)


def _resolve_codec_columns(
    codec:   CARLActionCodec,
    obs_dim: int
) -> tuple[int, int, int, int, float]:
    def resolve(index: int) -> int:
        return index if index >= 0 else obs_dim + index

    return (
        resolve(int(carl.OBS_EGO_ON_GROUND_INDEX)),
        resolve(int(carl.OBS_EGO_BOOST_INDEX)),
        resolve(int(carl.OBS_EGO_FLIP_INDEX - codec._controls_size)),
        resolve(int(carl.OBS_EGO_DODGE_TIME_INDEX - codec._controls_size)),
        float(carl.PHYS_DT)
    )


# ---------------------------------------------------------------------------
# 1. Fused Gather/Cast + Mask Extraction & Scalar Gather Kernels
# ---------------------------------------------------------------------------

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

    on_ground = tl.load(all_obs_ptr + row_base + on_ground_col, mask=mask_m, other=0.0) != 0.0
    has_boost = tl.load(all_obs_ptr + row_base + boost_col, mask=mask_m, other=0.0) > 0.0
    flip_avail = tl.load(all_obs_ptr + row_base + flip_col, mask=mask_m, other=0.0) != 0.0
    dodge_time = tl.load(all_obs_ptr + row_base + dodge_time_col, mask=mask_m, other=0.0)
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
    M, act_row_stride, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    idx = tl.load(batch_ptr + rm, mask=mask_m, other=0).to(tl.int64)

    tl.store(out_lp_ptr + rm, tl.load(all_lp_ptr + idx, mask=mask_m, other=0.0).to(tl.float32), mask=mask_m)
    tl.store(out_adv_ptr + rm, tl.load(all_adv_ptr + idx, mask=mask_m, other=0.0).to(tl.float32), mask=mask_m)
    tl.store(out_ret_ptr + rm, tl.load(all_ret_ptr + idx, mask=mask_m, other=0.0).to(tl.float32), mask=mask_m)

    act_src = idx * act_row_stride
    act_dst = rm * 7
    for h in tl.static_range(7):
        a = tl.load(all_act_ptr + act_src + h, mask=mask_m, other=0).to(tl.uint8)
        tl.store(out_act_ptr + act_dst + h, a, mask=mask_m)


# ---------------------------------------------------------------------------
# 2. L2-Swizzled BF16 Linear+ReLU Forward & dgrad+dReLU+bgrad Backward
# ---------------------------------------------------------------------------

@triton.jit
def _swizzled_tile_ids(pid, M, N, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr):
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.autotune(configs=GEMM_FWD_CONFIGS, key=["N", "K"])
@triton.jit
def _bf16_linear_relu_fwd(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    sx_m, sx_k, sw_n, sw_k, sy_m, sy_n,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr
):
    pid_m, pid_n = _swizzled_tile_ids(tl.program_id(0), M, N, BM, BN, GROUP_M)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_ptrs = X_ptr + rm[:, None] * sx_m + rk[None, :] * sx_k
    w_ptrs = W_ptr + rn[None, :] * sw_n + rk[:, None] * sw_k

    for k in range(0, K, BK):
        km = (k + rk) < K
        x = tl.load(x_ptrs, mask=(rm[:, None] < M) & km[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=(rn[None, :] < N) & km[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK * sx_k
        w_ptrs += BK * sw_k

    b = tl.load(B_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
    y = tl.maximum(acc + b[None, :], 0.0)

    tl.store(
        Y_ptr + rm[:, None] * sy_m + rn[None, :] * sy_n,
        y.to(tl.bfloat16),
        mask=(rm[:, None] < M) & (rn[None, :] < N)
    )


@triton.autotune(
    configs=GEMM_BWD_CONFIGS,
    key=["N_prev", "N_next"],
    reset_to_zero=["dBprev_ptr"]
)
@triton.jit
def _bf16_dgrad_drelu_bgrad(
    dZ_ptr, W_ptr, Yprev_ptr, dZprev_ptr, dBprev_ptr,
    M, N_prev, N_next,
    sdz_m, sdz_k, sw_k, sw_n, sy_m, sy_n,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr
):
    pid_m, pid_n = _swizzled_tile_ids(tl.program_id(0), M, N_prev, BM, BN, GROUP_M)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    dz_ptrs = dZ_ptr + rm[:, None] * sdz_m + rk[None, :] * sdz_k
    w_ptrs = W_ptr + rk[:, None] * sw_k + rn[None, :] * sw_n

    for k in range(0, N_next, BK):
        km = (k + rk) < N_next
        dz = tl.load(dz_ptrs, mask=(rm[:, None] < M) & km[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=km[:, None] & (rn[None, :] < N_prev), other=0.0)
        acc = tl.dot(dz, w, acc)
        dz_ptrs += BK * sdz_k
        w_ptrs += BK * sw_k

    mask_out = (rm[:, None] < M) & (rn[None, :] < N_prev)
    y_prev = tl.load(
        Yprev_ptr + rm[:, None] * sy_m + rn[None, :] * sy_n,
        mask=mask_out,
        other=0.0
    ).to(tl.float32)

    out = tl.where(y_prev > 0.0, acc, 0.0)
    tl.atomic_add(dBprev_ptr + rn, tl.sum(out, axis=0), mask=rn < N_prev)

    tl.store(
        dZprev_ptr + rm[:, None] * sy_m + rn[None, :] * sy_n,
        out.to(tl.bfloat16),
        mask=mask_out
    )


# ---------------------------------------------------------------------------
# 3. Fused Critic Output Head (Forward + Value Loss + Backward)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 4. Fused Actor Mask + 7-Head LogSoftmax + PPO Loss / Gumbel Sampling
# ---------------------------------------------------------------------------

@triton.jit
def _load_logit(logits_ptr, bias_ptr, base, col, mask_m):
    return (
        tl.load(logits_ptr + base + col, mask=mask_m, other=0.0)
        + tl.load(bias_ptr + col)
    )


@triton.jit
def _eval_head3(logits_ptr, bias_ptr, actions_ptr, base, abase, col0, head_idx, mask_m):
    act = tl.load(actions_ptr + abase + head_idx, mask=mask_m, other=0).to(tl.int32)
    l0 = _load_logit(logits_ptr, bias_ptr, base, col0 + 0, mask_m)
    l1 = _load_logit(logits_ptr, bias_ptr, base, col0 + 1, mask_m)
    l2 = _load_logit(logits_ptr, bias_ptr, base, col0 + 2, mask_m)

    mx = tl.maximum(tl.maximum(l0, l1), l2)
    e0, e1, e2 = tl.exp(l0 - mx), tl.exp(l1 - mx), tl.exp(l2 - mx)
    s = e0 + e1 + e2
    lse = mx + tl.log(s)
    inv_s = 1.0 / s

    lp0, lp1, lp2 = l0 - lse, l1 - lse, l2 - lse
    p0, p1, p2 = e0 * inv_s, e1 * inv_s, e2 * inv_s
    lp_a = tl.where(act == 0, lp0, tl.where(act == 1, lp1, lp2))
    ent = -(p0 * lp0 + p1 * lp1 + p2 * lp2)

    return act, lp_a, ent, p0, p1, p2, lp0, lp1, lp2


@triton.jit
def _eval_head2(logits_ptr, bias_ptr, actions_ptr, base, abase, col0, head_idx, avail, mask_m):
    act = tl.load(actions_ptr + abase + head_idx, mask=mask_m, other=0).to(tl.int32)
    l0 = _load_logit(logits_ptr, bias_ptr, base, col0 + 0, mask_m)
    l1 = tl.where(avail, _load_logit(logits_ptr, bias_ptr, base, col0 + 1, mask_m), -1e9)

    mx = tl.maximum(l0, l1)
    e0, e1 = tl.exp(l0 - mx), tl.exp(l1 - mx)
    s = e0 + e1
    lse = mx + tl.log(s)
    inv_s = 1.0 / s

    lp0, lp1 = l0 - lse, l1 - lse
    p0, p1 = e0 * inv_s, e1 * inv_s
    lp_a = tl.where(act == 0, lp0, lp1)
    ent = -(p0 * lp0 + tl.where(avail, p1 * lp1, 0.0))

    return act, lp_a, ent, p0, p1, lp0, lp1


@triton.jit
def _write_head3_grad(
    dlogits_ptr, db_last_ptr, base, col0, mask_m,
    g_lp, ec, act, p0, p1, p2, lp0, lp1, lp2, ent
):
    g_ent = tl.where(mask_m, ec, 0.0)
    d0 = g_lp * (tl.where(act == 0, 1.0, 0.0) - p0) + g_ent * p0 * (lp0 + ent)
    d1 = g_lp * (tl.where(act == 1, 1.0, 0.0) - p1) + g_ent * p1 * (lp1 + ent)
    d2 = g_lp * (tl.where(act == 2, 1.0, 0.0) - p2) + g_ent * p2 * (lp2 + ent)

    tl.store(dlogits_ptr + base + col0 + 0, d0.to(tl.bfloat16), mask=mask_m)
    tl.store(dlogits_ptr + base + col0 + 1, d1.to(tl.bfloat16), mask=mask_m)
    tl.store(dlogits_ptr + base + col0 + 2, d2.to(tl.bfloat16), mask=mask_m)

    tl.atomic_add(db_last_ptr + col0 + 0, tl.sum(d0, axis=0))
    tl.atomic_add(db_last_ptr + col0 + 1, tl.sum(d1, axis=0))
    tl.atomic_add(db_last_ptr + col0 + 2, tl.sum(d2, axis=0))


@triton.jit
def _write_head2_grad(
    dlogits_ptr, db_last_ptr, base, col0, mask_m,
    g_lp, ec, avail, act, p0, p1, lp0, lp1, ent
):
    g_ent = tl.where(mask_m, ec, 0.0)
    d0 = g_lp * (tl.where(act == 0, 1.0, 0.0) - p0) + g_ent * p0 * (lp0 + ent)
    d1 = tl.where(
        avail,
        g_lp * (tl.where(act == 1, 1.0, 0.0) - p1) + g_ent * p1 * (lp1 + ent),
        0.0
    )

    tl.store(dlogits_ptr + base + col0 + 0, d0.to(tl.bfloat16), mask=mask_m)
    tl.store(dlogits_ptr + base + col0 + 1, d1.to(tl.bfloat16), mask=mask_m)

    tl.atomic_add(db_last_ptr + col0 + 0, tl.sum(d0, axis=0))
    tl.atomic_add(db_last_ptr + col0 + 1, tl.sum(d1, axis=0))


@triton.jit
def _actor_ppo_loss_grad_kernel(
    logits_ptr, bias_ptr, mask_flags_ptr, actions_ptr,
    old_lp_ptr, adv_ptr, ent_coef_ptr,
    dlogits_ptr, db_last_ptr, loss_ptr, metrics_ptr,
    M, inv_m, clip_coef, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    base = rm * 18
    abase = rm * 7

    flags = tl.load(mask_flags_ptr + rm, mask=mask_m, other=0)
    on_ground = (flags & 1) != 0
    has_boost = (flags & 2) != 0
    jump_avail = (flags & 4) != 0

    a0, lp0, ent0, p00, p01, p02, q00, q01, q02 = _eval_head3(logits_ptr, bias_ptr, actions_ptr, base, abase, 0, 0, mask_m)
    a1, lp1, ent1, p10, p11, p12, q10, q11, q12 = _eval_head3(logits_ptr, bias_ptr, actions_ptr, base, abase, 3, 1, mask_m)
    a2, lp2, ent2, p20, p21, p22, q20, q21, q22 = _eval_head3(logits_ptr, bias_ptr, actions_ptr, base, abase, 6, 2, mask_m)
    a3, lp3, ent3, p30, p31, q30, q31 = _eval_head2(logits_ptr, bias_ptr, actions_ptr, base, abase, 9, 3, on_ground, mask_m)
    a4, lp4, ent4, p40, p41, q40, q41 = _eval_head2(logits_ptr, bias_ptr, actions_ptr, base, abase, 11, 4, has_boost, mask_m)
    a5, lp5, ent5, p50, p51, p52, q50, q51, q52 = _eval_head3(logits_ptr, bias_ptr, actions_ptr, base, abase, 13, 5, mask_m)
    a6, lp6, ent6, p60, p61, q60, q61 = _eval_head2(logits_ptr, bias_ptr, actions_ptr, base, abase, 16, 6, jump_avail, mask_m)

    log_prob = lp0 + lp1 + lp2 + lp3 + lp4 + lp5 + lp6
    old_lp = tl.load(old_lp_ptr + rm, mask=mask_m, other=0.0)
    adv = tl.load(adv_ptr + rm, mask=mask_m, other=0.0)

    log_ratio = log_prob - old_lp
    ratio = tl.exp(log_ratio)
    lo, hi = 1.0 - clip_coef, 1.0 + clip_coef
    clipped = tl.minimum(tl.maximum(ratio, lo), hi)
    ploss = tl.maximum(-adv * ratio, -adv * clipped)

    unclipped = ((adv >= 0.0) & (ratio <= hi)) | ((adv < 0.0) & (ratio >= lo))
    g_lp = tl.where(mask_m & unclipped, -adv * ratio, 0.0)

    ec0, ec1, ec2 = tl.load(ent_coef_ptr + 0), tl.load(ent_coef_ptr + 1), tl.load(ent_coef_ptr + 2)
    ec3, ec4 = tl.load(ent_coef_ptr + 3), tl.load(ent_coef_ptr + 4)
    ec5, ec6 = tl.load(ent_coef_ptr + 5), tl.load(ent_coef_ptr + 6)

    ent_total = ent0 + ent1 + ent2 + ent3 + ent4 + ent5 + ent6
    ent_bonus = (
        ec0 * ent0 + ec1 * ent1 + ec2 * ent2 + ec3 * ent3
        + ec4 * ent4 + ec5 * ent5 + ec6 * ent6
    )
    kl = (ratio - 1.0) - log_ratio
    clip_frac = (tl.abs(ratio - 1.0) > clip_coef).to(tl.float32)

    ploss_m = tl.sum(tl.where(mask_m, ploss, 0.0), axis=0) * inv_m
    ebonus_m = tl.sum(tl.where(mask_m, ent_bonus, 0.0), axis=0) * inv_m
    tl.atomic_add(loss_ptr, ploss_m - ebonus_m)
    tl.atomic_add(metrics_ptr + 0, ploss_m)
    tl.atomic_add(metrics_ptr + 2, tl.sum(tl.where(mask_m, ent_total, 0.0), axis=0) * inv_m)
    tl.atomic_add(metrics_ptr + 3, tl.sum(tl.where(mask_m, kl, 0.0), axis=0) * inv_m)
    tl.atomic_add(metrics_ptr + 4, tl.sum(tl.where(mask_m, clip_frac, 0.0), axis=0) * inv_m)

    _write_head3_grad(dlogits_ptr, db_last_ptr, base, 0, mask_m, g_lp, ec0, a0, p00, p01, p02, q00, q01, q02, ent0)
    _write_head3_grad(dlogits_ptr, db_last_ptr, base, 3, mask_m, g_lp, ec1, a1, p10, p11, p12, q10, q11, q12, ent1)
    _write_head3_grad(dlogits_ptr, db_last_ptr, base, 6, mask_m, g_lp, ec2, a2, p20, p21, p22, q20, q21, q22, ent2)
    _write_head2_grad(dlogits_ptr, db_last_ptr, base, 9, mask_m, g_lp, ec3, on_ground, a3, p30, p31, q30, q31, ent3)
    _write_head2_grad(dlogits_ptr, db_last_ptr, base, 11, mask_m, g_lp, ec4, has_boost, a4, p40, p41, q40, q41, ent4)
    _write_head3_grad(dlogits_ptr, db_last_ptr, base, 13, mask_m, g_lp, ec5, a5, p50, p51, p52, q50, q51, q52, ent5)
    _write_head2_grad(dlogits_ptr, db_last_ptr, base, 16, mask_m, g_lp, ec6, jump_avail, a6, p60, p61, q60, q61, ent6)


@triton.jit
def _gumbel_4(seed, offset):
    u0, u1, u2, u3 = uniform4(seed, offset)
    return (
        -tl.log(-tl.log(u0)),
        -tl.log(-tl.log(u1)),
        -tl.log(-tl.log(u2)),
        -tl.log(-tl.log(u3))
    )


@triton.jit
def _sample_write_head3(
    logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr,
    base, abase, col0, head_idx, g0, g1, g2, mask_m
):
    z0 = _load_logit(logits_ptr, bias_ptr, base, col0 + 0, mask_m)
    z1 = _load_logit(logits_ptr, bias_ptr, base, col0 + 1, mask_m)
    z2 = _load_logit(logits_ptr, bias_ptr, base, col0 + 2, mask_m)

    s0, s1, s2 = z0 + g0, z1 + g1, z2 + g2
    act = tl.where((s0 >= s1) & (s0 >= s2), 0, tl.where(s1 >= s2, 1, 2))
    mx = tl.maximum(tl.maximum(z0, z1), z2)
    lse = mx + tl.log(tl.exp(z0 - mx) + tl.exp(z1 - mx) + tl.exp(z2 - mx))
    lp = tl.where(act == 0, z0, tl.where(act == 1, z1, z2)) - lse

    tl.store(out_u8_ptr + abase + head_idx, act.to(tl.uint8), mask=mask_m)
    tl.store(out_i32_ptr + abase + head_idx, act.to(tl.int32), mask=mask_m)

    return lp


@triton.jit
def _sample_write_head2(
    logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr,
    base, abase, col0, head_idx, avail, g0, g1, mask_m
):
    z0 = _load_logit(logits_ptr, bias_ptr, base, col0 + 0, mask_m)
    z1 = tl.where(avail, _load_logit(logits_ptr, bias_ptr, base, col0 + 1, mask_m), -1e9)

    act = tl.where(avail & ((z1 + g1) > (z0 + g0)), 1, 0)
    mx = tl.maximum(z0, z1)
    lse = mx + tl.log(tl.exp(z0 - mx) + tl.exp(z1 - mx))
    lp = tl.where(act == 0, z0, z1) - lse

    tl.store(out_u8_ptr + abase + head_idx, act.to(tl.uint8), mask=mask_m)
    tl.store(out_i32_ptr + abase + head_idx, act.to(tl.int32), mask=mask_m)

    return lp


@triton.jit
def _sample_masked_actions_kernel(
    logits_ptr, bias_ptr, mask_flags_ptr, rng_step_ptr,
    out_u8_ptr, out_i32_ptr, out_lp_ptr,
    M, seed, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    base = rm * 18
    abase = rm * 7
    rng_off = (tl.load(rng_step_ptr) * M + rm) * 5

    g0, g1, g2, g3 = _gumbel_4(seed, rng_off + 0)
    g4, g5, g6, g7 = _gumbel_4(seed, rng_off + 1)
    g8, g9, g10, g11 = _gumbel_4(seed, rng_off + 2)
    g12, g13, g14, g15 = _gumbel_4(seed, rng_off + 3)
    g16, g17, _, _ = _gumbel_4(seed, rng_off + 4)

    flags = tl.load(mask_flags_ptr + rm, mask=mask_m, other=0)
    on_ground = (flags & 1) != 0
    has_boost = (flags & 2) != 0
    jump_avail = (flags & 4) != 0

    lp = (
        _sample_write_head3(logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr, base, abase, 0, 0, g0, g1, g2, mask_m)
        + _sample_write_head3(logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr, base, abase, 3, 1, g3, g4, g5, mask_m)
        + _sample_write_head3(logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr, base, abase, 6, 2, g6, g7, g8, mask_m)
        + _sample_write_head2(logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr, base, abase, 9, 3, on_ground, g9, g10, mask_m)
        + _sample_write_head2(logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr, base, abase, 11, 4, has_boost, g11, g12, mask_m)
        + _sample_write_head3(logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr, base, abase, 13, 5, g13, g14, g15, mask_m)
        + _sample_write_head2(logits_ptr, bias_ptr, out_u8_ptr, out_i32_ptr, base, abase, 16, 6, jump_avail, g16, g17, mask_m)
    )
    tl.store(out_lp_ptr + rm, lp, mask=mask_m)


# ---------------------------------------------------------------------------
# 5. Shared BF16 MLP Forward & Backward Launch Helpers
# ---------------------------------------------------------------------------

def _mlp_hidden_forward(
    x:           torch.Tensor,
    weights_bf:  list[torch.Tensor],
    biases_bf:   list[torch.Tensor],
    hidden_bufs: list[torch.Tensor],
    m:           int
) -> torch.Tensor:
    inp = x

    for i, buf in enumerate(hidden_bufs):
        out = buf[:m]
        wi, bi = weights_bf[i], biases_bf[i]
        n_out, k_in = wi.shape

        _bf16_linear_relu_fwd[
            lambda meta, _m=m, _n=n_out: (
                triton.cdiv(_m, meta["BM"]) * triton.cdiv(_n, meta["BN"]),
            )
        ](
            inp, wi, bi, out, m, n_out, k_in,
            inp.stride(0), inp.stride(1),
            wi.stride(0), wi.stride(1),
            out.stride(0), out.stride(1)
        )
        inp = out

    return inp


def _mlp_hidden_backward(
    dz_cur:      torch.Tensor,
    x_in:        torch.Tensor,
    layers:      list[nn.Linear],
    weights_bf:  list[torch.Tensor],
    hidden_bufs: list[torch.Tensor],
    dz_a:        torch.Tensor,
    dz_b:        torch.Tensor,
    m:           int
) -> None:
    dz_alt = dz_b

    for i in range(len(hidden_bufs) - 1, 0, -1):
        h_prev = hidden_bufs[i - 1][:m]
        layers[i].weight.grad.add_(mm_f32(dz_cur.t(), h_prev))

        n_prev = h_prev.shape[1]
        n_next = dz_cur.shape[1]
        dz_next = dz_alt[:m, :n_prev]
        wi = weights_bf[i]

        _bf16_dgrad_drelu_bgrad[
            lambda meta, _m=m, _n=n_prev: (
                triton.cdiv(_m, meta["BM"]) * triton.cdiv(_n, meta["BN"]),
            )
        ](
            dz_cur, wi, h_prev, dz_next,
            layers[i - 1].bias.grad,
            m, n_prev, n_next,
            dz_cur.stride(0), dz_cur.stride(1),
            wi.stride(0), wi.stride(1),
            h_prev.stride(0), h_prev.stride(1)
        )
        dz_cur, dz_alt = dz_next, (dz_a if dz_alt is dz_b else dz_b)

    layers[0].weight.grad.add_(mm_f32(dz_cur.t(), x_in))


# ---------------------------------------------------------------------------
# 6. FastCollectPolicy: Fused Triton + CUDA-Graph Rollout Inference
# ---------------------------------------------------------------------------

class FastCollectPolicy:
    """Fused BF16 rollout policy skipping unused entropy and int32 copies."""

    def __init__(self, agent: Agent, args: Namespace) -> None:
        self.agent = agent
        self.args = args

        actor_layers = _extract_relu_mlp_layers(agent.actor)
        critic_layers = _extract_relu_mlp_layers(agent.critic)
        assert actor_layers is not None and critic_layers is not None
        self.actor_layers = actor_layers
        self.critic_layers = critic_layers
        self.obs_dim = actor_layers[0].in_features
        self.device = actor_layers[0].weight.device

        codec = agent.action_codec
        assert isinstance(codec, CARLActionCodec)
        (
            self.on_ground_col,
            self.boost_col,
            self.flip_col,
            self.dodge_time_col,
            self.phys_dt
        ) = _resolve_codec_columns(codec, self.obs_dim)

        self._seed = int(torch.randint(1, 2**31 - 1, ()).item())
        self._rng_step = torch.zeros((), dtype=torch.int32, device=self.device)
        self._dummy = torch.ones((1,), dtype=torch.float32, device=self.device)

        self._n: int = 0
        self._graph: torch.cuda.CUDAGraph | None = None
        self._obs_buf: torch.Tensor | None = None
        self._obs_bf: torch.Tensor | None = None
        self._mask_flags: torch.Tensor | None = None
        self._actor_h: list[torch.Tensor] = []
        self._critic_h: list[torch.Tensor] = []
        self._logits: torch.Tensor | None = None
        self._val_2d: torch.Tensor | None = None
        self._values: torch.Tensor | None = None
        self._act_u8: torch.Tensor | None = None
        self._act_i32: torch.Tensor | None = None
        self._lp: torch.Tensor | None = None
        self.last_int32_actions: torch.Tensor | None = None

    def _allocate(self, n: int) -> None:
        self._n = n
        self._graph = None
        self._obs_buf = torch.empty((n, self.obs_dim), dtype=torch.float32, device=self.device)
        self._obs_bf = torch.empty((n, self.obs_dim), dtype=torch.bfloat16, device=self.device)
        self._mask_flags = torch.empty(n, dtype=torch.uint8, device=self.device)

        self._actor_h = [
            torch.empty((n, layer.out_features), dtype=torch.bfloat16, device=self.device)
            for layer in self.actor_layers[:-1]
        ]
        self._critic_h = [
            torch.empty((n, layer.out_features), dtype=torch.bfloat16, device=self.device)
            for layer in self.critic_layers[:-1]
        ]

        self._logits = torch.empty((n, 18), dtype=torch.float32, device=self.device)
        self._val_2d = torch.empty((n, 1), dtype=torch.float32, device=self.device)
        self._values = torch.empty(n, dtype=torch.float32, device=self.device)
        self._act_u8 = torch.empty((n, 7), dtype=torch.uint8, device=self.device)
        self._act_i32 = torch.empty((n, 7), dtype=torch.int32, device=self.device)
        self._lp = torch.empty(n, dtype=torch.float32, device=self.device)

    def _run_body(self, obs_src: torch.Tensor) -> None:
        assert self._obs_bf is not None and self._mask_flags is not None
        assert self._logits is not None and self._val_2d is not None and self._values is not None
        assert self._act_u8 is not None and self._act_i32 is not None and self._lp is not None

        n = self._n
        _gather_obs_and_masks_kernel[(triton.cdiv(n, 32),)](
            self._dummy, obs_src, self._obs_bf, self._mask_flags,
            n, obs_src.stride(0),
            obs_dim=self.obs_dim,
            on_ground_col=self.on_ground_col,
            boost_col=self.boost_col,
            flip_col=self.flip_col,
            dodge_time_col=self.dodge_time_col,
            phys_dt=self.phys_dt,
            USE_BATCH=False,
            BM=32,
            num_warps=4
        )

        aw = [layer.weight.detach().bfloat16().contiguous() for layer in self.actor_layers]
        ab = [layer.bias.detach().bfloat16().contiguous() for layer in self.actor_layers]
        a_last_h = _mlp_hidden_forward(self._obs_bf, aw, ab, self._actor_h, n)
        torch.mm(a_last_h, aw[-1].t(), out_dtype=torch.float32, out=self._logits)

        self._rng_step.add_(1)
        _sample_masked_actions_kernel[(triton.cdiv(n, 128),)](
            self._logits, ab[-1].float(), self._mask_flags, self._rng_step,
            self._act_u8, self._act_i32, self._lp,
            n, self._seed, BM=128, num_warps=4
        )

        cw = [layer.weight.detach().bfloat16().contiguous() for layer in self.critic_layers]
        cb = [layer.bias.detach().bfloat16().contiguous() for layer in self.critic_layers]
        c_last_h = _mlp_hidden_forward(self._obs_bf, cw, cb, self._critic_h, n)
        torch.mm(c_last_h, cw[-1].t(), out_dtype=torch.float32, out=self._val_2d)
        torch.add(self._val_2d.squeeze(-1), cb[-1].float(), out=self._values)

    @torch.no_grad()
    def __call__(
        self,
        observations:     torch.Tensor,
        actions:          torch.Tensor | None = None,
        entropy_per_head: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if actions is not None or entropy_per_head:
            self.last_int32_actions = None
            return self.agent.get_action_and_value(
                observations, actions, entropy_per_head=entropy_per_head
            )

        n = observations.shape[0]
        if n != self._n:
            self._allocate(n)

        assert self._obs_buf is not None
        self._obs_buf.copy_(observations)

        if self.args.cuda_graphs:
            self._replay_graph()
        else:
            self._run_body(self._obs_buf)

        assert self._act_u8 is not None and self._lp is not None
        assert self._values is not None and self._act_i32 is not None
        self.last_int32_actions = self._act_i32

        return (self._act_u8, self._lp, None, self._values)

    def _replay_graph(self) -> None:
        assert self._obs_buf is not None

        if self._graph is None:
            self._graph = capture_cuda_graph(
                self.device, lambda: self._run_body(self._obs_buf)
            )

        self._graph.replay()


# ---------------------------------------------------------------------------
# 7. FastPPOUpdateEngine: Pure-BF16 CUDA-Graph Engine
# ---------------------------------------------------------------------------

class FastPPOUpdateEngine:
    """Fused BF16 Triton + CUDA-Graph PPO update engine."""

    def __init__(
        self,
        agent:     Agent,
        optimizer: torch.optim.Optimizer,
        args:      Namespace
    ) -> None:
        self.agent = agent
        self.optimizer = optimizer
        self.args = args

        actor_layers = _extract_relu_mlp_layers(agent.actor)
        critic_layers = _extract_relu_mlp_layers(agent.critic)
        assert actor_layers is not None and critic_layers is not None

        self.actor_layers = actor_layers
        self.critic_layers = critic_layers
        self.obs_dim = actor_layers[0].in_features
        self.device = actor_layers[0].weight.device

        codec = agent.action_codec
        assert isinstance(codec, CARLActionCodec)
        (
            self.on_ground_col,
            self.boost_col,
            self.flip_col,
            self.dodge_time_col,
            self.phys_dt
        ) = _resolve_codec_columns(codec, self.obs_dim)

        self.minibatch_size = args.minibatch_size
        self.chunk_size = (
            self.minibatch_size // 2
            if self.minibatch_size >= 65_536 and self.minibatch_size % 2 == 0
            else self.minibatch_size
        )

        self._lr_tensors: list[torch.Tensor] = []
        self._warmed_up = False
        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_key: tuple[object, ...] | None = None

        m, mc = self.minibatch_size, self.chunk_size
        self._batch_buf = torch.empty(m, dtype=torch.int64, device=self.device)
        self._act_buf = torch.empty((m, 7), dtype=torch.uint8, device=self.device)
        self._old_lp_buf = torch.empty(m, dtype=torch.float32, device=self.device)
        self._adv_buf = torch.empty(m, dtype=torch.float32, device=self.device)
        self._ret_buf = torch.empty(m, dtype=torch.float32, device=self.device)

        self._x_bf = torch.empty((mc, self.obs_dim), dtype=torch.bfloat16, device=self.device)
        self._mask_flags = torch.empty(mc, dtype=torch.uint8, device=self.device)
        self._logits_buf = torch.empty((mc, 18), dtype=torch.float32, device=self.device)
        self._dlogits_buf = torch.empty((mc, 18), dtype=torch.bfloat16, device=self.device)

        self._actor_h = [
            torch.empty((mc, layer.out_features), dtype=torch.bfloat16, device=self.device)
            for layer in actor_layers[:-1]
        ]
        self._critic_h = [
            torch.empty((mc, layer.out_features), dtype=torch.bfloat16, device=self.device)
            for layer in critic_layers[:-1]
        ]
        max_h = max(
            *(layer.out_features for layer in actor_layers[:-1]),
            *(layer.out_features for layer in critic_layers[:-1])
        )
        self._dz_a = torch.empty((mc, max_h), dtype=torch.bfloat16, device=self.device)
        self._dz_b = torch.empty((mc, max_h), dtype=torch.bfloat16, device=self.device)

        self._ent_coef_buf = torch.empty(7, dtype=torch.float32, device=self.device)
        self._inv_vscale2_buf = torch.ones((), dtype=torch.float32, device=self.device)
        self._loss_acc = torch.zeros((), dtype=torch.float32, device=self.device)
        self._metrics_mb = torch.zeros(5, dtype=torch.float32, device=self.device)
        self._metrics_sum = torch.zeros(5, dtype=torch.float32, device=self.device)
        self._found_inf = torch.zeros((), dtype=torch.float32, device=self.device)

    def _run_bf16_chunks(
        self,
        batch_idx: torch.Tensor,
        all_obs:   torch.Tensor,
        act_m:     torch.Tensor,
        old_lp_m:  torch.Tensor,
        adv_norm:  torch.Tensor,
        ret_m:     torch.Tensor,
        clip_coef: float,
        vf_coef:   float,
        inv_m:     float
    ) -> None:
        m = batch_idx.shape[0]
        aw = [layer.weight.detach().bfloat16().contiguous() for layer in self.actor_layers]
        ab = [layer.bias.detach().bfloat16().contiguous() for layer in self.actor_layers]
        cw = [layer.weight.detach().bfloat16().contiguous() for layer in self.critic_layers]
        cb = [layer.bias.detach().bfloat16().contiguous() for layer in self.critic_layers]

        for start in range(0, m, self.chunk_size):
            stop = min(start + self.chunk_size, m)
            mc = stop - start

            x_c = self._x_bf[:mc]
            flags_c = self._mask_flags[:mc]
            _gather_obs_and_masks_kernel[(triton.cdiv(mc, 32),)](
                batch_idx[start:stop], all_obs, x_c, flags_c,
                mc, all_obs.stride(0),
                obs_dim=self.obs_dim,
                on_ground_col=self.on_ground_col,
                boost_col=self.boost_col,
                flip_col=self.flip_col,
                dodge_time_col=self.dodge_time_col,
                phys_dt=self.phys_dt,
                USE_BATCH=True,
                BM=32,
                num_warps=4
            )

            # Critic forward + output head + backward
            c_h_last = _mlp_hidden_forward(x_c, cw, cb, self._critic_h, mc)
            c_last, c_prev = self.critic_layers[-1], self.critic_layers[-2]
            c_h_dim = c_h_last.shape[1]
            dz_c = self._dz_a[:mc, :c_h_dim]
            _critic_head_fwd_bwd_kernel[(triton.cdiv(mc, 32),)](
                c_h_last, cw[-1], cb[-1], ret_m[start:stop], self._inv_vscale2_buf,
                dz_c, c_last.weight.grad.view(-1), c_last.bias.grad, c_prev.bias.grad,
                self._loss_acc, self._metrics_mb[1:2],
                mc, inv_m, vf_coef, H=c_h_dim, BM=32, num_warps=4
            )
            _mlp_hidden_backward(
                dz_c, x_c, self.critic_layers, cw, self._critic_h,
                self._dz_a, self._dz_b, mc
            )

            # Actor forward (reuses x_c hot in L2) + loss + backward
            a_h_last = _mlp_hidden_forward(x_c, aw, ab, self._actor_h, mc)
            logits_c = self._logits_buf[:mc]
            torch.mm(a_h_last, aw[-1].t(), out_dtype=torch.float32, out=logits_c)

            dlogits_c = self._dlogits_buf[:mc]
            a_last = self.actor_layers[-1]
            _actor_ppo_loss_grad_kernel[(triton.cdiv(mc, 128),)](
                logits_c, ab[-1].float(), flags_c,
                act_m[start:stop], old_lp_m[start:stop], adv_norm[start:stop],
                self._ent_coef_buf, dlogits_c, a_last.bias.grad,
                self._loss_acc, self._metrics_mb,
                mc, inv_m, clip_coef, BM=128, num_warps=4
            )

            a_last.weight.grad.add_(mm_f32(dlogits_c.t(), a_h_last))
            n_prev = a_h_last.shape[1]
            dz_a = self._dz_a[:mc, :n_prev]
            w_last = aw[-1]
            _bf16_dgrad_drelu_bgrad[
                lambda meta, _m=mc, _n=n_prev: (
                    triton.cdiv(_m, meta["BM"]) * triton.cdiv(_n, meta["BN"]),
                )
            ](
                dlogits_c, w_last, a_h_last, dz_a,
                self.actor_layers[-2].bias.grad,
                mc, n_prev, 18,
                dlogits_c.stride(0), dlogits_c.stride(1),
                w_last.stride(0), w_last.stride(1),
                a_h_last.stride(0), a_h_last.stride(1)
            )
            _mlp_hidden_backward(
                dz_a, x_c, self.actor_layers, aw, self._actor_h,
                self._dz_a, self._dz_b, mc
            )

    def _run_minibatch_body(
        self,
        batch_idx:       torch.Tensor,
        tensors:         tuple[torch.Tensor, ...],
        clip_coef:       float,
        vf_coef:         float,
        max_norm:        float,
        critic_max_norm: float
    ) -> None:
        all_obs, all_act, all_old_lp, all_adv, all_ret = tensors
        m = batch_idx.shape[0]
        inv_m = 1.0 / m

        act_m = self._act_buf[:m]
        old_lp_m = self._old_lp_buf[:m]
        adv_m = self._adv_buf[:m]
        ret_m = self._ret_buf[:m]

        _gather_ppo_scalars_kernel[(triton.cdiv(m, 256),)](
            batch_idx, all_act, all_old_lp, all_adv, all_ret,
            act_m, old_lp_m, adv_m, ret_m,
            m, all_act.stride(0), BM=256, num_warps=4
        )

        adv_centered = adv_m - adv_m.mean()
        adv_norm = adv_centered / adv_centered.square().mean().sqrt().clamp_min(1e-8)

        grads = [p.grad for p in self.agent.parameters()]
        torch._foreach_zero_(grads)
        self._loss_acc.zero_()
        self._metrics_mb.zero_()

        self._run_bf16_chunks(
            batch_idx, all_obs, act_m, old_lp_m, adv_norm, ret_m,
            clip_coef, vf_coef, inv_m
        )
        torch._foreach_mul_(grads, inv_m)

        actor_norm, critic_norm = clip_actor_critic_gradients(
            self.agent, max_norm, critic_max_norm, error_if_nonfinite=False
        )
        check = torch.stack((self._loss_acc, actor_norm, critic_norm))
        self._found_inf.logical_or_(~torch.isfinite(check).all())

        self.optimizer.found_inf = self._found_inf
        try:
            self.optimizer.step()
        finally:
            del self.optimizer.found_inf

        self._metrics_sum.add_(self._metrics_mb)

    def _ensure_graph(
        self,
        tensors:         tuple[torch.Tensor, ...],
        clip_coef:       float,
        vf_coef:         float,
        max_norm:        float,
        critic_max_norm: float
    ) -> None:
        key = (
            tuple((t.data_ptr(), t.shape, t.stride()) for t in tensors),
            clip_coef, vf_coef, max_norm, critic_max_norm
        )
        if self._graph is not None and self._graph_key == key:
            return

        self._batch_buf.copy_(
            torch.arange(self.minibatch_size, device=self.device) % len(tensors[0])
        )

        def run_step() -> None:
            self._run_minibatch_body(
                self._batch_buf, tensors, clip_coef, vf_coef, max_norm, critic_max_norm
            )

        def warmup() -> None:
            self._found_inf.fill_(1.0)
            run_step()

        def reset() -> None:
            self._warmed_up = True
            self._found_inf.zero_()
            self._metrics_sum.zero_()

        self._graph = capture_cuda_graph(
            self.device, run_step, warmup_fn=warmup, before_graph=reset
        )
        self._graph_key = key

    def _ensure_warmup(
        self,
        tensors:         tuple[torch.Tensor, ...],
        clip_coef:       float,
        vf_coef:         float,
        max_norm:        float,
        critic_max_norm: float
    ) -> None:
        if self._warmed_up:
            return
        sample = torch.arange(min(self.minibatch_size, len(tensors[0])), device=self.device)
        self._found_inf.fill_(1.0)
        self._run_minibatch_body(
            sample, tensors, clip_coef, vf_coef, max_norm, critic_max_norm
        )
        self._found_inf.zero_()
        self._metrics_sum.zero_()
        self._warmed_up = True

    def _step_minibatch(
        self,
        batch:           torch.Tensor,
        tensors:         tuple[torch.Tensor, ...],
        use_graph:       bool,
        clip_coef:       float,
        vf_coef:         float,
        max_norm:        float,
        critic_max_norm: float
    ) -> None:
        if use_graph and len(batch) == self.minibatch_size:
            self._batch_buf.copy_(batch)
            assert self._graph is not None
            self._graph.replay()

            return

        self._run_minibatch_body(
            batch, tensors, clip_coef, vf_coef, max_norm, critic_max_norm
        )

    def update(self, batch_state: PPOBatch) -> dict[str, float]:
        prepare_capturable_optimizer(
            self.optimizer, self.agent.parameters(), self.device, self._lr_tensors
        )

        clip_coef, ent_coef, vf_coef, value_scale = batch_state.loss_arguments
        assert torch.is_tensor(ent_coef)
        self._ent_coef_buf.copy_(ent_coef)

        if torch.is_tensor(value_scale):
            self._inv_vscale2_buf.copy_(value_scale.float().square().reciprocal())
        else:
            self._inv_vscale2_buf.fill_(1.0 / (float(value_scale) ** 2))

        self._found_inf.zero_()
        self._metrics_sum.zero_()

        tensors = tuple(t.contiguous() for t in batch_state.tensors)
        n_total = len(tensors[0])
        clip = float(clip_coef)
        vf = float(vf_coef)
        max_norm = float(self.args.max_gradient_norm)
        critic_max_norm = float(batch_state.critic_max_norm)
        use_graph = self.args.cuda_graphs and n_total >= self.minibatch_size

        if use_graph:
            self._ensure_graph(tensors, clip, vf, max_norm, critic_max_norm)
        else:
            self._ensure_warmup(tensors, clip, vf, max_norm, critic_max_norm)

        updates = 0

        for _ in range(self.args.update_epochs):
            indices = torch.randperm(n_total, device=self.device)

            for batch in indices.split(self.minibatch_size):
                self._step_minibatch(
                    batch, tensors, use_graph, clip, vf, max_norm, critic_max_norm
                )
                updates += 1

        if self._found_inf.item():
            raise FloatingPointError(
                "non-finite PPO loss/gradients; training stopped before "
                "corrupting a checkpoint"
            )

        return ppo_metrics(self._metrics_sum, updates, batch_state.diagnostics)
