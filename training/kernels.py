"""Shared Triton kernels and CUDA graph/optimizer utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
import triton
from triton import language as tl

# Gameplay diagnostic thresholds and counter slot layout (rewards/diagnostics.py).
_TOUCH_WINDOW_TICKS = tl.constexpr(8)
_AERIAL_MIN_Z = tl.constexpr(182.5)
_CROSSBAR_HEIGHT = tl.constexpr(642.775)

_COUNT_STEPS = tl.constexpr(0)
_COUNT_TOUCHES = tl.constexpr(1)
_COUNT_AERIAL = tl.constexpr(2)
_COUNT_TOUCH_WINDOWS = tl.constexpr(3)
_COUNT_LOW_AERIAL = tl.constexpr(4)
_COUNT_HIGH_AERIAL = tl.constexpr(5)
_COUNT_GOALS = tl.constexpr(6)
_COUNT_EPISODES = tl.constexpr(7)
_COUNT_TIMEOUTS = tl.constexpr(8)


# ---------------------------------------------------------------------------
# Shared CUDA / Triton Helpers
# ---------------------------------------------------------------------------

def mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mm(a, b, out_dtype=torch.float32)


def _sync_group_lr(
    group:      dict,
    device:     torch.device,
    lr_tensors: list[torch.Tensor],
    index:      int
) -> None:
    lr = group["lr"]
    group["capturable"] = True

    if index >= len(lr_tensors):
        rate = (
            lr.to(device)
            if torch.is_tensor(lr)
            else torch.tensor(float(lr), device=device)
        )
        group["lr"] = rate
        lr_tensors.append(rate)

        return

    rate = lr_tensors[index]

    if lr is rate:
        return

    if torch.is_tensor(lr):
        rate.copy_(lr)
    else:
        rate.fill_(float(lr))

    group["lr"] = rate


def prepare_capturable_optimizer(
    optimizer:  torch.optim.Optimizer,
    params:     Iterable[torch.Tensor],
    device:     torch.device,
    lr_tensors: list[torch.Tensor]
) -> None:
    """Bind capturable tensor LRs, static grad buffers, and initialized Adam state."""
    for index, group in enumerate(optimizer.param_groups):
        _sync_group_lr(group, device, lr_tensors, index)

    param_list = list(params)
    need_init = any(p not in optimizer.state for p in param_list)

    for param in param_list:
        if param.grad is None:
            param.grad = torch.zeros_like(param)

    if not need_init:
        return

    for param in param_list:
        param.grad.zero_()

    optimizer.found_inf = torch.ones((), device=device, dtype=torch.float32)

    try:
        optimizer.step()
    finally:
        del optimizer.found_inf


def capture_cuda_graph(
    device:       torch.device,
    capture_fn:   Callable[[], object],
    *,
    warmup_fn:    Callable[[], object] | None = None,
    before_graph: Callable[[], object] | None = None,
    warmup_iters: int = 2
) -> torch.cuda.CUDAGraph:
    """Warm up on a side stream, run optional reset hook, and capture a CUDA graph."""
    run_warmup = capture_fn if warmup_fn is None else warmup_fn
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        for _ in range(warmup_iters):
            run_warmup()

    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)

    if before_graph is not None:
        before_graph()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph, stream=stream):
        capture_fn()

    torch.cuda.synchronize(device)

    return graph


@triton.jit
def uniform4(seed, offset):
    """Four open-interval (0, 1) float32 uniforms from Philox randint4x."""
    r0, r1, r2, r3 = tl.randint4x(seed, offset)
    inv = 2.3283064365386963e-10

    return (
        (r0.to(tl.uint32).to(tl.float32) + 0.5) * inv,
        (r1.to(tl.uint32).to(tl.float32) + 0.5) * inv,
        (r2.to(tl.uint32).to(tl.float32) + 0.5) * inv,
        (r3.to(tl.uint32).to(tl.float32) + 0.5) * inv
    )


# ---------------------------------------------------------------------------
# 1. Terminal/Truncated Observation Capture (Zero Host Sync)
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=("step",))
def _capture_done_obs_kernel(
    final_obs_ptr,
    done_ptr,
    trunc_ptr,
    done_obs_ptr,
    done_flat_idx_ptr,
    done_is_trunc_ptr,
    done_slot_ptr,
    done_count_ptr,
    step,
    agents,
    obs_dim,
    max_cap,
    final_stride,
    BLOCK_D: tl.constexpr
):
    actor = tl.program_id(0)
    if tl.load(done_ptr + actor) == 0:
        return

    slot = tl.atomic_add(done_count_ptr, 1)
    if slot >= max_cap:
        return

    flat = step * agents + actor
    tl.store(done_flat_idx_ptr + slot, flat)
    tl.store(done_is_trunc_ptr + slot, tl.load(trunc_ptr + actor))
    tl.store(done_slot_ptr + flat, slot)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < obs_dim
    vals = tl.load(final_obs_ptr + actor * final_stride + offs, mask=mask)

    tl.store(
        done_obs_ptr + slot * obs_dim + offs,
        vals.to(done_obs_ptr.dtype.element_ty),
        mask=mask
    )


def capture_done_obs(
    final_obs:     torch.Tensor,
    done:          torch.Tensor,
    truncated:     torch.Tensor,
    step:          int,
    done_obs:      torch.Tensor,
    done_flat_idx: torch.Tensor,
    done_is_trunc: torch.Tensor,
    done_slot:     torch.Tensor,
    done_count:    torch.Tensor
) -> None:
    """Append terminal/truncated observations without host-device sync."""
    agents, obs_dim = final_obs.shape

    _capture_done_obs_kernel[(agents,)](
        final_obs,
        done,
        truncated,
        done_obs,
        done_flat_idx,
        done_is_trunc,
        done_slot,
        done_count,
        step,
        agents,
        obs_dim,
        done_obs.shape[0],
        final_obs.stride(0),
        BLOCK_D=triton.next_power_of_2(obs_dim),
        num_warps=4
    )


# ---------------------------------------------------------------------------
# 2. Strided Scene Window Gather from Rollout Storage
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=("n_items",))
def _gather_rollout_windows_kernel(
    prefix_ptr,
    obs_ptr,
    last_scene_ptr,
    done_obs_ptr,
    done_slot_ptr,
    reset_counts_ptr,
    indices_ptr,
    out_ptr,
    n_items,
    steps,
    agents,
    prefix_len,
    stride,
    span,
    obs_step_stride,
    obs_actor_stride,
    done_obs_stride,
    WINDOW:  tl.constexpr,
    SCENE:   tl.constexpr,
    BLOCK_S: tl.constexpr
):
    row = tl.program_id(0)
    if row >= n_items:
        return

    flat = tl.load(indices_ptr + row).to(tl.int64)
    step = flat // agents
    actor = flat % agents

    end = step + prefix_len + 1
    first = end - span
    end_count = tl.load(reset_counts_ptr + (end - 1) * agents + actor)

    offs = tl.arange(0, BLOCK_S)
    mask = offs < SCENE
    nan_val = tl.full([BLOCK_S], float("nan"), tl.float32)

    for w in tl.static_range(WINDOW - 1):
        frame_step = first + w * stride
        crossed = tl.load(reset_counts_ptr + frame_step * agents + actor) != end_count

        if crossed:
            vals = nan_val
        elif frame_step < prefix_len:
            base = (frame_step * agents + actor) * SCENE
            vals = tl.load(prefix_ptr + base + offs, mask=mask).to(tl.float32)
        else:
            base = (frame_step - prefix_len) * obs_step_stride + actor * obs_actor_stride
            vals = tl.load(obs_ptr + base + offs, mask=mask).to(tl.float32)

        tl.store(out_ptr + (row * WINDOW + w) * SCENE + offs, vals, mask=mask)

    slot = tl.load(done_slot_ptr + flat)

    if slot >= 0:
        base = slot.to(tl.int64) * done_obs_stride
        succ = tl.load(done_obs_ptr + base + offs, mask=mask).to(tl.float32)
    elif step + 1 < steps:
        base = (step + 1) * obs_step_stride + actor * obs_actor_stride
        succ = tl.load(obs_ptr + base + offs, mask=mask).to(tl.float32)
    else:
        succ = tl.load(last_scene_ptr + actor * SCENE + offs, mask=mask).to(tl.float32)

    tl.store(out_ptr + (row * WINDOW + WINDOW - 1) * SCENE + offs, succ, mask=mask)


def gather_rollout_windows(
    prefix:       torch.Tensor,
    observations: torch.Tensor,
    last_scene:   torch.Tensor,
    done_obs:     torch.Tensor,
    done_slot:    torch.Tensor,
    reset_counts: torch.Tensor,
    stride:       int,
    window:       int,
    indices:      torch.Tensor,
    scene_size:   int
) -> torch.Tensor:
    """Gather strided scene windows directly from rollout storage."""
    n_items = len(indices)
    out = torch.empty(
        (n_items, window, scene_size),
        dtype=torch.float32,
        device=observations.device
    )

    if not n_items:
        return out

    steps, agents, _ = observations.shape

    _gather_rollout_windows_kernel[(n_items,)](
        prefix,
        observations,
        last_scene,
        done_obs,
        done_slot,
        reset_counts,
        indices,
        out,
        n_items,
        steps,
        agents,
        prefix.shape[0],
        stride,
        stride * (window - 1),
        observations.stride(0),
        observations.stride(1),
        done_obs.stride(0),
        WINDOW=window,
        SCENE=scene_size,
        BLOCK_S=triton.next_power_of_2(scene_size),
        num_warps=2
    )

    return out


# ---------------------------------------------------------------------------
# 3. Fused Gameplay Diagnostic Accumulator
# ---------------------------------------------------------------------------

@triton.jit
def _record_diagnostics_kernel(
    touches_ptr,
    next_obs_ptr,
    final_obs_ptr,
    score_delta_ptr,
    done_ptr,
    truncated_ptr,
    team_sign_ptr,
    touch_steps_ptr,
    window_ticks_ptr,
    window_touches_ptr,
    counts_ptr,
    n_sim,
    obs_stride,
    frameskip,
    no_touch_timeout_steps,
    z_index,
    ground_index,
    z_scale,
    N_CARS:        tl.constexpr,
    FIXED_WINDOWS: tl.constexpr,
    BLOCK_S:       tl.constexpr
):
    pid = tl.program_id(0)
    sims = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = sims < n_sim

    is_done = tl.load(done_ptr + sims, mask=mask_s, other=0) != 0
    is_trunc = tl.load(truncated_ptr + sims, mask=mask_s, other=0) != 0
    score_delta = tl.load(score_delta_ptr + sims, mask=mask_s, other=0)

    any_touch = tl.zeros([BLOCK_S], dtype=tl.int1)

    for c in tl.static_range(N_CARS):
        any_touch |= tl.load(touches_ptr + sims * N_CARS + c, mask=mask_s, other=0) != 0

    ts = tl.where(any_touch, 0, tl.load(touch_steps_ptr + sims, mask=mask_s, other=0) + 1)
    is_timeout = is_trunc & (ts >= no_touch_timeout_steps)
    tl.store(touch_steps_ptr + sims, tl.where(is_done, 0, ts), mask=mask_s)

    complete = tl.zeros([BLOCK_S], dtype=tl.int1)
    clear = tl.zeros([BLOCK_S], dtype=tl.int1)

    if FIXED_WINDOWS:
        wt = tl.load(window_ticks_ptr + sims, mask=mask_s, other=0) + frameskip
        complete = wt == _TOUCH_WINDOW_TICKS
        clear = complete | is_done
        tl.store(window_ticks_ptr + sims, tl.where(clear, 0, wt), mask=mask_s)

    n_goals = tl.zeros([BLOCK_S], dtype=tl.int32)
    n_touches = tl.zeros([BLOCK_S], dtype=tl.int32)
    n_aerial = tl.zeros([BLOCK_S], dtype=tl.int32)
    n_low = tl.zeros([BLOCK_S], dtype=tl.int32)
    n_high = tl.zeros([BLOCK_S], dtype=tl.int32)

    for c in tl.static_range(N_CARS):
        actor = sims * N_CARS + c
        sign_c = tl.load(team_sign_ptr + c)
        n_goals += ((score_delta * sign_c) > 0).to(tl.int32)

        if FIXED_WINDOWS:
            t_c = tl.load(touches_ptr + actor, mask=mask_s, other=0) != 0
            prev_wt = tl.load(window_touches_ptr + actor, mask=mask_s, other=0) != 0
            cur_wt = prev_wt | t_c
            contacted = cur_wt & complete

            tl.store(
                window_touches_ptr + actor,
                tl.where(clear, 0, cur_wt).to(tl.uint8),
                mask=mask_s
            )

            obs_off = actor.to(tl.int64) * obs_stride
            z_next = tl.load(next_obs_ptr + obs_off + z_index, mask=mask_s, other=0.0)
            z_fin = tl.load(final_obs_ptr + obs_off + z_index, mask=mask_s, other=0.0)
            car_z = tl.where(is_done, z_fin, z_next) * z_scale

            g_next = tl.load(next_obs_ptr + obs_off + ground_index, mask=mask_s, other=0.0)
            g_fin = tl.load(final_obs_ptr + obs_off + ground_index, mask=mask_s, other=0.0)
            on_ground = tl.where(is_done, g_fin, g_next) > 0.5

            aer_contact = contacted & (~on_ground) & (car_z > _AERIAL_MIN_Z)
            high = car_z > _CROSSBAR_HEIGHT

            n_touches += contacted.to(tl.int32)
            n_aerial += aer_contact.to(tl.int32)
            n_low += (aer_contact & (~high)).to(tl.int32)
            n_high += (aer_contact & high).to(tl.int32)

    tl.atomic_add(
        counts_ptr + _COUNT_STEPS,
        (tl.sum(mask_s.to(tl.int32), axis=0) * N_CARS).to(tl.float32)
    )
    tl.atomic_add(
        counts_ptr + _COUNT_GOALS,
        tl.sum(tl.where(mask_s, n_goals, 0), axis=0).to(tl.float32)
    )
    tl.atomic_add(
        counts_ptr + _COUNT_EPISODES,
        (tl.sum((mask_s & is_done).to(tl.int32), axis=0) * N_CARS).to(tl.float32)
    )
    tl.atomic_add(
        counts_ptr + _COUNT_TIMEOUTS,
        (tl.sum((mask_s & is_timeout).to(tl.int32), axis=0) * N_CARS).to(tl.float32)
    )

    if not FIXED_WINDOWS:
        return

    tl.atomic_add(
        counts_ptr + _COUNT_TOUCHES,
        tl.sum(tl.where(mask_s, n_touches, 0), axis=0).to(tl.float32)
    )
    tl.atomic_add(
        counts_ptr + _COUNT_AERIAL,
        tl.sum(tl.where(mask_s, n_aerial, 0), axis=0).to(tl.float32)
    )
    tl.atomic_add(
        counts_ptr + _COUNT_TOUCH_WINDOWS,
        (tl.sum((mask_s & complete).to(tl.int32), axis=0) * N_CARS).to(tl.float32)
    )
    tl.atomic_add(
        counts_ptr + _COUNT_LOW_AERIAL,
        tl.sum(tl.where(mask_s, n_low, 0), axis=0).to(tl.float32)
    )
    tl.atomic_add(
        counts_ptr + _COUNT_HIGH_AERIAL,
        tl.sum(tl.where(mask_s, n_high, 0), axis=0).to(tl.float32)
    )


def record_diagnostics_fused(
    touches:                torch.Tensor,
    next_observation:       torch.Tensor,
    final_observation:      torch.Tensor,
    score_delta:            torch.Tensor,
    done:                   torch.Tensor,
    truncated:              torch.Tensor,
    team_sign:              torch.Tensor,
    touch_steps:            torch.Tensor,
    window_ticks:           torch.Tensor,
    window_touches:         torch.Tensor,
    counts_vec:             torch.Tensor,
    frameskip:              int,
    no_touch_timeout_steps: int,
    z_index:                int,
    ground_index:           int,
    z_scale:                float,
    fixed_windows:          bool
) -> None:
    """Single-kernel gameplay diagnostic accumulator on CUDA."""
    n_sim, n_cars = touches.shape
    block_s = 256

    _record_diagnostics_kernel[(triton.cdiv(n_sim, block_s),)](
        touches,
        next_observation,
        final_observation,
        score_delta,
        done,
        truncated,
        team_sign.reshape(-1),
        touch_steps,
        window_ticks,
        window_touches.view(torch.uint8),
        counts_vec,
        n_sim,
        next_observation.stride(0),
        frameskip,
        no_touch_timeout_steps,
        z_index,
        ground_index,
        z_scale,
        N_CARS=n_cars,
        FIXED_WINDOWS=fixed_windows,
        BLOCK_S=block_s,
        num_warps=4
    )
