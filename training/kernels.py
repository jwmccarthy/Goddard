from __future__ import annotations

from collections.abc import Callable

import torch
import triton
from triton import language as tl


def mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mm(a, b, out_dtype=torch.float32)


def require_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"non-finite {name}")


def prepare_optimizer(optimizer: torch.optim.Adam) -> torch.Tensor:
    group, = optimizer.param_groups
    device = group["params"][0].device
    group["capturable"] = True
    group["lr"] = torch.as_tensor(group["lr"], device=device)

    for parameter in group["params"]:
        parameter.grad = torch.zeros_like(parameter)

    return torch.zeros((), device=device)


def adam_step(
    optimizer: torch.optim.Adam,
    found_inf: torch.Tensor,
    loss:      torch.Tensor,
    *norms:    torch.Tensor
) -> None:
    # Latch the first failure so subsequent graph replays also skip Adam.
    check = torch.stack((loss, *norms))
    found_inf.logical_or_(~torch.isfinite(check).all())
    optimizer.found_inf = found_inf

    try:
        optimizer.step()
    finally:
        del optimizer.found_inf


def capture_cuda_graph(
    device:    torch.device,
    run:       Callable[[], None],
    found_inf: torch.Tensor | None = None
) -> torch.cuda.CUDAGraph:
    # Warm up kernels and allocate Adam state without taking a training step.
    if found_inf is not None:
        found_inf.fill_(1)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        run()
        run()

        if found_inf is not None:
            found_inf.zero_()

    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph, stream=stream):
        run()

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


@triton.jit(do_not_specialize=("step",))
def capture_done_obs(
    final_obs_ptr, done_ptr, trunc_ptr,
    done_obs_ptr, done_flat_idx_ptr, done_is_trunc_ptr, done_slot_ptr, done_count_ptr,
    step, agents, obs_dim, max_cap, final_stride,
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
    tl.store(done_obs_ptr + slot * obs_dim + offs, vals, mask=mask)


@triton.jit
def gather_rollout_windows(
    prefix_ptr, obs_ptr, last_scene_ptr, done_obs_ptr, done_slot_ptr,
    reset_counts_ptr, indices_ptr, out_ptr,
    steps, agents, width, prefix_len, stride,
    WINDOW:  tl.constexpr,
    SCENE:   tl.constexpr,
    BLOCK_S: tl.constexpr
):
    row = tl.program_id(0)
    flat = tl.load(indices_ptr + row).to(tl.int64)
    prefix = prefix_len * agents
    end_count = tl.load(reset_counts_ptr + prefix + flat)

    offs = tl.arange(0, BLOCK_S)
    mask = offs < SCENE
    dest = out_ptr + row * WINDOW * SCENE + offs

    # The prefix holds exactly the history preceding the first transition.
    for w in tl.static_range(WINDOW - 1):
        frame = flat + w * stride * agents

        if tl.load(reset_counts_ptr + frame) != end_count:
            vals = tl.full([BLOCK_S], float("nan"), tl.float32)
        elif frame < prefix:
            vals = tl.load(prefix_ptr + frame * SCENE + offs, mask=mask)
        else:
            vals = tl.load(obs_ptr + (frame - prefix) * width + offs, mask=mask)

        tl.store(dest + w * SCENE, vals, mask=mask)

    slot = tl.load(done_slot_ptr + flat)

    if slot >= 0:
        successor = done_obs_ptr + slot * width
    elif flat + agents < steps * agents:
        successor = obs_ptr + (flat + agents) * width
    else:
        successor = last_scene_ptr + flat % agents * SCENE

    vals = tl.load(successor + offs, mask=mask)
    tl.store(dest + (WINDOW - 1) * SCENE, vals, mask=mask)
