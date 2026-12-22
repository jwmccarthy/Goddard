from __future__ import annotations

from argparse import Namespace
from typing import NamedTuple

import torch
import triton
from torch import nn
from triton import language as tl

from training.discriminator import Discriminator, SceneDiscriminator
from training.kernels import (
    adam_step,
    capture_cuda_graph,
    mm_f32,
    prepare_optimizer,
    uniform4,
)

ENC_AUTOTUNE_CONFIGS = [
    triton.Config({"BM": 64}, num_stages=2, num_warps=4),
    triton.Config({"BM": 128}, num_stages=2, num_warps=4),
    triton.Config({"BM": 128}, num_stages=2, num_warps=8),
]

XYZ = tl.constexpr((0, 1, 2))
CAR_FIELDS = tl.constexpr((0, 1, 2, 9, 10, 11, 12, 13, 14, 15, 22, 23, 24))


@triton.jit
def _box_muller_4(seed, offset):
    u0, u1, u2, u3 = uniform4(seed, offset)
    rad0 = tl.sqrt(-2.0 * tl.log(u0))
    ang0 = 6.283185307179586 * u1
    rad1 = tl.sqrt(-2.0 * tl.log(u2))
    ang1 = 6.283185307179586 * u3

    return (
        rad0 * tl.cos(ang0),
        rad0 * tl.sin(ang0),
        rad1 * tl.cos(ang1),
        rad1 * tl.sin(ang1)
    )


@triton.jit
def _rodrigues_pair(fx, fy, fz, ux, uy, uz, ax, ay, az, angle):
    nrm = tl.sqrt(ax * ax + ay * ay + az * az)
    inv = tl.where(nrm > 1e-12, 1.0 / nrm, 0.0)
    kx, ky, kz = ax * inv, ay * inv, az * inv

    c = tl.cos(angle)
    s = tl.sin(angle)
    omc = 1.0 - c

    df = kx * fx + ky * fy + kz * fz
    rfx = fx * c + (ky * fz - kz * fy) * s + kx * df * omc
    rfy = fy * c + (kz * fx - kx * fz) * s + ky * df * omc
    rfz = fz * c + (kx * fy - ky * fx) * s + kz * df * omc

    du = kx * ux + ky * uy + kz * uz
    rux = ux * c + (ky * uz - kz * uy) * s + kx * du * omc
    ruy = uy * c + (kz * ux - kx * uz) * s + ky * du * omc
    ruz = uz * c + (kx * uy - ky * ux) * s + kz * du * omc

    return rfx, rfy, rfz, rux, ruy, ruz


@triton.jit
def _load_vec3(ptr, base, mask):
    return (
        tl.load(ptr + base + 0, mask=mask, other=0.0).to(tl.float32),
        tl.load(ptr + base + 1, mask=mask, other=0.0).to(tl.float32),
        tl.load(ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
    )


@triton.jit
def _reference(fields: tl.constexpr, BLOCK: tl.constexpr):
    values = ()

    for _ in tl.static_range(len(fields)):
        values += (tl.zeros([BLOCK], tl.float32),)

    return tl.zeros([BLOCK], tl.int1), values


@triton.jit
def _store_relative(ptr, mask, available, reference, values, fields: tl.constexpr):
    seen, origin = reference
    first = available & ~seen
    updated = ()

    # Keep the first visible frame absolute, then measure from it.
    for i in tl.static_range(len(values)):
        delta = tl.where(first, values[i], values[i] - origin[i])
        tl.store(ptr + fields[i], tl.where(available, delta, 0.0), mask=mask)
        updated += (tl.where(first, values[i], origin[i]),)

    return seen | available, updated


@triton.jit
def _encode_car(
    src, dest, mask, live, ball, reference, mirror,
    seed, rng, motion_scale, angular_scale, boost_scale,
    SIGN: tl.constexpr, NOISE: tl.constexpr
):
    x, y, z = _load_vec3(src, 0, mask)
    fx, fy, fz = _load_vec3(src, 9, mask)
    ux, uy, uz = _load_vec3(src, 12, mask)
    boost = tl.load(src + 15, mask=mask, other=0.0).to(tl.float32)
    demo = live & (tl.load(src + 17, mask=mask, other=0.0) > 0.5)
    available = live & ~demo

    if NOISE:
        dx, dy, dz, _ = _box_muller_4(seed, rng)
        _, _, ax, ay = _box_muller_4(seed, rng + 1)
        az, angle, db, _ = _box_muller_4(seed, rng + 2)
        x += dx * motion_scale
        y += dy * motion_scale
        z += dz * motion_scale
        fx, fy, fz, ux, uy, uz = _rodrigues_pair(
            fx, fy, fz, ux, uy, uz, ax, ay, az, angle * angular_scale
        )
        boost += db * boost_scale

    x *= mirror
    bx, by, bz = ball
    values = (
        x, y, z, fx * mirror, fy, fz, ux * mirror, uy, uz, boost,
        bx - x, by - y, bz - z
    )
    reference = _store_relative(dest, mask, available, reference, values, CAR_FIELDS)
    tl.store(dest + 17, demo.to(tl.float32), mask=mask)
    tl.store(dest + 21, SIGN, mask=mask)

    return (x, y, z), available, reference


@triton.jit(do_not_specialize=("N", "seed"))
def _scene_kernel(
    in_ptr, out_pad_ptr, out_ball_ptr, out_cars_ptr,
    N, W, in_row_stride, in_frame_stride,
    seed, motion_scale, angular_scale, boost_scale,
    DO_MIRROR:  tl.constexpr,
    DO_NOISE:   tl.constexpr,
    EXPERT:     tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK_N:    tl.constexpr
):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = rows < N
    out_rows = 2 * rows + EXPERT if INTERLEAVE else rows

    if DO_MIRROR:
        mirror = tl.where((tl.randint(seed, rows) & 1) != 0, -1.0, 1.0)
    else:
        mirror = 1.0

    ball_ref = _reference(XYZ, BLOCK_N)
    ego_ref = _reference(CAR_FIELDS, BLOCK_N)
    other_ref = _reference(CAR_FIELDS, BLOCK_N)
    offset_ref = _reference(XYZ, BLOCK_N)

    for f in range(W):
        src = in_ptr + rows.to(tl.int64) * in_row_stride + f * in_frame_stride
        frame = out_rows.to(tl.int64) * W + f
        cars = out_cars_ptr + frame * 56
        rng = (rows * W + f) * 8
        bx, by, bz = _load_vec3(src, 0, mask)
        is_pad = bx != bx

        if EXPERT:
            # Match the history available to the adjacent policy window.
            is_pad |= tl.load(out_pad_ptr + 2 * rows * W + f, mask=mask, other=0)

        tl.store(out_pad_ptr + frame, is_pad, mask=mask)
        live = ~is_pad

        if DO_NOISE:
            dx, dy, dz, _ = _box_muller_4(seed, rng)
            bx += dx * motion_scale
            by += dy * motion_scale
            bz += dz * motion_scale

        ball = (bx * mirror, by, bz)
        ball_ref = _store_relative(
            out_ball_ptr + frame * 9, mask, live, ball_ref, ball, XYZ
        )
        ego, ego_live, ego_ref = _encode_car(
            src + 9, cars, mask, live, ball, ego_ref, mirror,
            seed, rng + 2, motion_scale, angular_scale, boost_scale, 1, DO_NOISE
        )
        other, other_live, other_ref = _encode_car(
            src + 30, cars + 28, mask, live, ball, other_ref, mirror,
            seed, rng + 5, motion_scale, angular_scale, boost_scale, -1, DO_NOISE
        )

        offset = (other[0] - ego[0], other[1] - ego[1], other[2] - ego[2])
        offset_ref = _store_relative(
            cars + 28 + 25, mask, ego_live & other_live, offset_ref, offset, XYZ
        )


@triton.jit
def _encode_mlp(x_ptr, weights, rm, mask, WIDTH: tl.constexpr, STRIDE: tl.constexpr):
    w0_ptr, b0_ptr, w1_ptr, b1_ptr = weights
    rk = tl.arange(0, 16 if WIDTH == 9 else 32)
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)
    valid = rk < WIDTH

    # The ego-ball head omits the team sign before the three ball offsets.
    col = tl.where(rk < 21, rk, rk + 1) if WIDTH == 24 else rk
    x = tl.load(
        x_ptr + rm[:, None] * STRIDE + col[None, :],
        mask=mask[:, None] & valid[None, :], other=0.0
    )
    w0 = tl.load(
        w0_ptr + rh[None, :] * WIDTH + rk[:, None],
        mask=valid[:, None], other=0.0
    )
    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    h1 = tl.maximum(tl.dot(x, w0) + b0[None, :], 0.0)
    w1 = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2 = tl.maximum(tl.dot(h1.to(tl.bfloat16), w1) + b1[None, :], 0.0)

    return h1, h2


@triton.autotune(configs=ENC_AUTOTUNE_CONFIGS, key=["HEAD"])
@triton.jit
def _project_kernel(
    ball_ptr, cars_ptr, pad_ptr, ball_weights, car_weights,
    wp_ptr, bp_ptr, out_ptr, M, HEAD: tl.constexpr, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask = rm < M
    ro = tl.arange(0, 64)
    wp = wp_ptr + ro[None, :] * ((HEAD + 1) * 64) + ro[:, None]
    bias = tl.load(bp_ptr + ro).to(tl.float32)

    if HEAD == 0:
        _, ego = _encode_mlp(cars_ptr, car_weights, rm, mask, 21, 56)
        proj = tl.dot(ego.to(tl.bfloat16), tl.load(wp)) + bias[None, :]
    else:
        _, ball = _encode_mlp(ball_ptr, ball_weights, rm, mask, 9, 9)
        proj = tl.dot(ball.to(tl.bfloat16), tl.load(wp)) + bias[None, :]

        for car in tl.static_range(HEAD):
            _, encoded = _encode_mlp(
                cars_ptr + car * 28, car_weights, rm, mask,
                24 if HEAD == 1 else 28, 56
            )
            weights = tl.load(wp + (car + 1) * 64)
            proj = tl.dot(encoded.to(tl.bfloat16), weights, proj)

    padded = tl.load(pad_ptr + rm, mask=mask, other=0).to(tl.int1)
    proj = tl.where(padded[:, None], 0.0, proj)
    tl.store(
        out_ptr + rm[:, None] * 65 + ro[None, :],
        proj.to(tl.bfloat16), mask=mask[:, None]
    )
    tl.store(out_ptr + rm * 65 + 64, (~padded).to(tl.bfloat16), mask=mask)


@triton.jit
def _window_forward(
    x_ptr, w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    rm, mask_m, IN_DIM: tl.constexpr, BM: tl.constexpr
):
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)
    acc = tl.zeros((BM, 128), dtype=tl.float32)

    for k0 in tl.static_range(0, IN_DIM, 64):
        rk = k0 + tl.arange(0, 64)
        mk = rk < IN_DIM
        x = tl.load(
            x_ptr + rm[:, None] * IN_DIM + rk[None, :],
            mask=mask_m[:, None] & mk[None, :],
            other=0.0
        )
        w0 = tl.load(
            w0_ptr + rh[None, :] * IN_DIM + rk[:, None], mask=mk[:, None], other=0.0
        )
        acc = tl.dot(x, w0, acc)

    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    h1 = tl.maximum(acc + b0[None, :], 0.0)

    w1 = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2 = tl.maximum(tl.dot(h1.to(tl.bfloat16), w1) + b1[None, :], 0.0)

    w2 = tl.load(w2_ptr + ro).to(tl.float32)
    b2 = tl.load(b2_ptr).to(tl.float32)
    out = tl.sum(h2 * w2[None, :], axis=1) + b2

    return h1, h2, w2, out


@triton.autotune(configs=ENC_AUTOTUNE_CONFIGS, key=["IN_DIM"])
@triton.jit
def _fused_pairhead_fwd_kernel(
    x_ptr, w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    out_ptr, head_idx, N, IN_DIM: tl.constexpr, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask = rm < N
    _, _, _, out = _window_forward(
        x_ptr, w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
        rm, mask, IN_DIM, BM
    )
    tl.store(out_ptr + rm * 3 + head_idx, out, mask=mask)


@triton.jit
def _mlp_grad(
    h1, h2, grad, w1_ptr, dh1_ptr, dh2_ptr, db1_ptr, db0_ptr, rows, mask
):
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)
    dh2 = tl.where(h2 > 0.0, grad, 0.0)
    tl.store(dh2_ptr + rows[:, None] * 64 + ro[None, :], dh2, mask=mask[:, None])
    tl.atomic_add(db1_ptr + ro, tl.sum(dh2, axis=0))

    w1 = tl.load(w1_ptr + ro[:, None] * 128 + rh[None, :])
    dh1 = tl.where(h1 > 0.0, tl.dot(dh2.to(tl.bfloat16), w1), 0.0)
    tl.store(dh1_ptr + rows[:, None] * 128 + rh[None, :], dh1, mask=mask[:, None])
    tl.atomic_add(db0_ptr + rh, tl.sum(dh1, axis=0))

    return dh1.to(tl.bfloat16)


@triton.autotune(
    configs=ENC_AUTOTUNE_CONFIGS,
    key=["IN_DIM"],
    reset_to_zero=[
        "loss_ptr", "dw2_ptr", "db2_ptr", "db1_ptr", "db0_ptr", "dbproj_ptr"
    ]
)
@triton.jit
def _pairhead_fwd_dgrad_kernel(
    x_ptr, pad_ptr,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    h1_ptr, dh1_ptr, dh2_ptr, dproj_ptr,
    loss_ptr, dw2_ptr, db2_ptr, db1_ptr, db0_ptr, dbproj_ptr,
    N, start, count_ptr,
    W_LEN: tl.constexpr, IN_DIM: tl.constexpr,
    BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < N
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)

    h1_f, h2_f, w2, logit = _window_forward(
        x_ptr, w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
        rm, mask_m, IN_DIM, BM
    )
    tl.store(h1_ptr + rm[:, None] * 128 + rh[None, :], h1_f, mask=mask_m[:, None])

    valid = mask_m & (start + rm < tl.load(count_ptr))
    lbl = (rm % 2).to(tl.float32)
    abs_l = tl.abs(logit)
    row_loss = (
        tl.maximum(logit, 0.0) - logit * lbl + tl.log(1.0 + tl.exp(-abs_l))
    ) * 2.0
    d_logit = (tl.sigmoid(logit) - lbl) * 2.0

    row_loss = tl.where(valid, row_loss, 0.0)
    d_logit = tl.where(valid, d_logit, 0.0)
    tl.atomic_add(loss_ptr, tl.sum(row_loss, axis=0))
    tl.atomic_add(db2_ptr, tl.sum(d_logit, axis=0))
    tl.atomic_add(dw2_ptr + ro, tl.sum(d_logit[:, None] * h2_f, axis=0))

    dh1 = _mlp_grad(
        h1_f, h2_f, d_logit[:, None] * w2[None, :],
        w1_ptr, dh1_ptr, dh2_ptr, db1_ptr, db0_ptr, rm, mask_m
    )

    for f in tl.static_range(W_LEN):
        col_off = f * 65 + ro
        w0_f = tl.load(w0_ptr + rh[:, None] * IN_DIM + col_off[None, :])
        dp = tl.dot(dh1, w0_f)
        is_pad = tl.load(pad_ptr + rm * W_LEN + f, mask=mask_m, other=0).to(tl.int1)
        dp = tl.where(mask_m[:, None] & (~is_pad[:, None]), dp, 0.0)
        tl.atomic_add(dbproj_ptr + ro, tl.sum(dp, axis=0))
        out_m = rm * W_LEN + f
        tl.store(
            dproj_ptr + out_m[:, None] * 64 + ro[None, :],
            dp.to(tl.bfloat16),
            mask=mask_m[:, None]
        )


@triton.autotune(
    configs=ENC_AUTOTUNE_CONFIGS,
    key=["K_IN", "SRC_STRIDE"],
    reset_to_zero=["db1_ptr", "db0_ptr"]
)
@triton.jit
def _enc_bwd_recomp_kernel(
    x_ptr, dproj_ptr,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, wp_ptr,
    h1_ptr, h2_ptr, dh1_ptr, dh2_ptr, db1_ptr, db0_ptr, M,
    K_IN: tl.constexpr, SRC_STRIDE: tl.constexpr, WP_STRIDE: tl.constexpr,
    BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)
    weights = (w0_ptr, b0_ptr, w1_ptr, b1_ptr)
    h1_f, h2_f = _encode_mlp(x_ptr, weights, rm, mask_m, K_IN, SRC_STRIDE)
    tl.store(h1_ptr + rm[:, None] * 128 + rh[None, :], h1_f, mask=mask_m[:, None])
    tl.store(h2_ptr + rm[:, None] * 64 + ro[None, :], h2_f, mask=mask_m[:, None])

    dp = tl.load(
        dproj_ptr + rm[:, None] * 64 + ro[None, :], mask=mask_m[:, None], other=0.0
    )
    wp_s = tl.load(wp_ptr + ro[:, None] * WP_STRIDE + ro[None, :])
    _mlp_grad(
        h1_f, h2_f, tl.dot(dp, wp_s),
        w1_ptr, dh1_ptr, dh2_ptr, db1_ptr, db0_ptr, rm, mask_m
    )


def bf16(module: nn.Module) -> tuple[torch.Tensor, ...]:
    return tuple(p.detach().bfloat16() for p in module.parameters())


class HeadWeights(NamedTuple):
    ball:       tuple[torch.Tensor, ...]
    car:        tuple[torch.Tensor, ...]
    projection: tuple[torch.Tensor, ...]
    output:     tuple[torch.Tensor, ...]


def pack_weights(model: Discriminator) -> list[HeadWeights]:
    return [
        HeadWeights(
            bf16(head.ball_encoder) if index else (),
            bf16(head.car_encoder),
            bf16(head.head.projection),
            bf16(head.head.mlp) + bf16(head.head.output)
        )
        for index, head in enumerate(model.heads)
    ]


class DiscriminatorEngine:

    def __init__(
        self,
        args:      Namespace,
        model:     Discriminator,
        optimizer: torch.optim.Adam
    ) -> None:
        self.args = args
        self.model = model
        self.optimizer = optimizer
        self.device = device = next(model.parameters()).device
        self.found_inf = prepare_optimizer(optimizer)
        self.seed = int(torch.randint(1, 2**31 - 1, ()).item())
        self.graph = None

        self.window = window = model.window_length
        self.rows = 2 * min(args.discriminator_batch_size, args.rollout * args.n_sim * 2)
        self.chunk = min(args.discriminator_update_microbatch_size, self.rows)
        inference = args.discriminator_inference_microbatch_size
        rows = max(self.rows, inference)
        frames = self.chunk * window

        self.count = torch.empty((), dtype=torch.int32, device=device)
        self.padding = torch.zeros((rows, window), dtype=torch.bool, device=device)
        self.ball = torch.zeros((rows, window, 9), dtype=torch.bfloat16, device=device)
        self.cars = self.ball.new_zeros(rows, window, 2, 28)
        self.projection = self.ball.new_empty(max(self.chunk, inference), window * 65)
        self.logits = torch.empty((inference, 3), device=device)
        self.loss = torch.zeros((), device=device)

        self.dproj = self.ball.new_empty(frames, 64)
        self.h1 = self.ball.new_empty(frames, 128)
        self.h2 = self.ball.new_empty(frames, 64)
        self.dh1 = torch.empty_like(self.h1)
        self.dh2 = torch.empty_like(self.h2)

    def _encode(
        self,
        frames:   torch.Tensor,
        *,
        training: bool = False,
        expert:   bool = False
    ) -> None:
        self.seed = (self.seed * 1664525 + 1013904223) & 0x7FFFFFFF
        motion = self.args.discriminator_motion_noise_scale
        angular = self.args.discriminator_angular_noise_scale
        boost = self.args.discriminator_boost_noise_scale

        _scene_kernel[(triton.cdiv(len(frames), 128),)](
            frames, self.padding, self.ball, self.cars,
            len(frames), self.window, frames.stride(0), frames.stride(1),
            self.seed, motion, angular, boost,
            DO_MIRROR=training and self.args.discriminator_mirror,
            DO_NOISE=bool(motion or angular or boost),
            EXPERT=expert, INTERLEAVE=training,
            BLOCK_N=128, num_warps=4
        )

    def _project(
        self,
        index:   int,
        weights: HeadWeights,
        batch:   slice
    ) -> torch.Tensor:
        padding = self.padding[batch]
        frames = padding.numel()
        output = self.projection[:len(padding)]

        _project_kernel[lambda meta: (triton.cdiv(frames, meta["BM"]),)](
            self.ball[batch], self.cars[batch], padding, weights.ball, weights.car,
            *weights.projection, output, frames, HEAD=index
        )

        return output

    def _backward_encoder(
        self,
        encoder:    nn.Sequential,
        weights:    tuple[torch.Tensor, ...],
        inputs:     torch.Tensor,
        projection: torch.Tensor,
        grad:       torch.Tensor,
        offset:     int
    ) -> None:
        n = len(inputs)
        width = encoder[0].in_features
        columns = slice(offset, offset + 64)
        h1, h2 = self.h1[:n], self.h2[:n]
        dh1, dh2 = self.dh1[:n], self.dh2[:n]

        _enc_bwd_recomp_kernel[lambda meta: (triton.cdiv(n, meta["BM"]),)](
            inputs, self.dproj, *weights, projection[:, columns],
            h1, h2, dh1, dh2, encoder[2].bias.grad, encoder[0].bias.grad, n,
            K_IN=width, SRC_STRIDE=inputs.stride(0),
            WP_STRIDE=projection.stride(0)
        )

        grad[:, columns].add_(mm_f32(self.dproj[:n].t(), h2))
        encoder[2].weight.grad.add_(mm_f32(dh2.t(), h1))
        first = encoder[0].weight.grad

        if width == 24:
            first[:, :21].add_(mm_f32(dh1.t(), inputs[:, :21]))
            first[:, 21:].add_(mm_f32(dh1.t(), inputs[:, 22:25]))
            return

        first.add_(mm_f32(dh1.t(), inputs[:, :width]))

    def _backward_head(
        self,
        index:   int,
        weights: HeadWeights,
        batch:   slice
    ) -> None:
        model: SceneDiscriminator = self.model.heads[index]
        head = model.head
        proj = self._project(index, weights, batch)
        n = len(proj)

        _pairhead_fwd_dgrad_kernel[lambda meta: (triton.cdiv(n, meta["BM"]),)](
            proj, self.padding[batch], *weights.output,
            self.h1, self.dh1, self.dh2, self.dproj,
            self.loss, head.output.weight.grad.view(-1), head.output.bias.grad,
            head.mlp[2].bias.grad, head.mlp[0].bias.grad, head.projection.bias.grad,
            n, batch.start, self.count, W_LEN=self.window, IN_DIM=self.window * 65
        )

        head.mlp[2].weight.grad.add_(mm_f32(self.dh2[:n].t(), self.h1[:n]))
        head.mlp[0].weight.grad.add_(mm_f32(self.dh1[:n].t(), proj))
        projection = weights.projection[0]
        grad = head.projection.weight.grad
        cars = self.cars[batch].view(-1, 2, 28)

        if index:
            self._backward_encoder(
                model.ball_encoder, weights.ball, self.ball[batch].view(-1, 9),
                projection, grad, 0
            )

        self._backward_encoder(
            model.car_encoder, weights.car, cars[:, 0], projection, grad,
            64 if index else 0
        )

        if index == 2:
            self._backward_encoder(
                model.car_encoder, weights.car, cars[:, 1], projection, grad, 128
            )

    def _train(self) -> None:
        grads = [p.grad for p in self.model.parameters()]
        torch._foreach_zero_(grads)
        self.loss.zero_()
        weights = pack_weights(self.model)

        for start in range(0, self.rows, self.chunk):
            batch = slice(start, min(start + self.chunk, self.rows))

            for index, head in enumerate(weights):
                self._backward_head(index, head, batch)

        scale = 1 / (len(weights) * self.count)
        self.loss.mul_(scale)
        torch._foreach_mul_(grads, scale)
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_gradient_norm)
        adam_step(self.optimizer, self.found_inf, self.loss, norm)

    @torch.no_grad()
    def step(self, generated: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
        # Mask the final batch's unused rows inside the same captured update.
        self.count.fill_(2 * len(generated))
        self._encode(generated, training=True)
        self._encode(expert, training=True, expert=True)

        if self.graph is None:
            self.graph = capture_cuda_graph(self.device, self._train, self.found_inf)

        self.graph.replay()

        return self.loss

    @torch.no_grad()
    def score(self, frames: torch.Tensor, weights: list[HeadWeights]) -> torch.Tensor:
        self._encode(frames)
        n = len(frames)

        for index, head in enumerate(weights):
            proj = self._project(index, head, slice(0, n))
            _fused_pairhead_fwd_kernel[lambda meta: (triton.cdiv(n, meta["BM"]),)](
                proj, *head.output, self.logits, index, n,
                IN_DIM=self.window * 65
            )

        return self.logits[:n]
