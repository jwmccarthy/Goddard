"""Fused Triton SceneEncoder and SRAM-fused Discriminator kernels for 1v1 nested GAIfO."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

import torch
import triton
from torch import nn
from triton import language as tl

from replays.layout import (
    BALL_VELOCITY_SCALE,
    CAR_VELOCITY_SCALE,
    POSITION_SCALE,
)
from training.discriminator import Discriminator, polyak_update
from training.imitation import score_imitation_rewards
from training.kernels import (
    capture_cuda_graph,
    mm_f32,
    prepare_capturable_optimizer,
    uniform4,
)

if TYPE_CHECKING:
    from replays.dataset import ExpertDataset
    from training.imitation import TransitionPairs
    from training.rollout import Rollout


ENC_AUTOTUNE_CONFIGS = [
    triton.Config({"BM": 64}, num_stages=2, num_warps=4),
    triton.Config({"BM": 128}, num_stages=2, num_warps=4),
    triton.Config({"BM": 128}, num_stages=2, num_warps=8),
]


def supports_fast_discriminator(
    discriminator: nn.Module,
    args:          Namespace
) -> bool:
    if not isinstance(discriminator, Discriminator) or not args.bf16:
        return False

    first = next(discriminator.parameters(), None)
    if first is None or not first.is_cuda:
        return False

    features = discriminator.features
    scopes = tuple(head.scope for head in discriminator.heads)

    return (
        features.n_cars == 2
        and not features.car_angular_velocity
        and not features.round_boost
        and scopes == ("ego", "ego-ball", "global")
        and args.discriminator_hidden_size == 128
        and args.discriminator_embedding_size == 64
        and args.discriminator_layers == 1
    )


# ---------------------------------------------------------------------------
# 1. Streaming Triton SceneEncoder (noise + mirror + integrate + relative)
# ---------------------------------------------------------------------------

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
def _store_vec3_bf16(ptr, base, x, y, z, mask):
    tl.store(ptr + base + 0, x.to(tl.bfloat16), mask=mask)
    tl.store(ptr + base + 1, y.to(tl.bfloat16), mask=mask)
    tl.store(ptr + base + 2, z.to(tl.bfloat16), mask=mask)


@triton.jit
def _rel_step(val, avail, has_ref, ref):
    first = avail & (~has_ref)
    new_ref = tl.where(first, val, ref)
    out = tl.where(first, val, tl.where(avail, val - ref, 0.0))
    return out, new_ref


@triton.jit
def _rel_vec3(x, y, z, avail, has_ref, rx, ry, rz):
    ox, rx = _rel_step(x, avail, has_ref, rx)
    oy, ry = _rel_step(y, avail, has_ref, ry)
    oz, rz = _rel_step(z, avail, has_ref, rz)
    return ox, oy, oz, rx, ry, rz


@triton.jit
def _integrate_vec3(
    x, y, z, vx, vy, vz,
    px, py, pz, pvx, pvy, pvz,
    pavail, avail, sx, sy, sz
):
    link = pavail & avail
    x = tl.where(link, px + (pvx + vx) * sx, x)
    y = tl.where(link, py + (pvy + vy) * sy, y)
    z = tl.where(link, pz + (pvz + vz) * sz, z)
    return x, y, z, x, y, z, vx, vy, vz, avail


@triton.jit
def _load_car_fields(in_ptr, base, live, rmask):
    x, y, z = _load_vec3(in_ptr, base + 0, rmask)
    vx, vy, vz = _load_vec3(in_ptr, base + 3, rmask)
    fx, fy, fz = _load_vec3(in_ptr, base + 9, rmask)
    ux, uy, uz = _load_vec3(in_ptr, base + 12, rmask)
    bst = tl.load(in_ptr + base + 15, mask=rmask, other=0.0).to(tl.float32)
    demo = live & (
        tl.load(in_ptr + base + 17, mask=rmask, other=0.0).to(tl.float32) > 0.5
    )
    return x, y, z, vx, vy, vz, fx, fy, fz, ux, uy, uz, bst, demo


@triton.jit
def _noise_car_fields(
    x, y, z, vx, vy, vz, fx, fy, fz, ux, uy, uz, bst,
    avail, seed, rng_base, motion_scale, angular_scale, boost_scale
):
    n0, n1, n2, n3 = _box_muller_4(seed, rng_base + 0)
    n4, n5, n6, n7 = _box_muller_4(seed, rng_base + 1)
    n8, n9, n10, _ = _box_muller_4(seed, rng_base + 2)
    x += n0 * motion_scale
    y += n1 * motion_scale
    z += n2 * motion_scale
    vx += n3 * motion_scale
    vy += n4 * motion_scale
    vz += n5 * motion_scale
    fx, fy, fz, ux, uy, uz = _rodrigues_pair(
        fx, fy, fz, ux, uy, uz, n6, n7, n8, n9 * angular_scale
    )
    bst = tl.where(avail, bst + n10 * boost_scale, bst)
    return x, y, z, vx, vy, vz, fx, fy, fz, ux, uy, uz, bst


@triton.jit
def _mask_car_fields(
    x, y, z, vx, vy, vz, fx, fy, fz, ux, uy, uz, bst,
    avail, DO_BOOST: tl.constexpr
):
    return (
        tl.where(avail, x, 0.0),
        tl.where(avail, y, 0.0),
        tl.where(avail, z, 0.0),
        tl.where(avail, vx, 0.0),
        tl.where(avail, vy, 0.0),
        tl.where(avail, vz, 0.0),
        tl.where(avail, fx, 0.0),
        tl.where(avail, fy, 0.0),
        tl.where(avail, fz, 0.0),
        tl.where(avail, ux, 0.0),
        tl.where(avail, uy, 0.0),
        tl.where(avail, uz, 0.0),
        tl.where(avail & DO_BOOST, bst, 0.0)
    )


@triton.jit
def _store_car_features(
    out_ptr, base,
    ox, oy, oz, ovx, ovy, ovz, ofx, ofy, ofz, oux, ouy, ouz,
    obst, demo, team_sign,
    obrx, obry, obrz, otx, oty, otz,
    zeros, rmask
):
    _store_vec3_bf16(out_ptr, base + 0, ox, oy, oz, rmask)
    _store_vec3_bf16(out_ptr, base + 3, ovx, ovy, ovz, rmask)
    _store_vec3_bf16(out_ptr, base + 6, zeros, zeros, zeros, rmask)
    _store_vec3_bf16(out_ptr, base + 9, ofx, ofy, ofz, rmask)
    _store_vec3_bf16(out_ptr, base + 12, oux, ouy, ouz, rmask)
    tl.store(out_ptr + base + 15, obst.to(tl.bfloat16), mask=rmask)
    tl.store(out_ptr + base + 16, zeros.to(tl.bfloat16), mask=rmask)
    tl.store(
        out_ptr + base + 17, demo.to(tl.float32).to(tl.bfloat16), mask=rmask
    )
    _store_vec3_bf16(out_ptr, base + 18, zeros, zeros, zeros, rmask)
    tl.store(out_ptr + base + 21, team_sign.to(tl.bfloat16), mask=rmask)
    _store_vec3_bf16(out_ptr, base + 22, obrx, obry, obrz, rmask)
    _store_vec3_bf16(out_ptr, base + 25, otx, oty, otz, rmask)


@triton.jit(do_not_specialize=("N", "chunk_half", "half_offset", "seed"))
def _streaming_scene_encoder_duel_kernel(
    in_ptr,
    pad_override_ptr,
    out_pad_ptr,
    out_ball_ptr,
    out_cars_ptr,
    N,
    W,
    in_row_stride,
    in_frame_stride,
    chunk_half,
    half_offset,
    seed,
    motion_scale,
    angular_scale,
    boost_scale,
    b_sx,
    b_sy,
    b_sz,
    c_sx,
    c_sy,
    c_sz,
    INTEGRATE_POS:    tl.constexpr,
    DO_MIRROR:        tl.constexpr,
    DO_NOISE:         tl.constexpr,
    DO_BOOST:         tl.constexpr,
    DO_VELOCITY:      tl.constexpr,
    HAS_PAD_OVERRIDE: tl.constexpr,
    INTERLEAVE:       tl.constexpr,
    BLOCK_N:          tl.constexpr
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N

    if INTERLEAVE:
        out_rows = (
            (rows // chunk_half) * (2 * chunk_half)
            + half_offset
            + (rows % chunk_half)
        )
    else:
        out_rows = rows

    if DO_MIRROR:
        mx = tl.where((tl.randint(seed, rows) & 1) != 0, -1.0, 1.0)
    else:
        mx = tl.full([BLOCK_N], 1.0, tl.float32)

    zeros = tl.zeros([BLOCK_N], dtype=tl.float32)
    ones = tl.full([BLOCK_N], 1.0, tl.float32)
    neg_ones = tl.full([BLOCK_N], -1.0, tl.float32)
    false_v = tl.zeros([BLOCK_N], dtype=tl.int1)

    # Integration state (previous frame position/velocity/availability).
    b_pavail, c0_pavail, c1_pavail = false_v, false_v, false_v
    b_px, b_py, b_pz, b_pvx, b_pvy, b_pvz = zeros, zeros, zeros, zeros, zeros, zeros
    c0_px, c0_py, c0_pz, c0_pvx, c0_pvy, c0_pvz = zeros, zeros, zeros, zeros, zeros, zeros
    c1_px, c1_py, c1_pz, c1_pvx, c1_pvy, c1_pvz = zeros, zeros, zeros, zeros, zeros, zeros

    # Relative-frame anchor state (first available frame per entity).
    b_href, c0_href, c1_href, t1_href = false_v, false_v, false_v, false_v
    rb_x, rb_y, rb_z, rb_vx, rb_vy, rb_vz = zeros, zeros, zeros, zeros, zeros, zeros
    r0_x, r0_y, r0_z, r0_vx, r0_vy, r0_vz = zeros, zeros, zeros, zeros, zeros, zeros
    r0_fx, r0_fy, r0_fz, r0_ux, r0_uy, r0_uz, r0_bst = (
        zeros, zeros, zeros, zeros, zeros, zeros, zeros
    )
    r0_brx, r0_bry, r0_brz = zeros, zeros, zeros
    r1_x, r1_y, r1_z, r1_vx, r1_vy, r1_vz = zeros, zeros, zeros, zeros, zeros, zeros
    r1_fx, r1_fy, r1_fz, r1_ux, r1_uy, r1_uz, r1_bst = (
        zeros, zeros, zeros, zeros, zeros, zeros, zeros
    )
    r1_brx, r1_bry, r1_brz, rt1_x, rt1_y, rt1_z = zeros, zeros, zeros, zeros, zeros, zeros

    for f in range(W):
        base = rows.to(tl.int64) * in_row_stride + f * in_frame_stride

        bx, by, bz = _load_vec3(in_ptr, base + 0, rmask)
        bvx, bvy, bvz = _load_vec3(in_ptr, base + 3, rmask)
        is_pad = bx != bx

        if HAS_PAD_OVERRIDE:
            ov_row = (
                (rows // chunk_half) * (2 * chunk_half) + (rows % chunk_half)
                if INTERLEAVE
                else rows
            )
            ov = tl.load(
                pad_override_ptr + ov_row * W + f, mask=rmask, other=0
            ).to(tl.int1)
            is_pad = is_pad | ov

        live = ~is_pad

        (
            c0x, c0y, c0z, c0vx, c0vy, c0vz,
            c0fx, c0fy, c0fz, c0ux, c0uy, c0uz, c0bst, c0demo
        ) = _load_car_fields(in_ptr, base + 9, live, rmask)

        (
            c1x, c1y, c1z, c1vx, c1vy, c1vz,
            c1fx, c1fy, c1fz, c1ux, c1uy, c1uz, c1bst, c1demo
        ) = _load_car_fields(in_ptr, base + 30, live, rmask)

        c0_avail = live & (~c0demo)
        c1_avail = live & (~c1demo)

        if DO_NOISE:
            rng_base = (rows * W + f) * 8
            n0, n1, n2, n3 = _box_muller_4(seed, rng_base + 0)
            n4, n5, _, _ = _box_muller_4(seed, rng_base + 1)
            bx += n0 * motion_scale
            by += n1 * motion_scale
            bz += n2 * motion_scale
            bvx += n3 * motion_scale
            bvy += n4 * motion_scale
            bvz += n5 * motion_scale

            (
                c0x, c0y, c0z, c0vx, c0vy, c0vz,
                c0fx, c0fy, c0fz, c0ux, c0uy, c0uz, c0bst
            ) = _noise_car_fields(
                c0x, c0y, c0z, c0vx, c0vy, c0vz,
                c0fx, c0fy, c0fz, c0ux, c0uy, c0uz, c0bst,
                c0_avail, seed, rng_base + 2,
                motion_scale, angular_scale, boost_scale
            )

            (
                c1x, c1y, c1z, c1vx, c1vy, c1vz,
                c1fx, c1fy, c1fz, c1ux, c1uy, c1uz, c1bst
            ) = _noise_car_fields(
                c1x, c1y, c1z, c1vx, c1vy, c1vz,
                c1fx, c1fy, c1fz, c1ux, c1uy, c1uz, c1bst,
                c1_avail, seed, rng_base + 5,
                motion_scale, angular_scale, boost_scale
            )

        if DO_MIRROR:
            bx *= mx
            bvx *= mx
            c0x *= mx
            c0vx *= mx
            c0fx *= mx
            c0ux *= mx
            c1x *= mx
            c1vx *= mx
            c1fx *= mx
            c1ux *= mx

        bx = tl.where(live, bx, 0.0)
        by = tl.where(live, by, 0.0)
        bz = tl.where(live, bz, 0.0)
        bvx = tl.where(live, bvx, 0.0)
        bvy = tl.where(live, bvy, 0.0)
        bvz = tl.where(live, bvz, 0.0)

        (
            c0x, c0y, c0z, c0vx, c0vy, c0vz,
            c0fx, c0fy, c0fz, c0ux, c0uy, c0uz, c0bst
        ) = _mask_car_fields(
            c0x, c0y, c0z, c0vx, c0vy, c0vz,
            c0fx, c0fy, c0fz, c0ux, c0uy, c0uz, c0bst,
            c0_avail, DO_BOOST
        )

        (
            c1x, c1y, c1z, c1vx, c1vy, c1vz,
            c1fx, c1fy, c1fz, c1ux, c1uy, c1uz, c1bst
        ) = _mask_car_fields(
            c1x, c1y, c1z, c1vx, c1vy, c1vz,
            c1fx, c1fy, c1fz, c1ux, c1uy, c1uz, c1bst,
            c1_avail, DO_BOOST
        )

        if INTEGRATE_POS:
            bx, by, bz, b_px, b_py, b_pz, b_pvx, b_pvy, b_pvz, b_pavail = (
                _integrate_vec3(
                    bx, by, bz, bvx, bvy, bvz,
                    b_px, b_py, b_pz, b_pvx, b_pvy, b_pvz,
                    b_pavail, live, b_sx, b_sy, b_sz
                )
            )

            (
                c0x, c0y, c0z, c0_px, c0_py, c0_pz,
                c0_pvx, c0_pvy, c0_pvz, c0_pavail
            ) = _integrate_vec3(
                c0x, c0y, c0z, c0vx, c0vy, c0vz,
                c0_px, c0_py, c0_pz, c0_pvx, c0_pvy, c0_pvz,
                c0_pavail, c0_avail, c_sx, c_sy, c_sz
            )

            (
                c1x, c1y, c1z, c1_px, c1_py, c1_pz,
                c1_pvx, c1_pvy, c1_pvz, c1_pavail
            ) = _integrate_vec3(
                c1x, c1y, c1z, c1vx, c1vy, c1vz,
                c1_px, c1_py, c1_pz, c1_pvx, c1_pvy, c1_pvz,
                c1_pavail, c1_avail, c_sx, c_sy, c_sz
            )

        if not DO_VELOCITY:
            bvx, bvy, bvz = zeros, zeros, zeros
            c0vx, c0vy, c0vz = zeros, zeros, zeros
            c1vx, c1vy, c1vz = zeros, zeros, zeros

        obx, oby, obz, rb_x, rb_y, rb_z = _rel_vec3(
            bx, by, bz, live, b_href, rb_x, rb_y, rb_z
        )
        obvx, obvy, obvz, rb_vx, rb_vy, rb_vz = _rel_vec3(
            bvx, bvy, bvz, live, b_href, rb_vx, rb_vy, rb_vz
        )
        b_href = b_href | live

        o0x, o0y, o0z, r0_x, r0_y, r0_z = _rel_vec3(
            c0x, c0y, c0z, c0_avail, c0_href, r0_x, r0_y, r0_z
        )
        o0vx, o0vy, o0vz, r0_vx, r0_vy, r0_vz = _rel_vec3(
            c0vx, c0vy, c0vz, c0_avail, c0_href, r0_vx, r0_vy, r0_vz
        )
        o0fx, o0fy, o0fz, r0_fx, r0_fy, r0_fz = _rel_vec3(
            c0fx, c0fy, c0fz, c0_avail, c0_href, r0_fx, r0_fy, r0_fz
        )
        o0ux, o0uy, o0uz, r0_ux, r0_uy, r0_uz = _rel_vec3(
            c0ux, c0uy, c0uz, c0_avail, c0_href, r0_ux, r0_uy, r0_uz
        )
        o0bst, r0_bst = _rel_step(c0bst, c0_avail, c0_href, r0_bst)
        o0brx, o0bry, o0brz, r0_brx, r0_bry, r0_brz = _rel_vec3(
            bx - c0x, by - c0y, bz - c0z,
            c0_avail, c0_href, r0_brx, r0_bry, r0_brz
        )
        c0_href = c0_href | c0_avail

        o1x, o1y, o1z, r1_x, r1_y, r1_z = _rel_vec3(
            c1x, c1y, c1z, c1_avail, c1_href, r1_x, r1_y, r1_z
        )
        o1vx, o1vy, o1vz, r1_vx, r1_vy, r1_vz = _rel_vec3(
            c1vx, c1vy, c1vz, c1_avail, c1_href, r1_vx, r1_vy, r1_vz
        )
        o1fx, o1fy, o1fz, r1_fx, r1_fy, r1_fz = _rel_vec3(
            c1fx, c1fy, c1fz, c1_avail, c1_href, r1_fx, r1_fy, r1_fz
        )
        o1ux, o1uy, o1uz, r1_ux, r1_uy, r1_uz = _rel_vec3(
            c1ux, c1uy, c1uz, c1_avail, c1_href, r1_ux, r1_uy, r1_uz
        )
        o1bst, r1_bst = _rel_step(c1bst, c1_avail, c1_href, r1_bst)
        o1brx, o1bry, o1brz, r1_brx, r1_bry, r1_brz = _rel_vec3(
            bx - c1x, by - c1y, bz - c1z,
            c1_avail, c1_href, r1_brx, r1_bry, r1_brz
        )
        c1_href = c1_href | c1_avail

        t1_avail = c1_avail & c0_avail
        ot1x, ot1y, ot1z, rt1_x, rt1_y, rt1_z = _rel_vec3(
            c1x - c0x, c1y - c0y, c1z - c0z,
            t1_avail, t1_href, rt1_x, rt1_y, rt1_z
        )
        t1_href = t1_href | t1_avail

        frame_idx = out_rows.to(tl.int64) * W + f
        tl.store(out_pad_ptr + frame_idx, is_pad, mask=rmask)

        b_out = frame_idx * 9
        _store_vec3_bf16(out_ball_ptr, b_out + 0, obx, oby, obz, rmask)
        _store_vec3_bf16(out_ball_ptr, b_out + 3, obvx, obvy, obvz, rmask)
        _store_vec3_bf16(out_ball_ptr, b_out + 6, zeros, zeros, zeros, rmask)

        c0_out = frame_idx * 56

        _store_car_features(
            out_cars_ptr, c0_out,
            o0x, o0y, o0z, o0vx, o0vy, o0vz,
            o0fx, o0fy, o0fz, o0ux, o0uy, o0uz,
            o0bst, c0demo, ones,
            o0brx, o0bry, o0brz, zeros, zeros, zeros,
            zeros, rmask
        )

        _store_car_features(
            out_cars_ptr, c0_out + 28,
            o1x, o1y, o1z, o1vx, o1vy, o1vz,
            o1fx, o1fy, o1fz, o1ux, o1uy, o1uz,
            o1bst, c1demo, neg_ones,
            o1brx, o1bry, o1brz, ot1x, ot1y, ot1z,
            zeros, rmask
        )


# ---------------------------------------------------------------------------
# 2. SRAM-Fused Encoder + Projection + PairHead Kernels (Forward & Backward)
# ---------------------------------------------------------------------------

@triton.jit
def _mlp2_relu(x, w0, b0, w1, b1):
    h1 = tl.maximum(tl.dot(x, w0) + b0[None, :], 0.0).to(tl.bfloat16)
    return tl.maximum(tl.dot(h1, w1) + b1[None, :], 0.0).to(tl.bfloat16)


@triton.jit
def _store_projected_frame(out_ptr, pad_ptr, proj, rm, mask_m, ro):
    is_pad = tl.load(pad_ptr + rm, mask=mask_m, other=0).to(tl.int1)
    live = (~is_pad).to(tl.float32)
    proj = tl.where(is_pad[:, None], 0.0, proj)
    tl.store(
        out_ptr + rm[:, None] * 65 + ro[None, :],
        proj.to(tl.bfloat16),
        mask=mask_m[:, None]
    )
    tl.store(out_ptr + rm * 65 + 64, live.to(tl.bfloat16), mask=mask_m)


@triton.autotune(configs=ENC_AUTOTUNE_CONFIGS, key=[])
@triton.jit
def _fused_enc_proj_ego_kernel(
    cars_ptr, pad_ptr,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, wp_ptr, bp_ptr,
    out_ptr, M, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    rk = tl.arange(0, 32)
    mk = rk < 21
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)

    x = tl.load(
        cars_ptr + rm[:, None] * 56 + rk[None, :],
        mask=mask_m[:, None] & mk[None, :],
        other=0.0
    )
    w0 = tl.load(w0_ptr + rh[None, :] * 21 + rk[:, None], mask=mk[:, None], other=0.0)
    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    w1 = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2 = _mlp2_relu(x, w0, b0, w1, b1)

    wp = tl.load(wp_ptr + ro[None, :] * 64 + ro[:, None])
    bp = tl.load(bp_ptr + ro).to(tl.float32)
    proj = tl.dot(h2, wp) + bp[None, :]
    _store_projected_frame(out_ptr, pad_ptr, proj, rm, mask_m, ro)


@triton.autotune(configs=ENC_AUTOTUNE_CONFIGS, key=[])
@triton.jit
def _fused_enc_proj_ego_ball_kernel(
    ball_ptr, cars_ptr, pad_ptr,
    bw0_ptr, bb0_ptr, bw1_ptr, bb1_ptr,
    cw0_ptr, cb0_ptr, cw1_ptr, cb1_ptr,
    wp_ptr, bp_ptr, out_ptr, M, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)

    rkb = tl.arange(0, 16)
    mkb = rkb < 9
    xb = tl.load(
        ball_ptr + rm[:, None] * 9 + rkb[None, :],
        mask=mask_m[:, None] & mkb[None, :],
        other=0.0
    )
    bw0 = tl.load(bw0_ptr + rh[None, :] * 9 + rkb[:, None], mask=mkb[:, None], other=0.0)
    bb0 = tl.load(bb0_ptr + rh).to(tl.float32)
    bw1 = tl.load(bw1_ptr + ro[None, :] * 128 + rh[:, None])
    bb1 = tl.load(bb1_ptr + ro).to(tl.float32)
    hb2 = _mlp2_relu(xb, bw0, bb0, bw1, bb1)

    wpb = tl.load(wp_ptr + ro[None, :] * 128 + ro[:, None])
    bp = tl.load(bp_ptr + ro).to(tl.float32)
    proj = tl.dot(hb2, wpb) + bp[None, :]

    rkc = tl.arange(0, 32)
    mkc = rkc < 24
    src_col = tl.where(rkc < 21, rkc, rkc + 1)
    xc = tl.load(
        cars_ptr + rm[:, None] * 56 + src_col[None, :],
        mask=mask_m[:, None] & mkc[None, :],
        other=0.0
    )
    cw0 = tl.load(cw0_ptr + rh[None, :] * 24 + rkc[:, None], mask=mkc[:, None], other=0.0)
    cb0 = tl.load(cb0_ptr + rh).to(tl.float32)
    cw1 = tl.load(cw1_ptr + ro[None, :] * 128 + rh[:, None])
    cb1 = tl.load(cb1_ptr + ro).to(tl.float32)
    hc2 = _mlp2_relu(xc, cw0, cb0, cw1, cb1)

    wpc = tl.load(wp_ptr + ro[None, :] * 128 + (64 + ro)[:, None])
    proj = tl.dot(hc2, wpc, proj)
    _store_projected_frame(out_ptr, pad_ptr, proj, rm, mask_m, ro)


@triton.autotune(
    configs=[
        *ENC_AUTOTUNE_CONFIGS,
        triton.Config({"BM": 64}, num_stages=2, num_warps=8),
    ],
    key=[]
)
@triton.jit
def _fused_enc_proj_global_kernel(
    ball_ptr, cars_ptr, pad_ptr,
    bw0_ptr, bb0_ptr, bw1_ptr, bb1_ptr,
    cw0_ptr, cb0_ptr, cw1_ptr, cb1_ptr,
    wp_ptr, bp_ptr, out_ptr, M, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)

    rkb = tl.arange(0, 16)
    mkb = rkb < 9
    xb = tl.load(
        ball_ptr + rm[:, None] * 9 + rkb[None, :],
        mask=mask_m[:, None] & mkb[None, :],
        other=0.0
    )
    bw0 = tl.load(bw0_ptr + rh[None, :] * 9 + rkb[:, None], mask=mkb[:, None], other=0.0)
    bb0 = tl.load(bb0_ptr + rh).to(tl.float32)
    bw1 = tl.load(bw1_ptr + ro[None, :] * 128 + rh[:, None])
    bb1 = tl.load(bb1_ptr + ro).to(tl.float32)
    hb2 = _mlp2_relu(xb, bw0, bb0, bw1, bb1)

    wpb = tl.load(wp_ptr + ro[None, :] * 192 + ro[:, None])
    bp = tl.load(bp_ptr + ro).to(tl.float32)
    proj = tl.dot(hb2, wpb) + bp[None, :]

    rkc = tl.arange(0, 32)
    mkc = rkc < 28
    cw0 = tl.load(cw0_ptr + rh[None, :] * 28 + rkc[:, None], mask=mkc[:, None], other=0.0)
    cb0 = tl.load(cb0_ptr + rh).to(tl.float32)
    cw1 = tl.load(cw1_ptr + ro[None, :] * 128 + rh[:, None])
    cb1 = tl.load(cb1_ptr + ro).to(tl.float32)

    xc0 = tl.load(
        cars_ptr + rm[:, None] * 56 + rkc[None, :],
        mask=mask_m[:, None] & mkc[None, :],
        other=0.0
    )
    hc02 = _mlp2_relu(xc0, cw0, cb0, cw1, cb1)
    wpc0 = tl.load(wp_ptr + ro[None, :] * 192 + (64 + ro)[:, None])
    proj = tl.dot(hc02, wpc0, proj)

    xc1 = tl.load(
        cars_ptr + rm[:, None] * 56 + (28 + rkc)[None, :],
        mask=mask_m[:, None] & mkc[None, :],
        other=0.0
    )
    hc12 = _mlp2_relu(xc1, cw0, cb0, cw1, cb1)
    wpc1 = tl.load(wp_ptr + ro[None, :] * 192 + (128 + ro)[:, None])
    proj = tl.dot(hc12, wpc1, proj)

    _store_projected_frame(out_ptr, pad_ptr, proj, rm, mask_m, ro)


@triton.autotune(configs=ENC_AUTOTUNE_CONFIGS, key=["IN_DIM"])
@triton.jit
def _fused_pairhead_fwd_kernel(
    x_ptr, w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    out_ptr, head_idx, num_heads, N,
    IN_DIM: tl.constexpr, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < N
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
        w0 = tl.load(w0_ptr + rh[None, :] * IN_DIM + rk[:, None], mask=mk[:, None], other=0.0)
        acc = tl.dot(x, w0, acc)

    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    h1 = tl.maximum(acc + b0[None, :], 0.0).to(tl.bfloat16)

    w1 = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2 = tl.maximum(tl.dot(h1, w1) + b1[None, :], 0.0)

    w2 = tl.load(w2_ptr + ro).to(tl.float32)
    b2 = tl.load(b2_ptr).to(tl.float32)
    out = tl.sum(h2 * w2[None, :], axis=1) + b2
    tl.store(out_ptr + rm * num_heads + head_idx, out, mask=mask_m)


@triton.autotune(
    configs=ENC_AUTOTUNE_CONFIGS,
    key=["IN_DIM", "IS_AMP"],
    reset_to_zero=[
        "loss_ptr", "dw2_ptr", "db2_ptr", "db1_ptr", "db0_ptr", "dbproj_ptr"
    ]
)
@triton.jit
def _pairhead_fwd_dgrad_kernel(
    x_ptr, labels_ptr, pad_ptr,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    h1_ptr, h2_ptr, dh1_ptr, dh2_ptr, dproj_ptr,
    loss_ptr, dw2_ptr, db2_ptr, db1_ptr, db0_ptr, dbproj_ptr,
    N, loss_scale,
    W_LEN: tl.constexpr, IN_DIM: tl.constexpr,
    IS_AMP: tl.constexpr, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < N
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)

    acc0 = tl.zeros((BM, 128), dtype=tl.float32)
    for k0 in tl.static_range(0, IN_DIM, 64):
        rk = k0 + tl.arange(0, 64)
        mk = rk < IN_DIM
        x = tl.load(
            x_ptr + rm[:, None] * IN_DIM + rk[None, :],
            mask=mask_m[:, None] & mk[None, :],
            other=0.0
        )
        w0 = tl.load(w0_ptr + rh[None, :] * IN_DIM + rk[:, None], mask=mk[:, None], other=0.0)
        acc0 = tl.dot(x, w0, acc0)

    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    h1_f = tl.maximum(acc0 + b0[None, :], 0.0)
    h1 = h1_f.to(tl.bfloat16)
    tl.store(h1_ptr + rm[:, None] * 128 + rh[None, :], h1, mask=mask_m[:, None])

    w1_t = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2_f = tl.maximum(tl.dot(h1, w1_t) + b1[None, :], 0.0)
    h2 = h2_f.to(tl.bfloat16)
    tl.store(h2_ptr + rm[:, None] * 64 + ro[None, :], h2, mask=mask_m[:, None])

    w2 = tl.load(w2_ptr + ro).to(tl.float32)
    b2 = tl.load(b2_ptr).to(tl.float32)
    logit = tl.sum(h2_f * w2[None, :], axis=1) + b2

    lbl = tl.load(labels_ptr + rm, mask=mask_m, other=0.0).to(tl.float32)
    if IS_AMP:
        diff = logit - lbl
        row_loss = diff * diff * loss_scale
        d_logit = 2.0 * diff
    else:
        abs_l = tl.abs(logit)
        row_loss = (
            tl.maximum(logit, 0.0) - logit * lbl + tl.log(1.0 + tl.exp(-abs_l))
        ) * (2.0 * loss_scale)
        d_logit = (tl.sigmoid(logit) - lbl) * 2.0

    row_loss = tl.where(mask_m, row_loss, 0.0)
    d_logit = tl.where(mask_m, d_logit, 0.0)
    tl.atomic_add(loss_ptr, tl.sum(row_loss, axis=0))
    tl.atomic_add(db2_ptr, tl.sum(d_logit, axis=0))
    tl.atomic_add(dw2_ptr + ro, tl.sum(d_logit[:, None] * h2_f, axis=0))

    dh2_f = tl.where(h2_f > 0.0, d_logit[:, None] * w2[None, :], 0.0)
    dh2 = dh2_f.to(tl.bfloat16)
    tl.store(dh2_ptr + rm[:, None] * 64 + ro[None, :], dh2, mask=mask_m[:, None])
    tl.atomic_add(db1_ptr + ro, tl.sum(dh2_f, axis=0))

    w1 = tl.load(w1_ptr + ro[:, None] * 128 + rh[None, :])
    dh1_f = tl.where(h1_f > 0.0, tl.dot(dh2, w1), 0.0)
    dh1 = dh1_f.to(tl.bfloat16)
    tl.store(dh1_ptr + rm[:, None] * 128 + rh[None, :], dh1, mask=mask_m[:, None])
    tl.atomic_add(db0_ptr + rh, tl.sum(dh1_f, axis=0))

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
    K_IN: tl.constexpr, K_PAD: tl.constexpr,
    SRC_STRIDE: tl.constexpr, SRC_COL_OFF: tl.constexpr,
    SKIP_21: tl.constexpr, WP_STRIDE: tl.constexpr,
    WP_COL_OFF: tl.constexpr, BM: tl.constexpr
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mask_m = rm < M
    rk = tl.arange(0, K_PAD)
    mk = rk < K_IN
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)

    src_col = SRC_COL_OFF + (tl.where(rk < 21, rk, rk + 1) if SKIP_21 else rk)
    x = tl.load(
        x_ptr + rm[:, None] * SRC_STRIDE + src_col[None, :],
        mask=mask_m[:, None] & mk[None, :],
        other=0.0
    )
    w0_t = tl.load(w0_ptr + rh[None, :] * K_IN + rk[:, None], mask=mk[:, None], other=0.0)
    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    h1_f = tl.maximum(tl.dot(x, w0_t) + b0[None, :], 0.0)
    h1 = h1_f.to(tl.bfloat16)
    tl.store(h1_ptr + rm[:, None] * 128 + rh[None, :], h1, mask=mask_m[:, None])

    w1_t = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2_f = tl.maximum(tl.dot(h1, w1_t) + b1[None, :], 0.0)
    h2 = h2_f.to(tl.bfloat16)
    tl.store(h2_ptr + rm[:, None] * 64 + ro[None, :], h2, mask=mask_m[:, None])

    dp = tl.load(dproj_ptr + rm[:, None] * 64 + ro[None, :], mask=mask_m[:, None], other=0.0)
    wp_s = tl.load(wp_ptr + ro[:, None] * WP_STRIDE + (WP_COL_OFF + ro)[None, :])
    dh2_f = tl.where(h2_f > 0.0, tl.dot(dp, wp_s), 0.0)
    dh2 = dh2_f.to(tl.bfloat16)
    tl.store(dh2_ptr + rm[:, None] * 64 + ro[None, :], dh2, mask=mask_m[:, None])
    tl.atomic_add(db1_ptr + ro, tl.sum(dh2_f, axis=0))

    w1 = tl.load(w1_ptr + ro[:, None] * 128 + rh[None, :])
    dh1_f = tl.where(h1_f > 0.0, tl.dot(dh2, w1), 0.0)
    dh1 = dh1_f.to(tl.bfloat16)
    tl.store(dh1_ptr + rm[:, None] * 128 + rh[None, :], dh1, mask=mask_m[:, None])
    tl.atomic_add(db0_ptr + rh, tl.sum(dh1_f, axis=0))


# ---------------------------------------------------------------------------
# 3. Structured BF16 Weight Packing
# ---------------------------------------------------------------------------

class _MLPWeights(NamedTuple):
    w0: torch.Tensor
    b0: torch.Tensor
    w1: torch.Tensor
    b1: torch.Tensor


class _PairHeadWeights(NamedTuple):
    w_proj: torch.Tensor
    b_proj: torch.Tensor
    w0:     torch.Tensor
    b0:     torch.Tensor
    w1:     torch.Tensor
    b1:     torch.Tensor
    w2:     torch.Tensor
    b2:     torch.Tensor


class _EgoHeadWeights(NamedTuple):
    car:  _MLPWeights
    head: _PairHeadWeights


class _CompositeHeadWeights(NamedTuple):
    ball: _MLPWeights
    car:  _MLPWeights
    head: _PairHeadWeights


class _DuelDiscWeights(NamedTuple):
    ego:      _EgoHeadWeights
    ego_ball: _CompositeHeadWeights
    global_:  _CompositeHeadWeights


def _bf(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().bfloat16().contiguous()


def _pack_mlp(module: nn.Sequential) -> _MLPWeights:
    return _MLPWeights(
        _bf(module[0].weight), _bf(module[0].bias),
        _bf(module[2].weight), _bf(module[2].bias)
    )


def _pack_pairhead(head: nn.Module) -> _PairHeadWeights:
    return _PairHeadWeights(
        _bf(head.projection.weight), _bf(head.projection.bias),
        _bf(head.mlp[0].weight), _bf(head.mlp[0].bias),
        _bf(head.mlp[2].weight), _bf(head.mlp[2].bias),
        _bf(head.output.weight), _bf(head.output.bias)
    )


def _pack_bf16_weights(disc: Discriminator) -> _DuelDiscWeights:
    h0, h1, h2 = disc.heads[0], disc.heads[1], disc.heads[2]
    return _DuelDiscWeights(
        ego=_EgoHeadWeights(_pack_mlp(h0.car_encoder), _pack_pairhead(h0.head)),
        ego_ball=_CompositeHeadWeights(
            _pack_mlp(h1.ball_encoder),
            _pack_mlp(h1.car_encoder),
            _pack_pairhead(h1.head)
        ),
        global_=_CompositeHeadWeights(
            _pack_mlp(h2.ball_encoder),
            _pack_mlp(h2.car_encoder),
            _pack_pairhead(h2.head)
        )
    )


def _iter_tensors(tree: object) -> Iterator[torch.Tensor]:
    if torch.is_tensor(tree):
        yield tree
    elif isinstance(tree, tuple):
        for item in tree:
            yield from _iter_tensors(item)


def _restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    saved:     dict[torch.Tensor, dict[str, object]]
) -> None:
    for param, state in saved.items():
        target = optimizer.state[param]

        for key, value in state.items():
            if torch.is_tensor(value):
                target[key].copy_(value)
            else:
                target[key] = value


# ---------------------------------------------------------------------------
# 4. FastDuelDiscriminatorEngine
# ---------------------------------------------------------------------------

class FastDuelDiscriminatorEngine:
    """SRAM-fused training and inference engine for 1v1 nested discriminators."""

    def __init__(
        self,
        discriminator: Discriminator,
        optimizer:     torch.optim.Optimizer,
        target:        Discriminator | None,
        args:          Namespace
    ) -> None:
        self.disc = discriminator
        self.optimizer = optimizer
        self.target = target
        self.args = args
        self.device = next(discriminator.parameters()).device
        self.window = discriminator.window_length
        self.is_amp = args.discriminator_amp_reward
        self.batch_size = args.discriminator_batch_size
        self.inf_batch_size = args.discriminator_inference_microbatch_size

        self.chunk_half = 8192
        while self.chunk_half > 1024 and self.batch_size % self.chunk_half != 0:
            self.chunk_half //= 2
        self.chunk_size = 2 * self.chunk_half

        self.integrate = discriminator.features.integrate_positions
        factor = discriminator.features.spacing_ticks / 120.0 / 2.0
        self.b_scale = tuple(BALL_VELOCITY_SCALE / p * factor for p in POSITION_SCALE)
        self.c_scale = tuple(CAR_VELOCITY_SCALE / p * factor for p in POSITION_SCALE)

        self._seed = int(torch.randint(1, 2**31 - 1, ()).item())
        self._graph: torch.cuda.CUDAGraph | None = None
        self._chunk_graph: torch.cuda.CUDAGraph | None = None
        self._w_bf16: _DuelDiscWeights | None = None
        self._found_inf = torch.zeros((), device=self.device, dtype=torch.float32)
        self._lr_tensors: list[torch.Tensor] = []

        # Reusable batch buffers for training [2 * batch_size] and inference.
        n_buf = max(2 * self.batch_size, self.inf_batch_size)
        self._pad_buf = torch.empty((n_buf, self.window), dtype=torch.bool, device=self.device)
        self._ball_buf = torch.empty((n_buf, self.window, 9), dtype=torch.bfloat16, device=self.device)
        self._cars_buf = torch.empty((n_buf, self.window, 2, 28), dtype=torch.bfloat16, device=self.device)

        # Reusable L2-resident chunk scratch buffers.
        nc = self.chunk_size
        mc = nc * self.window
        self._c_pad = torch.empty((nc, self.window), dtype=torch.bool, device=self.device)
        self._c_ball = torch.empty((nc, self.window, 9), dtype=torch.bfloat16, device=self.device)
        self._c_cars = torch.empty((nc, self.window, 2, 28), dtype=torch.bfloat16, device=self.device)
        self._chunk_labels = torch.cat((
            torch.full((self.chunk_half,), -1.0 if self.is_amp else 0.0, device=self.device),
            torch.ones(self.chunk_half, device=self.device)
        ))

        self._loss_acc = torch.zeros((), device=self.device, dtype=torch.float32)
        self._proj_buf = torch.empty(
            (max(nc, self.inf_batch_size), self.window * 65),
            dtype=torch.bfloat16,
            device=self.device
        )
        self._logits_buf = torch.empty(
            (self.inf_batch_size, 3), dtype=torch.float32, device=self.device
        )
        self._dproj_buf = torch.empty((mc, 64), dtype=torch.bfloat16, device=self.device)

        self._ph_h1 = torch.empty((nc, 128), dtype=torch.bfloat16, device=self.device)
        self._ph_h2 = torch.empty((nc, 64), dtype=torch.bfloat16, device=self.device)
        self._ph_dh1 = torch.empty((nc, 128), dtype=torch.bfloat16, device=self.device)
        self._ph_dh2 = torch.empty((nc, 64), dtype=torch.bfloat16, device=self.device)

        self._eh1 = torch.empty((mc, 128), dtype=torch.bfloat16, device=self.device)
        self._eh2 = torch.empty((mc, 64), dtype=torch.bfloat16, device=self.device)
        self._edh1 = torch.empty((mc, 128), dtype=torch.bfloat16, device=self.device)
        self._edh2 = torch.empty((mc, 64), dtype=torch.bfloat16, device=self.device)

    def _next_seed(self) -> int:
        self._seed = (self._seed * 1664525 + 1013904223) & 0x7FFFFFFF
        return self._seed

    def _encode_frames(
        self,
        frames:       torch.Tensor,
        out_pad:      torch.Tensor,
        out_ball:     torch.Tensor,
        out_cars:     torch.Tensor,
        *,
        pad_override: torch.Tensor | None = None,
        mirror:       bool = False,
        interleave:   bool = False,
        chunk_half:   int = 1,
        half_offset:  int = 0
    ) -> None:
        n_rows, window, _ = frames.shape
        motion = self.args.discriminator_motion_noise_scale
        angular = self.args.discriminator_angular_noise_scale
        boost = getattr(self.args, "discriminator_boost_noise_scale", 0.0)

        _streaming_scene_encoder_duel_kernel[(triton.cdiv(n_rows, 128),)](
            frames,
            pad_override if pad_override is not None else out_pad,
            out_pad,
            out_ball,
            out_cars,
            n_rows,
            window,
            frames.stride(0),
            frames.stride(1),
            chunk_half,
            half_offset,
            self._next_seed(),
            motion,
            angular,
            boost,
            *self.b_scale,
            *self.c_scale,
            INTEGRATE_POS=self.integrate,
            DO_MIRROR=mirror,
            DO_NOISE=bool(motion or angular or boost),
            DO_BOOST=self.disc.features.boost,
            DO_VELOCITY=self.disc.features.linear_velocity,
            HAS_PAD_OVERRIDE=pad_override is not None,
            INTERLEAVE=interleave,
            BLOCK_N=128,
            num_warps=4
        )

    def _encode_interleaved_pair(
        self,
        generated: torch.Tensor,
        expert:    torch.Tensor,
        mirror:    bool
    ) -> None:
        self._encode_frames(
            generated,
            self._pad_buf,
            self._ball_buf,
            self._cars_buf,
            mirror=mirror,
            interleave=True,
            chunk_half=self.chunk_half,
            half_offset=0
        )
        self._encode_frames(
            expert,
            self._pad_buf,
            self._ball_buf,
            self._cars_buf,
            pad_override=self._pad_buf,
            mirror=mirror,
            interleave=True,
            chunk_half=self.chunk_half,
            half_offset=self.chunk_half
        )

    def _backward_pairhead(
        self,
        head:       nn.Module,
        hw:         _PairHeadWeights,
        proj:       torch.Tensor,
        l_c:        torch.Tensor,
        p_c:        torch.Tensor,
        loss_scale: float
    ) -> None:
        nc = p_c.shape[0]
        mc = nc * self.window
        ph_h1, ph_h2 = self._ph_h1[:nc], self._ph_h2[:nc]
        ph_dh1, ph_dh2 = self._ph_dh1[:nc], self._ph_dh2[:nc]
        dproj = self._dproj_buf[:mc]

        _pairhead_fwd_dgrad_kernel[lambda m: (triton.cdiv(nc, m["BM"]),)](
            proj, l_c, p_c,
            hw.w0, hw.b0, hw.w1, hw.b1, hw.w2, hw.b2,
            ph_h1, ph_h2, ph_dh1, ph_dh2, dproj,
            self._loss_acc,
            head.output.weight.grad.view(-1), head.output.bias.grad,
            head.mlp[2].bias.grad, head.mlp[0].bias.grad,
            head.projection.bias.grad,
            nc, loss_scale,
            W_LEN=self.window, IN_DIM=self.window * 65, IS_AMP=self.is_amp
        )
        head.mlp[2].weight.grad.add_(mm_f32(ph_dh2.t(), ph_h1))
        head.mlp[0].weight.grad.add_(mm_f32(ph_dh1.t(), proj))

    def _backward_encoder(
        self,
        encoder:     nn.Sequential,
        proj_grad:   torch.Tensor,
        x_src:       torch.Tensor,
        x_flat:      torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        ew:          _MLPWeights,
        wp:          torch.Tensor,
        *,
        k_in:        int,
        k_pad:       int,
        src_stride:  int,
        src_col_off: int,
        wp_stride:   int,
        wp_col_off:  int,
        skip_21:     bool = False
    ) -> None:
        mc = x_src.shape[0] * self.window
        dproj = self._dproj_buf[:mc]
        eh1, eh2 = self._eh1[:mc], self._eh2[:mc]
        edh1, edh2 = self._edh1[:mc], self._edh2[:mc]

        _enc_bwd_recomp_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            x_src, dproj, ew.w0, ew.b0, ew.w1, ew.b1, wp,
            eh1, eh2, edh1, edh2,
            encoder[2].bias.grad, encoder[0].bias.grad,
            mc,
            K_IN=k_in, K_PAD=k_pad,
            SRC_STRIDE=src_stride, SRC_COL_OFF=src_col_off,
            SKIP_21=skip_21, WP_STRIDE=wp_stride, WP_COL_OFF=wp_col_off
        )
        proj_grad.add_(mm_f32(dproj.t(), eh2))
        encoder[2].weight.grad.add_(mm_f32(edh2.t(), eh1))

        if isinstance(x_flat, tuple):
            encoder[0].weight.grad[:, :21].add_(mm_f32(edh1.t(), x_flat[0]))
            encoder[0].weight.grad[:, 21:].add_(mm_f32(edh1.t(), x_flat[1]))
        else:
            encoder[0].weight.grad.add_(mm_f32(edh1.t(), x_flat))

    def _accumulate_chunk(
        self,
        w:          _DuelDiscWeights,
        p_c:        torch.Tensor,
        b_c:        torch.Tensor,
        c_c:        torch.Tensor,
        l_c:        torch.Tensor,
        loss_scale: float
    ) -> None:
        nc = p_c.shape[0]
        mc = nc * self.window
        proj = self._proj_buf[:nc]
        b_flat = b_c.view(mc, 9)
        c_flat = c_c.view(mc, 2, 28)
        h0, h1, h2 = self.disc.heads[0], self.disc.heads[1], self.disc.heads[2]

        # Head 0: ego
        _fused_enc_proj_ego_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            c_c, p_c,
            w.ego.car.w0, w.ego.car.b0, w.ego.car.w1, w.ego.car.b1,
            w.ego.head.w_proj, w.ego.head.b_proj,
            proj, mc
        )
        self._backward_pairhead(h0.head, w.ego.head, proj, l_c, p_c, loss_scale)
        self._backward_encoder(
            h0.car_encoder, h0.head.projection.weight.grad,
            c_c, c_flat[:, 0, :21], w.ego.car, w.ego.head.w_proj,
            k_in=21, k_pad=32, src_stride=56, src_col_off=0,
            wp_stride=64, wp_col_off=0
        )

        # Head 1: ego-ball
        _fused_enc_proj_ego_ball_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            b_c, c_c, p_c,
            w.ego_ball.ball.w0, w.ego_ball.ball.b0, w.ego_ball.ball.w1, w.ego_ball.ball.b1,
            w.ego_ball.car.w0, w.ego_ball.car.b0, w.ego_ball.car.w1, w.ego_ball.car.b1,
            w.ego_ball.head.w_proj, w.ego_ball.head.b_proj,
            proj, mc
        )
        self._backward_pairhead(h1.head, w.ego_ball.head, proj, l_c, p_c, loss_scale)
        self._backward_encoder(
            h1.ball_encoder, h1.head.projection.weight.grad[:, :64],
            b_c, b_flat, w.ego_ball.ball, w.ego_ball.head.w_proj,
            k_in=9, k_pad=16, src_stride=9, src_col_off=0,
            wp_stride=128, wp_col_off=0
        )
        self._backward_encoder(
            h1.car_encoder, h1.head.projection.weight.grad[:, 64:],
            c_c, (c_flat[:, 0, :21], c_flat[:, 0, 22:25]),
            w.ego_ball.car, w.ego_ball.head.w_proj,
            k_in=24, k_pad=32, src_stride=56, src_col_off=0,
            wp_stride=128, wp_col_off=64, skip_21=True
        )

        # Head 2: global
        _fused_enc_proj_global_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            b_c, c_c, p_c,
            w.global_.ball.w0, w.global_.ball.b0, w.global_.ball.w1, w.global_.ball.b1,
            w.global_.car.w0, w.global_.car.b0, w.global_.car.w1, w.global_.car.b1,
            w.global_.head.w_proj, w.global_.head.b_proj,
            proj, mc
        )
        self._backward_pairhead(h2.head, w.global_.head, proj, l_c, p_c, loss_scale)
        self._backward_encoder(
            h2.ball_encoder, h2.head.projection.weight.grad[:, :64],
            b_c, b_flat, w.global_.ball, w.global_.head.w_proj,
            k_in=9, k_pad=16, src_stride=9, src_col_off=0,
            wp_stride=192, wp_col_off=0
        )
        self._backward_encoder(
            h2.car_encoder, h2.head.projection.weight.grad[:, 64:128],
            c_c, c_flat[:, 0, :], w.global_.car, w.global_.head.w_proj,
            k_in=28, k_pad=32, src_stride=56, src_col_off=0,
            wp_stride=192, wp_col_off=64
        )
        self._backward_encoder(
            h2.car_encoder, h2.head.projection.weight.grad[:, 128:],
            c_c, c_flat[:, 1, :], w.global_.car, w.global_.head.w_proj,
            k_in=28, k_pad=32, src_stride=56, src_col_off=28,
            wp_stride=192, wp_col_off=128
        )

    def _finish_batch_step(
        self,
        grads:      list[torch.Tensor],
        loss_scale: float
    ) -> torch.Tensor:
        torch._foreach_mul_(grads, loss_scale)
        norm = nn.utils.clip_grad_norm_(
            self.disc.parameters(),
            self.args.max_gradient_norm,
            error_if_nonfinite=False
        )
        check = torch.stack((self._loss_acc, norm))
        self._found_inf.logical_or_(~torch.isfinite(check).all())

        self.optimizer.found_inf = self._found_inf
        try:
            self.optimizer.step()
        finally:
            del self.optimizer.found_inf

        if self.target is not None:
            polyak_update(
                self.target, self.disc, self.args.discriminator_target_tau
            )

        return self._loss_acc

    def _run_full_batch_graph_body(self) -> torch.Tensor:
        grads = [p.grad for p in self.disc.parameters()]
        torch._foreach_zero_(grads)
        self._loss_acc.zero_()

        n_tot = 2 * self.batch_size
        loss_scale = 1.0 / (3.0 * n_tot)
        w = _pack_bf16_weights(self.disc)

        for c in range(n_tot // self.chunk_size):
            s0 = c * self.chunk_size
            s1 = s0 + self.chunk_size
            self._accumulate_chunk(
                w,
                self._pad_buf[s0:s1],
                self._ball_buf[s0:s1],
                self._cars_buf[s0:s1],
                self._chunk_labels,
                loss_scale
            )

        return self._finish_batch_step(grads, loss_scale)

    def _ensure_graph(self) -> None:
        if self._graph is not None:
            return

        # Warm up Triton autotuning without altering parameters or Adam state.
        saved_state = {k: v.clone() for k, v in self.disc.state_dict().items()}
        saved_opt = {
            p: {k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()}
            for p, s in self.optimizer.state.items()
        }
        saved_target = (
            {k: v.clone() for k, v in self.target.state_dict().items()}
            if self.target is not None else None
        )

        def warmup() -> None:
            self._found_inf.fill_(1.0)
            self._run_full_batch_graph_body()

        def restore() -> None:
            self.disc.load_state_dict(saved_state)
            _restore_optimizer_state(self.optimizer, saved_opt)

            if self.target is not None and saved_target is not None:
                self.target.load_state_dict(saved_target)

            self._found_inf.zero_()

        self._graph = capture_cuda_graph(
            self.device,
            self._run_full_batch_graph_body,
            warmup_fn=warmup,
            before_graph=restore
        )

    def _refresh_bf16_weights(self) -> _DuelDiscWeights:
        packed = _pack_bf16_weights(self.disc)
        if self._w_bf16 is None:
            self._w_bf16 = packed
        else:
            for dst, src in zip(_iter_tensors(self._w_bf16), _iter_tensors(packed)):
                dst.copy_(src)
        return self._w_bf16

    def _ensure_chunk_graph(self) -> None:
        if self._chunk_graph is not None:
            return

        w = self._refresh_bf16_weights()
        grads = [p.grad for p in self.disc.parameters()]

        def run_chunk() -> None:
            self._accumulate_chunk(
                w, self._c_pad, self._c_ball, self._c_cars,
                self._chunk_labels, 1.0
            )

        def reset_acc() -> None:
            torch._foreach_zero_(grads)
            self._loss_acc.zero_()

        def warmup() -> None:
            reset_acc()
            run_chunk()

        self._chunk_graph = capture_cuda_graph(
            self.device, run_chunk, warmup_fn=warmup, before_graph=reset_acc
        )

    def _replay_full_chunks(
        self,
        generated: torch.Tensor,
        expert:    torch.Tensor,
        n_full:    int,
        mirror:    bool,
        grads:     list[torch.Tensor]
    ) -> _DuelDiscWeights:
        self._encode_interleaved_pair(generated, expert, mirror)
        self._ensure_chunk_graph()
        w = self._refresh_bf16_weights()

        torch._foreach_zero_(grads)
        self._loss_acc.zero_()
        assert self._chunk_graph is not None

        for c in range(n_full):
            s0 = c * self.chunk_size
            s1 = s0 + self.chunk_size
            self._c_pad.copy_(self._pad_buf[s0:s1])
            self._c_ball.copy_(self._ball_buf[s0:s1])
            self._c_cars.copy_(self._cars_buf[s0:s1])
            self._chunk_graph.replay()

        return w

    def _accumulate_remainder(
        self,
        w:         _DuelDiscWeights,
        generated: torch.Tensor,
        expert:    torch.Tensor,
        mirror:    bool
    ) -> None:
        rem = len(generated)
        neg_lbl = -1.0 if self.is_amp else 0.0
        half = self.batch_size

        self._encode_frames(
            generated,
            self._pad_buf[:rem],
            self._ball_buf[:rem],
            self._cars_buf[:rem],
            mirror=mirror
        )
        self._encode_frames(
            expert,
            self._pad_buf[half : half + rem],
            self._ball_buf[half : half + rem],
            self._cars_buf[half : half + rem],
            pad_override=self._pad_buf[:rem],
            mirror=mirror
        )

        for start in range(0, rem, self.chunk_half):
            stop = min(start + self.chunk_half, rem)
            size = stop - start
            p_c = torch.cat((self._pad_buf[start:stop], self._pad_buf[half + start : half + stop]), 0)
            b_c = torch.cat((self._ball_buf[start:stop], self._ball_buf[half + start : half + stop]), 0)
            c_c = torch.cat((self._cars_buf[start:stop], self._cars_buf[half + start : half + stop]), 0)
            l_c = self._chunk_labels if size == self.chunk_half else torch.cat((
                torch.full((size,), neg_lbl, device=self.device),
                torch.ones(size, device=self.device)
            ))
            self._accumulate_chunk(w, p_c, b_c, c_c, l_c, 1.0)

    def _run_partial_batch(
        self,
        generated: torch.Tensor,
        expert:    torch.Tensor,
        mirror:    bool
    ) -> torch.Tensor:
        count = len(generated)
        grads = [p.grad for p in self.disc.parameters()]
        loss_scale = 1.0 / (6.0 * count)
        n_full = count // self.chunk_half if self.args.cuda_graphs else 0
        full_count = n_full * self.chunk_half

        if n_full:
            w = self._replay_full_chunks(
                generated[:full_count], expert[:full_count], n_full, mirror, grads
            )
        else:
            w = _pack_bf16_weights(self.disc)
            torch._foreach_zero_(grads)
            self._loss_acc.zero_()

        if full_count < count:
            self._accumulate_remainder(
                w, generated[full_count:], expert[full_count:], mirror
            )

        self._loss_acc.mul_(loss_scale)

        return self._finish_batch_step(grads, loss_scale)

    def _step_batch(
        self,
        generated: torch.Tensor,
        expert:    torch.Tensor,
        mirror:    bool
    ) -> torch.Tensor:
        can_graph = (
            len(generated) == self.batch_size
            and self.args.cuda_graphs
            and self.batch_size % self.chunk_half == 0
        )

        if not can_graph:
            return self._run_partial_batch(generated, expert, mirror)

        self._encode_interleaved_pair(generated, expert, mirror)
        self._ensure_graph()
        assert self._graph is not None
        self._graph.replay()

        return self._loss_acc

    def update(
        self,
        experts: ExpertDataset,
        scenes:  TransitionPairs,
        train:   torch.Tensor
    ) -> dict[str, float]:
        prepare_capturable_optimizer(
            self.optimizer, self.disc.parameters(), self.device, self._lr_tensors
        )
        self._found_inf.zero_()
        total = torch.zeros((), device=self.device)
        updates = 0
        mirror = self.args.discriminator_mirror

        for _ in range(self.args.discriminator_updates):
            order = train[torch.randperm(len(train), device=train.device)]

            for indices in order.split(self.batch_size):
                count = len(indices)

                if not count:
                    continue

                generated = scenes.pairs(indices)
                expert = experts.sample_raw(count)
                total += self._step_batch(generated, expert, mirror)
                updates += 1

        if self._found_inf.item():
            raise FloatingPointError(
                "non-finite discriminator loss/gradients; training stopped "
                "before corrupting a checkpoint"
            )

        return {"discriminator/train_loss": (total / max(updates, 1)).item()}

    def _eval_pairhead(
        self,
        proj:     torch.Tensor,
        hw:       _PairHeadWeights,
        logits:   torch.Tensor,
        head_idx: int,
        count:    int,
        in_dim:   int
    ) -> None:
        _fused_pairhead_fwd_kernel[lambda meta: (triton.cdiv(count, meta["BM"]),)](
            proj,
            hw.w0, hw.b0, hw.w1, hw.b1, hw.w2, hw.b2,
            logits, head_idx, 3, count, IN_DIM=in_dim
        )

    @torch.no_grad()
    def score_rewards(
        self,
        scenes:  TransitionPairs,
        rollout: Rollout
    ) -> dict[str, float]:
        model = self.target if self.target is not None else self.disc
        w = _pack_bf16_weights(model)
        in_dim = self.window * 65

        def eval_logits(generated: torch.Tensor) -> torch.Tensor:
            count = len(generated)
            pad = self._pad_buf[:count]
            ball = self._ball_buf[:count]
            cars = self._cars_buf[:count]
            self._encode_frames(generated, pad, ball, cars, mirror=False)

            m = count * self.window
            proj = self._proj_buf[:count]
            logits = self._logits_buf[:count]

            _fused_enc_proj_ego_kernel[lambda meta: (triton.cdiv(m, meta["BM"]),)](
                cars, pad,
                w.ego.car.w0, w.ego.car.b0, w.ego.car.w1, w.ego.car.b1,
                w.ego.head.w_proj, w.ego.head.b_proj,
                proj, m
            )
            self._eval_pairhead(proj, w.ego.head, logits, 0, count, in_dim)

            _fused_enc_proj_ego_ball_kernel[lambda meta: (triton.cdiv(m, meta["BM"]),)](
                ball, cars, pad,
                w.ego_ball.ball.w0, w.ego_ball.ball.b0, w.ego_ball.ball.w1, w.ego_ball.ball.b1,
                w.ego_ball.car.w0, w.ego_ball.car.b0, w.ego_ball.car.w1, w.ego_ball.car.b1,
                w.ego_ball.head.w_proj, w.ego_ball.head.b_proj,
                proj, m
            )
            self._eval_pairhead(proj, w.ego_ball.head, logits, 1, count, in_dim)

            _fused_enc_proj_global_kernel[lambda meta: (triton.cdiv(m, meta["BM"]),)](
                ball, cars, pad,
                w.global_.ball.w0, w.global_.ball.b0, w.global_.ball.w1, w.global_.ball.b1,
                w.global_.car.w0, w.global_.car.b0, w.global_.car.w1, w.global_.car.b1,
                w.global_.head.w_proj, w.global_.head.b_proj,
                proj, m
            )
            self._eval_pairhead(proj, w.global_.head, logits, 2, count, in_dim)

            return logits

        return score_imitation_rewards(scenes, rollout, self.args, eval_logits)
