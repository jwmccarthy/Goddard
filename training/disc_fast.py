"""Fused Triton SceneEncoder and SRAM-fused Discriminator kernels for 1v1 GAIfO."""

from __future__ import annotations

import math
from argparse import Namespace
from typing import TYPE_CHECKING

import torch
import triton
from torch import nn
from triton import language as tl
from triton.language.extra import libdevice

from replays.layout import (
    BALL_VELOCITY_SCALE,
    CAR_VELOCITY_SCALE,
    POSITION_SCALE,
)
from training.discriminator import (
    Discriminator,
    args_rewards,
    polyak_update,
)
from training.tensors import require_finite

if TYPE_CHECKING:
    from replays.dataset import ExpertDataset
    from training.imitation import TransitionPairs
    from training.rollout import Rollout


def _discriminator_layout(discriminator: Discriminator) -> str | None:
    scopes = tuple(head.scope for head in discriminator.heads)

    if scopes == ("ego", "global") and hasattr(discriminator.heads[0], "encoder"):
        return "legacy"

    if (
        scopes == ("ego", "ego-ball", "global")
        and hasattr(discriminator.heads[0], "car_encoder")
    ):
        return "nested"

    return None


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
    layout = _discriminator_layout(discriminator)

    return (
        features.n_cars == 2
        and not getattr(features, "legacy_pair", False)
        and layout is not None
        and args.discriminator_hidden_size == 128
        and args.discriminator_embedding_size == 64
        and args.discriminator_layers == 1
    )


# ---------------------------------------------------------------------------
# 1. Streaming Triton SceneEncoder (noise + mirror + integrate + relative)
# ---------------------------------------------------------------------------

@triton.jit
def _box_muller_4(seed, offset):
    r0, r1, r2, r3 = tl.randint4x(seed, offset)
    inv = 2.3283064365386963e-10
    u0 = (r0.to(tl.uint32).to(tl.float32) + 0.5) * inv
    u1 = (r1.to(tl.uint32).to(tl.float32) + 0.5) * inv
    u2 = (r2.to(tl.uint32).to(tl.float32) + 0.5) * inv
    u3 = (r3.to(tl.uint32).to(tl.float32) + 0.5) * inv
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
    kx = ax * inv
    ky = ay * inv
    kz = az * inv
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
def _rel_step(val, avail, has_ref, ref):
    first = avail & (~has_ref)
    new_ref = tl.where(first, val, ref)
    out = tl.where(first, val, tl.where(avail, val - ref, 0.0))

    return out, new_ref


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
    ROUND_BOOST:      tl.constexpr,
    CAR_ANG_VEL:      tl.constexpr,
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
        r_m = tl.randint(seed, rows)
        mx = tl.where((r_m & 1) != 0, -1.0, 1.0)
    else:
        mx = tl.full([BLOCK_N], 1.0, tl.float32)

    b_pavail = tl.zeros([BLOCK_N], dtype=tl.int1)
    b_px = tl.zeros([BLOCK_N], dtype=tl.float32)
    b_py = tl.zeros([BLOCK_N], dtype=tl.float32)
    b_pz = tl.zeros([BLOCK_N], dtype=tl.float32)
    b_pvx = tl.zeros([BLOCK_N], dtype=tl.float32)
    b_pvy = tl.zeros([BLOCK_N], dtype=tl.float32)
    b_pvz = tl.zeros([BLOCK_N], dtype=tl.float32)

    c0_pavail = tl.zeros([BLOCK_N], dtype=tl.int1)
    c0_px = tl.zeros([BLOCK_N], dtype=tl.float32)
    c0_py = tl.zeros([BLOCK_N], dtype=tl.float32)
    c0_pz = tl.zeros([BLOCK_N], dtype=tl.float32)
    c0_pvx = tl.zeros([BLOCK_N], dtype=tl.float32)
    c0_pvy = tl.zeros([BLOCK_N], dtype=tl.float32)
    c0_pvz = tl.zeros([BLOCK_N], dtype=tl.float32)

    c1_pavail = tl.zeros([BLOCK_N], dtype=tl.int1)
    c1_px = tl.zeros([BLOCK_N], dtype=tl.float32)
    c1_py = tl.zeros([BLOCK_N], dtype=tl.float32)
    c1_pz = tl.zeros([BLOCK_N], dtype=tl.float32)
    c1_pvx = tl.zeros([BLOCK_N], dtype=tl.float32)
    c1_pvy = tl.zeros([BLOCK_N], dtype=tl.float32)
    c1_pvz = tl.zeros([BLOCK_N], dtype=tl.float32)

    b_href = tl.zeros([BLOCK_N], dtype=tl.int1)
    rb_x = tl.zeros([BLOCK_N], dtype=tl.float32)
    rb_y = tl.zeros([BLOCK_N], dtype=tl.float32)
    rb_z = tl.zeros([BLOCK_N], dtype=tl.float32)
    rb_vx = tl.zeros([BLOCK_N], dtype=tl.float32)
    rb_vy = tl.zeros([BLOCK_N], dtype=tl.float32)
    rb_vz = tl.zeros([BLOCK_N], dtype=tl.float32)

    c0_href = tl.zeros([BLOCK_N], dtype=tl.int1)
    r0_x = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_y = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_z = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_vx = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_vy = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_vz = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_ax = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_ay = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_az = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_fx = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_fy = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_fz = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_ux = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_uy = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_uz = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_bst = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_brx = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_bry = tl.zeros([BLOCK_N], dtype=tl.float32)
    r0_brz = tl.zeros([BLOCK_N], dtype=tl.float32)

    c1_href = tl.zeros([BLOCK_N], dtype=tl.int1)
    r1_x = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_y = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_z = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_vx = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_vy = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_vz = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_ax = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_ay = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_az = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_fx = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_fy = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_fz = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_ux = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_uy = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_uz = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_bst = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_brx = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_bry = tl.zeros([BLOCK_N], dtype=tl.float32)
    r1_brz = tl.zeros([BLOCK_N], dtype=tl.float32)

    t1_href = tl.zeros([BLOCK_N], dtype=tl.int1)
    rt1_x = tl.zeros([BLOCK_N], dtype=tl.float32)
    rt1_y = tl.zeros([BLOCK_N], dtype=tl.float32)
    rt1_z = tl.zeros([BLOCK_N], dtype=tl.float32)

    zeros = tl.zeros([BLOCK_N], dtype=tl.float32)
    ones = tl.full([BLOCK_N], 1.0, tl.float32)
    neg_ones = tl.full([BLOCK_N], -1.0, tl.float32)

    for f in range(W):
        base = rows.to(tl.int64) * in_row_stride + f * in_frame_stride

        bx = tl.load(in_ptr + base + 0, mask=rmask, other=0.0).to(tl.float32)
        is_pad = bx != bx
        if HAS_PAD_OVERRIDE:
            if INTERLEAVE:
                ov_row = (
                    (rows // chunk_half) * (2 * chunk_half)
                    + (rows % chunk_half)
                )
            else:
                ov_row = rows
            ov = tl.load(
                pad_override_ptr + ov_row * W + f, mask=rmask, other=0
            ).to(tl.int1)
            is_pad = is_pad | ov
        live = ~is_pad

        by = tl.load(in_ptr + base + 1, mask=rmask, other=0.0).to(tl.float32)
        bz = tl.load(in_ptr + base + 2, mask=rmask, other=0.0).to(tl.float32)
        bvx = tl.load(in_ptr + base + 3, mask=rmask, other=0.0).to(tl.float32)
        bvy = tl.load(in_ptr + base + 4, mask=rmask, other=0.0).to(tl.float32)
        bvz = tl.load(in_ptr + base + 5, mask=rmask, other=0.0).to(tl.float32)

        c0x = tl.load(in_ptr + base + 9, mask=rmask, other=0.0).to(tl.float32)
        c0y = tl.load(in_ptr + base + 10, mask=rmask, other=0.0).to(tl.float32)
        c0z = tl.load(in_ptr + base + 11, mask=rmask, other=0.0).to(tl.float32)
        c0vx = tl.load(in_ptr + base + 12, mask=rmask, other=0.0).to(tl.float32)
        c0vy = tl.load(in_ptr + base + 13, mask=rmask, other=0.0).to(tl.float32)
        c0vz = tl.load(in_ptr + base + 14, mask=rmask, other=0.0).to(tl.float32)
        if CAR_ANG_VEL:
            c0ax = tl.load(in_ptr + base + 15, mask=rmask, other=0.0).to(
                tl.float32
            )
            c0ay = tl.load(in_ptr + base + 16, mask=rmask, other=0.0).to(
                tl.float32
            )
            c0az = tl.load(in_ptr + base + 17, mask=rmask, other=0.0).to(
                tl.float32
            )
        else:
            c0ax = zeros
            c0ay = zeros
            c0az = zeros
        c0fx = tl.load(in_ptr + base + 18, mask=rmask, other=0.0).to(tl.float32)
        c0fy = tl.load(in_ptr + base + 19, mask=rmask, other=0.0).to(tl.float32)
        c0fz = tl.load(in_ptr + base + 20, mask=rmask, other=0.0).to(tl.float32)
        c0ux = tl.load(in_ptr + base + 21, mask=rmask, other=0.0).to(tl.float32)
        c0uy = tl.load(in_ptr + base + 22, mask=rmask, other=0.0).to(tl.float32)
        c0uz = tl.load(in_ptr + base + 23, mask=rmask, other=0.0).to(tl.float32)
        c0bst = tl.load(in_ptr + base + 24, mask=rmask, other=0.0).to(
            tl.float32
        )
        c0demo_raw = tl.load(in_ptr + base + 26, mask=rmask, other=0.0).to(
            tl.float32
        )
        c0demo = live & (c0demo_raw > 0.5)

        c1x = tl.load(in_ptr + base + 30, mask=rmask, other=0.0).to(tl.float32)
        c1y = tl.load(in_ptr + base + 31, mask=rmask, other=0.0).to(tl.float32)
        c1z = tl.load(in_ptr + base + 32, mask=rmask, other=0.0).to(tl.float32)
        c1vx = tl.load(in_ptr + base + 33, mask=rmask, other=0.0).to(tl.float32)
        c1vy = tl.load(in_ptr + base + 34, mask=rmask, other=0.0).to(tl.float32)
        c1vz = tl.load(in_ptr + base + 35, mask=rmask, other=0.0).to(tl.float32)
        if CAR_ANG_VEL:
            c1ax = tl.load(in_ptr + base + 36, mask=rmask, other=0.0).to(
                tl.float32
            )
            c1ay = tl.load(in_ptr + base + 37, mask=rmask, other=0.0).to(
                tl.float32
            )
            c1az = tl.load(in_ptr + base + 38, mask=rmask, other=0.0).to(
                tl.float32
            )
        else:
            c1ax = zeros
            c1ay = zeros
            c1az = zeros
        c1fx = tl.load(in_ptr + base + 39, mask=rmask, other=0.0).to(tl.float32)
        c1fy = tl.load(in_ptr + base + 40, mask=rmask, other=0.0).to(tl.float32)
        c1fz = tl.load(in_ptr + base + 41, mask=rmask, other=0.0).to(tl.float32)
        c1ux = tl.load(in_ptr + base + 42, mask=rmask, other=0.0).to(tl.float32)
        c1uy = tl.load(in_ptr + base + 43, mask=rmask, other=0.0).to(tl.float32)
        c1uz = tl.load(in_ptr + base + 44, mask=rmask, other=0.0).to(tl.float32)
        c1bst = tl.load(in_ptr + base + 45, mask=rmask, other=0.0).to(
            tl.float32
        )
        c1demo_raw = tl.load(in_ptr + base + 47, mask=rmask, other=0.0).to(
            tl.float32
        )
        c1demo = live & (c1demo_raw > 0.5)

        if DO_NOISE:
            rng_stride = 9 if CAR_ANG_VEL else 7
            rng_base = (rows * W + f) * rng_stride
            n0, n1, n2, n3 = _box_muller_4(seed, rng_base + 0)
            n4, n5, n6, n7 = _box_muller_4(seed, rng_base + 1)
            n8, n9, n10, n11 = _box_muller_4(seed, rng_base + 2)
            n12, n13, n14, n15 = _box_muller_4(seed, rng_base + 3)
            n16, n17, n18, n19 = _box_muller_4(seed, rng_base + 4)
            n20, n21, n22, n23 = _box_muller_4(seed, rng_base + 5)
            n24, n25, n26, n27 = _box_muller_4(seed, rng_base + 6)

            bx += n0 * motion_scale
            by += n1 * motion_scale
            bz += n2 * motion_scale
            bvx += n3 * motion_scale
            bvy += n4 * motion_scale
            bvz += n5 * motion_scale

            c0x += n6 * motion_scale
            c0y += n7 * motion_scale
            c0z += n8 * motion_scale
            c0vx += n9 * motion_scale
            c0vy += n10 * motion_scale
            c0vz += n11 * motion_scale

            c1x += n12 * motion_scale
            c1y += n13 * motion_scale
            c1z += n14 * motion_scale
            c1vx += n15 * motion_scale
            c1vy += n16 * motion_scale
            c1vz += n17 * motion_scale

            if CAR_ANG_VEL:
                n28, n29, n30, n31 = _box_muller_4(seed, rng_base + 7)
                n32, n33, _, _ = _box_muller_4(seed, rng_base + 8)
                c0ax += n28 * motion_scale
                c0ay += n29 * motion_scale
                c0az += n30 * motion_scale
                c1ax += n31 * motion_scale
                c1ay += n32 * motion_scale
                c1az += n33 * motion_scale

            c0fx, c0fy, c0fz, c0ux, c0uy, c0uz = _rodrigues_pair(
                c0fx, c0fy, c0fz, c0ux, c0uy, c0uz,
                n18, n19, n20, n21 * angular_scale
            )
            c1fx, c1fy, c1fz, c1ux, c1uy, c1uz = _rodrigues_pair(
                c1fx, c1fy, c1fz, c1ux, c1uy, c1uz,
                n22, n23, n24, n25 * angular_scale
            )

            c0bst = tl.where(live & (~c0demo), c0bst + n26 * boost_scale, c0bst)
            c1bst = tl.where(live & (~c1demo), c1bst + n27 * boost_scale, c1bst)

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
            if CAR_ANG_VEL:
                c0ay *= mx
                c0az *= mx
                c1ay *= mx
                c1az *= mx

        c0_avail = live & (~c0demo)
        c1_avail = live & (~c1demo)

        bx = tl.where(live, bx, 0.0)
        by = tl.where(live, by, 0.0)
        bz = tl.where(live, bz, 0.0)
        bvx = tl.where(live, bvx, 0.0)
        bvy = tl.where(live, bvy, 0.0)
        bvz = tl.where(live, bvz, 0.0)

        c0x = tl.where(c0_avail, c0x, 0.0)
        c0y = tl.where(c0_avail, c0y, 0.0)
        c0z = tl.where(c0_avail, c0z, 0.0)
        c0vx = tl.where(c0_avail, c0vx, 0.0)
        c0vy = tl.where(c0_avail, c0vy, 0.0)
        c0vz = tl.where(c0_avail, c0vz, 0.0)
        if CAR_ANG_VEL:
            c0ax = tl.where(c0_avail, c0ax, 0.0)
            c0ay = tl.where(c0_avail, c0ay, 0.0)
            c0az = tl.where(c0_avail, c0az, 0.0)
        c0fx = tl.where(c0_avail, c0fx, 0.0)
        c0fy = tl.where(c0_avail, c0fy, 0.0)
        c0fz = tl.where(c0_avail, c0fz, 0.0)
        c0ux = tl.where(c0_avail, c0ux, 0.0)
        c0uy = tl.where(c0_avail, c0uy, 0.0)
        c0uz = tl.where(c0_avail, c0uz, 0.0)
        c0bst = tl.where(c0_avail & DO_BOOST, c0bst, 0.0)

        c1x = tl.where(c1_avail, c1x, 0.0)
        c1y = tl.where(c1_avail, c1y, 0.0)
        c1z = tl.where(c1_avail, c1z, 0.0)
        c1vx = tl.where(c1_avail, c1vx, 0.0)
        c1vy = tl.where(c1_avail, c1vy, 0.0)
        c1vz = tl.where(c1_avail, c1vz, 0.0)
        if CAR_ANG_VEL:
            c1ax = tl.where(c1_avail, c1ax, 0.0)
            c1ay = tl.where(c1_avail, c1ay, 0.0)
            c1az = tl.where(c1_avail, c1az, 0.0)
        c1fx = tl.where(c1_avail, c1fx, 0.0)
        c1fy = tl.where(c1_avail, c1fy, 0.0)
        c1fz = tl.where(c1_avail, c1fz, 0.0)
        c1ux = tl.where(c1_avail, c1ux, 0.0)
        c1uy = tl.where(c1_avail, c1uy, 0.0)
        c1uz = tl.where(c1_avail, c1uz, 0.0)
        c1bst = tl.where(c1_avail & DO_BOOST, c1bst, 0.0)

        if INTEGRATE_POS:
            b_link = b_pavail & live
            bx = tl.where(b_link, b_px + (b_pvx + bvx) * b_sx, bx)
            by = tl.where(b_link, b_py + (b_pvy + bvy) * b_sy, by)
            bz = tl.where(b_link, b_pz + (b_pvz + bvz) * b_sz, bz)
            b_px, b_py, b_pz = bx, by, bz
            b_pvx, b_pvy, b_pvz = bvx, bvy, bvz
            b_pavail = live

            c0_link = c0_pavail & c0_avail
            c0x = tl.where(c0_link, c0_px + (c0_pvx + c0vx) * c_sx, c0x)
            c0y = tl.where(c0_link, c0_py + (c0_pvy + c0vy) * c_sy, c0y)
            c0z = tl.where(c0_link, c0_pz + (c0_pvz + c0vz) * c_sz, c0z)
            c0_px, c0_py, c0_pz = c0x, c0y, c0z
            c0_pvx, c0_pvy, c0_pvz = c0vx, c0vy, c0vz
            c0_pavail = c0_avail

            c1_link = c1_pavail & c1_avail
            c1x = tl.where(c1_link, c1_px + (c1_pvx + c1vx) * c_sx, c1x)
            c1y = tl.where(c1_link, c1_py + (c1_pvy + c1vy) * c_sy, c1y)
            c1z = tl.where(c1_link, c1_pz + (c1_pvz + c1vz) * c_sz, c1z)
            c1_px, c1_py, c1_pz = c1x, c1y, c1z
            c1_pvx, c1_pvy, c1_pvz = c1vx, c1vy, c1vz
            c1_pavail = c1_avail

        obx, rb_x = _rel_step(bx, live, b_href, rb_x)
        oby, rb_y = _rel_step(by, live, b_href, rb_y)
        obz, rb_z = _rel_step(bz, live, b_href, rb_z)
        obvx, rb_vx = _rel_step(bvx, live, b_href, rb_vx)
        obvy, rb_vy = _rel_step(bvy, live, b_href, rb_vy)
        obvz, rb_vz = _rel_step(bvz, live, b_href, rb_vz)
        b_href = b_href | live

        o0x, r0_x = _rel_step(c0x, c0_avail, c0_href, r0_x)
        o0y, r0_y = _rel_step(c0y, c0_avail, c0_href, r0_y)
        o0z, r0_z = _rel_step(c0z, c0_avail, c0_href, r0_z)
        o0vx, r0_vx = _rel_step(c0vx, c0_avail, c0_href, r0_vx)
        o0vy, r0_vy = _rel_step(c0vy, c0_avail, c0_href, r0_vy)
        o0vz, r0_vz = _rel_step(c0vz, c0_avail, c0_href, r0_vz)
        if CAR_ANG_VEL:
            o0ax, r0_ax = _rel_step(c0ax, c0_avail, c0_href, r0_ax)
            o0ay, r0_ay = _rel_step(c0ay, c0_avail, c0_href, r0_ay)
            o0az, r0_az = _rel_step(c0az, c0_avail, c0_href, r0_az)
        else:
            o0ax = zeros
            o0ay = zeros
            o0az = zeros
        o0fx, r0_fx = _rel_step(c0fx, c0_avail, c0_href, r0_fx)
        o0fy, r0_fy = _rel_step(c0fy, c0_avail, c0_href, r0_fy)
        o0fz, r0_fz = _rel_step(c0fz, c0_avail, c0_href, r0_fz)
        o0ux, r0_ux = _rel_step(c0ux, c0_avail, c0_href, r0_ux)
        o0uy, r0_uy = _rel_step(c0uy, c0_avail, c0_href, r0_uy)
        o0uz, r0_uz = _rel_step(c0uz, c0_avail, c0_href, r0_uz)
        o0bst, r0_bst = _rel_step(c0bst, c0_avail, c0_href, r0_bst)
        if ROUND_BOOST:
            o0bst = libdevice.rint(o0bst * 100.0) / 100.0
        o0brx, r0_brx = _rel_step(bx - c0x, c0_avail, c0_href, r0_brx)
        o0bry, r0_bry = _rel_step(by - c0y, c0_avail, c0_href, r0_bry)
        o0brz, r0_brz = _rel_step(bz - c0z, c0_avail, c0_href, r0_brz)
        c0_href = c0_href | c0_avail

        o1x, r1_x = _rel_step(c1x, c1_avail, c1_href, r1_x)
        o1y, r1_y = _rel_step(c1y, c1_avail, c1_href, r1_y)
        o1z, r1_z = _rel_step(c1z, c1_avail, c1_href, r1_z)
        o1vx, r1_vx = _rel_step(c1vx, c1_avail, c1_href, r1_vx)
        o1vy, r1_vy = _rel_step(c1vy, c1_avail, c1_href, r1_vy)
        o1vz, r1_vz = _rel_step(c1vz, c1_avail, c1_href, r1_vz)
        if CAR_ANG_VEL:
            o1ax, r1_ax = _rel_step(c1ax, c1_avail, c1_href, r1_ax)
            o1ay, r1_ay = _rel_step(c1ay, c1_avail, c1_href, r1_ay)
            o1az, r1_az = _rel_step(c1az, c1_avail, c1_href, r1_az)
        else:
            o1ax = zeros
            o1ay = zeros
            o1az = zeros
        o1fx, r1_fx = _rel_step(c1fx, c1_avail, c1_href, r1_fx)
        o1fy, r1_fy = _rel_step(c1fy, c1_avail, c1_href, r1_fy)
        o1fz, r1_fz = _rel_step(c1fz, c1_avail, c1_href, r1_fz)
        o1ux, r1_ux = _rel_step(c1ux, c1_avail, c1_href, r1_ux)
        o1uy, r1_uy = _rel_step(c1uy, c1_avail, c1_href, r1_uy)
        o1uz, r1_uz = _rel_step(c1uz, c1_avail, c1_href, r1_uz)
        o1bst, r1_bst = _rel_step(c1bst, c1_avail, c1_href, r1_bst)
        if ROUND_BOOST:
            o1bst = libdevice.rint(o1bst * 100.0) / 100.0
        o1brx, r1_brx = _rel_step(bx - c1x, c1_avail, c1_href, r1_brx)
        o1bry, r1_bry = _rel_step(by - c1y, c1_avail, c1_href, r1_bry)
        o1brz, r1_brz = _rel_step(bz - c1z, c1_avail, c1_href, r1_brz)
        c1_href = c1_href | c1_avail

        t1_avail = c1_avail & c0_avail
        ot1x, rt1_x = _rel_step(c1x - c0x, t1_avail, t1_href, rt1_x)
        ot1y, rt1_y = _rel_step(c1y - c0y, t1_avail, t1_href, rt1_y)
        ot1z, rt1_z = _rel_step(c1z - c0z, t1_avail, t1_href, rt1_z)
        t1_href = t1_href | t1_avail

        frame_idx = out_rows.to(tl.int64) * W + f
        tl.store(out_pad_ptr + frame_idx, is_pad, mask=rmask)

        b_out = frame_idx * 9
        tl.store(out_ball_ptr + b_out + 0, obx.to(tl.bfloat16), mask=rmask)
        tl.store(out_ball_ptr + b_out + 1, oby.to(tl.bfloat16), mask=rmask)
        tl.store(out_ball_ptr + b_out + 2, obz.to(tl.bfloat16), mask=rmask)
        tl.store(out_ball_ptr + b_out + 3, obvx.to(tl.bfloat16), mask=rmask)
        tl.store(out_ball_ptr + b_out + 4, obvy.to(tl.bfloat16), mask=rmask)
        tl.store(out_ball_ptr + b_out + 5, obvz.to(tl.bfloat16), mask=rmask)
        tl.store(out_ball_ptr + b_out + 6, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_ball_ptr + b_out + 7, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_ball_ptr + b_out + 8, zeros.to(tl.bfloat16), mask=rmask)

        c0_out = frame_idx * 56
        tl.store(out_cars_ptr + c0_out + 0, o0x.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 1, o0y.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 2, o0z.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 3, o0vx.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 4, o0vy.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 5, o0vz.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 6, o0ax.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 7, o0ay.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 8, o0az.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 9, o0fx.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 10, o0fy.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 11, o0fz.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 12, o0ux.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 13, o0uy.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 14, o0uz.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 15, o0bst.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 16, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 17, c0demo.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 18, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 19, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 20, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 21, ones.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 22, o0brx.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 23, o0bry.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 24, o0brz.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 25, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 26, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c0_out + 27, zeros.to(tl.bfloat16), mask=rmask)

        c1_out = c0_out + 28
        tl.store(out_cars_ptr + c1_out + 0, o1x.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 1, o1y.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 2, o1z.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 3, o1vx.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 4, o1vy.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 5, o1vz.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 6, o1ax.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 7, o1ay.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 8, o1az.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 9, o1fx.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 10, o1fy.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 11, o1fz.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 12, o1ux.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 13, o1uy.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 14, o1uz.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 15, o1bst.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 16, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 17, c1demo.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 18, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 19, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 20, zeros.to(tl.bfloat16), mask=rmask)
        tl.store(
            out_cars_ptr + c1_out + 21, neg_ones.to(tl.bfloat16), mask=rmask
        )
        tl.store(out_cars_ptr + c1_out + 22, o1brx.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 23, o1bry.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 24, o1brz.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 25, ot1x.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 26, ot1y.to(tl.bfloat16), mask=rmask)
        tl.store(out_cars_ptr + c1_out + 27, ot1z.to(tl.bfloat16), mask=rmask)


# ---------------------------------------------------------------------------
# 2. SRAM-Fused Encoder + Projection + PairHead Kernels (Forward & Backward)
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BM": 64}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=8),
    ],
    key=[]
)
@triton.jit
def _fused_enc_proj_legacy_ego_kernel(
    cars_ptr,
    pad_ptr,
    w0_ptr,
    b0_ptr,
    w1_ptr,
    b1_ptr,
    wp_ptr,
    bp_ptr,
    out_ptr,
    M,
    BM: tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mask_m = rm < M
    rk = tl.arange(0, 32)
    mk = rk < 28
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)

    src_col = tl.where(
        rk < 21,
        rk,
        tl.where(rk < 24, rk + 1, tl.where(rk < 27, rk + 29, 45))
    )
    x = tl.load(
        cars_ptr + rm[:, None] * 56 + src_col[None, :],
        mask=mask_m[:, None] & mk[None, :],
        other=0.0
    )
    w0 = tl.load(
        w0_ptr + rh[None, :] * 28 + rk[:, None],
        mask=mk[:, None],
        other=0.0
    )
    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    h1 = tl.maximum(tl.dot(x, w0) + b0[None, :], 0.0).to(tl.bfloat16)

    w1 = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2 = tl.maximum(tl.dot(h1, w1) + b1[None, :], 0.0).to(tl.bfloat16)

    wp = tl.load(wp_ptr + ro[None, :] * 64 + ro[:, None])
    bp = tl.load(bp_ptr + ro).to(tl.float32)
    proj = tl.dot(h2, wp) + bp[None, :]

    is_pad = tl.load(pad_ptr + rm, mask=mask_m, other=0).to(tl.int1)
    live = (~is_pad).to(tl.float32)
    proj = tl.where(is_pad[:, None], 0.0, proj)

    tl.store(
        out_ptr + rm[:, None] * 65 + ro[None, :],
        proj.to(tl.bfloat16),
        mask=mask_m[:, None]
    )
    tl.store(out_ptr + rm * 65 + 64, live.to(tl.bfloat16), mask=mask_m)


@triton.autotune(
    configs=[
        triton.Config({"BM": 64}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=8),
    ],
    key=[]
)
@triton.jit
def _fused_enc_proj_ego_kernel(
    cars_ptr,
    pad_ptr,
    w0_ptr,
    b0_ptr,
    w1_ptr,
    b1_ptr,
    wp_ptr,
    bp_ptr,
    out_ptr,
    M,
    BM: tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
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
    w0 = tl.load(
        w0_ptr + rh[None, :] * 21 + rk[:, None],
        mask=mk[:, None],
        other=0.0
    )
    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    h1 = tl.maximum(tl.dot(x, w0) + b0[None, :], 0.0).to(tl.bfloat16)

    w1 = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2 = tl.maximum(tl.dot(h1, w1) + b1[None, :], 0.0).to(tl.bfloat16)

    wp = tl.load(wp_ptr + ro[None, :] * 64 + ro[:, None])
    bp = tl.load(bp_ptr + ro).to(tl.float32)
    proj = tl.dot(h2, wp) + bp[None, :]

    is_pad = tl.load(pad_ptr + rm, mask=mask_m, other=0).to(tl.int1)
    live = (~is_pad).to(tl.float32)
    proj = tl.where(is_pad[:, None], 0.0, proj)

    tl.store(
        out_ptr + rm[:, None] * 65 + ro[None, :],
        proj.to(tl.bfloat16),
        mask=mask_m[:, None]
    )
    tl.store(out_ptr + rm * 65 + 64, live.to(tl.bfloat16), mask=mask_m)


@triton.autotune(
    configs=[
        triton.Config({"BM": 64}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=8),
    ],
    key=[]
)
@triton.jit
def _fused_enc_proj_ego_ball_kernel(
    ball_ptr,
    cars_ptr,
    pad_ptr,
    bw0_ptr,
    bb0_ptr,
    bw1_ptr,
    bb1_ptr,
    cw0_ptr,
    cb0_ptr,
    cw1_ptr,
    cb1_ptr,
    wp_ptr,
    bp_ptr,
    out_ptr,
    M,
    BM: tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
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
    bw0 = tl.load(
        bw0_ptr + rh[None, :] * 9 + rkb[:, None],
        mask=mkb[:, None],
        other=0.0
    )
    bb0 = tl.load(bb0_ptr + rh).to(tl.float32)
    hb1 = tl.maximum(tl.dot(xb, bw0) + bb0[None, :], 0.0).to(tl.bfloat16)
    bw1 = tl.load(bw1_ptr + ro[None, :] * 128 + rh[:, None])
    bb1 = tl.load(bb1_ptr + ro).to(tl.float32)
    hb2 = tl.maximum(tl.dot(hb1, bw1) + bb1[None, :], 0.0).to(tl.bfloat16)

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
    cw0 = tl.load(
        cw0_ptr + rh[None, :] * 24 + rkc[:, None],
        mask=mkc[:, None],
        other=0.0
    )
    cb0 = tl.load(cb0_ptr + rh).to(tl.float32)
    hc1 = tl.maximum(tl.dot(xc, cw0) + cb0[None, :], 0.0).to(tl.bfloat16)
    cw1 = tl.load(cw1_ptr + ro[None, :] * 128 + rh[:, None])
    cb1 = tl.load(cb1_ptr + ro).to(tl.float32)
    hc2 = tl.maximum(tl.dot(hc1, cw1) + cb1[None, :], 0.0).to(tl.bfloat16)

    wpc = tl.load(wp_ptr + ro[None, :] * 128 + (64 + ro)[:, None])
    proj = tl.dot(hc2, wpc, proj)

    is_pad = tl.load(pad_ptr + rm, mask=mask_m, other=0).to(tl.int1)
    live = (~is_pad).to(tl.float32)
    proj = tl.where(is_pad[:, None], 0.0, proj)

    tl.store(
        out_ptr + rm[:, None] * 65 + ro[None, :],
        proj.to(tl.bfloat16),
        mask=mask_m[:, None]
    )
    tl.store(out_ptr + rm * 65 + 64, live.to(tl.bfloat16), mask=mask_m)


@triton.autotune(
    configs=[
        triton.Config({"BM": 64}, num_stages=2, num_warps=4),
        triton.Config({"BM": 64}, num_stages=2, num_warps=8),
        triton.Config({"BM": 128}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=8),
    ],
    key=[]
)
@triton.jit
def _fused_enc_proj_global_kernel(
    ball_ptr,
    cars_ptr,
    pad_ptr,
    bw0_ptr,
    bb0_ptr,
    bw1_ptr,
    bb1_ptr,
    cw0_ptr,
    cb0_ptr,
    cw1_ptr,
    cb1_ptr,
    wp_ptr,
    bp_ptr,
    out_ptr,
    M,
    BM: tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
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
    bw0 = tl.load(
        bw0_ptr + rh[None, :] * 9 + rkb[:, None],
        mask=mkb[:, None],
        other=0.0
    )
    bb0 = tl.load(bb0_ptr + rh).to(tl.float32)
    hb1 = tl.maximum(tl.dot(xb, bw0) + bb0[None, :], 0.0).to(tl.bfloat16)
    bw1 = tl.load(bw1_ptr + ro[None, :] * 128 + rh[:, None])
    bb1 = tl.load(bb1_ptr + ro).to(tl.float32)
    hb2 = tl.maximum(tl.dot(hb1, bw1) + bb1[None, :], 0.0).to(tl.bfloat16)

    wpb = tl.load(wp_ptr + ro[None, :] * 192 + ro[:, None])
    bp = tl.load(bp_ptr + ro).to(tl.float32)
    proj = tl.dot(hb2, wpb) + bp[None, :]

    rkc = tl.arange(0, 32)
    mkc = rkc < 28

    xc0 = tl.load(
        cars_ptr + rm[:, None] * 56 + rkc[None, :],
        mask=mask_m[:, None] & mkc[None, :],
        other=0.0
    )
    cw0_a = tl.load(
        cw0_ptr + rh[None, :] * 28 + rkc[:, None],
        mask=mkc[:, None],
        other=0.0
    )
    cb0_a = tl.load(cb0_ptr + rh).to(tl.float32)
    hc01 = tl.maximum(tl.dot(xc0, cw0_a) + cb0_a[None, :], 0.0).to(tl.bfloat16)
    cw1_a = tl.load(cw1_ptr + ro[None, :] * 128 + rh[:, None])
    cb1_a = tl.load(cb1_ptr + ro).to(tl.float32)
    hc02 = tl.maximum(tl.dot(hc01, cw1_a) + cb1_a[None, :], 0.0).to(tl.bfloat16)
    wpc0 = tl.load(wp_ptr + ro[None, :] * 192 + (64 + ro)[:, None])
    proj = tl.dot(hc02, wpc0, proj)

    xc1 = tl.load(
        cars_ptr + rm[:, None] * 56 + (28 + rkc)[None, :],
        mask=mask_m[:, None] & mkc[None, :],
        other=0.0
    )
    cw0_b = tl.load(
        cw0_ptr + rh[None, :] * 28 + rkc[:, None],
        mask=mkc[:, None],
        other=0.0
    )
    cb0_b = tl.load(cb0_ptr + rh).to(tl.float32)
    hc11 = tl.maximum(tl.dot(xc1, cw0_b) + cb0_b[None, :], 0.0).to(tl.bfloat16)
    cw1_b = tl.load(cw1_ptr + ro[None, :] * 128 + rh[:, None])
    cb1_b = tl.load(cb1_ptr + ro).to(tl.float32)
    hc12 = tl.maximum(tl.dot(hc11, cw1_b) + cb1_b[None, :], 0.0).to(tl.bfloat16)
    wpc1 = tl.load(wp_ptr + ro[None, :] * 192 + (128 + ro)[:, None])
    proj = tl.dot(hc12, wpc1, proj)

    is_pad = tl.load(pad_ptr + rm, mask=mask_m, other=0).to(tl.int1)
    live = (~is_pad).to(tl.float32)
    proj = tl.where(is_pad[:, None], 0.0, proj)

    tl.store(
        out_ptr + rm[:, None] * 65 + ro[None, :],
        proj.to(tl.bfloat16),
        mask=mask_m[:, None]
    )
    tl.store(out_ptr + rm * 65 + 64, live.to(tl.bfloat16), mask=mask_m)


@triton.autotune(
    configs=[
        triton.Config({"BM": 64}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=8),
    ],
    key=["IN_DIM"]
)
@triton.jit
def _fused_pairhead_fwd_kernel(
    x_ptr,
    w0_ptr,
    b0_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    out_ptr,
    head_idx,
    num_heads,
    N,
    IN_DIM: tl.constexpr,
    BM:     tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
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
        w0 = tl.load(
            w0_ptr + rh[None, :] * IN_DIM + rk[:, None],
            mask=mk[:, None],
            other=0.0
        )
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
    configs=[
        triton.Config({"BM": 64}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=8),
    ],
    key=["IN_DIM", "IS_AMP"],
    reset_to_zero=[
        "loss_ptr", "dw2_ptr", "db2_ptr", "db1_ptr", "db0_ptr", "dbproj_ptr"
    ]
)
@triton.jit
def _pairhead_fwd_dgrad_kernel(
    x_ptr,
    labels_ptr,
    pad_ptr,
    w0_ptr,
    b0_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    h1_ptr,
    h2_ptr,
    dh1_ptr,
    dh2_ptr,
    dproj_ptr,
    loss_ptr,
    dw2_ptr,
    db2_ptr,
    db1_ptr,
    db0_ptr,
    dbproj_ptr,
    N,
    loss_scale,
    W_LEN:  tl.constexpr,
    IN_DIM: tl.constexpr,
    IS_AMP: tl.constexpr,
    BM:     tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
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
        w0 = tl.load(
            w0_ptr + rh[None, :] * IN_DIM + rk[:, None],
            mask=mk[:, None],
            other=0.0
        )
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
    tl.store(
        dh1_ptr + rm[:, None] * 128 + rh[None, :], dh1, mask=mask_m[:, None]
    )
    tl.atomic_add(db0_ptr + rh, tl.sum(dh1_f, axis=0))

    for f in tl.static_range(W_LEN):
        col_off = f * 65 + ro
        w0_f = tl.load(w0_ptr + rh[:, None] * IN_DIM + col_off[None, :])
        dp = tl.dot(dh1, w0_f)
        is_pad = tl.load(
            pad_ptr + rm * W_LEN + f, mask=mask_m, other=0
        ).to(tl.int1)
        dp = tl.where(mask_m[:, None] & (~is_pad[:, None]), dp, 0.0)
        tl.atomic_add(dbproj_ptr + ro, tl.sum(dp, axis=0))
        out_m = rm * W_LEN + f
        tl.store(
            dproj_ptr + out_m[:, None] * 64 + ro[None, :],
            dp.to(tl.bfloat16),
            mask=mask_m[:, None]
        )


@triton.autotune(
    configs=[
        triton.Config({"BM": 64}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128}, num_stages=2, num_warps=8),
    ],
    key=["K_IN", "SRC_STRIDE", "COL_MODE"],
    reset_to_zero=["db1_ptr", "db0_ptr"]
)
@triton.jit
def _enc_bwd_recomp_kernel(
    x_ptr,
    dproj_ptr,
    w0_ptr,
    b0_ptr,
    w1_ptr,
    b1_ptr,
    wp_ptr,
    h1_ptr,
    h2_ptr,
    dh1_ptr,
    dh2_ptr,
    db1_ptr,
    db0_ptr,
    M,
    K_IN:        tl.constexpr,
    K_PAD:       tl.constexpr,
    SRC_STRIDE:  tl.constexpr,
    SRC_COL_OFF: tl.constexpr,
    COL_MODE:    tl.constexpr,
    WP_STRIDE:   tl.constexpr,
    WP_COL_OFF:  tl.constexpr,
    BM:          tl.constexpr
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mask_m = rm < M
    rk = tl.arange(0, K_PAD)
    mk = rk < K_IN
    rh = tl.arange(0, 128)
    ro = tl.arange(0, 64)

    if COL_MODE == 1:
        src_col = SRC_COL_OFF + tl.where(rk < 21, rk, rk + 1)
    elif COL_MODE == 2:
        src_col = tl.where(
            rk < 21,
            rk,
            tl.where(rk < 24, rk + 1, tl.where(rk < 27, rk + 29, 45))
        )
    else:
        src_col = SRC_COL_OFF + rk

    x = tl.load(
        x_ptr + rm[:, None] * SRC_STRIDE + src_col[None, :],
        mask=mask_m[:, None] & mk[None, :],
        other=0.0
    )
    w0_t = tl.load(
        w0_ptr + rh[None, :] * K_IN + rk[:, None],
        mask=mk[:, None],
        other=0.0
    )
    b0 = tl.load(b0_ptr + rh).to(tl.float32)
    h1_f = tl.maximum(tl.dot(x, w0_t) + b0[None, :], 0.0)
    h1 = h1_f.to(tl.bfloat16)
    tl.store(h1_ptr + rm[:, None] * 128 + rh[None, :], h1, mask=mask_m[:, None])

    w1_t = tl.load(w1_ptr + ro[None, :] * 128 + rh[:, None])
    b1 = tl.load(b1_ptr + ro).to(tl.float32)
    h2_f = tl.maximum(tl.dot(h1, w1_t) + b1[None, :], 0.0)
    h2 = h2_f.to(tl.bfloat16)
    tl.store(h2_ptr + rm[:, None] * 64 + ro[None, :], h2, mask=mask_m[:, None])

    dp = tl.load(
        dproj_ptr + rm[:, None] * 64 + ro[None, :],
        mask=mask_m[:, None],
        other=0.0
    )
    wp_s = tl.load(
        wp_ptr + ro[:, None] * WP_STRIDE + (WP_COL_OFF + ro)[None, :]
    )
    dh2_f = tl.where(h2_f > 0.0, tl.dot(dp, wp_s), 0.0)
    dh2 = dh2_f.to(tl.bfloat16)
    tl.store(dh2_ptr + rm[:, None] * 64 + ro[None, :], dh2, mask=mask_m[:, None])
    tl.atomic_add(db1_ptr + ro, tl.sum(dh2_f, axis=0))

    w1 = tl.load(w1_ptr + ro[:, None] * 128 + rh[None, :])
    dh1_f = tl.where(h1_f > 0.0, tl.dot(dh2, w1), 0.0)
    dh1 = dh1_f.to(tl.bfloat16)
    tl.store(
        dh1_ptr + rm[:, None] * 128 + rh[None, :], dh1, mask=mask_m[:, None]
    )
    tl.atomic_add(db0_ptr + rh, tl.sum(dh1_f, axis=0))


def _pack_bf16_weights(
    disc:   Discriminator,
    layout: str
) -> tuple[torch.Tensor, ...]:
    def bf(t: torch.Tensor) -> torch.Tensor:
        return t.detach().bfloat16().contiguous()

    if layout == "legacy":
        h0, h1 = disc.heads[0], disc.heads[1]
        return (
            bf(h0.encoder[0].weight), bf(h0.encoder[0].bias),
            bf(h0.encoder[2].weight), bf(h0.encoder[2].bias),
            bf(h0.head.projection.weight), bf(h0.head.projection.bias),
            bf(h0.head.mlp[0].weight), bf(h0.head.mlp[0].bias),
            bf(h0.head.mlp[2].weight), bf(h0.head.mlp[2].bias),
            bf(h0.head.output.weight), bf(h0.head.output.bias),
            bf(h1.ball_encoder[0].weight), bf(h1.ball_encoder[0].bias),
            bf(h1.ball_encoder[2].weight), bf(h1.ball_encoder[2].bias),
            bf(h1.car_encoder[0].weight), bf(h1.car_encoder[0].bias),
            bf(h1.car_encoder[2].weight), bf(h1.car_encoder[2].bias),
            bf(h1.head.projection.weight), bf(h1.head.projection.bias),
            bf(h1.head.mlp[0].weight), bf(h1.head.mlp[0].bias),
            bf(h1.head.mlp[2].weight), bf(h1.head.mlp[2].bias),
            bf(h1.head.output.weight), bf(h1.head.output.bias)
        )

    h0, h1, h2 = disc.heads[0], disc.heads[1], disc.heads[2]
    return (
        bf(h0.car_encoder[0].weight), bf(h0.car_encoder[0].bias),
        bf(h0.car_encoder[2].weight), bf(h0.car_encoder[2].bias),
        bf(h0.head.projection.weight), bf(h0.head.projection.bias),
        bf(h0.head.mlp[0].weight), bf(h0.head.mlp[0].bias),
        bf(h0.head.mlp[2].weight), bf(h0.head.mlp[2].bias),
        bf(h0.head.output.weight), bf(h0.head.output.bias),
        bf(h1.ball_encoder[0].weight), bf(h1.ball_encoder[0].bias),
        bf(h1.ball_encoder[2].weight), bf(h1.ball_encoder[2].bias),
        bf(h1.car_encoder[0].weight), bf(h1.car_encoder[0].bias),
        bf(h1.car_encoder[2].weight), bf(h1.car_encoder[2].bias),
        bf(h1.head.projection.weight), bf(h1.head.projection.bias),
        bf(h1.head.mlp[0].weight), bf(h1.head.mlp[0].bias),
        bf(h1.head.mlp[2].weight), bf(h1.head.mlp[2].bias),
        bf(h1.head.output.weight), bf(h1.head.output.bias),
        bf(h2.ball_encoder[0].weight), bf(h2.ball_encoder[0].bias),
        bf(h2.ball_encoder[2].weight), bf(h2.ball_encoder[2].bias),
        bf(h2.car_encoder[0].weight), bf(h2.car_encoder[0].bias),
        bf(h2.car_encoder[2].weight), bf(h2.car_encoder[2].bias),
        bf(h2.head.projection.weight), bf(h2.head.projection.bias),
        bf(h2.head.mlp[0].weight), bf(h2.head.mlp[0].bias),
        bf(h2.head.mlp[2].weight), bf(h2.head.mlp[2].bias),
        bf(h2.head.output.weight), bf(h2.head.output.bias)
    )


def _mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mm(a, b, out_dtype=torch.float32)


class FastDuelDiscriminatorEngine:
    """SRAM-fused training and inference engine for 1v1 discriminators."""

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

        layout = _discriminator_layout(discriminator)
        assert layout is not None
        self.layout = layout
        self.num_heads = len(discriminator.heads)

        self.window = args.discriminator_window_length
        self.is_amp = args.discriminator_amp_reward
        self.batch_size = args.discriminator_batch_size
        self.inf_batch_size = args.discriminator_inference_microbatch_size
        self.chunk_half = 8192
        while self.chunk_half > 1024 and self.batch_size % self.chunk_half != 0:
            self.chunk_half //= 2
        self.chunk_size = 2 * self.chunk_half

        features = discriminator.features
        self.integrate = features.integrate_positions
        self.round_boost = bool(features.round_boost)
        self.car_ang_vel = bool(getattr(features, "car_angular_velocity", True))
        spacing = features.spacing_ticks
        factor = spacing / 120.0 / 2.0
        self.b_scale = tuple(
            BALL_VELOCITY_SCALE / p * factor for p in POSITION_SCALE
        )
        self.c_scale = tuple(
            CAR_VELOCITY_SCALE / p * factor for p in POSITION_SCALE
        )

        self._seed = int(torch.randint(1, 2**31 - 1, ()).item())
        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_loss: torch.Tensor | None = None
        self._chunk_graph: torch.cuda.CUDAGraph | None = None
        self._w_bf16: tuple[torch.Tensor, ...] | None = None
        self._found_inf = torch.zeros((), device=self.device, dtype=torch.float32)
        self._lr_tensors: list[torch.Tensor] = []

        # Reusable buffers for training [2 * batch_size] and inference
        n_buf = max(2 * self.batch_size, self.inf_batch_size)
        self._pad_buf = torch.empty(
            (n_buf, self.window), dtype=torch.bool, device=self.device
        )
        self._ball_buf = torch.empty(
            (n_buf, self.window, 9), dtype=torch.bfloat16, device=self.device
        )
        self._cars_buf = torch.empty(
            (n_buf, self.window, 2, 28),
            dtype=torch.bfloat16,
            device=self.device
        )

        # Reusable L2-resident chunk scratch buffers
        nc = self.chunk_size
        mc = nc * self.window
        self._c_pad = torch.empty(
            (nc, self.window), dtype=torch.bool, device=self.device
        )
        self._c_ball = torch.empty(
            (nc, self.window, 9), dtype=torch.bfloat16, device=self.device
        )
        self._c_cars = torch.empty(
            (nc, self.window, 2, 28), dtype=torch.bfloat16, device=self.device
        )
        self._chunk_labels = torch.cat((
            torch.full(
                (self.chunk_half,),
                -1.0 if self.is_amp else 0.0,
                device=self.device
            ),
            torch.ones(self.chunk_half, device=self.device)
        ))
        self._loss_acc = torch.zeros((), device=self.device, dtype=torch.float32)
        self._proj_buf = torch.empty(
            (max(nc, self.inf_batch_size), self.window * 65),
            dtype=torch.bfloat16,
            device=self.device
        )
        self._logits_buf = torch.empty(
            (self.inf_batch_size, self.num_heads),
            dtype=torch.float32,
            device=self.device
        )
        self._dproj_buf = torch.empty(
            (mc, 64), dtype=torch.bfloat16, device=self.device
        )
        self._ph_h1 = torch.empty(
            (nc, 128), dtype=torch.bfloat16, device=self.device
        )
        self._ph_h2 = torch.empty(
            (nc, 64), dtype=torch.bfloat16, device=self.device
        )
        self._ph_dh1 = torch.empty(
            (nc, 128), dtype=torch.bfloat16, device=self.device
        )
        self._ph_dh2 = torch.empty(
            (nc, 64), dtype=torch.bfloat16, device=self.device
        )
        self._eh1 = torch.empty(
            (mc, 128), dtype=torch.bfloat16, device=self.device
        )
        self._eh2 = torch.empty(
            (mc, 64), dtype=torch.bfloat16, device=self.device
        )
        self._edh1 = torch.empty(
            (mc, 128), dtype=torch.bfloat16, device=self.device
        )
        self._edh2 = torch.empty(
            (mc, 64), dtype=torch.bfloat16, device=self.device
        )

    def _next_seed(self) -> int:
        self._seed = (self._seed * 1664525 + 1013904223) & 0x7FFFFFFF
        return self._seed

    def _prepare_optimizer(self) -> None:
        if not self._lr_tensors:
            for group in self.optimizer.param_groups:
                lr = group["lr"]
                rate = (
                    lr.to(self.device)
                    if torch.is_tensor(lr)
                    else torch.tensor(float(lr), device=self.device)
                )
                group["lr"] = rate
                group["capturable"] = True
                self._lr_tensors.append(rate)
        else:
            for group, rate in zip(self.optimizer.param_groups, self._lr_tensors):
                lr = group["lr"]
                if lr is not rate:
                    if torch.is_tensor(lr):
                        rate.copy_(lr)
                    else:
                        rate.fill_(float(lr))
                    group["lr"] = rate
                group["capturable"] = True

        # Ensure static grad buffers and Adam state tensors exist before capture.
        need_init = any(
            p not in self.optimizer.state for p in self.disc.parameters()
        )
        for p in self.disc.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if need_init:
            for p in self.disc.parameters():
                p.grad.zero_()
            self.optimizer.found_inf = torch.ones(
                (), device=self.device, dtype=torch.float32
            )
            try:
                self.optimizer.step()
            finally:
                del self.optimizer.found_inf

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
        do_noise = bool(motion or angular or boost)

        grid = (triton.cdiv(n_rows, 128),)
        _streaming_scene_encoder_duel_kernel[grid](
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
            self.b_scale[0], self.b_scale[1], self.b_scale[2],
            self.c_scale[0], self.c_scale[1], self.c_scale[2],
            INTEGRATE_POS=self.integrate,
            DO_MIRROR=mirror,
            DO_NOISE=do_noise,
            DO_BOOST=self.disc.features.boost,
            ROUND_BOOST=self.round_boost,
            CAR_ANG_VEL=self.car_ang_vel,
            HAS_PAD_OVERRIDE=pad_override is not None,
            INTERLEAVE=interleave,
            BLOCK_N=128,
            num_warps=4
        )

    def _accumulate_global_head(
        self,
        head:       nn.Module,
        w_slice:    tuple[torch.Tensor, ...],
        p_c:        torch.Tensor,
        b_c:        torch.Tensor,
        c_c:        torch.Tensor,
        l_c:        torch.Tensor,
        b_flat:     torch.Tensor,
        c_flat:     torch.Tensor,
        loss_scale: float
    ) -> None:
        nc = p_c.shape[0]
        mc = nc * self.window
        in_dim = self.window * 65

        proj = self._proj_buf[:nc]
        dproj = self._dproj_buf[:mc]
        ph_h1 = self._ph_h1[:nc]
        ph_h2 = self._ph_h2[:nc]
        ph_dh1 = self._ph_dh1[:nc]
        ph_dh2 = self._ph_dh2[:nc]
        eh1 = self._eh1[:mc]
        eh2 = self._eh2[:mc]
        edh1 = self._edh1[:mc]
        edh2 = self._edh2[:mc]

        _fused_enc_proj_global_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            b_c, c_c, p_c,
            w_slice[0], w_slice[1], w_slice[2], w_slice[3],
            w_slice[4], w_slice[5], w_slice[6], w_slice[7],
            w_slice[8], w_slice[9],
            proj, mc
        )
        _pairhead_fwd_dgrad_kernel[lambda m: (triton.cdiv(nc, m["BM"]),)](
            proj, l_c, p_c,
            w_slice[10], w_slice[11], w_slice[12], w_slice[13],
            w_slice[14], w_slice[15],
            ph_h1, ph_h2, ph_dh1, ph_dh2, dproj,
            self._loss_acc,
            head.head.output.weight.grad.view(-1), head.head.output.bias.grad,
            head.head.mlp[2].bias.grad, head.head.mlp[0].bias.grad,
            head.head.projection.bias.grad,
            nc, loss_scale, W_LEN=self.window, IN_DIM=in_dim, IS_AMP=self.is_amp
        )
        head.head.mlp[2].weight.grad.add_(_mm_f32(ph_dh2.t(), ph_h1))
        head.head.mlp[0].weight.grad.add_(_mm_f32(ph_dh1.t(), proj))

        _enc_bwd_recomp_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            b_c, dproj,
            w_slice[0], w_slice[1], w_slice[2], w_slice[3], w_slice[8],
            eh1, eh2, edh1, edh2,
            head.ball_encoder[2].bias.grad, head.ball_encoder[0].bias.grad,
            mc, K_IN=9, K_PAD=16, SRC_STRIDE=9, SRC_COL_OFF=0,
            COL_MODE=0, WP_STRIDE=192, WP_COL_OFF=0
        )
        head.head.projection.weight.grad[:, :64].add_(_mm_f32(dproj.t(), eh2))
        head.ball_encoder[2].weight.grad.add_(_mm_f32(edh2.t(), eh1))
        head.ball_encoder[0].weight.grad.add_(_mm_f32(edh1.t(), b_flat))

        _enc_bwd_recomp_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            c_c, dproj,
            w_slice[4], w_slice[5], w_slice[6], w_slice[7], w_slice[8],
            eh1, eh2, edh1, edh2,
            head.car_encoder[2].bias.grad, head.car_encoder[0].bias.grad,
            mc, K_IN=28, K_PAD=32, SRC_STRIDE=56, SRC_COL_OFF=0,
            COL_MODE=0, WP_STRIDE=192, WP_COL_OFF=64
        )
        head.head.projection.weight.grad[:, 64:128].add_(
            _mm_f32(dproj.t(), eh2)
        )
        head.car_encoder[2].weight.grad.add_(_mm_f32(edh2.t(), eh1))
        head.car_encoder[0].weight.grad.add_(_mm_f32(edh1.t(), c_flat[:, 0, :]))

        _enc_bwd_recomp_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            c_c, dproj,
            w_slice[4], w_slice[5], w_slice[6], w_slice[7], w_slice[8],
            eh1, eh2, edh1, edh2,
            head.car_encoder[2].bias.grad, head.car_encoder[0].bias.grad,
            mc, K_IN=28, K_PAD=32, SRC_STRIDE=56, SRC_COL_OFF=28,
            COL_MODE=0, WP_STRIDE=192, WP_COL_OFF=128
        )
        head.head.projection.weight.grad[:, 128:].add_(_mm_f32(dproj.t(), eh2))
        head.car_encoder[2].weight.grad.add_(_mm_f32(edh2.t(), eh1))
        head.car_encoder[0].weight.grad.add_(_mm_f32(edh1.t(), c_flat[:, 1, :]))

    def _accumulate_chunk(
        self,
        w:          tuple[torch.Tensor, ...],
        p_c:        torch.Tensor,
        b_c:        torch.Tensor,
        c_c:        torch.Tensor,
        l_c:        torch.Tensor,
        loss_scale: float
    ) -> None:
        nc = p_c.shape[0]
        mc = nc * self.window
        in_dim = self.window * 65

        proj = self._proj_buf[:nc]
        dproj = self._dproj_buf[:mc]
        ph_h1 = self._ph_h1[:nc]
        ph_h2 = self._ph_h2[:nc]
        ph_dh1 = self._ph_dh1[:nc]
        ph_dh2 = self._ph_dh2[:nc]
        eh1 = self._eh1[:mc]
        eh2 = self._eh2[:mc]
        edh1 = self._edh1[:mc]
        edh2 = self._edh2[:mc]

        b_flat = b_c.view(mc, 9)
        c_flat = c_c.view(mc, 2, 28)

        if self.layout == "legacy":
            h0, h1 = self.disc.heads[0], self.disc.heads[1]

            # Head 0: legacy ego (own car + ball_rel + opp_rel + opp_demo)
            _fused_enc_proj_legacy_ego_kernel[
                lambda m: (triton.cdiv(mc, m["BM"]),)
            ](c_c, p_c, w[0], w[1], w[2], w[3], w[4], w[5], proj, mc)
            _pairhead_fwd_dgrad_kernel[lambda m: (triton.cdiv(nc, m["BM"]),)](
                proj, l_c, p_c, w[6], w[7], w[8], w[9], w[10], w[11],
                ph_h1, ph_h2, ph_dh1, ph_dh2, dproj,
                self._loss_acc,
                h0.head.output.weight.grad.view(-1), h0.head.output.bias.grad,
                h0.head.mlp[2].bias.grad, h0.head.mlp[0].bias.grad,
                h0.head.projection.bias.grad,
                nc, loss_scale,
                W_LEN=self.window, IN_DIM=in_dim, IS_AMP=self.is_amp
            )
            h0.head.mlp[2].weight.grad.add_(_mm_f32(ph_dh2.t(), ph_h1))
            h0.head.mlp[0].weight.grad.add_(_mm_f32(ph_dh1.t(), proj))

            _enc_bwd_recomp_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
                c_c, dproj, w[0], w[1], w[2], w[3], w[4],
                eh1, eh2, edh1, edh2,
                h0.encoder[2].bias.grad, h0.encoder[0].bias.grad,
                mc, K_IN=28, K_PAD=32, SRC_STRIDE=56, SRC_COL_OFF=0,
                COL_MODE=2, WP_STRIDE=64, WP_COL_OFF=0
            )
            h0.head.projection.weight.grad.add_(_mm_f32(dproj.t(), eh2))
            h0.encoder[2].weight.grad.add_(_mm_f32(edh2.t(), eh1))
            h0.encoder[0].weight.grad[:, :21].add_(
                _mm_f32(edh1.t(), c_flat[:, 0, :21])
            )
            h0.encoder[0].weight.grad[:, 21:24].add_(
                _mm_f32(edh1.t(), c_flat[:, 0, 22:25])
            )
            h0.encoder[0].weight.grad[:, 24:27].add_(
                _mm_f32(edh1.t(), c_flat[:, 1, 25:28])
            )
            h0.encoder[0].weight.grad[:, 27:28].add_(
                _mm_f32(edh1.t(), c_flat[:, 1, 17:18])
            )

            # Head 1: global
            self._accumulate_global_head(
                h1, w[12:28], p_c, b_c, c_c, l_c, b_flat, c_flat, loss_scale
            )

            return

        h0, h1, h2 = self.disc.heads[0], self.disc.heads[1], self.disc.heads[2]

        # Head 0: nested ego
        _fused_enc_proj_ego_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            c_c, p_c, w[0], w[1], w[2], w[3], w[4], w[5], proj, mc
        )
        _pairhead_fwd_dgrad_kernel[lambda m: (triton.cdiv(nc, m["BM"]),)](
            proj, l_c, p_c, w[6], w[7], w[8], w[9], w[10], w[11],
            ph_h1, ph_h2, ph_dh1, ph_dh2, dproj,
            self._loss_acc,
            h0.head.output.weight.grad.view(-1), h0.head.output.bias.grad,
            h0.head.mlp[2].bias.grad, h0.head.mlp[0].bias.grad,
            h0.head.projection.bias.grad,
            nc, loss_scale, W_LEN=self.window, IN_DIM=in_dim, IS_AMP=self.is_amp
        )
        h0.head.mlp[2].weight.grad.add_(_mm_f32(ph_dh2.t(), ph_h1))
        h0.head.mlp[0].weight.grad.add_(_mm_f32(ph_dh1.t(), proj))

        _enc_bwd_recomp_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            c_c, dproj, w[0], w[1], w[2], w[3], w[4],
            eh1, eh2, edh1, edh2,
            h0.car_encoder[2].bias.grad, h0.car_encoder[0].bias.grad,
            mc, K_IN=21, K_PAD=32, SRC_STRIDE=56, SRC_COL_OFF=0,
            COL_MODE=0, WP_STRIDE=64, WP_COL_OFF=0
        )
        h0.head.projection.weight.grad.add_(_mm_f32(dproj.t(), eh2))
        h0.car_encoder[2].weight.grad.add_(_mm_f32(edh2.t(), eh1))
        h0.car_encoder[0].weight.grad.add_(_mm_f32(edh1.t(), c_flat[:, 0, :21]))

        # Head 1: nested ego-ball
        _fused_enc_proj_ego_ball_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            b_c, c_c, p_c,
            w[12], w[13], w[14], w[15], w[16], w[17], w[18], w[19],
            w[20], w[21],
            proj, mc
        )
        _pairhead_fwd_dgrad_kernel[lambda m: (triton.cdiv(nc, m["BM"]),)](
            proj, l_c, p_c, w[22], w[23], w[24], w[25], w[26], w[27],
            ph_h1, ph_h2, ph_dh1, ph_dh2, dproj,
            self._loss_acc,
            h1.head.output.weight.grad.view(-1), h1.head.output.bias.grad,
            h1.head.mlp[2].bias.grad, h1.head.mlp[0].bias.grad,
            h1.head.projection.bias.grad,
            nc, loss_scale, W_LEN=self.window, IN_DIM=in_dim, IS_AMP=self.is_amp
        )
        h1.head.mlp[2].weight.grad.add_(_mm_f32(ph_dh2.t(), ph_h1))
        h1.head.mlp[0].weight.grad.add_(_mm_f32(ph_dh1.t(), proj))

        _enc_bwd_recomp_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            b_c, dproj, w[12], w[13], w[14], w[15], w[20],
            eh1, eh2, edh1, edh2,
            h1.ball_encoder[2].bias.grad, h1.ball_encoder[0].bias.grad,
            mc, K_IN=9, K_PAD=16, SRC_STRIDE=9, SRC_COL_OFF=0,
            COL_MODE=0, WP_STRIDE=128, WP_COL_OFF=0
        )
        h1.head.projection.weight.grad[:, :64].add_(_mm_f32(dproj.t(), eh2))
        h1.ball_encoder[2].weight.grad.add_(_mm_f32(edh2.t(), eh1))
        h1.ball_encoder[0].weight.grad.add_(_mm_f32(edh1.t(), b_flat))

        _enc_bwd_recomp_kernel[lambda m: (triton.cdiv(mc, m["BM"]),)](
            c_c, dproj, w[16], w[17], w[18], w[19], w[20],
            eh1, eh2, edh1, edh2,
            h1.car_encoder[2].bias.grad, h1.car_encoder[0].bias.grad,
            mc, K_IN=24, K_PAD=32, SRC_STRIDE=56, SRC_COL_OFF=0,
            COL_MODE=1, WP_STRIDE=128, WP_COL_OFF=64
        )
        h1.head.projection.weight.grad[:, 64:].add_(_mm_f32(dproj.t(), eh2))
        h1.car_encoder[2].weight.grad.add_(_mm_f32(edh2.t(), eh1))
        h1.car_encoder[0].weight.grad[:, :21].add_(
            _mm_f32(edh1.t(), c_flat[:, 0, :21])
        )
        h1.car_encoder[0].weight.grad[:, 21:].add_(
            _mm_f32(edh1.t(), c_flat[:, 0, 22:25])
        )

        # Head 2: global
        self._accumulate_global_head(
            h2, w[28:44], p_c, b_c, c_c, l_c, b_flat, c_flat, loss_scale
        )

    def _run_full_batch_graph_body(self) -> torch.Tensor:
        grads = [p.grad for p in self.disc.parameters()]
        torch._foreach_zero_(grads)
        self._loss_acc.zero_()

        n_tot = 2 * self.batch_size
        n_chunks = n_tot // self.chunk_size
        loss_scale = 1.0 / (float(self.num_heads) * n_tot)
        w = _pack_bf16_weights(self.disc, self.layout)

        for c in range(n_chunks):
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

    def _ensure_graph(self) -> None:
        if self._graph is not None:
            return

        # Warm up Triton autotuning without altering parameters.
        saved_state = {
            k: v.clone() for k, v in self.disc.state_dict().items()
        }
        saved_opt = {
            p: {k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()}
            for p, s in self.optimizer.state.items()
        }
        saved_target = (
            {k: v.clone() for k, v in self.target.state_dict().items()}
            if self.target is not None else None
        )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._found_inf.fill_(1.0)
                self._run_full_batch_graph_body()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.disc.load_state_dict(saved_state)
        for p, s in saved_opt.items():
            for k, v in s.items():
                if torch.is_tensor(v):
                    self.optimizer.state[p][k].copy_(v)
                else:
                    self.optimizer.state[p][k] = v
        if self.target is not None and saved_target is not None:
            self.target.load_state_dict(saved_target)

        self._found_inf.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._graph_loss = self._run_full_batch_graph_body()
        torch.cuda.synchronize(self.device)
        self._graph = graph

    def _refresh_bf16_weights(self) -> tuple[torch.Tensor, ...]:
        packed = _pack_bf16_weights(self.disc, self.layout)
        if self._w_bf16 is None:
            self._w_bf16 = packed
        else:
            for dst, src in zip(self._w_bf16, packed):
                dst.copy_(src)
        return self._w_bf16

    def _ensure_chunk_graph(self) -> None:
        if self._chunk_graph is not None:
            return
        w = self._refresh_bf16_weights()
        grads = [p.grad for p in self.disc.parameters()]

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                torch._foreach_zero_(grads)
                self._loss_acc.zero_()
                self._accumulate_chunk(
                    w, self._c_pad, self._c_ball, self._c_cars,
                    self._chunk_labels, 1.0
                )
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        torch._foreach_zero_(grads)
        self._loss_acc.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._accumulate_chunk(
                w, self._c_pad, self._c_ball, self._c_cars,
                self._chunk_labels, 1.0
            )
        torch.cuda.synchronize(self.device)
        self._chunk_graph = graph

    def _run_partial_batch(
        self,
        generated: torch.Tensor,
        expert:    torch.Tensor,
        mirror:    bool
    ) -> torch.Tensor:
        count = len(generated)
        grads = [p.grad for p in self.disc.parameters()]
        n_tot = 2 * count
        loss_scale = 1.0 / (float(self.num_heads) * n_tot)

        n_full = count // self.chunk_half
        full_count = n_full * self.chunk_half
        rem = count - full_count

        if n_full and self.args.cuda_graphs:
            self._encode_frames(
                generated[:full_count],
                self._pad_buf,
                self._ball_buf,
                self._cars_buf,
                mirror=mirror,
                interleave=True,
                chunk_half=self.chunk_half,
                half_offset=0
            )
            self._encode_frames(
                expert[:full_count],
                self._pad_buf,
                self._ball_buf,
                self._cars_buf,
                pad_override=self._pad_buf,
                mirror=mirror,
                interleave=True,
                chunk_half=self.chunk_half,
                half_offset=self.chunk_half
            )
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
        else:
            full_count = 0
            rem = count
            w = _pack_bf16_weights(self.disc, self.layout)
            torch._foreach_zero_(grads)
            self._loss_acc.zero_()

        if rem:
            neg_lbl = -1.0 if self.is_amp else 0.0
            half = self.batch_size
            self._encode_frames(
                generated[full_count:],
                self._pad_buf[:rem],
                self._ball_buf[:rem],
                self._cars_buf[:rem],
                mirror=mirror
            )
            self._encode_frames(
                expert[full_count:],
                self._pad_buf[half : half + rem],
                self._ball_buf[half : half + rem],
                self._cars_buf[half : half + rem],
                pad_override=self._pad_buf[:rem],
                mirror=mirror
            )
            for start in range(0, rem, self.chunk_half):
                stop = min(start + self.chunk_half, rem)
                size = stop - start
                p_c = torch.cat(
                    (
                        self._pad_buf[start:stop],
                        self._pad_buf[half + start : half + stop]
                    ),
                    0
                )
                b_c = torch.cat(
                    (
                        self._ball_buf[start:stop],
                        self._ball_buf[half + start : half + stop]
                    ),
                    0
                )
                c_c = torch.cat(
                    (
                        self._cars_buf[start:stop],
                        self._cars_buf[half + start : half + stop]
                    ),
                    0
                )
                if size == self.chunk_half:
                    l_c = self._chunk_labels
                else:
                    l_c = torch.cat((
                        torch.full((size,), neg_lbl, device=self.device),
                        torch.ones(size, device=self.device)
                    ))
                self._accumulate_chunk(w, p_c, b_c, c_c, l_c, 1.0)

        self._loss_acc.mul_(loss_scale)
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

    def update(
        self,
        experts: ExpertDataset,
        scenes:  TransitionPairs,
        train:   torch.Tensor
    ) -> dict[str, float]:
        self._prepare_optimizer()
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

                if (
                    count == self.batch_size
                    and self.args.cuda_graphs
                    and self.batch_size % self.chunk_half == 0
                ):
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
                    self._ensure_graph()
                    assert (
                        self._graph is not None
                        and self._graph_loss is not None
                    )
                    self._graph.replay()
                    total += self._graph_loss
                else:
                    total += self._run_partial_batch(generated, expert, mirror)

                updates += 1

        if self._found_inf.item():
            raise FloatingPointError(
                "non-finite discriminator loss/gradients; training stopped "
                "before corrupting a checkpoint"
            )

        return {"discriminator/train_loss": (total / max(updates, 1)).item()}

    @torch.no_grad()
    def score_rewards(
        self,
        scenes:  TransitionPairs,
        rollout: Rollout
    ) -> dict[str, float]:
        model = self.target if self.target is not None else self.disc
        w = _pack_bf16_weights(model, self.layout)

        rewards = rollout.rewards.flatten()
        rewards.mul_(self.args.gameplay_reward_weight)

        reward_sum = rewards.new_zeros(())
        raw_reward_sum = rewards.new_zeros(())
        capped = rewards.new_zeros(())
        live_heads = rewards.new_zeros(())

        size = self.inf_batch_size
        in_dim = self.window * 65
        terminated = scenes.terminated.flatten()

        for start in range(0, len(rewards), size):
            stop = min(start + size, len(rewards))
            count = stop - start
            indices = torch.arange(start, stop, device=rewards.device)
            generated = scenes.pairs(indices)

            pad = self._pad_buf[:count]
            ball = self._ball_buf[:count]
            cars = self._cars_buf[:count]
            self._encode_frames(generated, pad, ball, cars, mirror=False)

            m = count * self.window
            proj = self._proj_buf[:count]
            logits = self._logits_buf[:count]

            if self.layout == "legacy":
                _fused_enc_proj_legacy_ego_kernel[
                    lambda meta: (triton.cdiv(m, meta["BM"]),)
                ](cars, pad, w[0], w[1], w[2], w[3], w[4], w[5], proj, m)
                _fused_pairhead_fwd_kernel[
                    lambda meta: (triton.cdiv(count, meta["BM"]),)
                ](
                    proj, w[6], w[7], w[8], w[9], w[10], w[11],
                    logits, 0, 2, count, IN_DIM=in_dim
                )

                _fused_enc_proj_global_kernel[
                    lambda meta: (triton.cdiv(m, meta["BM"]),)
                ](
                    ball, cars, pad,
                    w[12], w[13], w[14], w[15], w[16], w[17], w[18], w[19],
                    w[20], w[21],
                    proj, m
                )
                _fused_pairhead_fwd_kernel[
                    lambda meta: (triton.cdiv(count, meta["BM"]),)
                ](
                    proj, w[22], w[23], w[24], w[25], w[26], w[27],
                    logits, 1, 2, count, IN_DIM=in_dim
                )
            else:
                _fused_enc_proj_ego_kernel[
                    lambda meta: (triton.cdiv(m, meta["BM"]),)
                ](cars, pad, w[0], w[1], w[2], w[3], w[4], w[5], proj, m)
                _fused_pairhead_fwd_kernel[
                    lambda meta: (triton.cdiv(count, meta["BM"]),)
                ](
                    proj, w[6], w[7], w[8], w[9], w[10], w[11],
                    logits, 0, 3, count, IN_DIM=in_dim
                )

                _fused_enc_proj_ego_ball_kernel[
                    lambda meta: (triton.cdiv(m, meta["BM"]),)
                ](
                    ball, cars, pad,
                    w[12], w[13], w[14], w[15], w[16], w[17], w[18], w[19],
                    w[20], w[21],
                    proj, m
                )
                _fused_pairhead_fwd_kernel[
                    lambda meta: (triton.cdiv(count, meta["BM"]),)
                ](
                    proj, w[22], w[23], w[24], w[25], w[26], w[27],
                    logits, 1, 3, count, IN_DIM=in_dim
                )

                _fused_enc_proj_global_kernel[
                    lambda meta: (triton.cdiv(m, meta["BM"]),)
                ](
                    ball, cars, pad,
                    w[28], w[29], w[30], w[31], w[32], w[33], w[34], w[35],
                    w[36], w[37],
                    proj, m
                )
                _fused_pairhead_fwd_kernel[
                    lambda meta: (triton.cdiv(count, meta["BM"]),)
                ](
                    proj, w[38], w[39], w[40], w[41], w[42], w[43],
                    logits, 2, 3, count, IN_DIM=in_dim
                )

            values = args_rewards(logits, self.args)

            live = ~terminated[start:stop]
            raw = values.masked_fill(~live, 0)
            imitation = raw * self.args.imitation_reward_weight

            rewards[start:stop] += imitation
            reward_sum += imitation.sum()
            raw_reward_sum += raw.sum()

            if self.args.discriminator_forward_kl_reward:
                over_cap = logits.float() > math.log(
                    self.args.discriminator_ratio_cap
                )
                capped += (over_cap & live[:, None]).sum()
                live_heads += live.sum() * logits.shape[-1]

        goal_weight = rewards.new_tensor(self.args.goal_reward_weight)
        rollout.rewards.add_(scenes.score_deltas * goal_weight)
        require_finite(rollout.rewards, "GAIfO rewards")

        ticks = len(rewards) * self.args.frameskip
        metrics = {
            "imitation/reward_per_tick":     (reward_sum / ticks).item(),
            "imitation/raw_reward_per_tick": (raw_reward_sum / ticks).item(),
            "imitation/reward_weight":       self.args.imitation_reward_weight,
            "imitation/goal_weight":         goal_weight.item()
        }

        if self.args.discriminator_forward_kl_reward:
            fraction = capped / live_heads.clamp_min(1)
            metrics["imitation/ratio_capped_fraction"] = fraction.item()

        return metrics
