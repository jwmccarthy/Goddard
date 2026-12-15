import copy
import math
from argparse import Namespace
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from replays.layout import (
    BALL_SIZE,
    BALL_VELOCITY_SCALE,
    CAR_SIZE,
    CAR_VELOCITY_SCALE,
    POSITION_SCALE,
)

DEFAULT_FORWARD_KL_POOLING = "odds"


def mirror_scene_pairs(
    pairs:  torch.Tensor,
    n_cars: int,
    mask:   torch.Tensor | None = None
) -> torch.Tensor:
    """Reflect across x=0 with probability 0.5, consistently per temporal window."""

    # Position, linear velocity, then axial angular velocity.
    ball = [-1,  1,  1,  -1,  1,  1,   1, -1, -1]

    # Add forward/up axes. The six boost and flag fields stay unchanged.
    car = [
        -1,  1,  1,  -1,  1,  1,   1, -1, -1,
        -1,  1,  1,  -1,  1,  1
    ] + [1] * 6

    signs = pairs.new_tensor(ball + car * n_cars)

    if mask is None:
        mask = torch.rand(len(pairs), device=pairs.device) < 0.5

    signs = torch.where(mask[:, None], signs, 1)

    return pairs * signs[:, None]


def add_motion_noise(
    pairs:         torch.Tensor,
    n_cars:        int,
    scale:         float,
    angular_scale: float = 0.0,
    boost_scale:   float = 0.0
) -> torch.Tensor:
    """Add independent motion, orientation, and boost noise while preserving padding.

    Position, velocity and angular velocity get Gaussian noise of `scale`.
    Car orientations turn by an independent rotation per frame about a
    uniform axis, with a Gaussian angle of `angular_scale` radians.
    Live, non-demoed car boost gets Gaussian noise of `boost_scale`.
    """

    if not scale and not angular_scale and not boost_scale:
        return pairs

    result = pairs.clone()
    live = ~torch.isnan(pairs[..., :1])
    cars = [BALL_SIZE + car * CAR_SIZE for car in range(n_cars)]

    for start in (0, *cars) if scale else ():
        motion = pairs[..., start : start + 9]

        result[..., start : start + 9] = torch.where(
            live,
            motion + torch.randn_like(motion) * scale,
            motion
        )

    for start in cars if angular_scale else ():
        # Forward and up turn together, so they stay orthonormal.
        axes = pairs[..., start + 9 : start + 15].unflatten(-1, (2, 3))
        axis = F.normalize(torch.randn_like(axes[..., :1, :]), dim=-1)
        angle = torch.randn_like(axis[..., :1]) * angular_scale

        rotated = (
            axes * angle.cos()
            + torch.cross(axis.expand_as(axes), axes, dim=-1) * angle.sin()
            + axis * (axes * axis).sum(-1, keepdim=True) * (1 - angle.cos())
        )

        result[..., start + 9 : start + 15] = torch.where(
            live,
            rotated.flatten(-2),
            pairs[..., start + 9 : start + 15]
        )

    for start in cars if boost_scale else ():
        boost = pairs[..., start + 15 : start + 16]
        active = live & (pairs[..., start + 17 : start + 18] < 0.5)

        result[..., start + 15 : start + 16] = torch.where(
            active,
            boost + torch.randn_like(boost) * boost_scale,
            boost
        )

    return result


def balanced_pair_batch(
    generated: torch.Tensor,
    expert:    torch.Tensor
) -> torch.Tensor:
    padding = torch.isnan(generated[..., 0]) | torch.isnan(expert[..., 0])

    return torch.cat((generated, expert)).masked_fill(
        torch.cat((padding, padding))[..., None],
        float("nan")
    )


def relative_pair(
    frames:    torch.Tensor,
    available: torch.Tensor | None = None
) -> torch.Tensor:
    """Use each entity's first available frame as its motion reference."""

    if available is None:
        available = ~torch.isnan(frames[..., 0])

    first = available.long().argmax(1, keepdim=True)

    reference = frames.gather(
        1, first[..., None].expand_as(frames[:, :1])
    )

    steps = torch.arange(frames.shape[1], device=frames.device)
    steps = steps.view(1, -1, *([1] * (frames.ndim - 3)))

    relative = torch.where(
        (steps == first)[..., None], frames, frames - reference
    )

    return relative.masked_fill(~available[..., None], 0)


# Replay normalization constants (replays/parse.py) and physics tick rate.
TICK_RATE = 120.0


def integration_scale(n_cars: int, spacing_ticks: int) -> torch.Tensor:
    """Per-entity, per-axis factor from summed normalized velocities to positions."""

    velocity = torch.tensor([BALL_VELOCITY_SCALE] + [CAR_VELOCITY_SCALE] * n_cars)

    return (
        velocity[:, None] / torch.tensor(POSITION_SCALE)
        * spacing_ticks / TICK_RATE / 2
    )


def integrate_positions(
    frames:        torch.Tensor,
    n_cars:        int,
    spacing_ticks: int,
    scale:         torch.Tensor | None = None
) -> torch.Tensor:
    """Rebuild later positions from the first position and trapezoid velocities.

    Positions then carry no information beyond velocities plus an anchor, which
    hides reconstruction or timing error in the positions. Only steps where an
    entity is available in both frames are integrated; any other frame keeps
    its raw position as a new anchor. Padding stays NaN, trailing fields are
    untouched.
    """

    window = frames.shape[1]

    if window < 2:
        return frames

    starts = (0, *(BALL_SIZE + car * CAR_SIZE for car in range(n_cars)))

    entities = torch.stack(
        [frames[..., start : start + 6] for start in starts], -2
    )

    raw = entities[..., :3]

    padding = torch.isnan(frames[..., 0])
    cars = frames[..., BALL_SIZE : BALL_SIZE + n_cars * CAR_SIZE]
    demoed = cars.unflatten(-1, (n_cars, CAR_SIZE))[..., 17] > 0.5

    available = torch.cat(
        (~padding[..., None], ~(padding[..., None] | demoed)), -1
    )

    # Keep NaN out of arithmetic (and out of gradients) before reselecting.
    safe = entities.masked_fill(~available[..., None], 0).float()

    # Callers on the hot path pass a device-resident scale (no host copies).
    if scale is None:
        scale = integration_scale(n_cars, spacing_ticks).to(frames.device)

    previous = safe[:, 0, :, :3]
    positions = [raw[:, 0]]

    for i in range(1, window):
        step = (safe[:, i - 1, :, 3:] + safe[:, i, :, 3:]) * scale
        linked = available[:, i - 1] & available[:, i]

        rebuilt = torch.where(
            linked[..., None], previous + step, safe[:, i, :, :3]
        )

        previous = rebuilt

        positions.append(
            torch.where(linked[..., None], rebuilt.to(raw.dtype), raw[:, i])
        )

    positions = torch.stack(positions, 1)
    result = frames.clone()

    for entity, start in enumerate(starts):
        result[..., start : start + 3] = positions[:, :, entity]

    return result


def scene_fields(
    frames: torch.Tensor,
    n_cars: int,
    *,
    boost: bool = True,
    car_angular_velocity: bool = True,
    linear_velocity: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canonical absolute fields; absent cars retain only their demo bit."""
    padding = torch.isnan(frames[..., 0])
    cars = frames[..., BALL_SIZE:].unflatten(-1, (n_cars, CAR_SIZE))
    demoed = cars[..., 17:18] > 0.5
    available = ~(padding[..., None, None] | demoed)
    cars = cars.masked_fill(~available, 0)
    ball = frames[..., :BALL_SIZE].masked_fill(padding[..., None], 0)

    # Gameplay flags are hidden; availability is structural, so only the
    # demo bit survives past the boost field.
    cars = torch.cat(
        (
            cars[..., :16],
            torch.zeros_like(cars[..., 16:17]),
            demoed.to(cars.dtype),
            torch.zeros_like(cars[..., 18:])
        ),
        -1
    )

    if not linear_velocity:
        ball = torch.cat(
            (ball[..., :3], torch.zeros_like(ball[..., 3:6]), ball[..., 6:]),
            -1
        )
        cars = torch.cat(
            (cars[..., :3], torch.zeros_like(cars[..., 3:6]), cars[..., 6:]),
            -1
        )

    if not car_angular_velocity:
        cars = torch.cat(
            (cars[..., :6], torch.zeros_like(cars[..., 6:9]), cars[..., 9:]),
            -1
        )

    if not boost:
        cars = torch.cat(
            (cars[..., :15], torch.zeros_like(cars[..., 15:16]), cars[..., 16:]),
            -1
        )

    return padding, ball, cars


def discriminator_mlp(
    input_size: int,
    hidden:     int,
    width:      int,
    layers:     int
) -> nn.Sequential:
    modules: list[nn.Module] = []

    for _ in range(layers):
        modules.extend((nn.Linear(input_size, hidden), nn.ReLU()))
        input_size = hidden

    modules.extend((nn.Linear(input_size, width), nn.ReLU()))

    return nn.Sequential(*modules)


class PairHead(nn.Module):

    def __init__(self, input_size: int, args: Namespace) -> None:
        super().__init__()
        width = args.discriminator_embedding_size
        input_width = args.discriminator_window_length * (width + 1)

        self.projection = nn.Linear(input_size, width)

        self.mlp = discriminator_mlp(
            input_width,
            args.discriminator_hidden_size,
            width,
            args.discriminator_layers
        )

        self.output = nn.Linear(width, 1)

    def forward(
        self,
        frames:  torch.Tensor,
        padding: torch.Tensor
    ) -> torch.Tensor:
        encoded = self.projection(frames).masked_fill(padding[..., None], 0)

        features = torch.cat(
            (encoded, (~padding)[..., None].to(encoded.dtype)),
            -1
        )

        return self.output(self.mlp(features.flatten(1))).squeeze(-1)


class SceneFeatures(NamedTuple):
    padding:     torch.Tensor
    ego:         torch.Tensor
    ego_ball:    torch.Tensor
    ball:        torch.Tensor
    global_cars: torch.Tensor


class SceneEncoder(nn.Module):
    """Shared canonicalization, availability masks and temporal differences."""

    def __init__(self, args: Namespace, n_cars: int) -> None:
        super().__init__()
        self.n_cars = n_cars
        self.round_boost = args.discriminator_round_boost
        self.boost = args.discriminator_boost
        self.car_angular_velocity = getattr(
            args, "discriminator_car_angular_velocity", True
        )
        self.linear_velocity = getattr(
            args, "discriminator_linear_velocity", True
        )
        self.integrate_positions = args.discriminator_integrate_positions
        self.spacing_ticks = 0

        if self.integrate_positions:
            self.spacing_ticks = (
                args.frameskip * args.discriminator_decision_stride
            )

        # Not persistent: derived from config, so checkpoints are unchanged.
        self.register_buffer(
            "integration_scale",
            integration_scale(n_cars, self.spacing_ticks),
            persistent=False
        )

    def forward(self, frames: torch.Tensor) -> SceneFeatures:
        if self.integrate_positions:
            frames = integrate_positions(
                frames,
                self.n_cars,
                self.spacing_ticks,
                self.integration_scale
            )

        padding, ball, cars = scene_fields(
            frames,
            self.n_cars,
            boost=self.boost,
            car_angular_velocity=self.car_angular_velocity,
            linear_velocity=self.linear_velocity
        )

        # Ball angular velocity (6:9) is hidden from every downstream
        # feature; ball is the only source and padded frames are already 0.
        ball = torch.cat((ball[..., :6], torch.zeros_like(ball[..., 6:9])), -1)

        positions = cars[..., :3]
        available = (cars[..., 17] < 0.5) & ~padding[..., None]
        car_features = relative_pair(cars, available)

        if self.round_boost:
            boost = torch.round(car_features[..., 15:16] * 100) / 100

            car_features = torch.cat(
                (car_features[..., :15], boost, car_features[..., 16:]), -1
            )

        car_features = torch.cat(
            (
                car_features[..., :17],
                cars[..., 17:18],
                car_features[..., 18:]
            ),
            -1
        )

        ball_relative = relative_pair(
            ball[..., None, :3] - positions, available
        )

        half = self.n_cars // 2
        own_available = available[..., :half]
        own_positions = positions[..., :half, :]

        ego = car_features[..., 0, :]
        ego_ball = torch.cat((ego, ball_relative[..., 0, :]), -1)

        # A team-centered reference makes global scores independent of which
        # teammate occupies the ego slot. For 1v1 this is the original ego anchor.
        count = own_available.sum(-1, keepdim=True).clamp_min(1)
        center = own_positions.sum(-2) / count

        team_relative = relative_pair(
            positions - center[..., None, :],
            available & own_available.any(-1, keepdim=True)
        )

        sign = frames.new_tensor([1.0] * half + [-1.0] * half)
        sign = sign.view(1, 1, self.n_cars, 1).expand(*cars.shape[:-1], 1)

        global_cars = torch.cat(
            (car_features, sign, ball_relative, team_relative), -1
        )

        return SceneFeatures(
            padding, ego, ego_ball, relative_pair(ball, ~padding), global_cars
        )


class SceneDiscriminator(nn.Module):
    """Scoped scene summary, pooled across equivalent cars."""

    def __init__(self, args: Namespace, n_cars: int, scope: str) -> None:
        super().__init__()
        self.team_size = n_cars // 2
        self.scope = scope
        width, hidden = args.discriminator_embedding_size, args.discriminator_hidden_size

        def encoder(input_size: int) -> nn.Sequential:
            return discriminator_mlp(
                input_size,
                hidden,
                width,
                args.discriminator_layers
            )

        if scope == "ego":
            self.car_encoder = encoder(CAR_SIZE)
            head_size = width
        elif scope == "ego-ball":
            self.ball_encoder = encoder(BALL_SIZE)
            self.car_encoder = encoder(CAR_SIZE + 3)
            head_size = 2 * width
        elif scope in ("ego-ball-teammates", "global"):
            self.ball_encoder = encoder(BALL_SIZE)
            self.car_encoder = encoder(CAR_SIZE + 7)
            head_size = 3 * width
        else:
            raise ValueError(f"Unknown discriminator scope {scope!r}.")

        self.head = PairHead(head_size, args)

    def forward(self, features: SceneFeatures) -> torch.Tensor:
        if self.scope == "ego":
            encoded = self.car_encoder(features.ego)
        elif self.scope == "ego-ball":
            encoded = torch.cat(
                (
                    self.ball_encoder(features.ball),
                    self.car_encoder(features.ego_ball)
                ),
                -1
            )
        elif self.scope == "ego-ball-teammates":
            cars = self.car_encoder(
                features.global_cars[..., :self.team_size, :]
            )

            encoded = torch.cat(
                (
                    self.ball_encoder(features.ball),
                    cars[..., 0, :],
                    cars[..., 1:, :].mean(-2)
                ),
                -1
            )
        else:
            cars = self.car_encoder(features.global_cars)

            encoded = torch.cat(
                (
                    self.ball_encoder(features.ball),
                    cars[..., :self.team_size, :].mean(-2),
                    cars[..., self.team_size:, :].mean(-2)
                ),
                -1
            )

        return self.head(encoded, features.padding)


class Discriminator(nn.Module):

    def __init__(self, args: Namespace, n_cars: int) -> None:
        super().__init__()

        layout = getattr(args, "discriminator_heads", "nested")
        if layout == "global":
            scopes = ("global",)
        elif layout in ("nested", "nested-no-ego"):
            scopes = (
                ("ego-ball", "ego-ball-teammates", "global")
                if n_cars > 2
                else ("ego-ball", "global")
            )
            if layout == "nested":
                scopes = ("ego", *scopes)
        else:
            raise ValueError(f"Unknown discriminator head layout {layout!r}.")

        self.names = scopes
        self.window_length = args.discriminator_window_length
        self.frame_width = args.discriminator_embedding_size + 1
        self.features = SceneEncoder(args, n_cars)

        self.heads = nn.ModuleList(
            [SceneDiscriminator(args, n_cars, scope) for scope in scopes]
        )

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        features = self.features(pairs)

        return torch.stack([head(features) for head in self.heads], -1)


def check_discriminator_state(
    saved:  dict[str, torch.Tensor],
    module: nn.Module,
    label:  str = "discriminator"
) -> None:
    expected = module.state_dict()

    for key, tensor in expected.items():
        if key not in saved:
            raise ValueError(
                f"Checkpoint {label} is missing parameter {key!r}; its "
                "discriminator architecture is incompatible with the current "
                "code and a fresh run is needed."
            )

        if saved[key].shape != tensor.shape:
            raise ValueError(
                f"Checkpoint {label} parameter {key!r} has shape "
                f"{tuple(saved[key].shape)} but the current code expects "
                f"{tuple(tensor.shape)}; the checkpoint's discriminator "
                "architecture is incompatible with the current code and a "
                "fresh run is needed."
            )

    for key in saved:
        if key not in expected:
            raise ValueError(
                f"Checkpoint {label} has unexpected parameter {key!r}; its "
                "discriminator architecture is incompatible with the current "
                "code and a fresh run is needed."
            )


WINDOW_WEIGHT_SUFFIX = "head.mlp.0.weight"


def adapt_window_state(
    saved:      dict[str, torch.Tensor],
    module:     Discriminator,
    old_window: int,
    label:      str = "discriminator"
) -> tuple[dict[str, torch.Tensor], set[str]]:
    """Carry a saved discriminator onto a module with a different window length.

    Only each head's first MLP layer sees the window: one column block per frame
    (`discriminator_embedding_size` features plus an availability bit).
    Every other parameter is copied unchanged. In that layer the first block
    stays on the first frame, the absolute anchor that later frames are relative
    to, and the remaining blocks map onto the most recent frames. Returns the
    state and the names of reshaped parameters, whose optimizer moments must
    restart.
    """

    expected = module.state_dict()
    new_window = module.window_length
    frame = module.frame_width
    state, reshaped = {}, set()

    for key, tensor in expected.items():
        old = saved.get(key)

        if old is None:
            continue

        reshape = key.endswith(WINDOW_WEIGHT_SUFFIX) and old.shape != tensor.shape

        if not reshape:
            state[key] = old

            continue

        trailing = tensor.shape[1] - new_window * frame

        if (
            old.shape[0] != tensor.shape[0]
            or old.shape[1] - old_window * frame != trailing
        ):
            raise ValueError(
                f"Checkpoint {label} parameter {key!r} has shape "
                f"{tuple(old.shape)}, which a window change from "
                f"{old_window} to {new_window} frames does not explain."
            )

        blocks = old[:, : old_window * frame].unflatten(1, (old_window, frame))
        weight = old.new_zeros(tensor.shape[0], new_window, frame)
        weight[:, 0] = blocks[:, 0]

        shared = min(old_window, new_window) - 1

        if shared:
            weight[:, new_window - shared :] = blocks[:, old_window - shared :]

        state[key] = torch.cat(
            (weight.flatten(1), old[:, old_window * frame :]), 1
        )

        reshaped.add(key)

    # Anything else that differs is a real architecture change.
    check_discriminator_state(
        {**state, **{k: v for k, v in saved.items() if k not in expected}},
        module,
        label
    )

    return state, reshaped


def create_target_discriminator(
    discriminator: Discriminator,
    args:          Namespace
) -> Discriminator | None:
    if not args.discriminator_target:
        return None

    return copy.deepcopy(discriminator).requires_grad_(False).eval()


@torch.no_grad()
def polyak_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    torch._foreach_lerp_(
        list(target.parameters()),
        list(online.parameters()),
        tau
    )


def _soften_downside(values: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return values

    return torch.where(values < 0.0, values * scale, values)


def forward_kl_rewards(
    logits:         torch.Tensor,
    ratio_cap:      float,
    pooling:        str,
    downside_scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one reward per window and a flag for each ratio subject to the cap."""
    logits = logits.float()

    if pooling == "logit":
        log_odds = logits.mean(-1, keepdim=True)
    elif pooling == "probability":
        # Odds of the mean probability = sum(p) / sum(1-p). Work in log
        # space so that even highly confident heads retain their complement.
        expert = torch.logsumexp(F.logsigmoid(logits), -1, keepdim=True)
        policy = torch.logsumexp(F.logsigmoid(-logits), -1, keepdim=True)
        log_odds = expert - policy
    elif pooling == "odds":
        log_odds = logits
    else:
        raise ValueError(f"Unknown forward-KL pooling {pooling!r}")

    log_cap = math.log(ratio_cap)
    odds = log_odds.clamp_max(log_cap).exp().clamp_max(ratio_cap)
    reward = _soften_downside(odds - 1.0, downside_scale)

    return reward.mean(-1), log_odds > log_cap


def hellinger_rewards(
    logits:         torch.Tensor,
    ratio_cap:      float,
    downside_scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared-Hellinger reward 2 * (sqrt(r) - 1) per head, with ratio safety cap."""
    logits = logits.float()
    log_cap = math.log(ratio_cap)
    root_cap = math.sqrt(ratio_cap)
    root_odds = (0.5 * logits.clamp_max(log_cap)).exp().clamp_max(root_cap)
    reward = _soften_downside(2.0 * (root_odds - 1.0), downside_scale)

    return reward.mean(-1), logits > log_cap


def discriminator_rewards(
    logits:                           torch.Tensor,
    amp:                              bool = False,
    discriminator_log_reward:         bool = False,
    discriminator_logit_reward:       bool = False,
    discriminator_forward_kl_reward:  bool = False,
    discriminator_hellinger_reward:   bool = False,
    discriminator_ratio_cap:          float = 10.0,
    discriminator_forward_kl_pooling: str = DEFAULT_FORWARD_KL_POOLING,
    discriminator_downside_scale:     float = 1.0
) -> torch.Tensor:
    # Expert labels are one/+1, generated labels are zero/-1.
    logits = logits.float()

    if discriminator_forward_kl_reward:
        rewards, _ = forward_kl_rewards(
            logits,
            discriminator_ratio_cap,
            discriminator_forward_kl_pooling,
            discriminator_downside_scale
        )

        return rewards

    if discriminator_hellinger_reward:
        rewards, _ = hellinger_rewards(
            logits, discriminator_ratio_cap, discriminator_downside_scale
        )

        return rewards

    if discriminator_logit_reward:
        return _soften_downside(logits, discriminator_downside_scale).mean(-1)

    if discriminator_log_reward:
        return F.logsigmoid(logits).mean(-1)

    rewards = (
        (1 - 0.25 * (logits - 1).square()).clamp_min(0)
        if amp
        else F.softplus(logits)
    )

    return rewards.mean(-1)


def args_rewards(logits: torch.Tensor, args: Namespace) -> torch.Tensor:
    return discriminator_rewards(
        logits,
        amp=args.discriminator_amp_reward,
        discriminator_log_reward=args.discriminator_log_reward,
        discriminator_logit_reward=args.discriminator_logit_reward,
        discriminator_forward_kl_reward=args.discriminator_forward_kl_reward,
        discriminator_hellinger_reward=getattr(
            args, "discriminator_hellinger_reward", False
        ),
        discriminator_ratio_cap=args.discriminator_ratio_cap,
        discriminator_forward_kl_pooling=getattr(
            args, "discriminator_forward_kl_pooling", DEFAULT_FORWARD_KL_POOLING
        ),
        discriminator_downside_scale=getattr(
            args, "discriminator_downside_scale", 1.0
        )
    )


def score_discriminator_logits(
    logits: torch.Tensor,
    args:   Namespace
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert head logits to per-window rewards and optional ratio-cap flags."""
    downside_scale = getattr(args, "discriminator_downside_scale", 1.0)

    if args.discriminator_forward_kl_reward:
        pooling = getattr(
            args,
            "discriminator_forward_kl_pooling",
            DEFAULT_FORWARD_KL_POOLING
        )
        return forward_kl_rewards(
            logits, args.discriminator_ratio_cap, pooling, downside_scale
        )

    if getattr(args, "discriminator_hellinger_reward", False):
        return hellinger_rewards(
            logits, args.discriminator_ratio_cap, downside_scale
        )

    return args_rewards(logits, args), None


def args_motion_noise(pairs: torch.Tensor, args: Namespace) -> torch.Tensor:
    return add_motion_noise(
        pairs,
        args.team_size * 2,
        args.discriminator_motion_noise_scale,
        args.discriminator_angular_noise_scale,
        getattr(args, "discriminator_boost_noise_scale", 0.0)
    )
