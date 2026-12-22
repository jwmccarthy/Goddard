import torch
from torch import nn

from replays.layout import BALL_SIZE, CAR_SIZE


def relative(
    frames:    torch.Tensor,
    available: torch.Tensor
) -> torch.Tensor:
    first = available.long().argmax(1, keepdim=True)
    reference = frames.gather(1, first[..., None].expand_as(frames[:, :1]))
    steps = torch.arange(frames.shape[1], device=frames.device)
    steps = steps.view(1, -1, *([1] * (frames.ndim - 3)))
    delta = torch.where((steps == first)[..., None], frames, frames - reference)

    return delta.masked_fill(~available[..., None], 0)


def scene_features(
    frames: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    padding = torch.isnan(frames[..., 0])
    cars = frames[..., BALL_SIZE:].unflatten(-1, (2, CAR_SIZE))
    demoed = cars[..., 17] > 0.5
    available = ~padding[..., None] & ~demoed

    ball = torch.zeros_like(frames[..., :BALL_SIZE])
    ball[..., :3] = frames[..., :3]

    visible = torch.zeros_like(cars)
    visible[..., :3] = cars[..., :3]
    visible[..., 9:16] = cars[..., 9:16]
    features = relative(visible, available)
    features[..., 17] = demoed

    positions = cars[..., :3]
    to_ball = relative(ball[..., None, :3] - positions, available)
    to_ego = relative(
        positions - positions[..., :1, :], available & available[..., :1]
    )
    sign = frames.new_tensor([1, -1]).view(1, 1, 2, 1)
    sign = sign.expand_as(cars[..., :1])
    global_cars = torch.cat((features, sign, to_ball, to_ego), -1)

    return padding, relative(ball, ~padding), global_cars


def encoder(inputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU()
    )


class PairHead(nn.Module):

    def __init__(self, inputs: int, window: int) -> None:
        super().__init__()
        self.projection = nn.Linear(inputs, 64)
        self.mlp = encoder(window * 65)
        self.output = nn.Linear(64, 1)

    def forward(
        self,
        frames:  torch.Tensor,
        padding: torch.Tensor
    ) -> torch.Tensor:
        encoded = self.projection(frames).masked_fill(padding[..., None], 0)
        live = (~padding)[..., None].to(encoded.dtype)
        features = torch.cat((encoded, live), -1)

        return self.output(self.mlp(features.flatten(1))).squeeze(-1)


class SceneDiscriminator(nn.Module):

    def __init__(self, car_size: int, inputs: int, window: int) -> None:
        super().__init__()

        if inputs > 1:
            self.ball_encoder = encoder(BALL_SIZE)

        self.car_encoder = encoder(car_size)
        self.head = PairHead(inputs * 64, window)


class Discriminator(nn.Module):
    names = ("ego", "ego-ball", "global")

    def __init__(self, window: int) -> None:
        super().__init__()
        self.window_length = window
        self.heads = nn.ModuleList([
            SceneDiscriminator(CAR_SIZE, 1, window),
            SceneDiscriminator(CAR_SIZE + 3, 2, window),
            SceneDiscriminator(CAR_SIZE + 7, 3, window)
        ])

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        padding, ball, cars = scene_features(frames)
        ego, pair, scene = self.heads
        car = cars[..., 0, :CAR_SIZE]
        car_ball = torch.cat((car, cars[..., 0, 22:25]), -1)

        local = ego.car_encoder(car)
        paired = torch.cat((
            pair.ball_encoder(ball), pair.car_encoder(car_ball)
        ), -1)
        full = torch.cat((
            scene.ball_encoder(ball), scene.car_encoder(cars).flatten(-2)
        ), -1)

        return torch.stack((
            ego.head(local, padding),
            pair.head(paired, padding),
            scene.head(full, padding)
        ), -1)
