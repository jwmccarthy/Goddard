import math
from argparse import Namespace

import carl
import torch
from carl.gymnasium.action import CARLActionCodec
from torch import nn


def mlp(
    input_size:  int,
    output_size: int,
    hidden_size: int,
    layers:      int,
    gain:        float
) -> nn.Sequential:
    modules = []

    for _ in range(layers):
        linear = nn.Linear(input_size, hidden_size)
        nn.init.orthogonal_(linear.weight, math.sqrt(2))
        nn.init.zeros_(linear.bias)
        modules.extend((linear, nn.ReLU()))
        input_size = hidden_size

    linear = nn.Linear(input_size, output_size)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)

    return nn.Sequential(*modules, linear)


class Agent(nn.Module):

    def __init__(
        self,
        args:             Namespace,
        observation_size: int,
        action_codec:     CARLActionCodec
    ) -> None:
        super().__init__()

        if tuple(carl.ACTION_NVECS) != (3, 3, 3, 2, 2, 3, 2):
            raise ValueError("CARL action layout differs from the PPO kernels")

        self.action_codec = action_codec
        self.actor = mlp(
            observation_size, 18, args.policy_hidden_size, args.policy_layers, 0.01
        )
        self.critic = mlp(
            observation_size, 1, args.critic_hidden_size, args.critic_layers, 1.0
        )

    def get_value(self, observations: torch.Tensor) -> torch.Tensor:
        return self.critic(observations).squeeze(-1).float()
