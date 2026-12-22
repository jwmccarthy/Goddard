import random
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def read_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def restore(
    payload:   dict[str, Any],
    agent:     nn.Module,
    optimizer: torch.optim.Optimizer,
    reset_rng: torch.Generator | None
) -> None:
    agent.load_state_dict(payload["agent"])
    optimizer.load_state_dict(payload["optimizer"])

    torch.set_rng_state(payload["torch_rng"])
    torch.cuda.set_rng_state_all(payload["cuda_rng"])
    np.random.set_state(payload["numpy_rng"])
    random.setstate(payload["python_rng"])

    if reset_rng is not None and payload["replay_reset_rng"] is not None:
        reset_rng.set_state(payload["replay_reset_rng"])


def save_checkpoint(
    directory: Path,
    algorithm: str,
    args:      Namespace,
    agent:     nn.Module,
    optimizer: torch.optim.Optimizer,
    step:      int,
    reset_rng: torch.Generator | None,
    **extra:   Any
) -> None:
    payload = {
        "format":           "goddard-leanrl-v1",
        "algorithm":        algorithm,
        "config":           vars(args),
        "agent":            agent.state_dict(),
        "optimizer":        optimizer.state_dict(),
        "step":             step,
        "torch_rng":        torch.get_rng_state(),
        "cuda_rng":         torch.cuda.get_rng_state_all(),
        "numpy_rng":        np.random.get_state(),
        "python_rng":       random.getstate(),
        "replay_reset_rng": reset_rng.get_state() if reset_rng else None,
        **extra
    }

    path = directory / f"checkpoint_{step}.pt"
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)

    link = directory / "latest.pt.tmp"
    link.unlink(missing_ok=True)
    link.symlink_to(path.name)
    link.replace(directory / "latest.pt")
