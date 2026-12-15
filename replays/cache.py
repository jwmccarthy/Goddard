"""Atomic, source-stat/recipe-keyed caches of validated training tensors."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch


def _cache_directory() -> Path:
    root = os.environ.get("XDG_CACHE_HOME")
    base = Path(root) if root else Path.home() / ".cache"

    return base / "goddard" / "training-replays"


def _digest_path_stats(digest: Any, path: Path) -> None:
    sidecars = (
        path,
        path.with_suffix(".json"),
        path.with_suffix(".quality.npz")
    )

    for item in sidecars:
        digest.update(str(item.absolute()).encode())

        try:
            info = item.stat()
        except FileNotFoundError:
            continue

        entry = f"{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"
        digest.update(entry.encode())


class ReplayTensorCache:
    """Disk cache keyed by input file stats, recipe parameters and code."""

    def __init__(
        self,
        kind:    str,
        paths:   list[Path],
        recipe:  dict[str, Any],
        sources: tuple[Path, ...]
    ) -> None:
        self.kind = kind

        digest = hashlib.sha256()
        digest.update(kind.encode())
        digest.update(json.dumps(recipe, sort_keys=True).encode())

        for source in (Path(__file__), *sources):
            digest.update(source.read_bytes())

        for path in paths:
            _digest_path_stats(digest, path)

        self.path = _cache_directory() / f"{kind}-{digest.hexdigest()}.pt"

    def load(self) -> dict[str, Any] | None:
        if not self.path.is_file():
            logging.info(
                "Building %s replay cache (first launch or changed inputs).",
                self.kind
            )

            return None

        try:
            data = torch.load(
                self.path,
                map_location="cpu",
                weights_only=True,
                mmap=True
            )

            if not isinstance(data, dict):
                raise ValueError("invalid cache payload")
        except (
            OSError,
            RuntimeError,
            EOFError,
            ValueError,
            pickle.UnpicklingError
        ) as error:
            logging.warning(
                "Rebuilding unreadable replay cache %s: %s",
                self.path,
                error
            )

            return None

        logging.info("Loaded %s replay cache.", self.kind)

        return data

    def save(self, data: dict[str, Any]) -> None:
        temporary: Path | None = None

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)

            with NamedTemporaryFile(
                dir=self.path.parent,
                suffix=".tmp",
                delete=False
            ) as handle:
                temporary = Path(handle.name)

            torch.save(data, temporary)
            os.replace(temporary, self.path)
        except OSError as error:
            logging.warning(
                "Could not save %s replay cache: %s",
                self.kind,
                error
            )

            if temporary is not None:
                temporary.unlink(missing_ok=True)
