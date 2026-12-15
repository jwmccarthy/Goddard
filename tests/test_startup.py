import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from gaifo import add_gaifo_arguments, resolve_gaifo_defaults
from replays.cache import ReplayTensorCache
from replays.confidence import write_confidence
from replays.dataset import ExpertDataset
from replays.reconstruction import VERSION
from tests.test_team import Codec, arguments, scenes, write_replays
from training.arguments import add_ppo_arguments
from training.discriminator import Discriminator
from training.imitation import (
    TransitionPairs,
    compile_discriminator_functions,
    train_discriminator_batch,
)
from training.models import Agent
from training.replay_resets import ReplayResetDataset
from training.startup import gpu_preflight
from training.tensors import compilation_mode


class ReplayCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_round_trip_corruption_and_invalidation(self):
        data_file = self.root / "sample.npy"
        data_file.write_bytes(b"original")

        source_file = self.root / "source.py"
        source_file.write_text("value = 1\n")

        cache_dir = self.root / "xdg"

        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache_dir)}):
            store = ReplayTensorCache(
                "expert", [data_file], {"seed": 1}, (source_file,)
            )
            self.assertIsNone(store.load())

            payload = {"frames": torch.arange(6, dtype=torch.float32)}
            store.save(payload)

            loaded = store.load()
            self.assertIsNotNone(loaded)
            torch.testing.assert_close(loaded["frames"], payload["frames"])

            store.path.write_bytes(b"corrupt")
            self.assertIsNone(store.load())

            changed_recipe = ReplayTensorCache(
                "expert", [data_file], {"seed": 2}, (source_file,)
            )
            self.assertNotEqual(changed_recipe.path, store.path)

            source_file.write_text("value = 2\n")
            changed_source = ReplayTensorCache(
                "expert", [data_file], {"seed": 1}, (source_file,)
            )
            self.assertNotEqual(changed_source.path, store.path)

    def test_datasets_reuse_cached_tensors(self):
        replays = self.root / "replays"
        write_replays(replays / "parsed", 2)

        for path in (replays / "parsed").glob("*.npy"):
            rows = np.load(path, mmap_mode="r", allow_pickle=False)
            meta_path = path.with_suffix(".json")
            meta = json.loads(meta_path.read_text())
            meta["reconstruction"]["version"] = VERSION
            meta_path.write_text(json.dumps(meta))

            count, entities = len(rows), 5
            quality = {
                "row_ticks":    np.arange(count, dtype=np.int64) * 4,
                "entity_ids":   np.arange(entities, dtype=np.int64),
                "status":       np.zeros((count, entities), dtype=np.uint16),
                "confidence":   np.ones((count, entities), dtype=np.float32),
                "source_ticks": np.zeros((count, entities), dtype=np.int64),
                "unsafe":       np.zeros((count, entities), dtype=bool),
                "fresh_counts": np.zeros(entities, dtype=np.int64),
                "native_rows":  np.asarray(count)
            }
            write_confidence(path, quality, VERSION)

        cache_dir = self.root / "xdg"

        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache_dir)}):
            first_resets = ReplayResetDataset(
                replays, 2, "cpu", max_states=16, seed=3, cache=True
            )
            second_resets = ReplayResetDataset(
                replays, 2, "cpu", max_states=16, seed=3, cache=True
            )

            self.assertEqual(
                first_resets.eligible_states, second_resets.eligible_states
            )
            torch.testing.assert_close(
                first_resets.frames, second_resets.frames
            )
            torch.testing.assert_close(
                first_resets.internal_states, second_resets.internal_states
            )

            first_expert = ExpertDataset(
                replays, 2, "cpu", frameskip=4, seed=3, cache=True
            )
            second_expert = ExpertDataset(
                replays, 2, "cpu", frameskip=4, seed=3, cache=True
            )

            torch.testing.assert_close(
                first_expert.frames, second_expert.frames
            )
            torch.testing.assert_close(first_expert.ends, second_expert.ends)


class StartupAndCompileTests(unittest.TestCase):
    def test_compilation_mode_and_runtime_switches(self):
        self.assertEqual(compilation_mode(cuda_graphs=True), "reduce-overhead")
        self.assertEqual(compilation_mode(cuda_graphs=False), "default")
        self.assertEqual(
            compilation_mode(cuda_graphs=True, autotune=True),
            "max-autotune"
        )
        self.assertEqual(
            compilation_mode(cuda_graphs=False, autotune=True),
            "max-autotune-no-cudagraphs"
        )

        parser = argparse.ArgumentParser()
        add_ppo_arguments(parser)
        add_gaifo_arguments(parser)

        defaults = parser.parse_args([])
        self.assertTrue(defaults.replay_cache)
        self.assertTrue(defaults.startup_preflight)
        self.assertFalse(defaults.compile_autotune)

        overridden = parser.parse_args([
            "--no-replay-cache",
            "--no-startup-preflight",
            "--compile-autotune"
        ])
        self.assertFalse(overridden.replay_cache)
        self.assertFalse(overridden.startup_preflight)
        self.assertTrue(overridden.compile_autotune)

    def test_gpu_preflight_preserves_rng_and_clears_grads(self):
        args = arguments(2)
        agent = Agent(93, (3, 3, 3, 2, 2, 3, 2), Codec(), 16, 1)
        env = SimpleNamespace(
            device=torch.device("cpu"),
            n_envs=8,
            n_cars=4,
            single_observation_space=SimpleNamespace(shape=(93,))
        )

        torch.manual_seed(123)
        expected_rng = torch.get_rng_state()

        gpu_preflight(args, agent, env, "gaifo")

        torch.testing.assert_close(torch.get_rng_state(), expected_rng)
        self.assertTrue(all(p.grad is None for p in agent.parameters()))

    def test_compiled_imitation_functions_fullgraph(self):
        parser = argparse.ArgumentParser()
        add_ppo_arguments(parser)
        add_gaifo_arguments(parser)
        args = parser.parse_args([
            "--team-size=2",
            "--rollout=2",
            "--no-bf16",
            "--no-cuda-graphs",
            "--discriminator-hidden-size=16",
            "--discriminator-embedding-size=8",
            "--discriminator-update-microbatch-size=4",
            "--discriminator-decision-stride=1",
            "--discriminator-integrate-positions",
            "--discriminator-motion-noise-scale=0.01",
            "--discriminator-angular-noise-scale=0.01"
        ])
        resolve_gaifo_defaults(args)

        frames = scenes(n_cars=4, count=6, length=2)
        transitions = TransitionPairs.from_args(args, frames[:, 0])
        zeros = torch.zeros(6, dtype=torch.bool)
        delta = torch.zeros(6)

        transitions.record(0, frames[:, 0], frames[:, 1], frames[:, 1], zeros, zeros, delta)
        transitions.record(1, frames[:, 1], frames[:, 0], frames[:, 0], zeros, zeros, delta)

        gathered = transitions.pairs(torch.arange(6))
        self.assertEqual(gathered.shape, (6, 2, frames.shape[-1]))

        model = Discriminator(args, 4)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        functions = compile_discriminator_functions(model, None, args)

        loss = train_discriminator_batch(
            model,
            optimizer,
            gathered,
            frames,
            args,
            None,
            functions.loss,
            functions.batch
        )
        noisy = functions.noise(gathered, 4, 0.01, 0.01)

        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(noisy.shape, gathered.shape)


if __name__ == "__main__":
    unittest.main()
