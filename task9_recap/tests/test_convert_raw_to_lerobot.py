# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import hashlib
import json
import pickle
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from task9_recap.tools.convert_raw_to_lerobot import (
    GOAL9_INSTRUCTION,
    OFFICIAL_SFT_SHA256,
    ConversionError,
    ConversionPlan,
    EpisodeSource,
    ProfileSpec,
    _bool_scalar,
    _compute_success_metrics,
    _release_in_memory_episode_table,
    build_conversion_plan,
    convert_episode,
    convert_plan,
)
from task9_recap.tools.validate_raw_rollouts import (
    initial_observation_fingerprint,
)

IMAGE_SHAPE = (4, 4, 3)


def _observation(marker: int) -> dict:
    return {
        "main_images": np.full(IMAGE_SHAPE, marker, dtype=np.uint8),
        "wrist_images": np.full(IMAGE_SHAPE, marker + 1, dtype=np.uint8),
        "states": np.full((8,), marker, dtype=np.float64),
        "task_descriptions": GOAL9_INSTRUCTION,
    }


def _episode(
    success_at_end: list[bool],
    *,
    env_idx: int = 0,
    rank: int = 0,
    episode_id: int = 0,
    markers: list[int] | None = None,
) -> dict:
    num_steps = len(success_at_end)
    markers = markers or list(range(10, 10 + num_steps + 1))
    if len(markers) != num_steps + 1:
        raise ValueError("markers must include the terminal observation")

    seen = False
    infos = [{}]
    for success in success_at_end:
        seen = seen or success
        infos.append(
            {
                "episode": {
                    "success_at_end": np.array(success, dtype=bool),
                    "success_once": np.array(seen, dtype=bool),
                }
            }
        )
    return {
        "rank": rank,
        "env_idx": env_idx,
        "episode_id": episode_id,
        "step": num_steps,
        "success": any(success_at_end),
        "observations": [_observation(marker) for marker in markers],
        "actions": [
            np.full((7,), index + 0.25, dtype=np.float64) for index in range(num_steps)
        ],
        "rewards": [np.array(0.0, dtype=np.float32)] * (num_steps + 1),
        "terminated": [False] * (num_steps + 1),
        "truncated": [False] * num_steps + [True],
        "infos": infos,
    }


def _dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(value, file)


def _source(
    path: Path,
    episode: dict,
    success_at_end: list[bool],
    *,
    stable_steps: int,
    repeat_id: int = 0,
    split: str = "value_train",
) -> EpisodeSource:
    metrics = _compute_success_metrics(success_at_end, stable_steps)
    state_id = initial_observation_fingerprint(episode["observations"][0])
    validation = {
        "collector_success": episode["success"],
        **metrics,
    }
    return EpisodeSource(
        path=path,
        repeat_id=repeat_id,
        rollout_seed=100 + repeat_id,
        env_idx=episode["env_idx"],
        rank=episode["rank"],
        episode_id=episode["episode_id"],
        state_id=state_id,
        split=split,
        validation=validation,
    )


class ConvertEpisodeTest(unittest.TestCase):
    def test_uses_leading_observation_and_post_step_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            success_series = [True, True, False]
            episode = _episode(success_series, markers=[11, 22, 33, 44])
            _dump(path, episode)
            source = _source(path, episode, success_series, stable_steps=2)
            expected_raw_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            expected_raw_size = path.stat().st_size

            converted = convert_episode(
                source,
                expected_steps=3,
                stable_steps=2,
                image_shape=IMAGE_SHAPE,
            )

        self.assertEqual(len(converted.frames), 3)
        self.assertEqual(
            [int(frame["image"][0, 0, 0]) for frame in converted.frames],
            [11, 22, 33],
        )
        self.assertNotIn(
            44, [int(frame["image"][0, 0, 0]) for frame in converted.frames]
        )
        self.assertEqual(
            [bool(frame["done"][0]) for frame in converted.frames],
            [False, False, True],
        )
        # Sticky success is true, but the strict trailing-2 label is false.
        self.assertTrue(converted.provenance["collector_success"])
        self.assertTrue(converted.provenance["success_once"])
        self.assertFalse(converted.provenance["stable_success"])
        self.assertTrue(converted.provenance["lost_after_success"])
        self.assertTrue(
            all(not bool(frame["is_success"][0]) for frame in converted.frames)
        )
        self.assertEqual(converted.provenance["terminal_observation_index_dropped"], 3)
        self.assertEqual(converted.provenance["raw_sha256"], expected_raw_sha256)
        self.assertEqual(len(converted.provenance["action_trajectory_sha256"]), 64)
        self.assertEqual(converted.provenance["raw_size_bytes"], expected_raw_size)
        for index, frame in enumerate(converted.frames):
            self.assertEqual(frame["actions"].dtype, np.float32)
            self.assertEqual(frame["state"].dtype, np.float32)
            np.testing.assert_allclose(frame["actions"], index + 0.25)

    def test_strict_trailing_window_becomes_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            success_series = [False, True, True]
            episode = _episode(success_series)
            _dump(path, episode)
            source = _source(path, episode, success_series, stable_steps=2)

            converted = convert_episode(
                source,
                expected_steps=3,
                stable_steps=2,
                image_shape=IMAGE_SHAPE,
            )

        self.assertTrue(converted.provenance["stable_success"])
        self.assertEqual(converted.provenance["stable_success_step"], 3)
        self.assertTrue(all(bool(frame["is_success"][0]) for frame in converted.frames))

    def test_rejects_early_post_step_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            success_series = [False, False, False]
            episode = _episode(success_series)
            episode["terminated"][2] = True
            _dump(path, episode)
            source = _source(path, episode, success_series, stable_steps=2)

            with self.assertRaisesRegex(ConversionError, "only the final"):
                convert_episode(
                    source,
                    expected_steps=3,
                    stable_steps=2,
                    image_shape=IMAGE_SHAPE,
                )


class ScalarGateTest(unittest.TestCase):
    def test_strict_bool_accepts_only_bool_or_numeric_zero_one(self):
        for value, expected in (
            (True, True),
            (False, False),
            (1, True),
            (0, False),
            (1.0, True),
            (0.0, False),
            (np.array(True), True),
        ):
            self.assertIs(_bool_scalar(value, "field"), expected)

        for value in ("False", "True", 2, -1, 0.5, np.nan):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ConversionError, "bool or numeric 0/1"):
                    _bool_scalar(value, "field")

    def test_release_hook_is_required(self):
        writer = type("Writer", (), {"dataset": object()})()
        with self.assertRaisesRegex(ConversionError, "release hook"):
            _release_in_memory_episode_table(writer)


def _resolved_repeat_config(
    repeat_dir: Path,
    checkpoint_dir: Path,
    *,
    repeat_id: int,
    rollout_seed: int,
) -> dict:
    return {
        "env": {
            "eval": {
                "env_type": "libero",
                "task_suite_name": "libero_goal",
                "total_num_envs": 50,
                "auto_reset": False,
                "ignore_terminations": True,
                "max_steps_per_rollout_epoch": 320,
                "max_episode_steps": 320,
                "is_eval": True,
                "seed": 0,
                "use_fixed_reset_state_ids": True,
                "use_ordered_reset_state_ids": True,
                "task_id_filter": [9],
                "rollout_epoch": 1,
                "data_collection": {
                    "enabled": True,
                    "export_format": "pickle",
                    "only_success": False,
                    "save_dir": str((repeat_dir / "dataset" / "raw").resolve()),
                },
            }
        },
        "rollout": {
            "seed": rollout_seed,
            "generation_backend": "huggingface",
            "recompute_logprobs": False,
            "model": {
                "model_type": "openpi",
                "model_path": str(checkpoint_dir.resolve()),
                "num_action_chunks": 5,
                "num_steps": 5,
                "add_value_head": False,
                "openpi": {
                    "config_name": "pi05_libero",
                    "action_chunk": 5,
                    "num_steps": 5,
                    "noise_method": "flow_sde",
                    "noise_level": 0.3,
                    "add_value_head": False,
                    "value_after_vlm": False,
                    "use_dsrl": False,
                },
            },
        },
        "runner": {
            "task_type": "embodied_eval",
            "only_eval": True,
            "ckpt_path": None,
            "resume_dir": None,
            "logger": {
                "logger_backends": ["tensorboard"],
                "log_path": str(repeat_dir.resolve()),
                "experiment_name": (f"goal9_sft_collect_main_repeat_{repeat_id:02d}"),
            },
        },
        "cluster": {
            "num_nodes": 1,
            "component_placement": {"env,rollout": "all"},
        },
    }


def _write_main_plan_fixture(root: Path) -> tuple[Path, Path]:
    run_dir = root / "main_run"
    run_dir.mkdir()
    (run_dir / "STATUS").write_text("completed\n", encoding="utf-8")

    checkpoint_dir = root / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint_file = checkpoint_dir / "model.safetensors"
    checkpoint_file.write_bytes(b"frozen-checkpoint")
    checkpoint_sha = OFFICIAL_SFT_SHA256
    checkpoint_cache = root / "checkpoint.sha256"
    checkpoint_cache.write_text(checkpoint_sha + "\n", encoding="utf-8")
    checkpoint_stat = checkpoint_file.stat()

    run_manifest = {
        "profile": "main",
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint_dir.resolve()),
        "checkpoint_model_file": str(checkpoint_file.resolve()),
        "checkpoint_size_bytes": str(checkpoint_stat.st_size),
        "checkpoint_mtime_epoch_s": str(int(checkpoint_stat.st_mtime)),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_identity_cache": str(checkpoint_cache.resolve()),
        "collector_policy": "RLinf-Pi05-LIBERO-SFT",
        "task": "libero_goal:9",
        "instruction": GOAL9_INSTRUCTION,
        "official_states": "50",
        "repeats": "8",
        "expected_episodes": "400",
        "action_chunk": "5",
        "episode_horizon": "320",
        "stable_window_low_level_steps": "25",
        "noise_method": "flow_sde",
        "noise_level": "0.3",
        "denoise_steps": "5",
        "env_seed": "0",
        "rollout_base_seed": "20260807",
    }
    (run_dir / "run_manifest.txt").write_text(
        "".join(f"{key}={value}\n" for key, value in run_manifest.items()),
        encoding="utf-8",
    )

    rows = []
    state_counts: Counter[str] = Counter()
    for repeat_id in range(8):
        repeat_dir = run_dir / "repeats" / f"repeat_{repeat_id:02d}"
        raw_dir = repeat_dir / "dataset" / "raw"
        raw_dir.mkdir(parents=True)
        (repeat_dir / "STATUS").write_text("completed\n", encoding="utf-8")
        (repeat_dir / "repeat_manifest.txt").write_text(
            f"repeat_id={repeat_id}\n"
            f"rollout_seed={20260807 + repeat_id}\n"
            "num_states=50\n",
            encoding="utf-8",
        )
        config_path = repeat_dir / "tensorboard" / "config.yaml"
        config_path.parent.mkdir()
        config_path.write_text(
            json.dumps(
                _resolved_repeat_config(
                    repeat_dir,
                    checkpoint_dir,
                    repeat_id=repeat_id,
                    rollout_seed=20260807 + repeat_id,
                )
            ),
            encoding="utf-8",
        )

        for env_idx in range(50):
            path = raw_dir / f"rank_0_env_{env_idx}_episode_0_step_320_fail.pkl"
            path.touch()
            state_id = f"obs_sha256:{env_idx:064x}"
            state_counts[state_id] += 1
            rows.append(
                {
                    "path": str(path.resolve()),
                    "valid": True,
                    "errors": [],
                    "warnings": [],
                    "rank": 0,
                    "env_idx": env_idx,
                    "episode_id": 0,
                    "collector_step": 320,
                    "num_steps": 320,
                    "action_dim": 7,
                    "collector_success": False,
                    "success_once": False,
                    "first_success_step": None,
                    "final_success": False,
                    "stable_success": False,
                    "stable_success_step": None,
                    "lost_after_success": False,
                    "restricted_completion_steps": 320,
                    "trailing_success_steps": 0,
                    "state_id": state_id,
                }
            )

    summary = {
        "schema": "rlinf_collect_episode_pickle_v1",
        "config": {
            "expected_action_dim": 7,
            "expected_steps": 320,
            "stable_steps": 25,
            "required_observation_keys": [
                "main_images",
                "wrist_images",
                "states",
                "task_descriptions",
            ],
            "state_id_source": "initial_observation_sha256",
            "expected_episodes": 400,
            "expected_state_repeats": 8,
            "expected_unique_states": 50,
        },
        "overall_valid": True,
        "episode_count": 400,
        "valid_episode_count": 400,
        "invalid_episode_count": 0,
        "global_errors": [],
        "global_warnings": [],
        "aggregate": {
            "step_count_histogram": {"320": 400},
            "action_dim_histogram": {"7": 400},
        },
        "state_counts": dict(sorted(state_counts.items())),
        "episodes": rows,
    }
    validation_path = run_dir / "validation" / "validation_summary.json"
    validation_path.parent.mkdir()
    validation_path.write_text(json.dumps(summary), encoding="utf-8")
    return run_dir, validation_path


class ConversionPlanTest(unittest.TestCase):
    def test_main_plan_is_exact_400_and_300_50_50(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, validation_path = _write_main_plan_fixture(Path(tmp))

            plan = build_conversion_plan(
                run_dir, validation_json=validation_path, profile="main"
            )

        split_counts = Counter(source.split for source in plan.episodes)
        self.assertEqual(
            split_counts,
            {"value_train": 300, "value_val": 50, "holdout": 50},
        )
        self.assertEqual(len(plan.episodes), 400)
        self.assertEqual(plan.episodes[0].repeat_id, 0)
        self.assertEqual(plan.episodes[0].env_idx, 0)
        self.assertEqual(plan.episodes[-1].repeat_id, 7)
        self.assertEqual(plan.episodes[-1].env_idx, 49)
        self.assertEqual(plan.repeat_seeds[7], 20260814)
        self.assertEqual(plan.checkpoint_verification["sha256"], OFFICIAL_SFT_SHA256)
        self.assertTrue(plan.checkpoint_verification["official_sft_sha256_locked"])
        self.assertEqual(set(plan.repeat_config_sha256), set(range(8)))
        self.assertEqual(
            plan.checkpoint_verification["verification_mode"],
            "manifest+identity_cache+size+mtime",
        )

    def test_rejects_bad_seed_and_cross_repeat_state_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, validation_path = _write_main_plan_fixture(Path(tmp))
            repeat_manifest = run_dir / "repeats/repeat_07/repeat_manifest.txt"
            good_manifest = repeat_manifest.read_text(encoding="utf-8")
            repeat_manifest.write_text(
                good_manifest.replace("rollout_seed=20260814", "rollout_seed=7"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ConversionError, "rollout_seed"):
                build_conversion_plan(
                    run_dir, validation_json=validation_path, profile="main"
                )

            repeat_manifest.write_text(good_manifest, encoding="utf-8")
            config_path = run_dir / "repeats/repeat_07/tensorboard/config.yaml"
            good_config = json.loads(config_path.read_text(encoding="utf-8"))
            bad_config = json.loads(json.dumps(good_config))
            bad_config["rollout"]["model"]["add_value_head"] = True
            config_path.write_text(json.dumps(bad_config), encoding="utf-8")
            with self.assertRaisesRegex(ConversionError, "add_value_head"):
                build_conversion_plan(
                    run_dir, validation_json=validation_path, profile="main"
                )

            config_path.write_text(json.dumps(good_config), encoding="utf-8")
            summary = json.loads(validation_path.read_text(encoding="utf-8"))
            drift_row = next(
                row
                for row in summary["episodes"]
                if "repeat_07" in row["path"] and row["env_idx"] == 0
            )
            old_state_id = drift_row["state_id"]
            new_state_id = "obs_sha256:" + "f" * 64
            drift_row["state_id"] = new_state_id
            summary["state_counts"][old_state_id] -= 1
            summary["state_counts"][new_state_id] = 1
            validation_path.write_text(json.dumps(summary), encoding="utf-8")

            with self.assertRaisesRegex(ConversionError, "fingerprint changed"):
                build_conversion_plan(
                    run_dir, validation_json=validation_path, profile="main"
                )


class _EmptyTable:
    def __len__(self) -> int:
        return 0


class _FakeDataset:
    def __init__(self):
        self.hf_dataset = object()

    def create_hf_dataset(self) -> _EmptyTable:
        return _EmptyTable()


class _FakeWriter:
    def __init__(self):
        self.dataset = None
        self.root: Path | None = None
        self.episodes: list[list[dict]] = []
        self.create_kwargs: dict | None = None

    def create(self, **kwargs) -> None:
        self.create_kwargs = kwargs
        self.root = Path(kwargs["repo_id"])
        (self.root / "meta").mkdir(parents=True)
        self.dataset = _FakeDataset()

    def add_episode(self, episode_data: list[dict]) -> None:
        self.episodes.append(episode_data)

    def finalize(self) -> None:
        self.dataset = None


class ConvertPlanTest(unittest.TestCase):
    def test_writes_atomic_manifest_and_episode_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "immutable_run"
            run_dir.mkdir()
            validation_json = run_dir / "validation.json"
            validation_json.write_text("{}", encoding="utf-8")
            raw_path = run_dir / "source.pkl"
            success_series = [False, True, True]
            episode = _episode(success_series)
            _dump(raw_path, episode)
            source = _source(raw_path, episode, success_series, stable_steps=2)
            plan = ConversionPlan(
                run_dir=run_dir,
                validation_json=validation_json,
                validation_sha256=hashlib.sha256(b"{}").hexdigest(),
                profile=ProfileSpec("synthetic", episodes=1, states=1, repeats=1),
                run_manifest={},
                checkpoint_verification={"sha256": "a" * 64},
                repeat_seeds={0: 100},
                repeat_config_sha256={0: "b" * 64},
                episodes=(source,),
                expected_steps=3,
                stable_steps=2,
                image_shape=IMAGE_SHAPE,
            )
            writers: list[_FakeWriter] = []

            def writer_factory() -> _FakeWriter:
                writer = _FakeWriter()
                writers.append(writer)
                return writer

            output_root = root / "converted"
            result = convert_plan(
                plan,
                output_root,
                writer_factory=writer_factory,
                verify_written=False,
                allow_output_outside_task_data=True,
            )
            manifest = json.loads(
                (result / "conversion_manifest.json").read_text(encoding="utf-8")
            )
            provenance = [
                json.loads(line)
                for line in (result / "value_train/meta/rollout_episodes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]

            self.assertEqual(manifest["totals"], {"episodes": 1, "frames": 3})
            self.assertEqual(manifest["protocol"]["fps"], 20)
            self.assertEqual(manifest["splits"]["value_train"]["episodes"], 1)
            self.assertEqual(manifest["splits"]["value_val"]["episodes"], 0)
            self.assertEqual(provenance[0]["episode_index"], 0)
            self.assertEqual(provenance[0]["split"], "value_train")
            self.assertTrue(provenance[0]["stable_success"])
            self.assertEqual(provenance[0]["fps"], 20)
            self.assertEqual(len(writers[0].episodes[0]), 3)
            self.assertEqual(writers[0].create_kwargs["action_dim"], 7)
            self.assertFalse(writers[0].create_kwargs["has_intervene_flag"])
            self.assertFalse(
                any(root.glob(".converted.partial-*")),
                "atomic staging directory leaked",
            )
            with self.assertRaises(FileExistsError):
                convert_plan(
                    plan,
                    output_root,
                    writer_factory=writer_factory,
                    verify_written=False,
                    allow_output_outside_task_data=True,
                )


if __name__ == "__main__":
    unittest.main()
