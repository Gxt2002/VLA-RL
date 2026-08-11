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
"""CPU-only tests for the isolated Goal-9 ValueNet overfit smoke."""

from __future__ import annotations

import copy
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.data.datasets.recap import value_model
from rlinf.data.datasets.recap.value_model import (
    ValueDataset,
    resolve_sample_episode_frames,
)
from rlinf.workers.sft.fsdp_value_sft_worker import FSDPValueSftWorker
from task9_recap.tools.generate_value_predictions import (
    PredictionGenerationError,
    normalize_and_validate_state_dict,
)
from task9_recap.tools.value_overfit_smoke_goal9 import (
    EVAL_INTERVAL,
    EVAL_LOSS_TAG,
    EVAL_MAE_TAG,
    EXPECTED_SAMPLE_IDENTITY_SHA256,
    MAX_STEPS,
    SAMPLE_EPISODE_FRAMES,
    TRAIN_GRAD_NORM_TAG,
    TRAIN_LOSS_TAG,
    TRAIN_MAE_TAG,
    TRAIN_PRED_MEAN_TAG,
    TRAIN_PRED_STD_TAG,
    ScalarPoint,
    SmokeGateError,
    evaluate_metric_series,
    validate_config,
    validate_sample_records,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_CONFIG = REPO_ROOT / "task9_recap/configs/value/goal9_value_overfit_smoke.yaml"
FORMAL_CONFIG = REPO_ROOT / "task9_recap/configs/value/goal9_value_sft.yaml"
SMOKE_LAUNCHER = REPO_ROOT / "task9_recap/scripts/train_value_overfit_smoke_goal9.sh"
FORMAL_LAUNCHER = REPO_ROOT / "task9_recap/scripts/train_value_goal9.sh"
STRICT_GATE = REPO_ROOT / "task9_recap/tools/strict_load_value_smoke_goal9.py"


class _FakeHFDataset:
    def set_transform(self, _transform) -> None:
        pass


class _FakeBase:
    def __init__(self) -> None:
        self.hf_dataset = _FakeHFDataset()
        self.episode_data_index = {
            "from": torch.tensor([0, 5, 10]),
            "to": torch.tensor([5, 10, 15]),
        }

    def __len__(self) -> int:
        return 15


def _sample_records() -> list[dict]:
    records = []
    for episode_index, frame_index in SAMPLE_EPISODE_FRAMES:
        stable_success = episode_index in {3, 4}
        raw_return = float(frame_index - 319 if stable_success else frame_index - 639)
        records.append(
            {
                "dataset_index": episode_index * 320 + frame_index,
                "episode_index": episode_index,
                "frame_index": frame_index,
                "normalized_return": raw_return / 639.0,
                "raw_return": raw_return,
                "stable_success": stable_success,
            }
        )
    return records


def _metric_series(*, eval_fraction: float = 0.30) -> dict[str, list[ScalarPoint]]:
    train_steps = range(MAX_STEPS)
    eval_steps = list(range(EVAL_INTERVAL - 1, MAX_STEPS, EVAL_INTERVAL))

    def train(values: list[float]) -> list[ScalarPoint]:
        # Exercise the runner's current exact duplicate train events.
        return [
            point
            for step, value in zip(train_steps, values)
            for point in (ScalarPoint(step, value), ScalarPoint(step, value))
        ]

    eval_loss = [1.0 - eval_fraction * i / (len(eval_steps) - 1) for i in range(8)]
    eval_mae = [0.5 - 0.5 * eval_fraction * i / 7 for i in range(8)]
    return {
        TRAIN_LOSS_TAG: train([2.0 - 0.02 * step for step in train_steps]),
        TRAIN_MAE_TAG: train([0.8 - 0.008 * step for step in train_steps]),
        TRAIN_GRAD_NORM_TAG: train([0.5] * MAX_STEPS),
        TRAIN_PRED_MEAN_TAG: train([-0.5] * MAX_STEPS),
        TRAIN_PRED_STD_TAG: train([0.1] * MAX_STEPS),
        EVAL_LOSS_TAG: [
            ScalarPoint(step, value) for step, value in zip(eval_steps, eval_loss)
        ],
        EVAL_MAE_TAG: [
            ScalarPoint(step, value) for step, value in zip(eval_steps, eval_mae)
        ],
    }


class SmokeConfigTest(unittest.TestCase):
    def test_config_is_fixed_small_value_train_only(self) -> None:
        summary = validate_config(SMOKE_CONFIG)
        self.assertEqual(summary["subset_samples"], 16)
        self.assertEqual(summary["subset_passes"], 32)
        self.assertEqual(
            summary["sample_episode_frames"], [list(x) for x in SAMPLE_EPISODE_FRAMES]
        )

        env = {
            "REPO_PATH": str(REPO_ROOT),
            "TASK9_RECAP_VALUE_SMOKE_RUN_DIR": "/tmp/task9-value-smoke-test",
            "TASK9_RECAP_VALUE_CACHE_DIR": str(REPO_ROOT / "task9_recap/cache"),
            "TASK9_RECAP_VALUE_IPC_TMPDIR": "/tmp/t9v",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            with initialize_config_dir(
                version_base="1.1", config_dir=str(SMOKE_CONFIG.parent)
            ):
                config = compose(config_name="goal9_value_overfit_smoke")
                OmegaConf.resolve(config)
        keys = config.data.train_data_paths[0].sample_episode_frames
        self.assertNotIsInstance(keys[0], (list, tuple))
        episode_index = {
            "from": [episode * 320 for episode in range(5)],
            "to": [(episode + 1) * 320 for episode in range(5)],
        }
        self.assertEqual(
            resolve_sample_episode_frames(episode_index, keys),
            [episode * 320 + frame for episode, frame in SAMPLE_EPISODE_FRAMES],
        )
        self.assertFalse(config.data.do_augment)
        self.assertEqual(config.runner.max_steps, 64)
        self.assertNotIn("value_val", str(config).lower())
        self.assertNotIn("holdout", str(config).lower())
        self.assertEqual(
            config.cluster.component_placement["actor,env,rollout"].node_group,
            "value_cache",
        )
        worker_env = config.cluster.node_groups[0].env_configs[0].env_vars
        self.assertEqual(
            worker_env[1].HF_DATASETS_CACHE,
            str(REPO_ROOT / "task9_recap/cache/huggingface/datasets"),
        )
        self.assertEqual(worker_env[2].TMPDIR, "/tmp/t9v")

    def test_formal_training_contract_remains_separate(self) -> None:
        formal = yaml.safe_load(FORMAL_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(formal["runner"]["max_steps"], 7_500)
        self.assertTrue(formal["data"]["do_augment"])
        self.assertNotIn("sample_episode_frames", str(formal))
        self.assertNotIn("goal9_value_overfit_smoke", FORMAL_LAUNCHER.read_text())

    def test_launcher_is_attach_only_and_has_both_reload_gates(self) -> None:
        script = SMOKE_LAUNCHER.read_text(encoding="utf-8")
        self.assertNotRegex(script, r"(?m)^\s*(?:ray|\"\$\{RAY_BIN\}\")\s+start\b")
        self.assertNotIn('"$@"', script)
        self.assertIn("4 value_train episodes x 4 explicit frames", script)
        self.assertNotIn("first 16", script)
        self.assertIn("strict_load_value_smoke_goal9.py", script)
        self.assertIn("runner.resume_dir=${CHECKPOINT}", script)
        self.assertIn(
            'TASK9_RECAP_VALUE_CACHE_DIR="${REPO_PATH}/task9_recap/cache"',
            script,
        )
        self.assertIn('TASK9_RECAP_VALUE_IPC_TMPDIR="/tmp/t9v"', script)
        self.assertIn("--probe-ipc", script)
        self.assertIn(
            'mkdir -p -- "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TMPDIR}"',
            script,
        )
        self.assertLess(
            script.index("strict_load_command"), script.index("reload_command")
        )
        subprocess.run(["bash", "-n", str(SMOKE_LAUNCHER)], check=True)


class DatasetSamplingRegressionTest(unittest.TestCase):
    def _dataset(self, **kwargs) -> ValueDataset:
        metadata = SimpleNamespace(
            features={"action": {}},
            fps=10,
            total_episodes=3,
            tasks={},
        )
        with (
            mock.patch.object(
                value_model, "LeRobotDatasetMetadata", return_value=metadata
            ),
            mock.patch.object(value_model, "LeRobotDataset", return_value=_FakeBase()),
            mock.patch.object(value_model, "load_returns_sidecar", return_value={}),
            mock.patch.object(value_model, "load_task_descriptions", return_value=None),
            mock.patch.object(ValueDataset, "_build_transform", return_value=None),
        ):
            return ValueDataset(
                dataset_path="/tmp/fake-value-data",
                robot_type="libero",
                model_type="pi05",
                return_min=-1.0,
                return_max=0.0,
                **kwargs,
            )

    def test_default_and_episode_percentage_paths_are_unchanged(self) -> None:
        default = self._dataset()
        self.assertIsNone(default._indices)
        self.assertEqual(len(default), 15)
        percentage = self._dataset(episode_percentage=67)
        self.assertEqual(percentage._indices, list(range(10)))
        self.assertEqual(len(percentage), 10)
        full = self._dataset(episode_percentage=100)
        self.assertIsNone(full._indices)

    def test_explicit_keys_and_invalid_combinations(self) -> None:
        explicit = self._dataset(sample_episode_frames=[[1, 2], [0, 4]])
        self.assertEqual(explicit._indices, [7, 4])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self._dataset(sample_episode_frames=[[0, 0]], max_samples=1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            resolve_sample_episode_frames({"from": [0], "to": [5]}, [[0, 1], [0, 1]])
        with self.assertRaisesRegex(ValueError, "out of range"):
            resolve_sample_episode_frames({"from": [0], "to": [5]}, [[0, 5]])


class SmokeGateTest(unittest.TestCase):
    def test_sample_identity_is_content_addressed_and_balanced(self) -> None:
        summary = validate_sample_records(_sample_records())
        self.assertEqual(summary["identity_sha256"], EXPECTED_SAMPLE_IDENTITY_SHA256)
        self.assertEqual(summary["success_episodes"], [3, 4])
        self.assertEqual(summary["failure_episodes"], [0, 1])
        drifted = copy.deepcopy(_sample_records())
        drifted[0]["raw_return"] += 1.0
        with self.assertRaises(SmokeGateError):
            validate_sample_records(drifted)

    def test_expected_value_mae_uses_scalar_expectation(self) -> None:
        summary = FSDPValueSftWorker._compute_expected_value_mae(
            torch.tensor([-1.0, -0.25]),
            torch.tensor([-0.5, 0.0]),
        )
        self.assertAlmostEqual(summary["expected_value_mae"], 0.375)

    def test_metric_gate_requires_material_eval_improvement(self) -> None:
        summary = evaluate_metric_series(_metric_series(eval_fraction=0.30))
        self.assertEqual(summary["minimum_eval_relative_decrease"], 0.10)
        with self.assertRaisesRegex(SmokeGateError, "less than 10%"):
            evaluate_metric_series(_metric_series(eval_fraction=0.01))
        zero_grad = _metric_series()
        zero_grad[TRAIN_GRAD_NORM_TAG] = [
            ScalarPoint(point.step, 0.0) for point in zero_grad[TRAIN_GRAD_NORM_TAG]
        ]
        with self.assertRaisesRegex(SmokeGateError, "all gradient norms are zero"):
            evaluate_metric_series(zero_grad)

    def test_strict_state_normalization_rejects_shape_drift(self) -> None:
        state, summary = normalize_and_validate_state_dict(
            {"model.weight": torch.ones(2, 3)},
            {"weight": torch.zeros(2, 3)},
        )
        self.assertEqual(set(state), {"weight"})
        self.assertTrue(summary["strict"])
        with self.assertRaisesRegex(PredictionGenerationError, "shape mismatches"):
            normalize_and_validate_state_dict(
                {"weight": torch.ones(3, 2)},
                {"weight": torch.zeros(2, 3)},
            )
        strict_source = STRICT_GATE.read_text(encoding="utf-8")
        self.assertIn("weights_only=True", strict_source)
        self.assertIn("load_state_dict(normalized_state, strict=True)", strict_source)


if __name__ == "__main__":
    unittest.main()
