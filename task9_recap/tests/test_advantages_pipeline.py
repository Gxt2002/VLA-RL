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
"""Lightweight tests for the Goal-9 advantage wrapper pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from task9_recap.tools.advantage_runtime_goal9 import (
    CACHE_ENV_VAR,
    IPC_TMP_ENV_VAR,
    IPC_TMPDIR,
    WORK_TMP_ENV_VAR,
    validate_runtime_environment,
)
from task9_recap.tools.preflight_advantages import (
    AdvantagePreflightError,
    checkpoint_identity,
    ensure_output_absent,
    sha256_file,
    verify_checkpoint_identity,
)
from task9_recap.tools.publish_advantages import publish_advantages
from task9_recap.tools.validate_advantages import (
    AdvantageValidationError,
    atomic_write_json,
    validate_advantages,
)

SPLITS = ("value_train", "value_val", "holdout")
STAGE_TAG = "tiny__staging_test"
FINAL_TAG = "tiny"
RETURNS_TAG = "tiny"
SPECS = dict.fromkeys(SPLITS, (1, 4))


def _write_tiny_outputs(root: Path, *, corrupt_boundary: bool = False) -> float:
    returns = np.array([-3.0, -2.0, -1.0, 0.0], dtype=np.float64)
    rewards = np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float64)
    values = np.array([-0.8, -0.6, -0.4, -0.2], dtype=np.float64)
    next_values = np.array([-0.4, -0.2, 0.0, 0.0], dtype=np.float64)
    reward_sum_raw = np.array([-2.0, -2.0, -1.0, 0.0], dtype=np.float64)
    reward_sum = reward_sum_raw / 3.0
    continuous = reward_sum + next_values - values
    threshold = float(np.percentile(np.tile(continuous, 3), 50.0))

    for split in SPLITS:
        meta_dir = root / split / "meta"
        meta_dir.mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "episode_index": pa.array([0] * 4, type=pa.int64()),
                    "frame_index": pa.array(range(4), type=pa.int64()),
                    "return": pa.array(returns, type=pa.float32()),
                    "reward": pa.array(rewards, type=pa.float32()),
                }
            ),
            meta_dir / f"returns_{RETURNS_TAG}.parquet",
        )
        split_next = next_values.copy()
        if corrupt_boundary and split == "value_train":
            split_next[2] = -0.1
        pq.write_table(
            pa.table(
                {
                    "episode_index": pa.array([0] * 4, type=pa.int64()),
                    "frame_index": pa.array(range(4), type=pa.int64()),
                    "advantage_continuous": pa.array(continuous, type=pa.float64()),
                    "return": pa.array(returns, type=pa.float64()),
                    "value_current": pa.array(values, type=pa.float64()),
                    "value_next": pa.array(split_next, type=pa.float64()),
                    "reward_sum": pa.array(reward_sum, type=pa.float64()),
                    "reward_sum_raw": pa.array(reward_sum_raw, type=pa.float64()),
                    "num_valid_rewards": pa.array([2, 2, 2, 1], type=pa.int64()),
                    "advantage": pa.array(continuous >= threshold, type=pa.bool_()),
                    "dataset_name": pa.array([split] * 4, type=pa.string()),
                }
            ),
            meta_dir / f"advantages_{STAGE_TAG}.parquet",
        )
        mixture = {
            "global_return_min": -3.0,
            "global_return_max": 0.0,
            "datasets": [{"name": name, "weight": 1.0} for name in SPLITS],
            "tags": {
                STAGE_TAG: {
                    "unified_threshold": threshold,
                    "positive_quantile": 0.5,
                }
            },
        }
        (root / split / "mixture_config.yaml").write_text(
            yaml.safe_dump(mixture, sort_keys=True),
            encoding="utf-8",
        )
    return threshold


class AdvantageConfigTest(unittest.TestCase):
    def test_goal9_protocol_is_locked_in_config(self) -> None:
        path = (
            Path(__file__).parents[1]
            / "configs"
            / "process"
            / "compute_advantages_goal9.yaml"
        )
        config = yaml.safe_load(path.read_text(encoding="utf-8"))

        self.assertEqual(config["data"]["advantage_lookahead_step"], 50)
        self.assertEqual(config["advantage"]["positive_quantile"], 0.3)
        self.assertEqual(
            config["advantage"]["work_tmpdir"],
            "${oc.env:TASK9_RECAP_ADVANTAGE_WORK_TMPDIR}",
        )
        self.assertEqual(config["data"]["return_min"], -639.0)
        self.assertEqual(config["data"]["return_max"], 0.0)
        entries = config["data"]["train_data_paths"]
        self.assertEqual(len(entries), 3)
        self.assertTrue(all(entry["type"] == "rollout" for entry in entries))

    def test_formal_launcher_separates_ipc_and_nas_work_temp(self) -> None:
        task_root = Path(__file__).parents[1]
        launcher = (task_root / "scripts/compute_advantages_goal9.sh").read_text(
            encoding="utf-8"
        )
        core = (
            task_root.parent / "examples/recap/process/compute_advantages.py"
        ).read_text(encoding="utf-8")

        self.assertIn('TASK9_RECAP_ADVANTAGE_IPC_TMPDIR="/tmp/t9a"', launcher)
        self.assertIn('TASK9_RECAP_ADVANTAGE_WORK_TMPDIR="${WORK_TMPDIR}"', launcher)
        self.assertIn(
            'HF_HOME="${TASK9_RECAP_ADVANTAGE_CACHE_DIR}/huggingface"',
            launcher,
        )
        self.assertIn('export TMPDIR="${TASK9_RECAP_ADVANTAGE_IPC_TMPDIR}"', launcher)
        self.assertNotIn('export TMPDIR="${RUN_DIR}/tmp"', launcher)
        self.assertIn("dir=resolved_work_tmpdir", core)


class AdvantageRuntimeContractTest(unittest.TestCase):
    def test_runtime_paths_keep_cache_and_work_files_on_task_storage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repo_root = Path(temporary) / "repo"
            run_dir = repo_root / "task9_recap/runs/advantages/formal-test"
            cache_root = repo_root / "task9_recap/cache"
            work_tmpdir = run_dir / "tmp"
            for path in (
                cache_root / "huggingface/datasets",
                work_tmpdir,
            ):
                path.mkdir(parents=True)
            runtime_env = {
                CACHE_ENV_VAR: str(cache_root),
                IPC_TMP_ENV_VAR: str(IPC_TMPDIR),
                WORK_TMP_ENV_VAR: str(work_tmpdir),
                "HF_HOME": str(cache_root / "huggingface"),
                "HF_DATASETS_CACHE": str(cache_root / "huggingface/datasets"),
                "TMPDIR": str(IPC_TMPDIR),
            }
            IPC_TMPDIR.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", runtime_env, clear=False):
                summary = validate_runtime_environment(repo_root, run_dir)

        self.assertEqual(summary["ipc_tmpdir"], str(IPC_TMPDIR))
        self.assertEqual(summary["work_tmpdir"], str(work_tmpdir.resolve()))
        self.assertEqual(summary["cache_root"], str(cache_root.resolve()))


class AdvantagePreflightTest(unittest.TestCase):
    def test_checkpoint_identity_detects_post_preflight_change(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint"
            weight = checkpoint / "actor" / "model_state_dict" / "full_weights.pt"
            weight.parent.mkdir(parents=True)
            weight.write_bytes(b"value-v1")
            identity = checkpoint_identity(checkpoint)
            verify_checkpoint_identity(identity)

            weight.write_bytes(b"value-v2")
            with self.assertRaisesRegex(AdvantagePreflightError, "identity changed"):
                verify_checkpoint_identity(identity)

    def test_checkpoint_identity_detects_norm_stats_change(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint"
            weight = checkpoint / "model_state_dict" / "full_weights.pt"
            norm_stats = checkpoint / "norm_stats" / "libero" / "norm_stats.json"
            weight.parent.mkdir(parents=True)
            norm_stats.parent.mkdir(parents=True)
            weight.write_bytes(b"value")
            norm_stats.write_text('{"state": "v1"}', encoding="utf-8")
            identity = checkpoint_identity(checkpoint)
            verify_checkpoint_identity(identity)

            norm_stats.write_text('{"state": "v2"}', encoding="utf-8")
            with self.assertRaisesRegex(AdvantagePreflightError, "identity changed"):
                verify_checkpoint_identity(identity)

    def test_output_guard_refuses_existing_final_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in SPLITS:
                (root / split / "meta").mkdir(parents=True)
            ensure_output_absent(
                root,
                final_tag=FINAL_TAG,
                stage_tag=STAGE_TAG,
            )
            (root / "value_val" / "meta" / "advantages_tiny.parquet").touch()
            with self.assertRaisesRegex(
                AdvantagePreflightError, "refusing to overwrite"
            ):
                ensure_output_absent(
                    root,
                    final_tag=FINAL_TAG,
                    stage_tag=STAGE_TAG,
                )


class AdvantageValidationTest(unittest.TestCase):
    def test_validates_global_threshold_and_episode_tail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            threshold = _write_tiny_outputs(root)
            summary = validate_advantages(
                root,
                advantage_tag=STAGE_TAG,
                returns_tag=RETURNS_TAG,
                split_specs=SPECS,
                expected_steps=4,
                lookahead_steps=2,
                positive_quantile=0.5,
                return_min=-3.0,
                return_max=0.0,
            )

        self.assertEqual(summary["threshold"], threshold)
        self.assertEqual(summary["totals"]["rows"], 12)
        self.assertEqual(summary["totals"]["positive_count"], 6)
        self.assertEqual(
            summary["protocol"]["threshold_scope"],
            "global_across_all_goal9_splits",
        )
        for split in SPLITS:
            self.assertEqual(summary["splits"][split]["positive_count"], 2)

    def test_rejects_cross_episode_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_tiny_outputs(root, corrupt_boundary=True)
            with self.assertRaisesRegex(AdvantageValidationError, "bootstraps across"):
                validate_advantages(
                    root,
                    advantage_tag=STAGE_TAG,
                    returns_tag=RETURNS_TAG,
                    split_specs=SPECS,
                    expected_steps=4,
                    lookahead_steps=2,
                    positive_quantile=0.5,
                    return_min=-3.0,
                    return_max=0.0,
                )

    def test_publish_adds_canonical_columns_and_commit_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_tiny_outputs(root)
            stage_summary = validate_advantages(
                root,
                advantage_tag=STAGE_TAG,
                returns_tag=RETURNS_TAG,
                split_specs=SPECS,
                expected_steps=4,
                lookahead_steps=2,
                positive_quantile=0.5,
                return_min=-3.0,
                return_max=0.0,
            )
            preflight_path = root / "preflight.json"
            stage_validation_path = root / "stage_validation.json"
            atomic_write_json(
                preflight_path,
                {
                    "schema": "task9_recap_advantage_preflight_v1",
                    "overall_valid": True,
                    "dataset_root": str(root.resolve()),
                    "stage_tag": STAGE_TAG,
                    "final_tag": FINAL_TAG,
                    "value_checkpoint": {"aggregate_sha256": "frozen"},
                    "assets": {},
                    "source_files": [],
                },
            )
            stage_summary["preflight_report_sha256"] = sha256_file(preflight_path)
            atomic_write_json(stage_validation_path, stage_summary)

            manifest = publish_advantages(
                root,
                stage_tag=STAGE_TAG,
                final_tag=FINAL_TAG,
                run_id="unit-test",
                preflight_report_path=preflight_path,
                stage_validation_path=stage_validation_path,
                expected_lookahead_steps=2,
                expected_positive_quantile=0.5,
            )
            summary = validate_advantages(
                root,
                advantage_tag=FINAL_TAG,
                returns_tag=RETURNS_TAG,
                split_specs=SPECS,
                expected_steps=4,
                lookahead_steps=2,
                positive_quantile=0.5,
                return_min=-3.0,
                return_max=0.0,
                require_canonical=True,
                manifest_path=manifest,
            )
            final_columns = set(
                pq.read_schema(
                    root / "value_train" / "meta" / f"advantages_{FINAL_TAG}.parquet"
                ).names
            )

        self.assertTrue(
            {"value", "next_value", "advantage_raw", "threshold"} <= final_columns
        )
        self.assertEqual(summary["totals"]["positive_count"], 6)
        self.assertTrue(manifest.name.endswith("_manifest.json"))


if __name__ == "__main__":
    unittest.main()
