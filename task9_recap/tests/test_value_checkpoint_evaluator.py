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
"""Unit tests for strict Goal-9 ValueNet checkpoint evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from task9_recap.tools.evaluate_value_checkpoints import publish_evaluation_report
from task9_recap.tools.value_checkpoint_evaluator import (
    ADAPTER_NAME,
    PREDICTION_SCHEMA,
    REPORT_SCHEMA,
    EvaluationContext,
    EvaluationSpec,
    ValueEvaluationError,
    _roc_auc,
    _validate_manifest,
    approved_adapter_code_sha256,
    compute_value_metrics,
    validate_complete_candidate_set,
)


def _metric_frames() -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    rows = []
    prediction_rows = []
    for episode_index, success in enumerate((False, False, True, True)):
        for frame_index in range(50):
            if success:
                value = -0.60 if frame_index < 25 else -0.10
            else:
                value = -0.95 if frame_index == 0 else -0.70
            rows.append(
                {
                    "episode_index": episode_index,
                    "frame_index": frame_index,
                    "target_value": value,
                    "stable_success": success,
                }
            )
            prediction_rows.append(
                {
                    "episode_index": episode_index,
                    "frame_index": frame_index,
                    "predicted_value": value,
                }
            )
    train_targets = np.tile(np.array([-1.0, 0.0], dtype=np.float64), 100)
    return train_targets, pd.DataFrame(rows), pd.DataFrame(prediction_rows)


def _context(root: Path) -> EvaluationContext:
    spec = EvaluationSpec(
        repo_root=root,
        config_path=root / "config.yaml",
        dataset_root=root / "data",
        siglip_dir=root / "siglip",
        gemma_dir=root / "gemma",
        training_runs_root=root / "training",
        predictions_root=root / "predictions",
        reports_root=root / "reports",
        train_episodes=1,
        train_rows=2,
        val_episodes=4,
        val_rows=200,
        steps_per_episode=50,
        conversion_manifest_sha256="a" * 64,
        train_returns_sha256="b" * 64,
        val_returns_sha256="c" * 64,
        val_provenance_sha256="d" * 64,
    )
    train_targets, value_val, _ = _metric_frames()
    return EvaluationContext(
        spec=spec,
        train_targets=train_targets,
        value_val=value_val,
        config_summary={"config_sha256": "e" * 64},
        data_identity={
            "split": "value_val",
            "holdout_opened": False,
        },
        model_identity={"combined_sha256": "f" * 64},
    )


class ValueMetricsTest(unittest.TestCase):
    def test_perfect_predictions_pass_every_frozen_gate(self) -> None:
        train_targets, value_val, predictions = _metric_frames()
        metrics = compute_value_metrics(
            train_targets=train_targets,
            value_val=value_val,
            predictions=predictions,
        )

        self.assertEqual(metrics["all_frame_mae"], 0.0)
        self.assertEqual(metrics["frame0_stable_success_roc_auc"], 1.0)
        self.assertTrue(metrics["all_gates_passed"])
        self.assertEqual(
            metrics["gates"]["frame0_stable_success_roc_auc"]["threshold"],
            0.65,
        )
        self.assertGreater(
            metrics["temporal_diagnostics"][
                "stable_success_mean_last_25_minus_first_25"
            ],
            0.0,
        )

    def test_auc_uses_frame_zero_only_and_handles_ties(self) -> None:
        train_targets, value_val, predictions = _metric_frames()
        later = predictions["frame_index"] > 0
        predictions.loc[later & value_val["stable_success"], "predicted_value"] = -1.0
        predictions.loc[later & ~value_val["stable_success"], "predicted_value"] = 0.0
        metrics = compute_value_metrics(
            train_targets=train_targets,
            value_val=value_val,
            predictions=predictions,
        )

        self.assertEqual(metrics["frame0_stable_success_roc_auc"], 1.0)
        self.assertEqual(
            _roc_auc(
                np.array([False, True]),
                np.array([-0.5, -0.5]),
            ),
            0.5,
        )

    def test_non_positive_success_terminal_trend_fails_closed(self) -> None:
        train_targets, value_val, predictions = _metric_frames()
        predictions.loc[value_val["stable_success"], "predicted_value"] = -0.60
        metrics = compute_value_metrics(
            train_targets=train_targets,
            value_val=value_val,
            predictions=predictions,
        )

        gate = metrics["gates"]["stable_success_terminal_window_trend"]
        self.assertEqual(gate["window_frames"], 25)
        self.assertFalse(gate["passed"])
        self.assertFalse(metrics["all_gates_passed"])

    def test_nan_predictions_are_rejected(self) -> None:
        train_targets, value_val, predictions = _metric_frames()
        predictions.loc[0, "predicted_value"] = np.nan
        with self.assertRaisesRegex(ValueEvaluationError, "NaN/Inf"):
            compute_value_metrics(
                train_targets=train_targets,
                value_val=value_val,
                predictions=predictions,
            )


class PredictionManifestTest(unittest.TestCase):
    def test_holdout_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            context = _context(Path(temporary))
            checkpoint = {"path": "/checkpoint", "full_weights_sha256": "1" * 64}
            manifest = {
                "schema": PREDICTION_SCHEMA,
                "split": "holdout",
                "tag": "goal9_sft_r1",
                "episodes": 4,
                "rows": 200,
                "steps_per_episode": 50,
                "producer": {
                    "adapter": ADAPTER_NAME,
                    "status": "completed",
                    "adapter_code_sha256": approved_adapter_code_sha256(),
                    "holdout_accessed": False,
                },
                "checkpoint": checkpoint,
                "data_identity": context.data_identity,
                "model_identity": context.model_identity,
                "normalization": {
                    "prediction_scale": "normalized_return_minus_one_zero",
                    "return_min": -639.0,
                    "return_max": 0.0,
                    "v_min": -1.0,
                    "v_max": 0.0,
                },
                "predictions": {
                    "file": "predictions.parquet",
                    "sha256": "3" * 64,
                    "columns": [
                        "episode_index",
                        "frame_index",
                        "predicted_value",
                    ],
                },
            }
            with self.assertRaisesRegex(ValueEvaluationError, "only value_val"):
                _validate_manifest(
                    manifest,
                    checkpoint=checkpoint,
                    context=context,
                )

    def test_checkpoint_manifest_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            context = _context(Path(temporary))
            checkpoint = {"path": "/checkpoint", "full_weights_sha256": "1" * 64}
            manifest_checkpoint = dict(checkpoint)
            manifest_checkpoint["full_weights_sha256"] = "9" * 64
            manifest = {
                "schema": PREDICTION_SCHEMA,
                "split": "value_val",
                "tag": "goal9_sft_r1",
                "episodes": 4,
                "rows": 200,
                "steps_per_episode": 50,
                "producer": {
                    "adapter": ADAPTER_NAME,
                    "status": "completed",
                    "adapter_code_sha256": approved_adapter_code_sha256(),
                    "holdout_accessed": False,
                },
                "checkpoint": manifest_checkpoint,
                "data_identity": context.data_identity,
                "model_identity": context.model_identity,
                "normalization": {
                    "prediction_scale": "normalized_return_minus_one_zero",
                    "return_min": -639.0,
                    "return_max": 0.0,
                    "v_min": -1.0,
                    "v_max": 0.0,
                },
                "predictions": {
                    "file": "predictions.parquet",
                    "sha256": "3" * 64,
                    "columns": [
                        "episode_index",
                        "frame_index",
                        "predicted_value",
                    ],
                },
            }
            with self.assertRaisesRegex(ValueEvaluationError, "checkpoint identity"):
                _validate_manifest(
                    manifest,
                    checkpoint=checkpoint,
                    context=context,
                )


class CompleteCandidateSetTest(unittest.TestCase):
    def test_requires_every_formal_epoch_from_one_run(self) -> None:
        candidates = [
            {
                "checkpoint": {
                    "path": f"/run/checkpoints/global_step_{step}",
                    "global_step": step,
                    "run_dir": "/run",
                }
            }
            for step in (1500, 3000, 4500, 6000, 7500)
        ]
        self.assertEqual(validate_complete_candidate_set(candidates), "/run")

        with self.assertRaisesRegex(ValueEvaluationError, "all five"):
            validate_complete_candidate_set(candidates[:-1])

        candidates[-1]["checkpoint"]["global_step"] = 6000
        with self.assertRaisesRegex(ValueEvaluationError, "exactly"):
            validate_complete_candidate_set(candidates)


class AtomicReportTest(unittest.TestCase):
    def test_report_is_atomic_and_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            context = _context(Path(temporary))
            report = {
                "schema": REPORT_SCHEMA,
                "all_gates_passed": False,
                "final_selection": {"checkpoint": None},
            }
            result = publish_evaluation_report(
                report,
                spec=context.spec,
                report_id="unit-test",
                created_at="2026-01-01T00:00:00+00:00",
            )
            report_dir = Path(result["report_dir"])
            self.assertEqual((report_dir / "STATUS").read_text(), "completed\n")
            self.assertTrue((report_dir / "report.sha256").is_file())
            with self.assertRaisesRegex(ValueEvaluationError, "overwrite"):
                publish_evaluation_report(
                    report,
                    spec=context.spec,
                    report_id="unit-test",
                )


if __name__ == "__main__":
    unittest.main()
