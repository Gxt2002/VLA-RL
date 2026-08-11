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
"""Tests for the final ValueNet-selection gate on advantage generation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from task9_recap.tools.evaluate_value_checkpoints import publish_evaluation_report
from task9_recap.tools.preflight_advantages import (
    AdvantagePreflightError,
    sha256_file,
    validate_value_selection_report,
)
from task9_recap.tools.value_checkpoint_evaluator import REPORT_SCHEMA, EvaluationSpec


def _spec(root: Path) -> EvaluationSpec:
    return EvaluationSpec(
        repo_root=root,
        config_path=root / "config.yaml",
        dataset_root=root / "data",
        siglip_dir=root / "siglip",
        gemma_dir=root / "gemma",
        training_runs_root=root / "training",
        predictions_root=root / "predictions",
        reports_root=root / "reports",
    )


def _checkpoint(root: Path, name: str = "global_step_1500") -> tuple[Path, dict]:
    checkpoint = root / "training/run/goal9_value_sft/checkpoints" / name
    weight = checkpoint / "actor/model_state_dict/full_weights.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"strict-value-weights")
    identity = {
        "path": str(checkpoint.resolve()),
        "run_dir": str((root / "training/run").resolve()),
        "global_step": int(name.rsplit("_", 1)[-1]),
        "full_weights_path": str(weight.resolve()),
        "full_weights_size_bytes": weight.stat().st_size,
        "full_weights_sha256": sha256_file(weight),
        "run_config_sha256": "e" * 64,
        "dcp_present": True,
    }
    return checkpoint, identity


def _report(checkpoint: dict) -> dict:
    required_steps = [1500, 3000, 4500, 6000, 7500]
    candidates = []
    for step in required_steps:
        evaluated_checkpoint = dict(checkpoint)
        evaluated_checkpoint["global_step"] = step
        evaluated_checkpoint["path"] = str(
            Path(checkpoint["path"]).with_name(f"global_step_{step}")
        )
        evaluated_checkpoint["full_weights_path"] = checkpoint[
            "full_weights_path"
        ].replace("global_step_1500", f"global_step_{step}")
        gates = {
            "mae_vs_train_mean": {
                "threshold": 0.10,
                "observed": 0.20,
                "passed": True,
            },
            "mae_vs_train_median": {
                "threshold": 0.10,
                "observed": 0.20,
                "passed": True,
            },
            "frame0_stable_success_roc_auc": {
                "threshold": 0.65,
                "observed": 0.75,
                "passed": True,
            },
            "stable_success_terminal_window_trend": {
                "threshold": 0.0,
                "observed": 0.05,
                "window_frames": 25,
                "passed": True,
            },
        }
        candidates.append(
            {
                "checkpoint": evaluated_checkpoint,
                "prediction_bundle": {
                    "producer": {
                        "adapter": "task9_recap_goal9_value_prediction_adapter_v1",
                        "status": "completed",
                        "adapter_code_sha256": sha256_file(
                            Path(__file__).parents[1]
                            / "tools/generate_value_predictions.py"
                        ),
                        "holdout_accessed": False,
                    }
                },
                "metrics": {"gates": gates, "all_gates_passed": True},
                "all_gates_passed": True,
            }
        )
    return {
        "schema": REPORT_SCHEMA,
        "protocol": {
            "selection_split": "value_val",
            "constant_baseline_source_split": "value_train",
            "holdout_evaluated": False,
            "tensorboard_selection_is_provisional": True,
            "candidate_count": 5,
            "required_global_steps": required_steps,
        },
        "data_identity": {
            "split": "value_val",
            "holdout_opened": False,
            "conversion_manifest_sha256": "e837473dee534c388a748cd2b386ae5e12cc2a6d838b8da9ebdd2c2c2ab704e5",
            "value_train_returns_sha256": "f4570b171884bc2ddd0b76778ec3e2ec57474d9d29d2a80932b29a03779112a2",
            "value_val_returns_sha256": "5c13a1f211fccd769c0484660c2f158a09f9e53629a3174f9d7d1957994aeccb",
            "value_val_provenance_sha256": "63c626fd74906050cec919b79ccae938c9598f9e69d6773462658e86ea3b765f",
        },
        "candidates": candidates,
        "final_selection": {
            "status": "final_value_val_checkpoint_selected",
            "checkpoint": checkpoint,
            "all_gates_passed": True,
        },
        "all_gates_passed": True,
    }


def _publish(root: Path, report: dict, report_id: str) -> Path:
    result = publish_evaluation_report(
        report,
        spec=_spec(root),
        report_id=report_id,
        created_at="2026-01-01T00:00:00+00:00",
    )
    return Path(result["report_path"])


class ValueSelectionGateTest(unittest.TestCase):
    def test_accepts_exact_final_selected_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, identity = _checkpoint(root)
            report_path = _publish(root, _report(identity), "accepted")
            result = validate_value_selection_report(
                report_path,
                value_checkpoint=checkpoint,
                reports_root=root / "reports",
            )

        self.assertTrue(result["all_gates_passed"])
        self.assertEqual(result["selected_checkpoint"]["global_step"], 1500)

    def test_rejects_checkpoint_not_selected_by_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected, identity = _checkpoint(root)
            other, _ = _checkpoint(root, "global_step_3000")
            report_path = _publish(root, _report(identity), "wrong-checkpoint")
            with self.assertRaisesRegex(
                AdvantagePreflightError, "not the final selected"
            ):
                validate_value_selection_report(
                    report_path,
                    value_checkpoint=other,
                    reports_root=root / "reports",
                )
            self.assertNotEqual(selected, other)

    def test_rejects_consistently_hashed_failed_gate_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, identity = _checkpoint(root)
            report = _report(identity)
            gate = report["candidates"][0]["metrics"]["gates"][
                "frame0_stable_success_roc_auc"
            ]
            gate["observed"] = 0.64
            gate["passed"] = False
            report_path = _publish(root, report, "failed-gate")
            with self.assertRaisesRegex(AdvantagePreflightError, "gate did not pass"):
                validate_value_selection_report(
                    report_path,
                    value_checkpoint=checkpoint,
                    reports_root=root / "reports",
                )

    def test_rejects_holdout_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, identity = _checkpoint(root)
            report = _report(identity)
            report["protocol"]["holdout_evaluated"] = True
            report_path = _publish(root, report, "holdout-leak")
            with self.assertRaisesRegex(AdvantagePreflightError, "opened holdout"):
                validate_value_selection_report(
                    report_path,
                    value_checkpoint=checkpoint,
                    reports_root=root / "reports",
                )

    def test_rejects_missing_epoch_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, identity = _checkpoint(root)
            report = _report(identity)
            report["candidates"].pop()
            report["protocol"]["candidate_count"] = 4
            report_path = _publish(root, report, "missing-epoch")
            with self.assertRaisesRegex(AdvantagePreflightError, "all five"):
                validate_value_selection_report(
                    report_path,
                    value_checkpoint=checkpoint,
                    reports_root=root / "reports",
                )

    def test_rejects_tampered_report_even_if_json_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, identity = _checkpoint(root)
            report_path = _publish(root, _report(identity), "tampered")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["all_gates_passed"] = False
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(AdvantagePreflightError, "SHA256 mismatch"):
                validate_value_selection_report(
                    report_path,
                    value_checkpoint=checkpoint,
                    reports_root=root / "reports",
                )


if __name__ == "__main__":
    unittest.main()
