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
"""Tests for the formal Goal-9 Advantage automated diagnostic."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from task9_recap.tools.diagnose_advantages_goal9 import (
    AdvantageDiagnosticError,
    compute_automated_gates,
    ensure_run_output_absent,
    join_outcome_metadata,
    select_representative_episodes,
    validate_canonical_inputs,
)


def _episode_metrics() -> pd.DataFrame:
    rows = []
    for repeat_id in range(8):
        split = (
            "value_train"
            if repeat_id < 6
            else "value_val"
            if repeat_id == 6
            else "holdout"
        )
        for state_slot in range(50):
            episode_index = repeat_id * 50 + state_slot if repeat_id < 6 else state_slot
            if state_slot < 34:
                outcome = "stable"
                first = -0.70 + state_slot * 1e-4
                last = -0.10 + state_slot * 1e-4
                positive_rate = 0.40 + (state_slot % 5) * 0.002
            elif state_slot < 42:
                outcome = "lost"
                first = -0.90 + state_slot * 1e-4
                last = -0.60 + state_slot * 1e-4
                positive_rate = 0.20 + (state_slot % 5) * 0.002
            else:
                outcome = "never"
                first = -0.92 + state_slot * 1e-4
                last = -0.62 + state_slot * 1e-4
                positive_rate = 0.15 + (state_slot % 5) * 0.002
            rows.append(
                {
                    "split": split,
                    "episode_index": episode_index,
                    "repeat_id": repeat_id,
                    "state_slot": state_slot,
                    "outcome": outcome,
                    "value_first25_mean": first,
                    "value_last25_mean": last,
                    "value_last25_minus_first25": last - first,
                    "positive_rate_valid_anchor": positive_rate,
                }
            )
    return pd.DataFrame(rows)


def _join_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    sidecar_rows = []
    metadata_rows = []
    outcomes = {
        "value_train": "stable",
        "value_val": "lost",
        "holdout": "never",
    }
    for split_index, (split, outcome) in enumerate(outcomes.items()):
        stable = outcome == "stable"
        success_once = outcome != "never"
        lost = outcome == "lost"
        metadata_rows.append(
            {
                "split": split,
                "episode_index": 0,
                "repeat_id": split_index,
                "state_slot": 0,
                "stable_success": stable,
                "success_once": success_once,
                "lost_after_success": lost,
                "final_success": stable,
                "first_success_step": 100 if success_once else None,
                "stable_success_step": 150 if stable else None,
                "trailing_success_steps": 30 if stable else 0,
                "num_steps": 320,
            }
        )
        for frame_index in range(320):
            raw_return = (
                float(frame_index - 319) if stable else float(frame_index - 639)
            )
            sidecar_rows.append(
                {
                    "split": split,
                    "episode_index": 0,
                    "frame_index": frame_index,
                    "return": raw_return,
                    "advantage_continuous": 0.1 if frame_index % 3 == 0 else -0.1,
                    "value_current": -0.5,
                    "value_next": -0.4,
                    "reward_sum": -0.2,
                    "advantage": frame_index % 3 == 0,
                }
            )
    return pd.DataFrame(sidecar_rows), pd.DataFrame(metadata_rows)


class AutomatedGateTest(unittest.TestCase):
    def test_strong_synthetic_curves_pass_every_frozen_gate(self) -> None:
        result = compute_automated_gates(
            _episode_metrics(),
            bootstrap_samples=200,
        )

        self.assertEqual(result["name"], "automated_gate")
        self.assertFalse(result["manual_visual_review_performed"])
        self.assertTrue(result["all_passed"])
        self.assertTrue(all(gate["passed"] for gate in result["gates"]))
        self.assertEqual(result["protocol"]["bootstrap"]["seed"], 910052)

    def test_value_trend_and_positive_rate_fail_closed(self) -> None:
        metrics = _episode_metrics()
        holdout_stable = (metrics["split"] == "holdout") & (
            metrics["outcome"] == "stable"
        )
        metrics.loc[holdout_stable, "value_last25_mean"] = -0.80
        metrics.loc[holdout_stable, "value_last25_minus_first25"] = (
            metrics.loc[holdout_stable, "value_last25_mean"]
            - metrics.loc[holdout_stable, "value_first25_mean"]
        )
        metrics.loc[holdout_stable, "positive_rate_valid_anchor"] = 0.05

        result = compute_automated_gates(metrics, bootstrap_samples=100)

        self.assertFalse(result["all_passed"])
        failed = {gate["name"] for gate in result["gates"] if not gate["passed"]}
        self.assertIn(
            "holdout/stable_value_last25_minus_first25",
            failed,
        )
        self.assertIn(
            "holdout/stable_minus_failure_positive_rate_gap",
            failed,
        )


class RepresentativeSelectionTest(unittest.TestCase):
    def test_quantile_selection_is_deterministic_under_row_shuffle(self) -> None:
        metrics = _episode_metrics()
        expected = select_representative_episodes(metrics)
        shuffled = metrics.sample(frac=1.0, random_state=17).reset_index(drop=True)

        actual = select_representative_episodes(shuffled)

        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 9)
        self.assertEqual(
            {(row["outcome"], row["quantile_name"]) for row in actual},
            {
                (outcome, quantile)
                for outcome in ("stable", "lost", "never")
                for quantile in ("q25", "q50", "q75")
            },
        )
        keys = {(row["split"], row["episode_index"]) for row in actual}
        self.assertEqual(len(keys), 9)


class OutcomeJoinTest(unittest.TestCase):
    def test_stable_lost_never_partition_joins_by_keys(self) -> None:
        sidecars, metadata = _join_inputs()

        joined = join_outcome_metadata(
            sidecars,
            metadata,
            enforce_formal_shape=False,
        )

        self.assertEqual(len(joined), 960)
        self.assertEqual(set(joined["outcome"]), {"stable", "lost", "never"})

    def test_tampered_lost_label_is_rejected(self) -> None:
        sidecars, metadata = _join_inputs()
        metadata.loc[metadata["split"] == "value_val", "lost_after_success"] = False

        with self.assertRaisesRegex(
            AdvantageDiagnosticError,
            "lost_after_success semantics drifted",
        ):
            join_outcome_metadata(
                sidecars,
                metadata,
                enforce_formal_shape=False,
            )

    def test_metadata_return_label_mismatch_is_rejected(self) -> None:
        sidecars, metadata = _join_inputs()
        train = metadata["split"] == "value_train"
        metadata.loc[train, "stable_success"] = False
        metadata.loc[train, "success_once"] = False
        metadata.loc[train, "final_success"] = False
        metadata.loc[train, "first_success_step"] = None
        metadata.loc[train, "stable_success_step"] = None
        metadata.loc[train, "trailing_success_steps"] = 0

        with self.assertRaisesRegex(
            AdvantageDiagnosticError,
            "initial return label",
        ):
            join_outcome_metadata(
                sidecars,
                metadata,
                enforce_formal_shape=False,
            )


class CanonicalClosureTest(unittest.TestCase):
    def test_recomputed_validation_must_match_saved_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            canonical = root / "validation_summary.json"
            canonical.write_text(
                json.dumps({"overall_valid": True, "threshold": 0.2}),
                encoding="utf-8",
            )
            with patch(
                "task9_recap.tools.diagnose_advantages_goal9.validate_advantages",
                return_value={"overall_valid": True, "threshold": 0.1},
            ) as validator:
                with self.assertRaisesRegex(
                    AdvantageDiagnosticError,
                    "does not match validation_summary",
                ):
                    validate_canonical_inputs(
                        root,
                        advantage_tag="goal9_sft_r1",
                        returns_tag="goal9_sft_r1",
                        manifest_path=root / "manifest.json",
                        preflight_report=root / "preflight.json",
                        canonical_validation_summary=canonical,
                    )

            self.assertTrue(validator.call_args.kwargs["require_canonical"])
            self.assertEqual(
                validator.call_args.kwargs["manifest_path"],
                root / "manifest.json",
            )
            self.assertEqual(
                validator.call_args.kwargs["preflight_report"],
                root / "preflight.json",
            )


class ImmutableOutputTest(unittest.TestCase):
    def test_existing_run_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "existing"
            run_dir.mkdir()
            with self.assertRaisesRegex(
                AdvantageDiagnosticError,
                "refusing to reuse diagnostic run directory",
            ):
                ensure_run_output_absent(run_dir)


if __name__ == "__main__":
    unittest.main()
