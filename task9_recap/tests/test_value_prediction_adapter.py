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
"""Mock and contract tests for strict Goal-9 ValueNet prediction generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from task9_recap.tests.test_value_checkpoint_evaluator import _context
from task9_recap.tools.generate_value_predictions import (
    PredictionGenerationError,
    adapter_code_sha256,
    build_prediction_manifest,
    collect_predictions,
    normalize_and_validate_state_dict,
)


class _FakeValueModel:
    def infer_batch(self, observations, **kwargs):
        del kwargs
        return [{"value": observation["value"]} for observation in observations]


class StrictStateDictTest(unittest.TestCase):
    def test_accepts_exact_or_uniform_model_prefix(self) -> None:
        model_state = {
            "layer.weight": torch.zeros(2, 3),
            "head.bias": torch.zeros(2),
        }
        prefixed = {
            "model.layer.weight": torch.ones(2, 3),
            "model.head.bias": torch.ones(2),
        }
        normalized, summary = normalize_and_validate_state_dict(prefixed, model_state)

        self.assertEqual(set(normalized), set(model_state))
        self.assertTrue(summary["strict"])
        self.assertEqual(summary["missing_key_count"], 0)

    def test_rejects_missing_unexpected_or_wrong_shape(self) -> None:
        model_state = {
            "layer.weight": torch.zeros(2, 3),
            "head.bias": torch.zeros(2),
        }
        with self.assertRaisesRegex(PredictionGenerationError, "missing keys"):
            normalize_and_validate_state_dict(
                {"layer.weight": torch.zeros(2, 3)}, model_state
            )
        with self.assertRaisesRegex(PredictionGenerationError, "unexpected keys"):
            normalize_and_validate_state_dict(
                {
                    "layer.weight": torch.zeros(2, 3),
                    "extra": torch.zeros(1),
                },
                {"layer.weight": torch.zeros(2, 3)},
            )
        with self.assertRaisesRegex(PredictionGenerationError, "shape mismatches"):
            normalize_and_validate_state_dict(
                {"layer.weight": torch.zeros(3, 2)},
                {"layer.weight": torch.zeros(2, 3)},
            )


class MockInferenceTest(unittest.TestCase):
    def test_collects_complete_ordered_finite_predictions(self) -> None:
        batches = [
            (
                [{"value": -0.9}, {"value": -0.8}],
                [
                    {"episode_index": 0, "frame_index": 0},
                    {"episode_index": 0, "frame_index": 1},
                ],
            ),
            (
                [{"value": -0.3}, {"value": -0.1}],
                [
                    {"episode_index": 1, "frame_index": 0},
                    {"episode_index": 1, "frame_index": 1},
                ],
            ),
        ]
        predictions = collect_predictions(
            batches,
            value_model=_FakeValueModel(),
            batch_size=2,
            episodes=2,
            steps_per_episode=2,
            expected_rows=4,
        )

        self.assertEqual(
            list(predictions.columns),
            [
                "episode_index",
                "frame_index",
                "predicted_value",
            ],
        )
        self.assertEqual(
            predictions["predicted_value"].tolist(), [-0.9, -0.8, -0.3, -0.1]
        )

    def test_rejects_missing_or_out_of_support_predictions(self) -> None:
        incomplete = [
            (
                [{"value": -0.5}],
                [{"episode_index": 0, "frame_index": 0}],
            )
        ]
        with self.assertRaisesRegex(PredictionGenerationError, "row count"):
            collect_predictions(
                incomplete,
                value_model=_FakeValueModel(),
                batch_size=1,
                episodes=1,
                steps_per_episode=2,
                expected_rows=2,
            )
        outside_support = [
            (
                [{"value": 0.2}],
                [{"episode_index": 0, "frame_index": 0}],
            )
        ]
        with self.assertRaisesRegex(PredictionGenerationError, "support"):
            collect_predictions(
                outside_support,
                value_model=_FakeValueModel(),
                batch_size=1,
                episodes=1,
                steps_per_episode=1,
                expected_rows=1,
            )


class AdapterContractTest(unittest.TestCase):
    def test_manifest_is_value_val_only_and_source_bound(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            context = _context(Path(temporary))
            manifest = build_prediction_manifest(
                checkpoint={"path": "/checkpoint"},
                context=context,
                prediction_sha256="1" * 64,
            )

        self.assertEqual(manifest["split"], "value_val")
        self.assertFalse(manifest["producer"]["holdout_accessed"])
        self.assertEqual(
            manifest["producer"]["adapter_code_sha256"],
            adapter_code_sha256(),
        )


if __name__ == "__main__":
    unittest.main()
