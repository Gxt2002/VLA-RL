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
"""Tests for strict Goal-9 return-sidecar validation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from task9_recap.tools.validate_returns import (
    GOAL9_INSTRUCTION,
    ReturnValidationError,
    validate_split,
)


class ValidateReturnsTest(unittest.TestCase):
    """Exercise success/failure reward semantics on a tiny local dataset."""

    def _make_split(self, root: Path, *, corrupt_failure: bool = False) -> None:
        data_dir = root / "data" / "chunk-000"
        meta_dir = root / "meta"
        data_dir.mkdir(parents=True)
        meta_dir.mkdir(parents=True)

        for episode_index, is_success in enumerate((True, False)):
            pq.write_table(
                pa.table(
                    {
                        "episode_index": pa.array([episode_index] * 4, type=pa.int64()),
                        "frame_index": pa.array(range(4), type=pa.int64()),
                        "is_success": pa.array([is_success] * 4, type=pa.bool_()),
                    }
                ),
                data_dir / f"episode_{episode_index:06d}.parquet",
            )

        success_rewards = np.array([-1, -1, -1, 0], dtype=np.float32)
        failure_rewards = np.array(
            [-1, -1, -1, 0 if corrupt_failure else -4], dtype=np.float32
        )
        rewards = np.concatenate([success_rewards, failure_rewards])
        returns = np.concatenate(
            [
                np.cumsum(success_rewards[::-1])[::-1],
                np.cumsum(failure_rewards[::-1])[::-1],
            ]
        ).astype(np.float32)
        pq.write_table(
            pa.table(
                {
                    "episode_index": pa.array([0] * 4 + [1] * 4, type=pa.int64()),
                    "frame_index": pa.array(list(range(4)) * 2, type=pa.int64()),
                    "return": pa.array(returns, type=pa.float32()),
                    "reward": pa.array(rewards, type=pa.float32()),
                    "prompt": pa.array([GOAL9_INSTRUCTION] * 8, type=pa.string()),
                }
            ),
            meta_dir / "returns_tiny.parquet",
        )
        (meta_dir / "stats.json").write_text(
            json.dumps(
                {
                    "return": {
                        "min": float(returns.min()),
                        "max": float(returns.max()),
                    },
                    "reward": {
                        "min": float(rewards.min()),
                        "max": float(rewards.max()),
                    },
                }
            ),
            encoding="utf-8",
        )
        (meta_dir / "info.json").write_text(
            json.dumps(
                {
                    "features": {
                        "return": {"dtype": "float32"},
                        "reward": {"dtype": "float32"},
                        "prompt": {"dtype": "string"},
                    }
                }
            ),
            encoding="utf-8",
        )

    def test_accepts_success_and_penalized_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._make_split(root)
            result = validate_split(
                root,
                split="tiny",
                tag="tiny",
                expected_episodes=2,
                expected_rows=8,
                expected_successes=1,
                expected_steps=4,
                failure_reward=-4.0,
            )
        self.assertEqual(result.successes, 1)
        self.assertEqual(result.failures, 1)
        self.assertEqual(result.return_min, -7.0)
        self.assertEqual(result.reward_values, (-4.0, -1.0, 0.0))

    def test_rejects_failure_treated_as_sft_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._make_split(root, corrupt_failure=True)
            with self.assertRaisesRegex(ReturnValidationError, "reward protocol"):
                validate_split(
                    root,
                    split="tiny",
                    tag="tiny",
                    expected_episodes=2,
                    expected_rows=8,
                    expected_successes=1,
                    expected_steps=4,
                    failure_reward=-4.0,
                )


if __name__ == "__main__":
    unittest.main()
