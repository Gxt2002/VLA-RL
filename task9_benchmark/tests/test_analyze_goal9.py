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

"""Tests for the frozen Goal-9 paired analyzer."""

from __future__ import annotations

import json

import pytest

from task9_benchmark.tools.analyze_goal9 import (
    EXPECTED_PROTOCOL,
    BenchmarkError,
    _validate_protocol,
    compare_candidate,
)


def _records(stable_count: int) -> dict[tuple[int, str], dict[str, object]]:
    records = {}
    for index in range(100):
        stable = index < stable_count
        records[(index // 50, f"state-{index % 50:02d}")] = {
            "stable_success": stable,
            "success_once": stable,
            "final_success": stable,
            "lost_after_success": False,
            "restricted_completion_steps": 200 if stable else 320,
        }
    return records


def test_compare_candidate_reports_paired_improvement() -> None:
    result = compare_candidate(
        baseline_records=_records(71),
        candidate_records=_records(85),
        candidate_name="ppo_step40",
    )

    stable = result["metrics"]["stable_success"]
    assert result["pair_count"] == 100
    assert stable["baseline_count"] == 71
    assert stable["candidate_count"] == 85
    assert stable["percentage_point_difference_candidate_minus_sft"] == pytest.approx(
        14.0
    )
    assert stable["mcnemar_exact"]["n01_sft_false_candidate_true"] == 14
    assert stable["mcnemar_exact"]["n10_sft_true_candidate_false"] == 0


def test_compare_candidate_rejects_unpaired_state_ids() -> None:
    candidate = _records(85)
    candidate.pop((1, "state-49"))
    with pytest.raises(BenchmarkError, match="same paired state IDs"):
        compare_candidate(
            baseline_records=_records(71),
            candidate_records=candidate,
            candidate_name="ppo_step40",
        )


def test_protocol_validation_fails_closed(tmp_path) -> None:
    protocol = dict(EXPECTED_PROTOCOL)
    protocol["max_episode_steps"] = 319
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")

    with pytest.raises(BenchmarkError, match="max_episode_steps"):
        _validate_protocol(path)
