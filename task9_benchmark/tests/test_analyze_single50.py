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

"""Tests for the Goal-9 Single-50 analyzer."""

from __future__ import annotations

import pytest

from task9_benchmark.tools.analyze_single50 import Single50Error, summarize


def _summary(success_count: int, *, state_prefix: str = "state") -> dict:
    episodes = []
    for index in range(50):
        success = index < success_count
        episodes.append(
            {
                "valid": True,
                "state_id": f"{state_prefix}-{index:02d}",
                "success_once": success,
                "final_success": success,
                "stable_success": success,
                "lost_after_success": False,
                "restricted_completion_steps": 200 if success else 320,
            }
        )
    return {
        "overall_valid": True,
        "episode_count": 50,
        "valid_episode_count": 50,
        "config": {
            "expected_episodes": 50,
            "expected_state_repeats": 1,
            "expected_unique_states": 50,
            "expected_steps": 320,
            "stable_steps": 25,
        },
        "episodes": episodes,
    }


def test_single50_uses_success_once_as_primary_metric() -> None:
    report = summarize(
        {
            "sft": _summary(30),
            "ppo_step40": _summary(40),
            "cfg_epoch5": _summary(35),
        }
    )

    assert report["protocol"]["primary_metric"] == "success_once"
    assert report["policy_metrics"]["sft"]["success_once_rate"] == 0.6
    assert report["policy_metrics"]["ppo_step40"]["success_once_rate"] == 0.8
    assert report["comparisons"]["ppo_step40_minus_sft"][
        "success_once_percentage_points"
    ] == pytest.approx(20.0)


def test_single50_rejects_different_initial_states() -> None:
    with pytest.raises(Single50Error, match="same 50 initial states"):
        summarize(
            {
                "sft": _summary(30),
                "ppo_step40": _summary(40, state_prefix="different"),
                "cfg_epoch5": _summary(35),
            }
        )
