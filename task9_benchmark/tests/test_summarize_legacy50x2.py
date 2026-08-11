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

"""Tests for combining two legacy 50-trial evaluations."""

import pytest

from task9_benchmark.tools.summarize_legacy50x2 import (
    LegacySummaryError,
    counts_from_rates,
)


def test_counts_from_two_50_trial_rates() -> None:
    summary = counts_from_rates([0.94, 0.98])
    assert summary["repeat_counts"] == [47, 49]
    assert summary["combined_count"] == 96
    assert summary["combined_rate"] == 0.96


def test_counts_reject_non_50_trial_rate() -> None:
    with pytest.raises(LegacySummaryError, match="not compatible"):
        counts_from_rates([0.931, 0.98])
