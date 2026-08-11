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
"""Tests for deterministic formal Goal-9 paired statistics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from task9_recap.tests.test_cfg_checkpoint_selector import (
    _make_inventory,
    _make_screen,
    _resolved_config,
    _write_config,
    _write_summary,
)
from task9_recap.tools.analyze_cfg_eval import (
    ANALYSIS_SCHEMA,
    analyze_full_results,
    compute_paired_comparison,
    exact_mcnemar_two_sided,
)
from task9_recap.tools.select_cfg_checkpoints import (
    FULL_POLICY_NOISE_SEEDS,
    FULL_RESET_SEED,
    SelectionProtocolError,
    initialize_full_protocol,
    select_top2,
    validate_full_pairing,
)


def _make_full_eval(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    inventory_path, inventory, base_sft = _make_inventory(tmp_path)
    screen_root, screen_protocol = _make_screen(
        tmp_path, inventory_path, inventory, base_sft
    )
    selection_path = screen_root / "top2_selection.json"
    selection = select_top2(
        inventory_path=inventory_path,
        screen_root=screen_root,
        protocol_path=screen_protocol,
        output=selection_path,
    )

    eval_root = tmp_path / "full_eval"
    eval_root.mkdir()
    full_protocol = eval_root / "full50_protocol.json"
    initialize_full_protocol(selection_path=selection_path, output=full_protocol)
    policies = [("baseline", base_sft, False)]
    policies.extend(
        (
            f"cfg_rank{rank}_step_{item['global_step']}",
            Path(item["checkpoint_dir"]),
            True,
        )
        for rank, item in enumerate(selection["selected"], start=1)
    )
    for policy_name, checkpoint, cfg_policy in policies:
        policy_root = eval_root / policy_name
        for repeat_index, policy_seed in enumerate(FULL_POLICY_NOISE_SEEDS):
            repeat_dir = policy_root / f"repeat_{repeat_index:02d}"
            _write_config(
                repeat_dir,
                _resolved_config(
                    repeat_dir,
                    states=50,
                    reset_seed=FULL_RESET_SEED,
                    policy_seed=policy_seed,
                    checkpoint=checkpoint,
                    base_sft=base_sft,
                    cfg_policy=cfg_policy,
                ),
            )
        _write_summary(
            policy_root,
            states=50,
            repeats=2,
            stable_count=60,
            completion=250.0,
        )

    paired_validation = eval_root / "paired_validation.json"
    validate_full_pairing(
        selection_path=selection_path,
        eval_root=eval_root,
        protocol_path=full_protocol,
        output=paired_validation,
    )
    return selection_path, eval_root, full_protocol, selection


def test_analyzer_publishes_two_complete_deterministic_comparisons(
    tmp_path: Path,
) -> None:
    selection_path, eval_root, full_protocol, _ = _make_full_eval(tmp_path)
    output = eval_root / "paired_analysis.json"
    report = analyze_full_results(
        selection_path=selection_path,
        eval_root=eval_root,
        protocol_path=full_protocol,
        paired_validation_path=eval_root / "paired_validation.json",
        output=output,
    )

    assert report["schema"] == ANALYSIS_SCHEMA
    assert report["overall_valid"] is True
    assert report["paired_episode_count"] == 100
    assert set(report["comparisons"]) == {
        "cfg_rank1_step_5829",
        "cfg_rank2_step_7772",
    }
    for comparison in report["comparisons"].values():
        primary = comparison["primary_metric"]
        assert comparison["pair_count"] == 100
        assert len(comparison["paired_episodes"]) == 100
        assert primary["percentage_point_difference_cfg_minus_sft"] == 0.0
        assert primary["paired_bootstrap_95ci"]["lower_percentage_points"] == 0.0
        assert primary["paired_bootstrap_95ci"]["upper_percentage_points"] == 0.0
        assert primary["mcnemar_exact"]["discordant_pair_count"] == 0
        assert primary["mcnemar_exact"]["p_value"] == 1.0
    assert json.loads(output.read_text(encoding="utf-8")) == report


def test_analyzer_rejects_summary_pair_drift_after_validation(tmp_path: Path) -> None:
    selection_path, eval_root, full_protocol, selection = _make_full_eval(tmp_path)
    cfg_name = f"cfg_rank2_step_{selection['selected'][1]['global_step']}"
    summary_path = eval_root / cfg_name / "validation/validation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["episodes"][0]["state_id"] = summary["episodes"][1]["state_id"]
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    output = eval_root / "must_not_exist.json"
    with pytest.raises(SelectionProtocolError, match="duplicate paired episode"):
        analyze_full_results(
            selection_path=selection_path,
            eval_root=eval_root,
            protocol_path=full_protocol,
            paired_validation_path=eval_root / "paired_validation.json",
            output=output,
        )
    assert not output.exists()


def _small_record(stable: bool) -> dict[str, object]:
    return {
        "path": "/synthetic.pkl",
        "stable_success": stable,
        "success_once": stable,
        "final_success": stable,
        "lost_after_success": False,
        "restricted_completion_steps": 100 if stable else 320,
    }


def test_known_small_sample_statistics_and_bootstrap_are_deterministic() -> None:
    keys = ((0, "a"), (0, "b"), (1, "c"), (1, "d"))
    baseline = dict(
        zip(keys, map(_small_record, (True, True, False, False)), strict=True)
    )
    candidate = dict(
        zip(keys, map(_small_record, (True, False, True, True)), strict=True)
    )
    kwargs = {
        "baseline_records": baseline,
        "cfg_records": candidate,
        "candidate": {"rank": 1, "global_step": 123},
        "policy_name": "cfg_rank1_step_123",
        "bootstrap_seed": 17,
        "bootstrap_resamples": 2_000,
        "confidence_level": 0.95,
    }
    first = compute_paired_comparison(**kwargs)
    second = compute_paired_comparison(**kwargs)
    primary = first["primary_metric"]

    assert first == second
    assert primary["baseline_rate"] == 0.5
    assert primary["cfg_rate"] == 0.75
    assert primary["percentage_point_difference_cfg_minus_sft"] == 25.0
    assert primary["mcnemar_exact"] == {
        "n01_baseline_false_cfg_true": 2,
        "n10_baseline_true_cfg_false": 1,
        "discordant_pair_count": 3,
        "alternative": "two_sided",
        "p_value": 1.0,
    }
    assert exact_mcnemar_two_sided(4, 0) == 0.125
