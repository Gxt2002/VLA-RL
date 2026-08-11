#!/usr/bin/env python3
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
"""Deterministic paired statistics for formal Goal-9 CFG evaluation.

The analyzer consumes only immutable validator summaries after the full-pairing
gate has passed. It recomputes episode aggregates, verifies the existing
pairing report against current inputs, and publishes one immutable JSON report.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from task9_recap.tools.select_cfg_checkpoints import (
    FULL_POLICY_NOISE_SEEDS,
    SelectionProtocolError,
    _atomic_write_json,
    _identity,
    _read_json,
    build_full_pairing_report,
    frozen_paired_analysis_protocol,
)

ANALYSIS_SCHEMA = "task9_recap_cfg_full50_paired_analysis_v1"
BOOLEAN_METRICS = (
    "stable_success",
    "success_once",
    "final_success",
    "lost_after_success",
)
DIAGNOSTIC_BOOLEAN_METRICS = (
    "success_once",
    "final_success",
    "lost_after_success",
)
_REPEAT_DIRECTORY = re.compile(r"^repeat_(\d+)$")
_UINT64_MASK = (1 << 64) - 1


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SelectionProtocolError(message)


def exact_mcnemar_two_sided(n01: int, n10: int) -> float:
    """Return the two-sided exact McNemar binomial p-value.

    ``n01`` means baseline failure / CFG success; ``n10`` means baseline
    success / CFG failure. Under the null, either discordant direction has
    probability 0.5.
    """
    for value, name in ((n01, "n01"), (n10, "n10")):
        _require(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0,
            f"{name} must be a non-negative integer",
        )
    discordant = n01 + n10
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, index) for index in range(min(n01, n10) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def _splitmix64_values(seed: int) -> Iterator[int]:
    """Yield a cross-version deterministic stream of unsigned 64-bit values."""
    state = seed & _UINT64_MASK
    while True:
        state = (state + 0x9E3779B97F4A7C15) & _UINT64_MASK
        value = state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
        yield value ^ (value >> 31)


def _linear_quantile(sorted_values: Sequence[float], quantile: float) -> float:
    _require(bool(sorted_values), "cannot compute a quantile of no values")
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def paired_bootstrap_mean_ci(
    differences: Sequence[float],
    *,
    seed: int,
    resamples: int,
    confidence_level: float,
) -> tuple[float, float]:
    """Return a deterministic percentile CI for a paired mean difference."""
    _require(bool(differences), "paired bootstrap needs at least one pair")
    _require(
        isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
        "bootstrap seed must be a non-negative integer",
    )
    _require(
        isinstance(resamples, int)
        and not isinstance(resamples, bool)
        and resamples > 0,
        "bootstrap resamples must be a positive integer",
    )
    _require(
        isinstance(confidence_level, (int, float))
        and not isinstance(confidence_level, bool)
        and 0.0 < float(confidence_level) < 1.0,
        "bootstrap confidence level must be in (0, 1)",
    )
    values = [float(value) for value in differences]
    _require(all(math.isfinite(value) for value in values), "non-finite difference")
    generator = _splitmix64_values(seed)
    sample_size = len(values)
    bootstrap_means = []
    for _ in range(resamples):
        total = sum(values[next(generator) % sample_size] for _ in range(sample_size))
        bootstrap_means.append(total / sample_size)
    bootstrap_means.sort()
    alpha = (1.0 - float(confidence_level)) / 2.0
    return (
        _linear_quantile(bootstrap_means, alpha),
        _linear_quantile(bootstrap_means, 1.0 - alpha),
    )


def _repeat_index(path: str) -> int:
    matches = [
        match
        for part in Path(path).parts
        if (match := _REPEAT_DIRECTORY.fullmatch(part)) is not None
    ]
    _require(len(matches) == 1, f"cannot identify exactly one repeat from {path}")
    repeat_index = int(matches[0].group(1))
    _require(
        0 <= repeat_index < len(FULL_POLICY_NOISE_SEEDS),
        f"repeat index is outside the frozen full protocol: {repeat_index}",
    )
    return repeat_index


def _mean(values: Sequence[int | float]) -> float:
    _require(bool(values), "cannot compute a mean of no values")
    return float(sum(values) / len(values))


def _validate_summary_aggregate(
    summary: Mapping[str, Any],
    records: Mapping[tuple[int, str], Mapping[str, Any]],
    *,
    policy_name: str,
) -> None:
    aggregate = summary.get("aggregate")
    _require(isinstance(aggregate, Mapping), f"{policy_name} aggregate is missing")
    _require(
        aggregate.get("metric_episode_count") == len(records),
        f"{policy_name} metric episode count disagrees with rows",
    )
    for metric in BOOLEAN_METRICS:
        count = sum(bool(row[metric]) for row in records.values())
        _require(
            aggregate.get(f"{metric}_count") == count,
            f"{policy_name} {metric} count disagrees with episode rows",
        )
        rate = aggregate.get(f"{metric}_rate")
        _require(
            isinstance(rate, (int, float))
            and not isinstance(rate, bool)
            and math.isclose(
                float(rate), count / len(records), rel_tol=0.0, abs_tol=1e-12
            ),
            f"{policy_name} {metric} rate disagrees with episode rows",
        )
    completion_mean = _mean(
        [int(row["restricted_completion_steps"]) for row in records.values()]
    )
    reported_completion = aggregate.get("mean_restricted_completion_steps")
    _require(
        isinstance(reported_completion, (int, float))
        and not isinstance(reported_completion, bool)
        and math.isclose(
            float(reported_completion), completion_mean, rel_tol=0.0, abs_tol=1e-12
        ),
        f"{policy_name} completion mean disagrees with episode rows",
    )


def _extract_policy_records(
    summary: Mapping[str, Any], *, policy_name: str
) -> dict[tuple[int, str], dict[str, Any]]:
    episodes = summary.get("episodes")
    _require(isinstance(episodes, list), f"{policy_name} episode rows are missing")
    records: dict[tuple[int, str], dict[str, Any]] = {}
    for row in episodes:
        _require(isinstance(row, Mapping), f"{policy_name} episode row is invalid")
        path = row.get("path")
        state_id = row.get("state_id")
        _require(
            isinstance(path, str) and path, f"{policy_name} episode path is invalid"
        )
        _require(
            isinstance(state_id, str) and state_id,
            f"{policy_name} state_id is invalid",
        )
        _require(row.get("valid") is True, f"{policy_name} contains an invalid episode")
        _require(row.get("errors") == [], f"{policy_name} episode has validator errors")
        normalized: dict[str, Any] = {"path": path}
        for metric in BOOLEAN_METRICS:
            value = row.get(metric)
            _require(
                isinstance(value, bool),
                f"{policy_name}.{metric} must be boolean for every episode",
            )
            normalized[metric] = value
        completion = row.get("restricted_completion_steps")
        _require(
            isinstance(completion, int)
            and not isinstance(completion, bool)
            and 1 <= completion <= 320,
            f"{policy_name}.restricted_completion_steps must be in [1, 320]",
        )
        normalized["restricted_completion_steps"] = completion
        _require(
            normalized["lost_after_success"]
            == (normalized["success_once"] and not normalized["stable_success"]),
            f"{policy_name} lost_after_success semantics drifted",
        )
        _require(
            not normalized["stable_success"] or normalized["final_success"],
            f"{policy_name} stable success must imply final success",
        )
        _require(
            normalized["success_once"] or not normalized["final_success"],
            f"{policy_name} final success must imply success_once",
        )
        _require(
            normalized["stable_success"] or completion == 320,
            f"{policy_name} unstable episode completion must equal horizon 320",
        )
        key = (_repeat_index(path), state_id)
        _require(key not in records, f"duplicate paired episode key: {key}")
        records[key] = normalized

    _require(len(records) == 100, f"{policy_name} must contain exactly 100 pairs")
    _validate_summary_aggregate(summary, records, policy_name=policy_name)
    return records


def _binary_metric_comparison(
    baseline: Sequence[bool], candidate: Sequence[bool]
) -> dict[str, Any]:
    _require(
        len(baseline) == len(candidate) and bool(baseline),
        "binary pairs are invalid",
    )
    baseline_count = sum(baseline)
    candidate_count = sum(candidate)
    pair_count = len(baseline)
    difference = (candidate_count - baseline_count) / pair_count
    return {
        "baseline_count": baseline_count,
        "baseline_rate": baseline_count / pair_count,
        "cfg_count": candidate_count,
        "cfg_rate": candidate_count / pair_count,
        "rate_difference_cfg_minus_sft": difference,
        "percentage_point_difference_cfg_minus_sft": 100.0 * difference,
    }


def compute_paired_comparison(
    *,
    baseline_records: Mapping[tuple[int, str], Mapping[str, Any]],
    cfg_records: Mapping[tuple[int, str], Mapping[str, Any]],
    candidate: Mapping[str, Any],
    policy_name: str,
    bootstrap_seed: int,
    bootstrap_resamples: int,
    confidence_level: float,
) -> dict[str, Any]:
    """Compute one CFG-vs-SFT paired comparison from normalized episode rows."""
    _require(
        set(cfg_records) == set(baseline_records),
        f"{policy_name} episode keys are not paired to baseline",
    )
    keys = sorted(baseline_records)
    _require(bool(keys), "paired comparison has no episodes")
    baseline_stable = [bool(baseline_records[key]["stable_success"]) for key in keys]
    cfg_stable = [bool(cfg_records[key]["stable_success"]) for key in keys]
    stable_differences = [
        int(cfg_value) - int(baseline_value)
        for baseline_value, cfg_value in zip(baseline_stable, cfg_stable, strict=True)
    ]
    lower, upper = paired_bootstrap_mean_ci(
        stable_differences,
        seed=bootstrap_seed,
        resamples=bootstrap_resamples,
        confidence_level=confidence_level,
    )
    n01 = sum(
        not baseline_value and cfg_value
        for baseline_value, cfg_value in zip(baseline_stable, cfg_stable, strict=True)
    )
    n10 = sum(
        baseline_value and not cfg_value
        for baseline_value, cfg_value in zip(baseline_stable, cfg_stable, strict=True)
    )
    primary = _binary_metric_comparison(baseline_stable, cfg_stable)
    primary["paired_bootstrap_95ci"] = {
        "seed": bootstrap_seed,
        "resamples": bootstrap_resamples,
        "confidence_level": confidence_level,
        "method": "paired_nonparametric_percentile_splitmix64",
        "lower_rate_difference": lower,
        "upper_rate_difference": upper,
        "lower_percentage_points": 100.0 * lower,
        "upper_percentage_points": 100.0 * upper,
    }
    primary["mcnemar_exact"] = {
        "n01_baseline_false_cfg_true": n01,
        "n10_baseline_true_cfg_false": n10,
        "discordant_pair_count": n01 + n10,
        "alternative": "two_sided",
        "p_value": exact_mcnemar_two_sided(n01, n10),
    }

    diagnostics: dict[str, Any] = {}
    for metric in DIAGNOSTIC_BOOLEAN_METRICS:
        diagnostics[metric] = _binary_metric_comparison(
            [bool(baseline_records[key][metric]) for key in keys],
            [bool(cfg_records[key][metric]) for key in keys],
        )
    baseline_completion = [
        int(baseline_records[key]["restricted_completion_steps"]) for key in keys
    ]
    cfg_completion = [
        int(cfg_records[key]["restricted_completion_steps"]) for key in keys
    ]
    diagnostics["restricted_completion_steps"] = {
        "baseline_mean": _mean(baseline_completion),
        "cfg_mean": _mean(cfg_completion),
        "mean_difference_cfg_minus_sft": _mean(
            [
                cfg_value - baseline_value
                for baseline_value, cfg_value in zip(
                    baseline_completion, cfg_completion, strict=True
                )
            ]
        ),
        "direction_note": "negative_means_cfg_completed_faster",
    }

    paired_episodes = []
    for pair_index, key in enumerate(keys):
        repeat_index, state_id = key
        baseline_row = baseline_records[key]
        cfg_row = cfg_records[key]
        paired_episodes.append(
            {
                "pair_index": pair_index,
                "repeat_index": repeat_index,
                "policy_noise_seed": FULL_POLICY_NOISE_SEEDS[repeat_index],
                "state_id": state_id,
                "baseline": dict(baseline_row),
                "cfg": dict(cfg_row),
                "cfg_minus_sft": {
                    **{
                        metric: int(bool(cfg_row[metric]))
                        - int(bool(baseline_row[metric]))
                        for metric in BOOLEAN_METRICS
                    },
                    "restricted_completion_steps": int(
                        cfg_row["restricted_completion_steps"]
                    )
                    - int(baseline_row["restricted_completion_steps"]),
                },
            }
        )

    target = float(
        frozen_paired_analysis_protocol()[
            "project_target_cfg_minus_sft_percentage_points"
        ]
    )
    return {
        "policy": policy_name,
        "selected_checkpoint": dict(candidate),
        "pair_count": len(keys),
        "primary_metric": {
            "name": "stable_success",
            **primary,
            "project_target_percentage_points": target,
            "project_target_met": primary["percentage_point_difference_cfg_minus_sft"]
            >= target,
        },
        "diagnostic_metrics": diagnostics,
        "paired_episodes": paired_episodes,
    }


def analyze_full_results(
    *,
    selection_path: Path,
    eval_root: Path,
    protocol_path: Path,
    paired_validation_path: Path,
    output: Path,
) -> dict[str, Any]:
    """Validate all evidence and atomically publish formal paired statistics."""
    root = eval_root.expanduser().resolve(strict=True)
    selection_file = selection_path.expanduser().resolve(strict=True)
    protocol_file = protocol_path.expanduser().resolve(strict=True)
    paired_file = paired_validation_path.expanduser().resolve(strict=True)
    _require(
        paired_file == (root / "paired_validation.json").resolve(strict=True),
        "paired validation must be the canonical eval-root report",
    )

    expected_pairing = build_full_pairing_report(
        selection_path=selection_file,
        eval_root=root,
        protocol_path=protocol_file,
    )
    paired_report = _read_json(paired_file)
    _require(
        dict(paired_report) == expected_pairing,
        "paired validation report no longer matches current formal evidence",
    )
    latest_input_mtime = max(
        int(policy["summary"]["mtime_ns"])
        for policy in expected_pairing["policies"].values()
    )
    _require(
        paired_file.stat().st_mtime_ns >= latest_input_mtime,
        "paired validation predates an input summary",
    )

    protocol = _read_json(protocol_file)
    analysis_protocol = protocol.get("analysis")
    _require(
        analysis_protocol == frozen_paired_analysis_protocol(),
        "paired analysis protocol drifted",
    )
    selection = _read_json(selection_file)
    selected = selection.get("selected")
    _require(isinstance(selected, list) and len(selected) == 2, "top2 is incomplete")

    summary_records: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    policy_names = ["baseline"] + [
        f"cfg_rank{item['rank']}_step_{item['global_step']}" for item in selected
    ]
    for policy_name in policy_names:
        summary_path = root / policy_name / "validation/validation_summary.json"
        summary_records[policy_name] = _extract_policy_records(
            _read_json(summary_path), policy_name=policy_name
        )

    _require(isinstance(analysis_protocol, Mapping), "analysis protocol is invalid")
    bootstrap = analysis_protocol.get("paired_bootstrap")
    _require(isinstance(bootstrap, Mapping), "bootstrap protocol is invalid")
    comparisons = {}
    for candidate, policy_name in zip(selected, policy_names[1:], strict=True):
        _require(isinstance(candidate, Mapping), "selected candidate is invalid")
        comparisons[policy_name] = compute_paired_comparison(
            baseline_records=summary_records["baseline"],
            cfg_records=summary_records[policy_name],
            candidate=candidate,
            policy_name=policy_name,
            bootstrap_seed=int(bootstrap["seed"]),
            bootstrap_resamples=int(bootstrap["resamples"]),
            confidence_level=float(bootstrap["confidence_level"]),
        )

    report = {
        "schema": ANALYSIS_SCHEMA,
        "overall_valid": True,
        "comparison_direction": "cfg_minus_sft",
        "pair_key": ["repeat_index", "state_id"],
        "paired_episode_count": 100,
        "analysis_protocol": analysis_protocol,
        "selection_manifest": _identity(selection_file),
        "full_protocol_manifest": _identity(protocol_file),
        "paired_validation": _identity(paired_file),
        "input_summaries": {
            policy_name: expected_pairing["policies"][policy_name]["summary"]
            for policy_name in policy_names
        },
        "comparisons": comparisons,
    }
    _atomic_write_json(output, report)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--eval-root", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--paired-validation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = analyze_full_results(
            selection_path=args.selection,
            eval_root=args.eval_root,
            protocol_path=args.protocol,
            paired_validation_path=args.paired_validation,
            output=args.output,
        )
    except (SelectionProtocolError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
