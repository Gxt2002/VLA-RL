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

"""Build a paired SFT/PPO/CFG report for the frozen Goal-9 benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from task9_recap.tools.analyze_cfg_eval import (
    BOOLEAN_METRICS,
    _extract_policy_records,
    exact_mcnemar_two_sided,
    paired_bootstrap_mean_ci,
)

SCHEMA = "task9_goal9_unified_formal50x2_v1"
PAIR_KEY = ("repeat_index", "state_id")
EXPECTED_PROTOCOL = {
    "schema": "task9_goal9_unified_protocol_v1",
    "task_id": 9,
    "instruction": "put the wine bottle on the rack",
    "unique_reset_states": 50,
    "policy_repeats": 2,
    "episode_count_per_policy": 100,
    "reset_seed": 910050,
    "policy_noise_seeds": [20261001, 20261002],
    "ordered_reset_state_ids": True,
    "max_episode_steps": 320,
    "action_chunks": 5,
    "denoise_steps": 5,
    "noise_method": "flow_sde",
    "noise_level": 0.3,
    "stable_success_window": 25,
    "primary_metric": "stable_success",
}
BOOTSTRAP_SEED = 910051
BOOTSTRAP_RESAMPLES = 20_000
CONFIDENCE_LEVEL = 0.95


class BenchmarkError(RuntimeError):
    """Raised when benchmark evidence violates the frozen protocol."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BenchmarkError(message)


def _read_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, Mapping), f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    _require(resolved.is_file(), f"expected file: {resolved}")
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(resolved),
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    _require(not target.exists(), f"refusing to overwrite report: {target}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _validate_protocol(path: Path) -> Mapping[str, Any]:
    protocol = _read_json(path)
    for key, expected in EXPECTED_PROTOCOL.items():
        _require(
            protocol.get(key) == expected,
            f"protocol drift for {key}: {protocol.get(key)!r} != {expected!r}",
        )
    return protocol


def _binary_comparison(
    baseline: Sequence[bool], candidate: Sequence[bool]
) -> dict[str, Any]:
    _require(
        len(baseline) == len(candidate) == 100,
        "every formal binary metric must contain 100 paired episodes",
    )
    baseline_count = sum(baseline)
    candidate_count = sum(candidate)
    difference = (candidate_count - baseline_count) / len(baseline)
    return {
        "baseline_count": baseline_count,
        "baseline_rate": baseline_count / len(baseline),
        "candidate_count": candidate_count,
        "candidate_rate": candidate_count / len(candidate),
        "rate_difference_candidate_minus_sft": difference,
        "percentage_point_difference_candidate_minus_sft": 100.0 * difference,
    }


def compare_candidate(
    *,
    baseline_records: Mapping[tuple[int, str], Mapping[str, Any]],
    candidate_records: Mapping[tuple[int, str], Mapping[str, Any]],
    candidate_name: str,
) -> dict[str, Any]:
    """Return paired metrics for one candidate against the SFT baseline."""
    _require(
        set(candidate_records) == set(baseline_records),
        f"{candidate_name} does not contain the same paired state IDs as SFT",
    )
    keys = sorted(baseline_records)
    baseline_stable = [bool(baseline_records[key]["stable_success"]) for key in keys]
    candidate_stable = [bool(candidate_records[key]["stable_success"]) for key in keys]
    differences = [
        int(candidate) - int(baseline)
        for baseline, candidate in zip(baseline_stable, candidate_stable, strict=True)
    ]
    lower, upper = paired_bootstrap_mean_ci(
        differences,
        seed=BOOTSTRAP_SEED,
        resamples=BOOTSTRAP_RESAMPLES,
        confidence_level=CONFIDENCE_LEVEL,
    )
    n01 = sum(
        not baseline and candidate
        for baseline, candidate in zip(baseline_stable, candidate_stable, strict=True)
    )
    n10 = sum(
        baseline and not candidate
        for baseline, candidate in zip(baseline_stable, candidate_stable, strict=True)
    )

    metrics = {
        metric: _binary_comparison(
            [bool(baseline_records[key][metric]) for key in keys],
            [bool(candidate_records[key][metric]) for key in keys],
        )
        for metric in BOOLEAN_METRICS
    }
    metrics["stable_success"]["paired_bootstrap_95ci"] = {
        "seed": BOOTSTRAP_SEED,
        "resamples": BOOTSTRAP_RESAMPLES,
        "confidence_level": CONFIDENCE_LEVEL,
        "lower_percentage_points": 100.0 * lower,
        "upper_percentage_points": 100.0 * upper,
    }
    metrics["stable_success"]["mcnemar_exact"] = {
        "n01_sft_false_candidate_true": n01,
        "n10_sft_true_candidate_false": n10,
        "discordant_pair_count": n01 + n10,
        "two_sided_p_value": exact_mcnemar_two_sided(n01, n10),
    }

    baseline_completion = [
        int(baseline_records[key]["restricted_completion_steps"]) for key in keys
    ]
    candidate_completion = [
        int(candidate_records[key]["restricted_completion_steps"]) for key in keys
    ]
    metrics["restricted_completion_steps"] = {
        "baseline_mean": sum(baseline_completion) / len(keys),
        "candidate_mean": sum(candidate_completion) / len(keys),
        "mean_difference_candidate_minus_sft": sum(
            candidate - baseline
            for baseline, candidate in zip(
                baseline_completion, candidate_completion, strict=True
            )
        )
        / len(keys),
        "direction_note": "negative_means_candidate_completed_faster",
    }

    return {
        "candidate": candidate_name,
        "pair_count": len(keys),
        "primary_metric": "stable_success",
        "metrics": metrics,
        "stable_success_wins": [
            {"repeat_index": key[0], "state_id": key[1]}
            for key in keys
            if not baseline_records[key]["stable_success"]
            and candidate_records[key]["stable_success"]
        ],
        "stable_success_losses": [
            {"repeat_index": key[0], "state_id": key[1]}
            for key in keys
            if baseline_records[key]["stable_success"]
            and not candidate_records[key]["stable_success"]
        ],
    }


def analyze(
    *,
    protocol_path: Path,
    sft_summary_path: Path,
    ppo_summary_path: Path,
    cfg_summary_path: Path,
    output_path: Path,
    source_validation_path: Path | None = None,
) -> dict[str, Any]:
    """Validate three summaries and publish one immutable paired report."""
    _validate_protocol(protocol_path)
    paths = {
        "sft": sft_summary_path.expanduser().resolve(strict=True),
        "ppo_step40": ppo_summary_path.expanduser().resolve(strict=True),
        "cfg_epoch5": cfg_summary_path.expanduser().resolve(strict=True),
    }
    summaries = {name: _read_json(path) for name, path in paths.items()}
    records = {
        name: _extract_policy_records(summary, policy_name=name)
        for name, summary in summaries.items()
    }
    paired_keys = set(records["sft"])
    for name in ("ppo_step40", "cfg_epoch5"):
        _require(
            records[name].keys() == records["sft"].keys(), f"{name} pairing drifted"
        )

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "overall_valid": True,
        "pair_key": list(PAIR_KEY),
        "unique_paired_keys": len(paired_keys),
        "protocol": _identity(protocol_path),
        "input_summaries": {name: _identity(path) for name, path in paths.items()},
        "policy_aggregates": {
            name: dict(summary["aggregate"]) for name, summary in summaries.items()
        },
        "comparisons": {
            name: compare_candidate(
                baseline_records=records["sft"],
                candidate_records=records[name],
                candidate_name=name,
            )
            for name in ("ppo_step40", "cfg_epoch5")
        },
    }
    if source_validation_path is not None:
        report["source_sft_cfg_paired_validation"] = _identity(source_validation_path)
    _atomic_write_json(output_path, report)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--sft-summary", required=True, type=Path)
    parser.add_argument("--ppo-summary", required=True, type=Path)
    parser.add_argument("--cfg-summary", required=True, type=Path)
    parser.add_argument("--source-validation", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = analyze(
            protocol_path=args.protocol,
            sft_summary_path=args.sft_summary,
            ppo_summary_path=args.ppo_summary,
            cfg_summary_path=args.cfg_summary,
            output_path=args.output,
            source_validation_path=args.source_validation,
        )
    except (BenchmarkError, FileNotFoundError, KeyError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
