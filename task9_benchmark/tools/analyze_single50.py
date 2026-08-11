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

"""Validate and summarize one shared 50-state run for SFT, PPO, and CFG."""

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

SCHEMA = "task9_goal9_single50_comparison_v1"
POLICIES = ("sft", "ppo_step40", "cfg_epoch5")
BOOLEAN_METRICS = (
    "success_once",
    "final_success",
    "stable_success",
    "lost_after_success",
)


class Single50Error(RuntimeError):
    """Raised when Single-50 evidence is incomplete or not paired."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Single50Error(message)


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(payload, Mapping), f"expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "sha256": _sha256(resolved),
    }


def _records(summary: Mapping[str, Any], *, policy: str) -> dict[str, dict[str, Any]]:
    _require(summary.get("overall_valid") is True, f"{policy} validation failed")
    _require(summary.get("episode_count") == 50, f"{policy} must have 50 episodes")
    _require(
        summary.get("valid_episode_count") == 50,
        f"{policy} must have 50 valid episodes",
    )
    config = summary.get("config")
    _require(isinstance(config, Mapping), f"{policy} validator config is missing")
    expected = {
        "expected_episodes": 50,
        "expected_state_repeats": 1,
        "expected_unique_states": 50,
        "expected_steps": 320,
        "stable_steps": 25,
    }
    for key, value in expected.items():
        _require(config.get(key) == value, f"{policy} validator {key} drifted")

    episodes = summary.get("episodes")
    _require(isinstance(episodes, list), f"{policy} episodes are missing")
    records: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        _require(isinstance(episode, Mapping), f"{policy} episode row is invalid")
        _require(episode.get("valid") is True, f"{policy} has an invalid episode")
        state_id = episode.get("state_id")
        _require(isinstance(state_id, str) and state_id, f"{policy} state_id missing")
        _require(state_id not in records, f"{policy} duplicate state_id: {state_id}")
        record: dict[str, Any] = {}
        for metric in BOOLEAN_METRICS:
            value = episode.get(metric)
            _require(isinstance(value, bool), f"{policy}.{metric} is not boolean")
            record[metric] = value
        completion = episode.get("restricted_completion_steps")
        _require(
            isinstance(completion, int) and 1 <= completion <= 320,
            f"{policy} completion steps are invalid",
        )
        record["restricted_completion_steps"] = completion
        records[state_id] = record
    _require(len(records) == 50, f"{policy} must contain 50 unique states")
    return records


def summarize(
    summaries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Return a paired Single-50 result with success_once as primary metric."""
    records = {
        policy: _records(summaries[policy], policy=policy) for policy in POLICIES
    }
    state_ids = set(records["sft"])
    for policy in POLICIES[1:]:
        _require(
            set(records[policy]) == state_ids,
            f"{policy} did not evaluate the same 50 initial states as SFT",
        )

    metrics: dict[str, Any] = {}
    for policy in POLICIES:
        rows = records[policy]
        counts = {
            metric: sum(bool(row[metric]) for row in rows.values())
            for metric in BOOLEAN_METRICS
        }
        metrics[policy] = {
            **{f"{metric}_count": count for metric, count in counts.items()},
            **{f"{metric}_rate": count / 50 for metric, count in counts.items()},
            "mean_restricted_completion_steps": sum(
                int(row["restricted_completion_steps"]) for row in rows.values()
            )
            / 50,
        }

    comparisons = {}
    for policy in POLICIES[1:]:
        wins = sum(
            not records["sft"][state_id]["success_once"]
            and records[policy][state_id]["success_once"]
            for state_id in state_ids
        )
        losses = sum(
            records["sft"][state_id]["success_once"]
            and not records[policy][state_id]["success_once"]
            for state_id in state_ids
        )
        comparisons[f"{policy}_minus_sft"] = {
            "success_once_percentage_points": 100.0
            * (
                metrics[policy]["success_once_rate"]
                - metrics["sft"]["success_once_rate"]
            ),
            "paired_sft_failure_candidate_success": wins,
            "paired_sft_success_candidate_failure": losses,
        }

    return {
        "schema": SCHEMA,
        "overall_valid": True,
        "protocol": {
            "unique_initial_states": 50,
            "rollouts_per_state_per_policy": 1,
            "episodes_per_policy": 50,
            "primary_metric": "success_once",
            "pair_key": "initial_observation_sha256",
        },
        "policy_metrics": metrics,
        "comparisons": comparisons,
    }


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    _require(not target.exists(), f"refusing to overwrite: {target}")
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-summary", required=True, type=Path)
    parser.add_argument("--ppo-summary", required=True, type=Path)
    parser.add_argument("--cfg-summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    paths = {
        "sft": args.sft_summary,
        "ppo_step40": args.ppo_summary,
        "cfg_epoch5": args.cfg_summary,
    }
    try:
        report = summarize({policy: _read_json(path) for policy, path in paths.items()})
        report["input_summaries"] = {
            policy: _identity(path) for policy, path in paths.items()
        }
        _atomic_write(args.output, report)
    except (FileNotFoundError, KeyError, OSError, Single50Error, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
