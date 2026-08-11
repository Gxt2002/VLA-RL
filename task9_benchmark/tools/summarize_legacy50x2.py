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

"""Combine two historical-protocol CFG evaluations into one 100-trial row."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SCHEMA = "task9_cfg_legacy_k5_50x2_v1"
METRICS = ("eval/success_once", "eval/success_at_end")


class LegacySummaryError(RuntimeError):
    """Raised when one of the two historical-protocol runs is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LegacySummaryError(message)


def counts_from_rates(rates: Sequence[float]) -> dict[str, Any]:
    """Convert two 50-trial rates into per-repeat and combined counts."""
    _require(len(rates) == 2, "exactly two 50-trial rates are required")
    counts = []
    for rate in rates:
        _require(math.isfinite(rate) and 0.0 <= rate <= 1.0, "invalid success rate")
        count = round(rate * 50)
        _require(
            math.isclose(rate, count / 50, rel_tol=0.0, abs_tol=1e-5),
            f"rate is not compatible with 50 trials: {rate}",
        )
        counts.append(count)
    return {
        "repeat_counts": counts,
        "repeat_rates": [count / 50 for count in counts],
        "combined_count": sum(counts),
        "combined_trials": 100,
        "combined_rate": sum(counts) / 100,
    }


def _read_repeat(repeat_dir: Path) -> dict[str, float]:
    status = (repeat_dir / "STATUS").read_text(encoding="utf-8").strip()
    _require(status == "COMPLETED", f"repeat is not complete: {repeat_dir}")
    event_files = sorted(repeat_dir.rglob("events.out.tfevents.*"))
    _require(len(event_files) == 1, f"expected one event file in {repeat_dir}")
    accumulator = EventAccumulator(str(event_files[0]))
    accumulator.Reload()
    values: dict[str, float] = {}
    for metric in (*METRICS, "eval/num_trajectories"):
        scalars = accumulator.Scalars(metric)
        _require(bool(scalars), f"missing {metric} in {repeat_dir}")
        values[metric] = float(scalars[-1].value)
    _require(
        math.isclose(values["eval/num_trajectories"], 50.0),
        f"repeat does not contain 50 trajectories: {repeat_dir}",
    )
    return values


def summarize(run_root: Path) -> dict[str, Any]:
    """Read two completed repeats and return the frozen table row."""
    root = run_root.expanduser().resolve(strict=True)
    repeat_values = [_read_repeat(root / f"repeat_{index:02d}") for index in range(2)]
    return {
        "schema": SCHEMA,
        "model": "CFG epoch-5 (global_step_9715)",
        "protocol": {
            "source": "task9_ft historical K=5 evaluation",
            "repeats": 2,
            "trials_per_repeat": 50,
            "total_trials": 100,
            "task_id": 9,
            "action_chunks": 5,
            "denoise_steps": 5,
            "horizon": 320,
            "env_seed": 0,
            "auto_reset": True,
            "ordered_reset_state_ids": False,
        },
        "metrics": {
            metric.removeprefix("eval/"): counts_from_rates(
                [values[metric] for values in repeat_values]
            )
            for metric in METRICS
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = summarize(args.run_root)
        output = args.output.expanduser().resolve()
        _require(not output.exists(), f"refusing to overwrite: {output}")
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (FileNotFoundError, KeyError, LegacySummaryError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
