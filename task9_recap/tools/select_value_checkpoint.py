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
"""Select a provisional Goal-9 ValueNet checkpoint from actual value_val events."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from task9_recap.tools.preflight_value_goal9 import (
        CHECKPOINT_INTERVAL,
        MAX_STEPS,
        SELECTION_MAE_TAG,
        PreflightError,
        _sha256,
        default_spec,
        validate_config,
    )
except ModuleNotFoundError:
    from preflight_value_goal9 import (
        CHECKPOINT_INTERVAL,
        MAX_STEPS,
        SELECTION_MAE_TAG,
        PreflightError,
        _sha256,
        default_spec,
        validate_config,
    )

MAE_TAG = SELECTION_MAE_TAG
SPEARMAN_TAG = "eval/goal9_value_val/value_spearman"


class SelectionError(RuntimeError):
    """Raised when checkpoint selection cannot be performed safely."""


@dataclass(frozen=True)
class ScalarPoint:
    """One scalar event read from TensorBoard."""

    step: int
    value: float
    wall_time: float


@dataclass(frozen=True)
class Candidate:
    """A complete checkpoint paired with its actual validation event."""

    global_step: int
    tensorboard_step: int
    value_val_mae: float
    value_val_spearman: float | None
    checkpoint: str
    event_wall_time: float


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SelectionError(message)


def _complete_checkpoint(checkpoint: Path) -> tuple[bool, str]:
    actor = checkpoint / "actor"
    dcp = actor / "dcp_checkpoint"
    full_weights = actor / "model_state_dict/full_weights.pt"
    if not (dcp / ".metadata").is_file():
        return False, "missing actor/dcp_checkpoint/.metadata"
    if not any(dcp.glob("*.distcp")):
        return False, "missing actor/dcp_checkpoint/*.distcp"
    if not full_weights.is_file() or full_weights.stat().st_size <= 0:
        return False, "missing or empty actor/model_state_dict/full_weights.pt"
    return True, "complete"


def _unique_events(
    events: Iterable[ScalarPoint],
    *,
    metric_name: str,
) -> dict[int, ScalarPoint]:
    by_step: dict[int, ScalarPoint] = {}
    for event in events:
        _require(
            isinstance(event.step, int) and event.step >= 0,
            f"{metric_name} has invalid TensorBoard step: {event.step!r}",
        )
        _require(
            math.isfinite(event.value),
            f"{metric_name} has NaN/Inf at TensorBoard step {event.step}",
        )
        _require(
            event.step not in by_step,
            f"{metric_name} has duplicate events at TensorBoard step {event.step}; "
            "selection fails closed to avoid ambiguous resumed-run metrics",
        )
        by_step[event.step] = event
    return by_step


def build_candidates(
    *,
    mae_events: Iterable[ScalarPoint],
    spearman_events: Iterable[ScalarPoint],
    checkpoint_root: Path,
) -> list[Candidate]:
    """Pair actual validation events with complete saved checkpoints."""
    mae_by_step = _unique_events(mae_events, metric_name=MAE_TAG)
    spearman_by_step = _unique_events(
        spearman_events,
        metric_name=SPEARMAN_TAG,
    )
    _require(bool(mae_by_step), f"no scalar events found for {MAE_TAG}")

    candidates: list[Candidate] = []
    for tensorboard_step, mae_event in sorted(mae_by_step.items()):
        # SFTRunner increments global_step, saves/evaluates, then logs at the
        # zero-based loop index. Therefore checkpoint N maps to TB step N - 1.
        global_step = tensorboard_step + 1
        _require(
            global_step % CHECKPOINT_INTERVAL == 0
            and CHECKPOINT_INTERVAL <= global_step <= MAX_STEPS,
            f"{MAE_TAG} event at TensorBoard step {tensorboard_step} does not "
            "map to a formal epoch-boundary checkpoint",
        )
        checkpoint = checkpoint_root / f"global_step_{global_step}"
        complete, reason = _complete_checkpoint(checkpoint)
        _require(
            complete,
            f"validation event maps to incomplete checkpoint {checkpoint}: {reason}",
        )
        spearman_event = spearman_by_step.get(tensorboard_step)
        candidates.append(
            Candidate(
                global_step=global_step,
                tensorboard_step=tensorboard_step,
                value_val_mae=mae_event.value,
                value_val_spearman=(
                    spearman_event.value if spearman_event is not None else None
                ),
                checkpoint=str(checkpoint.resolve()),
                event_wall_time=mae_event.wall_time,
            )
        )
    return candidates


def choose_candidate(candidates: Sequence[Candidate]) -> Candidate:
    """Choose minimum MAE, then maximum Spearman, then earliest step."""
    _require(bool(candidates), "no valid checkpoint candidates")

    def key(candidate: Candidate) -> tuple[float, float, int]:
        spearman_key = (
            -candidate.value_val_spearman
            if candidate.value_val_spearman is not None
            else math.inf
        )
        return candidate.value_val_mae, spearman_key, candidate.global_step

    return min(candidates, key=key)


def _event_accumulator(log_dir: Path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError as exc:
        raise SelectionError(
            "tensorboard is required to read actual validation events"
        ) from exc
    accumulator = EventAccumulator(
        str(log_dir),
        size_guidance={"scalars": 0},
    )
    try:
        accumulator.Reload()
    except Exception as exc:
        raise SelectionError(
            f"cannot read TensorBoard events in {log_dir}: {exc}"
        ) from exc
    return accumulator


def _points(accumulator: Any, tag: str) -> list[ScalarPoint]:
    try:
        events = accumulator.Scalars(tag)
    except KeyError:
        return []
    return [
        ScalarPoint(
            step=int(event.step),
            value=float(event.value),
            wall_time=float(event.wall_time),
        )
        for event in events
    ]


def select_from_run(run_dir: Path) -> dict[str, Any]:
    """Read a formal run and return a provisional value_val-only selection."""
    try:
        run_dir = run_dir.resolve(strict=True)
    except OSError as exc:
        raise SelectionError(f"run directory does not exist: {run_dir}") from exc
    _require(run_dir.is_dir(), f"run path is not a directory: {run_dir}")

    spec = default_spec()
    allowed_root = spec.runs_root.resolve()
    _require(
        allowed_root in run_dir.parents,
        f"run directory must be a child of {allowed_root}",
    )
    run_config = run_dir / "config.yaml"
    _require(run_config.is_file(), f"run config is missing: {run_config}")
    try:
        config_summary = validate_config(run_config)
    except PreflightError as exc:
        raise SelectionError(f"run config failed formal contract: {exc}") from exc
    current_sha = _sha256(spec.config_path)
    _require(
        config_summary["config_sha256"] == current_sha,
        "run config differs from the current formal Goal-9 ValueNet config",
    )

    tensorboard_dir = run_dir / "tensorboard"
    _require(
        tensorboard_dir.is_dir(), f"TensorBoard directory is missing: {tensorboard_dir}"
    )
    accumulator = _event_accumulator(tensorboard_dir)
    scalar_tags = list(accumulator.Tags().get("scalars", []))
    contaminated = [tag for tag in scalar_tags if "holdout" in tag.lower()]
    _require(
        not contaminated,
        f"holdout metric contamination detected in TensorBoard: {contaminated}",
    )
    _require(MAE_TAG in scalar_tags, f"required scalar tag is missing: {MAE_TAG}")

    checkpoint_root = run_dir / "goal9_value_sft/checkpoints"
    candidates = build_candidates(
        mae_events=_points(accumulator, MAE_TAG),
        spearman_events=_points(accumulator, SPEARMAN_TAG),
        checkpoint_root=checkpoint_root,
    )
    selected = choose_candidate(candidates)
    event_files = sorted(
        str(path.resolve())
        for path in tensorboard_dir.rglob("events.out.tfevents.*")
        if path.is_file()
    )
    _require(bool(event_files), "no TensorBoard event files were found")

    return {
        "schema": "task9_recap_goal9_value_checkpoint_selection_v1",
        "run_dir": str(run_dir),
        "run_config_sha256": config_summary["config_sha256"],
        "metric_source": {
            "type": "actual_tensorboard_scalar_events",
            "event_files": event_files,
            "mae_tag": MAE_TAG,
            "spearman_tiebreak_tag": SPEARMAN_TAG,
            "runner_step_mapping": "global_step = tensorboard_step + 1",
        },
        "selection_split": "value_val",
        "selection_status": "provisional_requires_value_val_gate_evaluator",
        "ranking": "minimum MAE, maximum Spearman tie-break, earliest-step tie-break",
        "candidates": [asdict(candidate) for candidate in candidates],
        "provisional_selected": asdict(selected),
        "required_before_final_selection": {
            "frame_mae_gate": (
                "all value_val frames; at least 10% improvement over both "
                "constant-mean and constant-median baselines"
            ),
            "success_auc_gate": (
                "episode frame-0 predictions against stable_success; never "
                "all-frame success AUC"
            ),
            "temporal_trend_gate": (
                "within-episode prediction-vs-frame Spearman and mean delta-V"
            ),
            "implementation": (
                "run a separate read-only per-checkpoint evaluator; the existing "
                "ValueNet runner does not emit these metrics"
            ),
        },
        "holdout_policy": (
            "not read here; evaluate exactly once only after the final checkpoint "
            "passes value_val gates"
        ),
        "best_model_directory_used": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = select_from_run(args.run_dir)
    except SelectionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
