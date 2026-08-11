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
"""Create a fail-closed automated Goal-9 Advantage diagnostic run."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from task9_recap.tools.preflight_advantages import sha256_file
from task9_recap.tools.validate_advantages import (
    AdvantageValidationError,
    validate_advantages,
)

REPORT_SCHEMA = "task9_recap_advantage_diagnostics_v1"
SPLITS = ("value_train", "value_val", "holdout")
OUTCOMES = ("stable", "lost", "never")
EXPECTED_REPEAT_IDS = {
    "value_train": tuple(range(6)),
    "value_val": (6,),
    "holdout": (7,),
}
EXPECTED_STEPS = 320
LOOKAHEAD_BOUNDARY = 270
LAST_VALID_ANCHOR = 310
EARLY_WINDOW = (0, 24)
LATE_WINDOW = (295, 319)
BOOTSTRAP_SEED = 910_052
BOOTSTRAP_SAMPLES = 20_000
BOOTSTRAP_CONFIDENCE = 0.95
MIN_STABLE_TREND = 0.23
MIN_LATE_VALUE_GAP = 0.25
MIN_AUC_CI_LOWER = 0.65
MIN_POSITIVE_RATE_GAP = 0.05
REPRESENTATIVE_QUANTILES = (0.25, 0.50, 0.75)


class AdvantageDiagnosticError(RuntimeError):
    """Raised when the formal diagnostic contract is violated."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AdvantageDiagnosticError(message)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdvantageDiagnosticError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AdvantageDiagnosticError(f"cannot read JSONL {path}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AdvantageDiagnosticError(
                f"invalid JSONL at {path}:{line_number}: {exc}"
            ) from exc
        _require(isinstance(row, dict), f"non-object JSONL row at {path}:{line_number}")
        rows.append(row)
    return rows


def _resolve_reference(reference: object, *, relative_to: Path) -> Path:
    _require(isinstance(reference, str) and reference, "missing path reference")
    path = Path(reference).expanduser()
    if not path.is_absolute():
        path = relative_to / path
    try:
        return path.resolve(strict=True)
    except OSError as exc:
        raise AdvantageDiagnosticError(
            f"referenced path is unavailable: {path}"
        ) from exc


def resolve_formal_reports(
    manifest_path: Path,
    *,
    preflight_report: Path | None = None,
    canonical_validation_summary: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Resolve the formal preflight and canonical validation reports."""
    manifest_path = manifest_path.expanduser().resolve(strict=True)
    manifest = _load_json(manifest_path)
    if preflight_report is None:
        preflight = _resolve_reference(
            manifest.get("preflight_report"), relative_to=manifest_path.parent
        )
    else:
        preflight = preflight_report.expanduser().resolve(strict=True)
    if canonical_validation_summary is None:
        stage_report = _resolve_reference(
            manifest.get("stage_validation"), relative_to=manifest_path.parent
        )
        validation = stage_report.parent / "validation_summary.json"
        try:
            validation = validation.resolve(strict=True)
        except OSError as exc:
            raise AdvantageDiagnosticError(
                f"canonical validation summary is unavailable: {validation}"
            ) from exc
    else:
        validation = canonical_validation_summary.expanduser().resolve(strict=True)
    return preflight, validation, manifest


def validate_canonical_inputs(
    dataset_root: Path,
    *,
    advantage_tag: str,
    returns_tag: str,
    manifest_path: Path,
    preflight_report: Path,
    canonical_validation_summary: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Revalidate canonical inputs and close them against the saved summary."""
    recomputed = validate_advantages(
        dataset_root,
        advantage_tag=advantage_tag,
        returns_tag=returns_tag,
        require_canonical=True,
        preflight_report=preflight_report,
        manifest_path=manifest_path,
    )
    canonical = _load_json(canonical_validation_summary)
    _require(
        canonical.get("overall_valid") is True,
        "canonical validation summary did not pass",
    )
    _require(
        canonical == recomputed,
        "recomputed canonical validation does not match validation_summary.json",
    )
    identities = {
        "manifest": _file_identity(manifest_path),
        "preflight_report": _file_identity(preflight_report),
        "canonical_validation_summary": _file_identity(canonical_validation_summary),
    }
    return recomputed, identities


def _file_identity(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _strict_bool_column(frame: pd.DataFrame, column: str, *, split: str) -> None:
    _require(column in frame, f"{split} rollout metadata is missing {column}")
    _require(
        all(type(value) is bool for value in frame[column].tolist()),
        f"{split} {column} is not strict bool",
    )


def _validate_rollout_metadata(
    metadata: pd.DataFrame,
    *,
    split: str,
    expected_episodes: int,
    expected_steps: int,
    enforce_formal_shape: bool,
) -> pd.DataFrame:
    required = {
        "split",
        "episode_index",
        "repeat_id",
        "state_slot",
        "stable_success",
        "success_once",
        "lost_after_success",
        "final_success",
        "first_success_step",
        "stable_success_step",
        "trailing_success_steps",
        "num_steps",
    }
    missing = required - set(metadata.columns)
    _require(not missing, f"{split} rollout metadata missing: {sorted(missing)}")
    _require(len(metadata) == expected_episodes, f"{split} metadata count mismatch")
    _require(
        metadata["split"].map(str).eq(split).all(),
        f"{split} metadata split field drifted",
    )
    _require(
        not metadata["episode_index"].duplicated().any(),
        f"{split} metadata has duplicate episode_index",
    )
    ordered = metadata.sort_values("episode_index").reset_index(drop=True)
    _require(
        np.array_equal(
            ordered["episode_index"].to_numpy(dtype=np.int64),
            np.arange(expected_episodes, dtype=np.int64),
        ),
        f"{split} metadata episode indices are incomplete",
    )
    for column in (
        "stable_success",
        "success_once",
        "lost_after_success",
        "final_success",
    ):
        _strict_bool_column(ordered, column, split=split)

    stable = ordered["stable_success"].to_numpy(dtype=bool)
    success_once = ordered["success_once"].to_numpy(dtype=bool)
    lost = ordered["lost_after_success"].to_numpy(dtype=bool)
    final = ordered["final_success"].to_numpy(dtype=bool)
    _require(
        np.array_equal(lost, success_once & ~stable),
        f"{split} lost_after_success semantics drifted",
    )
    _require(np.all(~stable | final), f"{split} stable_success lacks final_success")
    _require(
        np.all(~stable | success_once),
        f"{split} stable_success lacks success_once",
    )
    never = ~success_once
    outcome_count = stable.astype(int) + lost.astype(int) + never.astype(int)
    _require(
        np.all(outcome_count == 1),
        f"{split} stable/lost/never do not form a partition",
    )

    first_steps = ordered["first_success_step"]
    stable_steps = ordered["stable_success_step"]
    _require(
        first_steps[never].isna().all() and first_steps[~never].notna().all(),
        f"{split} first_success_step coverage drifted",
    )
    _require(
        stable_steps[stable].notna().all() and stable_steps[~stable].isna().all(),
        f"{split} stable_success_step coverage drifted",
    )
    for values, mask, name in (
        (first_steps, ~never, "first_success_step"),
        (stable_steps, stable, "stable_success_step"),
    ):
        selected = values[mask].to_numpy(dtype=np.int64)
        _require(
            np.all((selected >= 1) & (selected <= expected_steps)),
            f"{split} {name} escaped 1..{expected_steps}",
        )
    _require(
        np.all(ordered["num_steps"].to_numpy(dtype=np.int64) == expected_steps),
        f"{split} metadata num_steps drifted",
    )

    if enforce_formal_shape:
        expected_repeats = EXPECTED_REPEAT_IDS[split]
        repeat_ids = tuple(
            sorted(ordered["repeat_id"].to_numpy(dtype=np.int64).tolist())
        )
        expected_repeat_rows = tuple(
            sorted(np.repeat(expected_repeats, 50).astype(np.int64).tolist())
        )
        _require(
            repeat_ids == expected_repeat_rows, f"{split} repeat inventory drifted"
        )
        for repeat_id, group in ordered.groupby("repeat_id"):
            _require(len(group) == 50, f"repeat {repeat_id} does not have 50 episodes")
            _require(
                np.array_equal(
                    np.sort(group["state_slot"].to_numpy(dtype=np.int64)),
                    np.arange(50, dtype=np.int64),
                ),
                f"repeat {repeat_id} state_slot inventory drifted",
            )

    ordered["outcome"] = np.select([stable, lost], ["stable", "lost"], default="never")
    return ordered


def join_outcome_metadata(
    sidecars: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    expected_steps: int = EXPECTED_STEPS,
    enforce_formal_shape: bool = True,
) -> pd.DataFrame:
    """Strictly join frame sidecars to episode outcomes and verify labels."""
    required_sidecar = {
        "split",
        "episode_index",
        "frame_index",
        "return",
        "advantage_continuous",
        "value_current",
        "value_next",
        "reward_sum",
        "advantage",
    }
    missing = required_sidecar - set(sidecars.columns)
    _require(not missing, f"sidecars missing diagnostic columns: {sorted(missing)}")
    ordered_parts: list[pd.DataFrame] = []
    metadata_parts: list[pd.DataFrame] = []
    for split in SPLITS:
        split_frames = sidecars.loc[sidecars["split"] == split].copy()
        split_meta = metadata.loc[metadata["split"] == split].copy()
        _require(not split_frames.empty, f"sidecars have no {split} rows")
        expected_episodes = split_frames["episode_index"].nunique()
        validated_meta = _validate_rollout_metadata(
            split_meta,
            split=split,
            expected_episodes=expected_episodes,
            expected_steps=expected_steps,
            enforce_formal_shape=enforce_formal_shape,
        )
        ordered_parts.append(split_frames)
        metadata_parts.append(validated_meta)
    ordered_sidecars = pd.concat(ordered_parts, ignore_index=True)
    ordered_metadata = pd.concat(metadata_parts, ignore_index=True)
    _require(
        not ordered_sidecars.duplicated(
            ["split", "episode_index", "frame_index"]
        ).any(),
        "sidecars have duplicate split/episode/frame keys",
    )
    joined = ordered_sidecars.merge(
        ordered_metadata,
        on=["split", "episode_index"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_episode"),
    )
    _require(len(joined) == len(ordered_sidecars), "outcome join changed row count")
    _require(joined["outcome"].notna().all(), "outcome join left unmatched rows")

    episode_ends = (
        joined.sort_values(["split", "episode_index", "frame_index"])
        .groupby(["split", "episode_index"], sort=False)
        .agg(
            first_frame=("frame_index", "first"),
            last_frame=("frame_index", "last"),
            first_return=("return", "first"),
            last_return=("return", "last"),
            stable_success=("stable_success", "first"),
        )
        .reset_index()
    )
    _require(
        np.all(episode_ends["first_frame"].to_numpy(dtype=np.int64) == 0)
        and np.all(
            episode_ends["last_frame"].to_numpy(dtype=np.int64) == expected_steps - 1
        ),
        "joined episodes do not span the full frame range",
    )
    stable = episode_ends["stable_success"].to_numpy(dtype=bool)
    expected_first = np.where(stable, -(expected_steps - 1), -(2 * expected_steps - 1))
    expected_last = np.where(stable, 0.0, -float(expected_steps))
    _require(
        np.allclose(episode_ends["first_return"], expected_first, atol=1e-6),
        "stable_success metadata disagrees with initial return label",
    )
    _require(
        np.allclose(episode_ends["last_return"], expected_last, atol=1e-6),
        "stable_success metadata disagrees with terminal return label",
    )
    return joined.sort_values(["split", "episode_index", "frame_index"]).reset_index(
        drop=True
    )


def load_canonical_frames(
    dataset_root: Path,
    *,
    advantage_tag: str,
    validation_summary: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load canonical sidecars and rollout metadata after formal validation."""
    root = dataset_root.expanduser().resolve(strict=True)
    sidecar_parts: list[pd.DataFrame] = []
    metadata_parts: list[pd.DataFrame] = []
    metadata_identities: dict[str, Any] = {}
    for split in SPLITS:
        expected = validation_summary["splits"][split]
        sidecar_path = root / split / "meta" / f"advantages_{advantage_tag}.parquet"
        sidecar = pd.read_parquet(sidecar_path)
        _require(len(sidecar) == expected["rows"], f"{split} sidecar row count drifted")
        sidecar["split"] = split
        sidecar_parts.append(sidecar)

        metadata_path = root / split / "meta" / "rollout_episodes.jsonl"
        rows = _read_jsonl(metadata_path)
        metadata_parts.append(pd.DataFrame(rows))
        metadata_identities[split] = _file_identity(metadata_path)
    joined = join_outcome_metadata(
        pd.concat(sidecar_parts, ignore_index=True),
        pd.concat(metadata_parts, ignore_index=True),
    )
    return joined, metadata_identities


def _longest_run(labels: np.ndarray, target: bool) -> int:
    longest = 0
    current = 0
    for label in labels:
        if bool(label) is target:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def compute_episode_metrics(frames: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic per-episode Value and Advantage diagnostics."""
    records: list[dict[str, Any]] = []
    for (split, episode_index), episode in frames.groupby(
        ["split", "episode_index"], sort=False
    ):
        episode = episode.sort_values("frame_index")
        early = episode.loc[episode["frame_index"].between(*EARLY_WINDOW)]
        late = episode.loc[episode["frame_index"].between(*LATE_WINDOW)]
        valid = episode.loc[episode["frame_index"] <= LAST_VALID_ANCHOR]
        labels = episode["advantage"].to_numpy(dtype=bool)
        continuous = episode["advantage_continuous"].to_numpy(dtype=np.float64)
        residual = (
            episode["reward_sum"].to_numpy(dtype=np.float64)
            + episode["value_next"].to_numpy(dtype=np.float64)
            - episode["value_current"].to_numpy(dtype=np.float64)
            - continuous
        )
        first = episode.iloc[0]
        record = {
            "split": str(split),
            "episode_index": int(episode_index),
            "repeat_id": int(first["repeat_id"]),
            "state_slot": int(first["state_slot"]),
            "outcome": str(first["outcome"]),
            "stable_success": bool(first["stable_success"]),
            "success_once": bool(first["success_once"]),
            "lost_after_success": bool(first["lost_after_success"]),
            "final_success": bool(first["final_success"]),
            "first_success_step": first["first_success_step"],
            "stable_success_step": first["stable_success_step"],
            "trailing_success_steps": int(first["trailing_success_steps"]),
            "value_first25_mean": float(early["value_current"].mean()),
            "value_last25_mean": float(late["value_current"].mean()),
            "value_last25_minus_first25": float(
                late["value_current"].mean() - early["value_current"].mean()
            ),
            "advantage_mean": float(continuous.mean()),
            "advantage_std": float(continuous.std(ddof=0)),
            "advantage_p10": float(np.quantile(continuous, 0.10)),
            "advantage_p50": float(np.quantile(continuous, 0.50)),
            "advantage_p90": float(np.quantile(continuous, 0.90)),
            "positive_rate_all": float(labels.mean()),
            "positive_rate_valid_anchor": float(valid["advantage"].mean()),
            "positive_rate_0_269": float(
                episode.loc[
                    episode["frame_index"] < LOOKAHEAD_BOUNDARY, "advantage"
                ].mean()
            ),
            "positive_rate_270_310": float(
                episode.loc[
                    episode["frame_index"].between(
                        LOOKAHEAD_BOUNDARY, LAST_VALID_ANCHOR
                    ),
                    "advantage",
                ].mean()
            ),
            "positive_rate_311_319": float(
                episode.loc[
                    episode["frame_index"] > LAST_VALID_ANCHOR, "advantage"
                ].mean()
            ),
            "label_switches": int(np.count_nonzero(labels[1:] != labels[:-1])),
            "longest_positive_run": _longest_run(labels, True),
            "longest_negative_run": _longest_run(labels, False),
            "formula_residual_max_abs": float(np.abs(residual).max()),
        }
        records.append(record)
    result = pd.DataFrame(records)
    split_rank = result["split"].map({name: i for i, name in enumerate(SPLITS)})
    result = result.assign(_split_rank=split_rank).sort_values(
        ["_split_rank", "episode_index"]
    )
    return result.drop(columns="_split_rank").reset_index(drop=True)


def _roc_auc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    _require(
        len(positive_scores) > 0 and len(negative_scores) > 0,
        "ROC-AUC requires both outcome classes",
    )
    comparisons = positive_scores[:, None] - negative_scores[None, :]
    return float(
        (np.count_nonzero(comparisons > 0) + 0.5 * np.count_nonzero(comparisons == 0))
        / comparisons.size
    )


def _stratified_auc_interval(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    *,
    seed: int,
    samples: int,
    confidence: float,
) -> tuple[float, float]:
    _require(samples > 0, "bootstrap sample count must be positive")
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        positive = positive_scores[
            rng.integers(0, len(positive_scores), size=len(positive_scores))
        ]
        negative = negative_scores[
            rng.integers(0, len(negative_scores), size=len(negative_scores))
        ]
        estimates[index] = _roc_auc(positive, negative)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(estimates, alpha)), float(
        np.quantile(estimates, 1.0 - alpha)
    )


def _gate(
    name: str,
    observed: float,
    threshold: float,
    *,
    comparison: str,
) -> dict[str, Any]:
    if comparison == "gte":
        passed = observed >= threshold
    elif comparison == "gt":
        passed = observed > threshold
    else:
        raise AdvantageDiagnosticError(f"unknown gate comparison: {comparison}")
    return {
        "name": name,
        "observed": float(observed),
        "threshold": float(threshold),
        "comparison": comparison,
        "passed": bool(passed),
    }


def compute_automated_gates(
    episode_metrics: pd.DataFrame,
    *,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    bootstrap_confidence: float = BOOTSTRAP_CONFIDENCE,
) -> dict[str, Any]:
    """Evaluate the frozen automated pre-Policy diagnostic gates."""
    gates: list[dict[str, Any]] = []
    split_metrics: dict[str, Any] = {}
    for split in ("value_val", "holdout"):
        current = episode_metrics.loc[episode_metrics["split"] == split]
        stable = current.loc[current["outcome"] == "stable"]
        failure = current.loc[current["outcome"] != "stable"]
        lost = current.loc[current["outcome"] == "lost"]
        never = current.loc[current["outcome"] == "never"]
        _require(
            all(not group.empty for group in (stable, failure, lost, never)),
            f"{split} lacks a required outcome group",
        )
        stable_delta = float(stable["value_last25_minus_first25"].mean())
        late_gap = float(
            stable["value_last25_mean"].mean() - failure["value_last25_mean"].mean()
        )
        positive_scores = stable["value_last25_mean"].to_numpy(dtype=np.float64)
        negative_scores = failure["value_last25_mean"].to_numpy(dtype=np.float64)
        auc = _roc_auc(positive_scores, negative_scores)
        auc_lower, auc_upper = _stratified_auc_interval(
            positive_scores,
            negative_scores,
            seed=bootstrap_seed,
            samples=bootstrap_samples,
            confidence=bootstrap_confidence,
        )
        positive_rates = {
            outcome: float(
                current.loc[
                    current["outcome"] == outcome, "positive_rate_valid_anchor"
                ].mean()
            )
            for outcome in OUTCOMES
        }
        failure_positive_rate = float(failure["positive_rate_valid_anchor"].mean())
        positive_gap = positive_rates["stable"] - failure_positive_rate
        split_metrics[split] = {
            "episode_counts": {
                outcome: int((current["outcome"] == outcome).sum())
                for outcome in OUTCOMES
            },
            "stable_value_last25_minus_first25": stable_delta,
            "late25_stable_minus_failure_value_gap": late_gap,
            "late25_stable_failure_roc_auc": auc,
            "late25_roc_auc_bootstrap_ci": [auc_lower, auc_upper],
            "positive_rate_valid_anchor": positive_rates,
            "failure_positive_rate_valid_anchor": failure_positive_rate,
            "stable_minus_failure_positive_rate_gap": positive_gap,
        }
        gates.extend(
            [
                _gate(
                    f"{split}/stable_value_last25_minus_first25",
                    stable_delta,
                    MIN_STABLE_TREND,
                    comparison="gte",
                ),
                _gate(
                    f"{split}/late25_stable_minus_failure_value_gap",
                    late_gap,
                    MIN_LATE_VALUE_GAP,
                    comparison="gte",
                ),
                _gate(
                    f"{split}/late25_auc_bootstrap_ci_lower",
                    auc_lower,
                    MIN_AUC_CI_LOWER,
                    comparison="gte",
                ),
                _gate(
                    f"{split}/stable_minus_failure_positive_rate_gap",
                    positive_gap,
                    MIN_POSITIVE_RATE_GAP,
                    comparison="gte",
                ),
                _gate(
                    f"{split}/stable_minus_lost_positive_rate",
                    positive_rates["stable"] - positive_rates["lost"],
                    0.0,
                    comparison="gt",
                ),
                _gate(
                    f"{split}/stable_minus_never_positive_rate",
                    positive_rates["stable"] - positive_rates["never"],
                    0.0,
                    comparison="gt",
                ),
            ]
        )

    repeat_metrics: dict[str, Any] = {}
    observed_repeats = tuple(
        sorted(episode_metrics["repeat_id"].to_numpy(dtype=np.int64).tolist())
    )
    expected_repeats = tuple(sorted(np.repeat(np.arange(8), 50).tolist()))
    _require(observed_repeats == expected_repeats, "repeat inventory is not 8 x 50")
    for repeat_id, current in episode_metrics.groupby("repeat_id", sort=True):
        stable = current.loc[current["outcome"] == "stable"]
        failure = current.loc[current["outcome"] != "stable"]
        _require(
            not stable.empty and not failure.empty,
            f"repeat {repeat_id} lacks stable/failure outcomes",
        )
        gap = float(
            stable["positive_rate_valid_anchor"].mean()
            - failure["positive_rate_valid_anchor"].mean()
        )
        repeat_metrics[str(int(repeat_id))] = {
            "stable_episodes": len(stable),
            "failure_episodes": len(failure),
            "stable_minus_failure_positive_rate_gap": gap,
        }
    minimum_repeat_gap = min(
        value["stable_minus_failure_positive_rate_gap"]
        for value in repeat_metrics.values()
    )
    gates.append(
        _gate(
            "all_repeats/min_stable_minus_failure_positive_rate_gap",
            minimum_repeat_gap,
            0.0,
            comparison="gt",
        )
    )
    return {
        "name": "automated_gate",
        "manual_visual_review_performed": False,
        "all_passed": all(gate["passed"] for gate in gates),
        "protocol": {
            "bootstrap": {
                "method": "stratified_nonparametric_percentile",
                "seed": bootstrap_seed,
                "samples": bootstrap_samples,
                "confidence": bootstrap_confidence,
            },
            "early_window_frames": list(EARLY_WINDOW),
            "late_window_frames": list(LATE_WINDOW),
            "last_valid_policy_anchor": LAST_VALID_ANCHOR,
            "thresholds": {
                "stable_value_last25_minus_first25_gte": MIN_STABLE_TREND,
                "late25_stable_minus_failure_value_gap_gte": MIN_LATE_VALUE_GAP,
                "late25_auc_bootstrap_ci_lower_gte": MIN_AUC_CI_LOWER,
                "stable_minus_failure_positive_rate_gap_gte": MIN_POSITIVE_RATE_GAP,
                "all_eight_repeat_gaps_gt": 0.0,
                "stable_minus_each_failure_subgroup_positive_rate_gt": 0.0,
            },
        },
        "split_metrics": split_metrics,
        "repeat_metrics": repeat_metrics,
        "gates": gates,
    }


def select_representative_episodes(
    episode_metrics: pd.DataFrame,
    *,
    quantiles: Sequence[float] = REPRESENTATIVE_QUANTILES,
) -> list[dict[str, Any]]:
    """Select deterministic q25/q50/q75 positive-rate representatives."""
    selections: list[dict[str, Any]] = []
    split_order = {split: index for index, split in enumerate(SPLITS)}
    for outcome in OUTCOMES:
        pool = episode_metrics.loc[episode_metrics["outcome"] == outcome].copy()
        _require(
            len(pool) >= len(quantiles),
            f"{outcome} has too few episodes for representative quantiles",
        )
        pool["_split_rank"] = pool["split"].map(split_order)
        pool = pool.sort_values(
            ["positive_rate_valid_anchor", "_split_rank", "repeat_id", "episode_index"]
        ).reset_index(drop=True)
        selected_indices: set[int] = set()
        rates = pool["positive_rate_valid_anchor"].to_numpy(dtype=np.float64)
        for quantile in quantiles:
            _require(
                0.0 <= quantile <= 1.0, f"invalid representative quantile {quantile}"
            )
            target = float(np.quantile(rates, quantile))
            candidates = []
            for index, row in pool.iterrows():
                if index in selected_indices:
                    continue
                candidates.append(
                    (
                        abs(float(row["positive_rate_valid_anchor"]) - target),
                        int(row["_split_rank"]),
                        int(row["repeat_id"]),
                        int(row["episode_index"]),
                        index,
                    )
                )
            _, _, _, _, selected_index = min(candidates)
            selected_indices.add(selected_index)
            row = pool.iloc[selected_index]
            selections.append(
                {
                    "outcome": outcome,
                    "quantile": float(quantile),
                    "quantile_name": f"q{int(round(quantile * 100)):02d}",
                    "target_positive_rate": target,
                    "split": str(row["split"]),
                    "episode_index": int(row["episode_index"]),
                    "repeat_id": int(row["repeat_id"]),
                    "actual_positive_rate": float(row["positive_rate_valid_anchor"]),
                    "absolute_distance": abs(
                        float(row["positive_rate_valid_anchor"]) - target
                    ),
                    "selection_rule": (
                        "nearest valid-anchor positive rate to outcome quantile; "
                        "without replacement; ties by split, repeat, then episode_index"
                    ),
                }
            )
    return selections


def _q25(values: pd.Series) -> float:
    return float(values.quantile(0.25))


def _q75(values: pd.Series) -> float:
    return float(values.quantile(0.75))


def build_curve_tables(
    frames: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build outcome, repeat, and first-success-aligned audit curve tables."""
    enriched = frames.copy()
    enriched["return_normalized"] = (
        enriched["return"].to_numpy(dtype=np.float64) / 639.0
    )

    def aggregate(group_columns: list[str], source: pd.DataFrame) -> pd.DataFrame:
        return (
            source.groupby(group_columns, sort=True, observed=True)
            .agg(
                episode_count=("episode_index", "nunique"),
                value_mean=("value_current", "mean"),
                value_median=("value_current", "median"),
                value_q25=("value_current", _q25),
                value_q75=("value_current", _q75),
                advantage_mean=("advantage_continuous", "mean"),
                advantage_median=("advantage_continuous", "median"),
                advantage_q25=("advantage_continuous", _q25),
                advantage_q75=("advantage_continuous", _q75),
                positive_rate=("advantage", "mean"),
                return_normalized_mean=("return_normalized", "mean"),
            )
            .reset_index()
        )

    outcome_curves = aggregate(["outcome", "frame_index"], enriched)
    repeat_curves = aggregate(["repeat_id", "outcome", "frame_index"], enriched)
    aligned = enriched.loc[enriched["first_success_step"].notna()].copy()
    aligned["relative_frame"] = aligned["frame_index"] - (
        aligned["first_success_step"].to_numpy(dtype=np.int64) - 1
    )
    aligned = aligned.loc[aligned["relative_frame"].between(-100, 100)]
    first_success_curves = aggregate(["outcome", "relative_frame"], aligned)
    return outcome_curves, repeat_curves, first_success_curves


def _mark_policy_boundaries(axis: Any) -> None:
    axis.axvline(LOOKAHEAD_BOUNDARY, color="tab:orange", linestyle="--", linewidth=1)
    axis.axvline(LAST_VALID_ANCHOR, color="tab:red", linestyle=":", linewidth=1)


def plot_aggregate_outcomes(curves: pd.DataFrame, output_path: Path) -> None:
    """Plot median/IQR Value, Advantage, and positive-rate outcome curves."""
    plt.switch_backend("Agg")
    colors = {"stable": "tab:green", "lost": "tab:orange", "never": "tab:blue"}
    figure, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    specs = (
        ("value_median", "value_q25", "value_q75", "Value"),
        (
            "advantage_median",
            "advantage_q25",
            "advantage_q75",
            "Advantage continuous",
        ),
    )
    for outcome in OUTCOMES:
        current = curves.loc[curves["outcome"] == outcome].sort_values("frame_index")
        x = current["frame_index"].to_numpy(dtype=np.float64)
        for axis, (center, low, high, label) in zip(axes[:2], specs, strict=True):
            axis.plot(x, current[center], color=colors[outcome], label=outcome)
            axis.fill_between(
                x,
                current[low].to_numpy(dtype=np.float64),
                current[high].to_numpy(dtype=np.float64),
                color=colors[outcome],
                alpha=0.15,
            )
            axis.set_ylabel(label)
        axes[2].plot(x, current["positive_rate"], color=colors[outcome], label=outcome)
    axes[2].set_ylabel("Positive rate")
    axes[2].set_xlabel("Frame index")
    for axis in axes:
        _mark_policy_boundaries(axis)
        axis.grid(alpha=0.2)
        axis.legend(loc="best")
    axes[0].set_title(
        "Automated aggregate diagnostic (median and IQR); t=270 / t=310 marked"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_first_success_aligned(curves: pd.DataFrame, output_path: Path) -> None:
    """Plot stable/lost trajectories aligned to the first success transition."""
    plt.switch_backend("Agg")
    colors = {"stable": "tab:green", "lost": "tab:orange"}
    figure, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    for outcome in ("stable", "lost"):
        current = curves.loc[curves["outcome"] == outcome].sort_values("relative_frame")
        x = current["relative_frame"].to_numpy(dtype=np.float64)
        axes[0].plot(x, current["value_median"], color=colors[outcome], label=outcome)
        axes[0].fill_between(
            x,
            current["value_q25"].to_numpy(dtype=np.float64),
            current["value_q75"].to_numpy(dtype=np.float64),
            color=colors[outcome],
            alpha=0.15,
        )
        axes[1].plot(
            x, current["advantage_median"], color=colors[outcome], label=outcome
        )
        axes[1].fill_between(
            x,
            current["advantage_q25"].to_numpy(dtype=np.float64),
            current["advantage_q75"].to_numpy(dtype=np.float64),
            color=colors[outcome],
            alpha=0.15,
        )
        axes[2].plot(x, current["positive_rate"], color=colors[outcome], label=outcome)
    for axis, label in zip(
        axes, ("Value", "Advantage continuous", "Positive rate"), strict=True
    ):
        axis.axvline(0, color="black", linestyle="--", linewidth=1)
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
        axis.legend(loc="best")
    axes[2].set_xlabel("Frame relative to first_success_step - 1")
    axes[0].set_title(
        "Automated first-success alignment; lost means once-success but non-stable"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_representative_trajectories(
    frames: pd.DataFrame,
    selections: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    output_path: Path,
) -> None:
    """Plot deterministic q25/q50/q75 trajectories for every outcome group."""
    plt.switch_backend("Agg")
    figure, axes = plt.subplots(3, 3, figsize=(18, 13), sharex=True)
    for row_index, outcome in enumerate(OUTCOMES):
        outcome_selections = [
            selection for selection in selections if selection["outcome"] == outcome
        ]
        outcome_selections.sort(key=lambda item: item["quantile"])
        for column_index, selection in enumerate(outcome_selections):
            axis = axes[row_index, column_index]
            current = frames.loc[
                (frames["split"] == selection["split"])
                & (frames["episode_index"] == selection["episode_index"])
            ].sort_values("frame_index")
            x = current["frame_index"].to_numpy(dtype=np.float64)
            axis.plot(x, current["value_current"], label="value", color="tab:blue")
            axis.plot(
                x,
                current["advantage_continuous"],
                label="advantage",
                color="tab:purple",
                alpha=0.8,
            )
            axis.axhline(
                threshold,
                color="tab:purple",
                linestyle="--",
                linewidth=0.8,
                label="threshold",
            )
            positive = current["advantage"].to_numpy(dtype=bool)
            axis.scatter(
                x[positive],
                np.full(np.count_nonzero(positive), 0.08),
                color="tab:green",
                s=3,
                alpha=0.5,
                label="positive",
            )
            _mark_policy_boundaries(axis)
            first_success = current["first_success_step"].iloc[0]
            if pd.notna(first_success):
                axis.axvline(
                    int(first_success) - 1,
                    color="black",
                    linestyle="-.",
                    linewidth=0.8,
                )
            axis.set_title(
                f"{outcome} {selection['quantile_name']} | "
                f"{selection['split']} ep={selection['episode_index']} | "
                f"pos={selection['actual_positive_rate']:.3f}"
            )
            axis.grid(alpha=0.15)
            if row_index == 2:
                axis.set_xlabel("Frame index")
            if column_index == 0:
                axis.set_ylabel("Value / Advantage")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4)
    figure.suptitle(
        "Deterministic outcome q25/q50/q75 representatives; t=270 / t=310 marked",
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.98))
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def compute_boundary_effect(frames: pd.DataFrame) -> dict[str, Any]:
    """Quantify positive never-success anchors in the terminal valid window."""
    valid = frames.loc[frames["frame_index"] <= LAST_VALID_ANCHOR]
    never_boundary = valid.loc[
        (valid["outcome"] == "never") & valid["frame_index"].between(300, 310)
    ]
    positive_count = int(never_boundary["advantage"].sum())
    all_valid_positive = int(valid["advantage"].sum())
    return {
        "outcome": "never",
        "frame_window": [300, 310],
        "anchors": len(never_boundary),
        "positive_count": positive_count,
        "positive_rate": float(never_boundary["advantage"].mean()),
        "share_of_all_valid_positive_anchors": positive_count / all_valid_positive,
        "interpretation": (
            "reported boundary diagnostic only; it is not an automated gate and "
            "does not imply that positive labels must come only from successful episodes"
        ),
    }


def compute_policy_anchor_totals(frames: pd.DataFrame) -> dict[str, Any]:
    """Summarize the exact horizon-10-valid anchor label inventory."""
    valid = frames.loc[frames["frame_index"] <= LAST_VALID_ANCHOR]
    positive_count = int(valid["advantage"].sum())
    stable_positive_count = int(
        valid.loc[valid["outcome"] == "stable", "advantage"].sum()
    )
    _require(len(valid) == 124_400, "formal policy anchor total is not 124400")
    _require(positive_count > 0, "formal policy anchors have no positive labels")
    return {
        "rows": len(valid),
        "positive_count": positive_count,
        "negative_count": len(valid) - positive_count,
        "positive_rate": positive_count / len(valid),
        "stable_positive_count": stable_positive_count,
        "stable_share_of_positive_pool": stable_positive_count / positive_count,
        "last_valid_frame_index": LAST_VALID_ANCHOR,
        "excluded_tail_frames_per_episode": EXPECTED_STEPS - LAST_VALID_ANCHOR - 1,
    }


def _atomic_write_text(path: Path, content: str) -> None:
    _require(
        not path.exists() and not path.is_symlink(), f"refusing to overwrite {path}"
    )
    temporary = path.with_name(f".{path.name}.tmp")
    _require(
        not temporary.exists() and not temporary.is_symlink(),
        f"temporary output already exists: {temporary}",
    )
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _write_status(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(value + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    _require(
        not path.exists() and not path.is_symlink(), f"refusing to overwrite {path}"
    )
    temporary = path.with_name(f".{path.name}.tmp")
    _require(not temporary.exists(), f"temporary output already exists: {temporary}")
    frame.to_csv(temporary, index=False, float_format="%.10g", lineterminator="\n")
    os.replace(temporary, path)


def ensure_run_output_absent(run_dir: Path) -> None:
    """Reject an existing or symlinked immutable diagnostic run directory."""
    _require(
        not run_dir.exists() and not run_dir.is_symlink(),
        f"refusing to reuse diagnostic run directory: {run_dir}",
    )


def _outcome_summary(episode_metrics: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for outcome in OUTCOMES:
        current = episode_metrics.loc[episode_metrics["outcome"] == outcome]
        summary[outcome] = {
            "episodes": len(current),
            "value_first25_mean": float(current["value_first25_mean"].mean()),
            "value_last25_mean": float(current["value_last25_mean"].mean()),
            "value_last25_minus_first25": float(
                current["value_last25_minus_first25"].mean()
            ),
            "positive_rate_valid_anchor": float(
                current["positive_rate_valid_anchor"].mean()
            ),
            "final_success_true": int(current["final_success"].sum()),
            "final_success_false": int((~current["final_success"]).sum()),
        }
    return summary


def run_diagnostic(
    dataset_root: Path,
    *,
    advantage_tag: str,
    returns_tag: str,
    manifest_path: Path,
    preflight_report: Path,
    canonical_validation_summary: Path,
    launcher_path: Path,
    run_dir: Path,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Run validation, compute gates, and publish one immutable diagnostic run."""
    run_dir = run_dir.expanduser().resolve(strict=False)
    ensure_run_output_absent(run_dir)
    validation, input_identities = validate_canonical_inputs(
        dataset_root,
        advantage_tag=advantage_tag,
        returns_tag=returns_tag,
        manifest_path=manifest_path,
        preflight_report=preflight_report,
        canonical_validation_summary=canonical_validation_summary,
    )
    frames, metadata_identities = load_canonical_frames(
        dataset_root,
        advantage_tag=advantage_tag,
        validation_summary=validation,
    )
    episode_metrics = compute_episode_metrics(frames)
    automated_gate = compute_automated_gates(
        episode_metrics,
        bootstrap_samples=bootstrap_samples,
    )
    representatives = select_representative_episodes(episode_metrics)
    outcome_curves, repeat_curves, first_success_curves = build_curve_tables(frames)
    boundary_effect = compute_boundary_effect(frames)
    policy_anchor_totals = compute_policy_anchor_totals(frames)
    source_identities = {
        "diagnostic_tool": _file_identity(Path(__file__)),
        "launcher": _file_identity(launcher_path),
    }

    ensure_run_output_absent(run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(mode=0o700)
    status_path = run_dir / "STATUS"
    _write_status(status_path, "running")
    try:
        output_frames = {
            "episode_metrics.csv": episode_metrics,
            "curves_by_outcome.csv": outcome_curves,
            "curves_by_repeat.csv": repeat_curves,
            "curves_first_success_aligned.csv": first_success_curves,
        }
        for name, frame in output_frames.items():
            _atomic_write_csv(run_dir / name, frame)
        plot_aggregate_outcomes(
            outcome_curves, run_dir / "aggregate_outcome_curves.png"
        )
        plot_first_success_aligned(
            first_success_curves, run_dir / "first_success_aligned.png"
        )
        plot_representative_trajectories(
            frames,
            representatives,
            threshold=float(validation["threshold"]),
            output_path=run_dir / "representative_trajectories.png",
        )
        output_names = tuple(output_frames) + (
            "aggregate_outcome_curves.png",
            "first_success_aligned.png",
            "representative_trajectories.png",
        )
        outputs = {name: _file_identity(run_dir / name) for name in output_names}
        report = {
            "schema": REPORT_SCHEMA,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": (
                "completed" if automated_gate["all_passed"] else "automated_gate_failed"
            ),
            "review_scope": "automated_gate_only",
            "manual_visual_review_performed": False,
            "dataset_root": str(dataset_root.expanduser().resolve(strict=True)),
            "advantage_tag": advantage_tag,
            "returns_tag": returns_tag,
            "canonical_validation_closed": True,
            "canonical_validation": validation,
            "input_identities": {
                **input_identities,
                "rollout_episode_metadata": metadata_identities,
            },
            "source_identities": source_identities,
            "outcome_partition": _outcome_summary(episode_metrics),
            "policy_anchor_totals": policy_anchor_totals,
            "automated_gate": automated_gate,
            "never_terminal_boundary_effect": boundary_effect,
            "representative_selection": {
                "metric": "positive_rate_valid_anchor",
                "quantiles": list(REPRESENTATIVE_QUANTILES),
                "hand_selection_used": False,
                "episodes": representatives,
            },
            "publication": {
                "immutable_run_directory": True,
                "report_sha256_file": "report.sha256",
            },
            "outputs": outputs,
        }
        report_path = run_dir / "report.json"
        _atomic_write_text(
            report_path,
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        _atomic_write_text(
            run_dir / "report.sha256",
            f"{sha256_file(report_path)}  report.json\n",
        )
        _write_status(status_path, report["status"])
    except Exception:
        _write_status(status_path, "failed")
        raise
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--advantage-tag", default="goal9_sft_r1")
    parser.add_argument("--returns-tag", default="goal9_sft_r1")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--canonical-validation-summary", type=Path)
    parser.add_argument("--launcher-path", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    return parser


def main() -> int:
    """Run the formal automated diagnostic and report its gate status."""
    args = build_parser().parse_args()
    try:
        preflight, canonical_validation, _ = resolve_formal_reports(
            args.manifest,
            preflight_report=args.preflight_report,
            canonical_validation_summary=args.canonical_validation_summary,
        )
        report = run_diagnostic(
            args.dataset_root,
            advantage_tag=args.advantage_tag,
            returns_tag=args.returns_tag,
            manifest_path=args.manifest,
            preflight_report=preflight,
            canonical_validation_summary=canonical_validation,
            run_dir=args.run_dir,
            launcher_path=args.launcher_path,
        )
    except (AdvantageDiagnosticError, AdvantageValidationError) as exc:
        raise SystemExit(f"Goal-9 Advantage diagnostic failed: {exc}") from exc
    print(
        json.dumps(
            {
                "run_dir": str(args.run_dir.expanduser().resolve(strict=True)),
                "status": report["status"],
                "automated_gate_passed": report["automated_gate"]["all_passed"],
                "manual_visual_review_performed": False,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["automated_gate"]["all_passed"] else 3


if __name__ == "__main__":
    sys.exit(main())
