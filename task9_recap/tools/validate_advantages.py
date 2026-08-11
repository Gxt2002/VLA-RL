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
"""Validate Goal-9 N=50 advantage sidecars without decoding images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from task9_recap.tools.preflight_advantages import (
    AdvantagePreflightError,
    sha256_file,
    verify_checkpoint_identity,
)

SPLIT_SPECS = {
    "value_train": (300, 96_000),
    "value_val": (50, 16_000),
    "holdout": (50, 16_000),
}
CORE_COLUMNS = {
    "episode_index",
    "frame_index",
    "advantage_continuous",
    "return",
    "value_current",
    "value_next",
    "reward_sum",
    "reward_sum_raw",
    "num_valid_rewards",
    "advantage",
}
CANONICAL_ALIASES = {
    "value": "value_current",
    "next_value": "value_next",
    "advantage_raw": "advantage_continuous",
}


class AdvantageValidationError(RuntimeError):
    """Raised when an advantage output violates the frozen Goal-9 protocol."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AdvantageValidationError(message)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdvantageValidationError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def _load_mixture_threshold(
    dataset_root: Path,
    *,
    tag: str,
    splits: tuple[str, ...],
    positive_quantile: float,
    return_min: float,
    return_max: float,
) -> float:
    thresholds = []
    for split in splits:
        path = dataset_root / split / "mixture_config.yaml"
        try:
            mixture = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise AdvantageValidationError(f"cannot read {path}: {exc}") from exc
        _require(isinstance(mixture, dict), f"invalid mixture config: {path}")
        tags = mixture.get("tags")
        _require(isinstance(tags, dict), f"{path} has no tags mapping")
        stats = tags.get(tag)
        _require(isinstance(stats, dict), f"{path} has no tag {tag!r}")
        threshold = stats.get("unified_threshold")
        quantile = stats.get("positive_quantile")
        _require(
            isinstance(threshold, (int, float)) and np.isfinite(threshold),
            f"{path} has invalid unified threshold",
        )
        _require(
            quantile == positive_quantile,
            f"{path} positive_quantile drifted: {quantile}",
        )
        _require(
            mixture.get("global_return_min") == return_min
            and mixture.get("global_return_max") == return_max,
            f"{path} global return range drifted",
        )
        datasets = mixture.get("datasets")
        _require(isinstance(datasets, list), f"{path} has no datasets list")
        names = tuple(item.get("name") for item in datasets if isinstance(item, dict))
        _require(names == splits, f"{path} threshold dataset scope drifted: {names}")
        thresholds.append(float(threshold))

    first = thresholds[0]
    _require(
        all(np.isclose(item, first, rtol=0.0, atol=1e-12) for item in thresholds),
        f"split mixture thresholds differ: {thresholds}",
    )
    return first


def _assert_complete_keys(
    frame: pd.DataFrame,
    *,
    split: str,
    expected_episodes: int,
    expected_rows: int,
    expected_steps: int,
) -> pd.DataFrame:
    missing = {"episode_index", "frame_index"} - set(frame.columns)
    _require(not missing, f"{split} missing key columns: {sorted(missing)}")
    _require(
        not frame[["episode_index", "frame_index"]].isna().any().any(),
        f"{split} has null keys",
    )
    ordered = frame.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    _require(
        not ordered.duplicated(["episode_index", "frame_index"]).any(),
        f"{split} has duplicate episode/frame keys",
    )
    _require(len(ordered) == expected_rows, f"{split} row count mismatch")
    expected_episode = np.repeat(
        np.arange(expected_episodes, dtype=np.int64), expected_steps
    )
    expected_frame = np.tile(
        np.arange(expected_steps, dtype=np.int64), expected_episodes
    )
    _require(
        np.array_equal(
            ordered["episode_index"].to_numpy(dtype=np.int64), expected_episode
        ),
        f"{split} episode indices are incomplete",
    )
    _require(
        np.array_equal(ordered["frame_index"].to_numpy(dtype=np.int64), expected_frame),
        f"{split} frame indices are not 0..{expected_steps - 1}",
    )
    return ordered


def _expected_reward_sums(
    returns: np.ndarray,
    *,
    expected_episodes: int,
    expected_steps: int,
    lookahead_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    reward_sum_raw = np.empty_like(returns, dtype=np.float64)
    num_valid = np.tile(
        np.minimum(
            lookahead_steps,
            expected_steps - np.arange(expected_steps, dtype=np.int64),
        ),
        expected_episodes,
    )
    for episode_index in range(expected_episodes):
        start = episode_index * expected_steps
        episode_returns = returns[start : start + expected_steps]
        for frame_index in range(expected_steps):
            index = start + frame_index
            next_frame = frame_index + lookahead_steps
            reward_sum_raw[index] = (
                episode_returns[frame_index]
                if next_frame >= expected_steps
                else episode_returns[frame_index] - episode_returns[next_frame]
            )
    return reward_sum_raw, num_valid


def _validate_preflight(
    path: Path,
    *,
    dataset_root: Path,
    returns_tag: str,
    advantage_tag: str,
) -> dict[str, Any]:
    report = _load_json(path)
    _require(
        report.get("schema") == "task9_recap_advantage_preflight_v1",
        "preflight schema mismatch",
    )
    _require(report.get("overall_valid") is True, "preflight did not pass")
    _require(
        Path(str(report.get("dataset_root"))).resolve() == dataset_root,
        "preflight dataset root mismatch",
    )
    _require(report.get("returns_tag") == returns_tag, "preflight returns tag mismatch")
    _require(
        advantage_tag in {report.get("stage_tag"), report.get("final_tag")},
        "advantage tag is not covered by preflight",
    )
    identity = report.get("value_checkpoint")
    _require(isinstance(identity, dict), "preflight has no checkpoint identity")
    try:
        verify_checkpoint_identity(identity)
    except AdvantagePreflightError as exc:
        raise AdvantageValidationError(str(exc)) from exc
    return report


def _validate_manifest(
    path: Path,
    *,
    dataset_root: Path,
    tag: str,
    sidecar_hashes: Mapping[str, str],
    threshold: float,
    lookahead_steps: int,
    positive_quantile: float,
    return_min: float,
    return_max: float,
    preflight_report: Path | None,
) -> dict[str, Any]:
    manifest = _load_json(path)
    _require(
        manifest.get("schema") == "task9_recap_advantages_manifest_v1",
        "advantage manifest schema mismatch",
    )
    _require(manifest.get("tag") == tag, "advantage manifest tag mismatch")
    _require(
        Path(str(manifest.get("dataset_root"))).resolve() == dataset_root,
        "advantage manifest dataset root mismatch",
    )
    _require(
        isinstance(manifest.get("threshold"), (int, float))
        and np.isclose(manifest["threshold"], threshold, rtol=0.0, atol=1e-12),
        "advantage manifest threshold mismatch",
    )
    protocol = manifest.get("protocol")
    _require(isinstance(protocol, dict), "advantage manifest protocol is missing")
    _require(
        protocol.get("lookahead_steps") == lookahead_steps
        and protocol.get("gamma") == 1.0
        and protocol.get("threshold_scope") == "global_across_all_goal9_splits"
        and protocol.get("positive_quantile") == positive_quantile
        and protocol.get("return_range") == [return_min, return_max]
        and protocol.get("dataset_type") == "rollout",
        "advantage manifest protocol mismatch",
    )
    outputs = manifest.get("outputs")
    _require(isinstance(outputs, dict), "advantage manifest outputs are missing")
    for split, digest in sidecar_hashes.items():
        entry = outputs.get(split)
        _require(isinstance(entry, dict), f"manifest missing output {split}")
        _require(
            entry.get("sidecar_sha256") == digest,
            f"manifest sidecar hash mismatch for {split}",
        )
        mixture_path = dataset_root / split / "mixture_config.yaml"
        _require(
            entry.get("mixture_config_sha256") == sha256_file(mixture_path),
            f"manifest mixture config hash mismatch for {split}",
        )
    if preflight_report is not None:
        _require(
            manifest.get("preflight_report_sha256") == sha256_file(preflight_report),
            "advantage manifest preflight hash mismatch",
        )
    return manifest


def validate_advantages(
    dataset_root: Path,
    *,
    advantage_tag: str,
    returns_tag: str,
    split_specs: Mapping[str, tuple[int, int]] | None = None,
    expected_steps: int = 320,
    lookahead_steps: int = 50,
    positive_quantile: float = 0.3,
    return_min: float = -639.0,
    return_max: float = 0.0,
    require_canonical: bool = False,
    preflight_report: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Validate continuous advantages, labels, boundaries, and provenance."""
    root = dataset_root.expanduser().resolve(strict=True)
    specs = dict(split_specs or SPLIT_SPECS)
    splits = tuple(specs)
    _require(splits, "at least one split is required")
    _require(0.0 < positive_quantile < 1.0, "positive quantile must be in (0, 1)")
    _require(lookahead_steps > 0, "lookahead_steps must be positive")
    threshold = _load_mixture_threshold(
        root,
        tag=advantage_tag,
        splits=splits,
        positive_quantile=positive_quantile,
        return_min=return_min,
        return_max=return_max,
    )

    preflight = None
    if preflight_report is not None:
        preflight = _validate_preflight(
            preflight_report,
            dataset_root=root,
            returns_tag=returns_tag,
            advantage_tag=advantage_tag,
        )

    split_results: dict[str, dict[str, Any]] = {}
    continuous_parts = []
    sidecar_hashes = {}
    tolerance = 2e-5

    for split, (expected_episodes, expected_rows) in specs.items():
        sidecar_path = root / split / "meta" / f"advantages_{advantage_tag}.parquet"
        _require(sidecar_path.is_file(), f"missing advantage sidecar: {sidecar_path}")
        sidecar = _assert_complete_keys(
            pq.read_table(sidecar_path).to_pandas(),
            split=split,
            expected_episodes=expected_episodes,
            expected_rows=expected_rows,
            expected_steps=expected_steps,
        )
        missing = CORE_COLUMNS - set(sidecar.columns)
        _require(not missing, f"{split} missing advantage columns: {sorted(missing)}")
        if require_canonical:
            canonical_missing = (set(CANONICAL_ALIASES) | {"threshold"}) - set(
                sidecar.columns
            )
            _require(
                not canonical_missing,
                f"{split} missing canonical columns: {sorted(canonical_missing)}",
            )

        returns_path = root / split / "meta" / f"returns_{returns_tag}.parquet"
        _require(returns_path.is_file(), f"missing return sidecar: {returns_path}")
        returns_frame = _assert_complete_keys(
            pq.read_table(
                returns_path,
                columns=["episode_index", "frame_index", "return", "reward"],
            ).to_pandas(),
            split=f"{split} returns",
            expected_episodes=expected_episodes,
            expected_rows=expected_rows,
            expected_steps=expected_steps,
        )
        true_returns = returns_frame["return"].to_numpy(dtype=np.float64)
        output_returns = sidecar["return"].to_numpy(dtype=np.float64)
        _require(
            np.allclose(output_returns, true_returns, rtol=0.0, atol=1e-6),
            f"{split} return column does not match tagged return sidecar",
        )

        numeric_columns = [
            "advantage_continuous",
            "return",
            "value_current",
            "value_next",
            "reward_sum",
            "reward_sum_raw",
            "num_valid_rewards",
        ]
        _require(
            np.isfinite(sidecar[numeric_columns].to_numpy(dtype=np.float64)).all(),
            f"{split} advantage output contains NaN/Inf",
        )
        values = sidecar["value_current"].to_numpy(dtype=np.float64)
        next_values = sidecar["value_next"].to_numpy(dtype=np.float64)
        _require(
            np.all((values >= -1.0 - tolerance) & (values <= tolerance)),
            f"{split} value_current escaped [-1, 0]",
        )
        _require(
            np.all((next_values >= -1.0 - tolerance) & (next_values <= tolerance)),
            f"{split} value_next escaped [-1, 0]",
        )

        expected_raw, expected_num_valid = _expected_reward_sums(
            true_returns,
            expected_episodes=expected_episodes,
            expected_steps=expected_steps,
            lookahead_steps=lookahead_steps,
        )
        actual_num_valid = sidecar["num_valid_rewards"].to_numpy(dtype=np.int64)
        _require(
            np.array_equal(actual_num_valid, expected_num_valid),
            f"{split} num_valid_rewards violates the N={lookahead_steps} boundary",
        )
        frame_indices = sidecar["frame_index"].to_numpy(dtype=np.int64)
        next_is_terminal_pad = frame_indices + lookahead_steps >= expected_steps
        _require(
            np.allclose(next_values[next_is_terminal_pad], 0.0, rtol=0.0, atol=1e-7),
            f"{split} bootstraps across an episode boundary",
        )
        actual_raw = sidecar["reward_sum_raw"].to_numpy(dtype=np.float64)
        _require(
            np.allclose(actual_raw, expected_raw, rtol=0.0, atol=1e-5),
            f"{split} reward_sum_raw mismatch",
        )
        expected_normalized = (expected_raw - return_min) / (
            return_max - return_min
        ) - 1.0
        actual_normalized = sidecar["reward_sum"].to_numpy(dtype=np.float64)
        _require(
            np.allclose(
                actual_normalized, expected_normalized, rtol=0.0, atol=tolerance
            ),
            f"{split} normalized reward_sum mismatch",
        )
        expected_advantage = expected_normalized + next_values - values
        continuous = sidecar["advantage_continuous"].to_numpy(dtype=np.float64)
        _require(
            np.allclose(continuous, expected_advantage, rtol=0.0, atol=tolerance),
            f"{split} continuous advantage formula mismatch",
        )

        labels = sidecar["advantage"].to_numpy()
        _require(labels.dtype == np.dtype(bool), f"{split} advantage label is not bool")
        expected_labels = continuous >= threshold
        _require(
            np.array_equal(labels, expected_labels),
            f"{split} labels do not use the unified threshold",
        )
        _require(labels.any() and (~labels).any(), f"{split} lacks both label classes")

        if "dataset_name" in sidecar:
            _require(
                np.all(sidecar["dataset_name"].astype(str).to_numpy() == split),
                f"{split} dataset_name drifted",
            )
        if require_canonical:
            for alias, source in CANONICAL_ALIASES.items():
                _require(
                    np.allclose(
                        sidecar[alias].to_numpy(dtype=np.float64),
                        sidecar[source].to_numpy(dtype=np.float64),
                        rtol=0.0,
                        atol=0.0,
                    ),
                    f"{split} canonical alias {alias} mismatches {source}",
                )
            _require(
                np.allclose(
                    sidecar["threshold"].to_numpy(dtype=np.float64),
                    threshold,
                    rtol=0.0,
                    atol=1e-12,
                ),
                f"{split} threshold column mismatch",
            )

        digest = sha256_file(sidecar_path)
        sidecar_hashes[split] = digest
        continuous_parts.append(continuous)
        positive_count = int(labels.sum())
        split_results[split] = {
            "episodes": expected_episodes,
            "rows": expected_rows,
            "positive_count": positive_count,
            "negative_count": expected_rows - positive_count,
            "positive_rate": positive_count / expected_rows,
            "continuous_min": float(continuous.min()),
            "continuous_max": float(continuous.max()),
            "continuous_mean": float(continuous.mean()),
            "sidecar_sha256": digest,
        }

    combined = np.concatenate(continuous_parts)
    recomputed_threshold = float(
        np.percentile(combined, (1.0 - positive_quantile) * 100.0)
    )
    _require(
        np.isclose(recomputed_threshold, threshold, rtol=0.0, atol=1e-12),
        f"threshold is not global over all splits: {threshold} != {recomputed_threshold}",
    )
    labels = combined >= threshold
    positive_count = int(labels.sum())
    target_positive_count = positive_quantile * len(combined)
    strict_above_count = int((combined > threshold).sum())
    tie_count = int((combined == threshold).sum())
    _require(
        positive_count >= int(np.ceil(target_positive_count)),
        "global positive count is below the requested top fraction",
    )

    manifest = None
    if manifest_path is not None:
        manifest = _validate_manifest(
            manifest_path,
            dataset_root=root,
            tag=advantage_tag,
            sidecar_hashes=sidecar_hashes,
            threshold=threshold,
            lookahead_steps=lookahead_steps,
            positive_quantile=positive_quantile,
            return_min=return_min,
            return_max=return_max,
            preflight_report=preflight_report,
        )

    return {
        "schema": "task9_recap_advantages_validation_v1",
        "overall_valid": True,
        "dataset_root": str(root),
        "advantage_tag": advantage_tag,
        "returns_tag": returns_tag,
        "protocol": {
            "lookahead_steps": lookahead_steps,
            "gamma": 1.0,
            "threshold_scope": "global_across_all_goal9_splits",
            "positive_quantile": positive_quantile,
            "return_range": [return_min, return_max],
            "dataset_type": "rollout",
        },
        "threshold": threshold,
        "totals": {
            "rows": len(combined),
            "positive_count": positive_count,
            "negative_count": len(combined) - positive_count,
            "positive_rate": positive_count / len(combined),
            "target_positive_count": target_positive_count,
            "positive_count_deviation_from_target": (
                positive_count - target_positive_count
            ),
            "strict_above_threshold_count": strict_above_count,
            "threshold_tie_count": tie_count,
        },
        "splits": split_results,
        "preflight_report_sha256": (
            sha256_file(preflight_report) if preflight_report is not None else None
        ),
        "value_checkpoint": (
            preflight.get("value_checkpoint") if preflight is not None else None
        ),
        "manifest_sha256": (
            sha256_file(manifest_path) if manifest is not None else None
        ),
    }


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Atomically write one JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_tensorboard(summary: Mapping[str, Any], log_dir: Path) -> None:
    """Write deterministic scalar summaries for post-run inspection."""
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=str(log_dir))
    totals = summary["totals"]
    writer.add_scalar("advantage/global/threshold", summary["threshold"], 0)
    writer.add_scalar("advantage/global/positive_rate", totals["positive_rate"], 0)
    writer.add_scalar(
        "advantage/global/threshold_tie_count", totals["threshold_tie_count"], 0
    )
    for split, values in summary["splits"].items():
        writer.add_scalar(
            f"advantage/{split}/positive_rate", values["positive_rate"], 0
        )
        writer.add_scalar(
            f"advantage/{split}/continuous_mean", values["continuous_mean"], 0
        )
        writer.add_scalar(
            f"advantage/{split}/continuous_min", values["continuous_min"], 0
        )
        writer.add_scalar(
            f"advantage/{split}/continuous_max", values["continuous_max"], 0
        )
    writer.flush()
    writer.close()


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--advantage-tag", required=True)
    parser.add_argument("--returns-tag", required=True)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--require-canonical", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tensorboard-dir", type=Path)
    return parser


def main() -> int:
    """Validate formal outputs and optionally write reports and metrics."""
    args = build_parser().parse_args()
    try:
        summary = validate_advantages(
            args.dataset_root,
            advantage_tag=args.advantage_tag,
            returns_tag=args.returns_tag,
            require_canonical=args.require_canonical,
            preflight_report=args.preflight_report,
            manifest_path=args.manifest,
        )
    except AdvantageValidationError as exc:
        raise SystemExit(f"advantage validation failed: {exc}") from exc

    if args.output is not None:
        atomic_write_json(args.output, summary)
    if args.tensorboard_dir is not None:
        write_tensorboard(summary, args.tensorboard_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
