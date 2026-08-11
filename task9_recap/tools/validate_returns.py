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
"""Validate Goal-9 rollout return sidecars without decoding images."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SPLIT_SPECS = {
    "value_train": (300, 96_000),
    "value_val": (50, 16_000),
    "holdout": (50, 16_000),
}
EXPECTED_STEPS = 320
FAILURE_REWARD = -320.0
GOAL9_INSTRUCTION = "put the wine bottle on the rack"


class ReturnValidationError(RuntimeError):
    """Raised when a return sidecar violates the frozen Goal-9 protocol."""


@dataclass(frozen=True)
class SplitValidation:
    """Validated statistics for one LeRobot split."""

    split: str
    episodes: int
    rows: int
    successes: int
    failures: int
    return_min: float
    return_max: float
    reward_values: tuple[float, ...]
    sidecar_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "split": self.split,
            "episodes": self.episodes,
            "rows": self.rows,
            "successes": self.successes,
            "failures": self.failures,
            "return_min": self.return_min,
            "return_max": self.return_max,
            "reward_values": list(self.reward_values),
            "sidecar_sha256": self.sidecar_sha256,
        }


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReturnValidationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReturnValidationError(f"expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReturnValidationError(message)


def _read_base_table(split_root: Path) -> pd.DataFrame:
    parquet_files = sorted(split_root.glob("data/chunk-*/episode_*.parquet"))
    _require(bool(parquet_files), f"no episode parquet files under {split_root}")
    tables = [
        pq.read_table(
            path,
            columns=["episode_index", "frame_index", "is_success"],
        )
        for path in parquet_files
    ]
    return pa.concat_tables(tables).to_pandas()


def _assert_keys(
    frame: pd.DataFrame,
    *,
    expected_episodes: int,
    expected_steps: int,
    label: str,
) -> pd.DataFrame:
    required = {"episode_index", "frame_index"}
    missing = required - set(frame.columns)
    _require(not missing, f"{label} missing columns: {sorted(missing)}")
    _require(not frame[list(required)].isna().any().any(), f"{label} has null keys")
    ordered = frame.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    _require(
        not ordered.duplicated(["episode_index", "frame_index"]).any(),
        f"{label} has duplicate episode/frame keys",
    )
    expected_episode = np.repeat(
        np.arange(expected_episodes, dtype=np.int64), expected_steps
    )
    expected_frame = np.tile(
        np.arange(expected_steps, dtype=np.int64), expected_episodes
    )
    actual_episode = ordered["episode_index"].to_numpy(dtype=np.int64)
    actual_frame = ordered["frame_index"].to_numpy(dtype=np.int64)
    _require(
        np.array_equal(actual_episode, expected_episode),
        f"{label} episode indices are not contiguous and complete",
    )
    _require(
        np.array_equal(actual_frame, expected_frame),
        f"{label} frame indices are not 0..{expected_steps - 1} per episode",
    )
    return ordered


def _validate_stats(
    split_root: Path,
    returns: np.ndarray,
    rewards: np.ndarray,
) -> None:
    stats = _load_json(split_root / "meta" / "stats.json")
    for name, values in (("return", returns), ("reward", rewards)):
        entry = stats.get(name)
        _require(isinstance(entry, dict), f"stats.json missing {name}")
        for key, expected in (("min", values.min()), ("max", values.max())):
            actual = entry.get(key)
            _require(
                isinstance(actual, (int, float))
                and np.isclose(float(actual), float(expected), rtol=0.0, atol=1e-6),
                f"stats.json {name}.{key} mismatch: {actual} != {expected}",
            )

    info = _load_json(split_root / "meta" / "info.json")
    features = info.get("features")
    _require(isinstance(features, dict), "info.json has no features object")
    for name, dtype in (
        ("return", "float32"),
        ("reward", "float32"),
        ("prompt", "string"),
    ):
        entry = features.get(name)
        _require(isinstance(entry, dict), f"info.json missing feature {name}")
        _require(entry.get("dtype") == dtype, f"info.json {name}.dtype mismatch")


def validate_split(
    split_root: Path,
    *,
    split: str,
    tag: str,
    expected_episodes: int,
    expected_rows: int,
    expected_successes: int,
    expected_steps: int = EXPECTED_STEPS,
    failure_reward: float = FAILURE_REWARD,
    instruction: str = GOAL9_INSTRUCTION,
) -> SplitValidation:
    """Validate one split's base keys, rewards, returns, and metadata."""
    base = _assert_keys(
        _read_base_table(split_root),
        expected_episodes=expected_episodes,
        expected_steps=expected_steps,
        label=f"{split} base parquet",
    )
    _require(len(base) == expected_rows, f"{split} base row count mismatch")
    success_values = base["is_success"].to_numpy()
    _require(success_values.dtype == np.dtype(bool), f"{split} is_success is not bool")

    sidecar_path = split_root / "meta" / f"returns_{tag}.parquet"
    _require(sidecar_path.is_file(), f"return sidecar is missing: {sidecar_path}")
    sidecar = _assert_keys(
        pq.read_table(sidecar_path).to_pandas(),
        expected_episodes=expected_episodes,
        expected_steps=expected_steps,
        label=f"{split} return sidecar",
    )
    _require(len(sidecar) == expected_rows, f"{split} sidecar row count mismatch")
    for column in ("return", "reward", "prompt"):
        _require(column in sidecar, f"{split} sidecar missing {column}")

    returns = sidecar["return"].to_numpy(dtype=np.float32)
    rewards = sidecar["reward"].to_numpy(dtype=np.float32)
    _require(np.isfinite(returns).all(), f"{split} return contains NaN/Inf")
    _require(np.isfinite(rewards).all(), f"{split} reward contains NaN/Inf")
    prompts = sidecar["prompt"].astype(str).to_numpy()
    _require(np.all(prompts == instruction), f"{split} prompt drift detected")

    successes = 0
    for episode_index in range(expected_episodes):
        start = episode_index * expected_steps
        end = start + expected_steps
        episode_success = success_values[start:end]
        _require(
            np.all(episode_success == episode_success[0]),
            f"{split} episode {episode_index} is_success is not episode-constant",
        )
        is_success = bool(episode_success[0])
        successes += int(is_success)
        expected_rewards = np.full(expected_steps, -1.0, dtype=np.float32)
        expected_rewards[-1] = 0.0 if is_success else failure_reward
        expected_returns = np.cumsum(expected_rewards[::-1], dtype=np.float64)[
            ::-1
        ].astype(np.float32)
        _require(
            np.array_equal(rewards[start:end], expected_rewards),
            f"{split} episode {episode_index} reward protocol mismatch",
        )
        _require(
            np.array_equal(returns[start:end], expected_returns),
            f"{split} episode {episode_index} return recursion mismatch",
        )

    _require(
        successes == expected_successes,
        f"{split} stable-success count mismatch: {successes} != {expected_successes}",
    )
    _validate_stats(split_root, returns, rewards)
    reward_values = tuple(float(value) for value in np.unique(rewards))
    return SplitValidation(
        split=split,
        episodes=expected_episodes,
        rows=expected_rows,
        successes=successes,
        failures=expected_episodes - successes,
        return_min=float(returns.min()),
        return_max=float(returns.max()),
        reward_values=reward_values,
        sidecar_sha256=_sha256(sidecar_path),
    )


def validate_dataset_root(dataset_root: Path, tag: str) -> dict[str, Any]:
    """Validate all formal Goal-9 splits and return a summary."""
    dataset_root = dataset_root.resolve()
    manifest_path = dataset_root / "conversion_manifest.json"
    manifest = _load_json(manifest_path)
    _require(manifest.get("tag") == tag, "conversion manifest tag mismatch")
    _require(
        manifest.get("totals") == {"episodes": 400, "frames": 128_000},
        "conversion totals mismatch",
    )
    manifest_splits = manifest.get("splits")
    _require(isinstance(manifest_splits, dict), "conversion manifest has no splits")

    validations: list[SplitValidation] = []
    for split, (expected_episodes, expected_rows) in SPLIT_SPECS.items():
        split_manifest = manifest_splits.get(split)
        _require(isinstance(split_manifest, dict), f"manifest missing split {split}")
        _require(
            split_manifest.get("episodes") == expected_episodes,
            f"{split} manifest episode mismatch",
        )
        _require(
            split_manifest.get("frames") == expected_rows,
            f"{split} manifest frame mismatch",
        )
        expected_successes = split_manifest.get("stable_success_count")
        _require(
            isinstance(expected_successes, int), f"{split} stable count is not int"
        )
        validations.append(
            validate_split(
                dataset_root / split,
                split=split,
                tag=tag,
                expected_episodes=expected_episodes,
                expected_rows=expected_rows,
                expected_successes=expected_successes,
            )
        )

    total_successes = sum(item.successes for item in validations)
    total_rows = sum(item.rows for item in validations)
    _require(
        total_successes == 268, f"global stable-success mismatch: {total_successes}"
    )
    _require(total_rows == 128_000, f"global sidecar rows mismatch: {total_rows}")
    global_return_min = min(item.return_min for item in validations)
    global_return_max = max(item.return_max for item in validations)
    _require(
        global_return_min == -639.0, f"global return min mismatch: {global_return_min}"
    )
    _require(
        global_return_max == 0.0, f"global return max mismatch: {global_return_max}"
    )
    reward_values = sorted(
        {value for item in validations for value in item.reward_values}
    )
    _require(
        reward_values == [-320.0, -1.0, 0.0],
        f"global reward values mismatch: {reward_values}",
    )
    return {
        "schema": "task9_recap_returns_validation_v1",
        "overall_valid": True,
        "dataset_root": str(dataset_root),
        "tag": tag,
        "conversion_manifest_sha256": _sha256(manifest_path),
        "protocol": {
            "dataset_type": "rollout",
            "gamma": 1.0,
            "failure_reward": FAILURE_REWARD,
            "expected_steps": EXPECTED_STEPS,
            "global_return_range": [global_return_min, global_return_max],
        },
        "totals": {
            "episodes": 400,
            "rows": total_rows,
            "successes": total_successes,
            "failures": 400 - total_successes,
        },
        "splits": {item.split: item.to_dict() for item in validations},
    }


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--tag", default="goal9_sft_r1")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = validate_dataset_root(args.dataset_root, args.tag)
        if args.output is not None:
            _atomic_write_json(args.output, summary)
    except ReturnValidationError as exc:
        print(f"ERROR: {exc}")
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
