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
"""Fail-closed gates for formal Goal-9 advantage-conditioned CFG training.

The worker only consumes a boolean ``advantage`` lookup.  This preflight is
deliberately stricter: it proves that every one of the 400 x 320 source rows is
present exactly once, that the labels came from the frozen N=50 protocol, and
that all splits share one threshold.  After training it inventories every
epoch checkpoint without reading metrics; selection is delegated to the frozen
screen20 protocol, so policy-training holdout cannot choose a checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

TAG = "goal9_sft_r1"
CONVERTER_SCHEMA = "task9_recap_raw_to_lerobot_v1"
ADVANTAGE_MANIFEST_SCHEMA = "task9_recap_advantages_manifest_v1"
ADVANTAGE_PREFLIGHT_SCHEMA = "task9_recap_advantage_preflight_v1"
ADVANTAGE_VALIDATION_SCHEMA = "task9_recap_advantages_validation_v1"
INVENTORY_SCHEMA = "task9_recap_cfg_checkpoint_inventory_v1"
TOP2_SELECTION_SCHEMA = "task9_recap_cfg_screen20_top2_v1"
PREFLIGHT_SCHEMA = "task9_recap_cfg_preflight_v1"
GOAL9_TASK = "libero_goal:9"
GOAL9_INSTRUCTION = "put the wine bottle on the rack"
OFFICIAL_SFT_SHA256 = "4616e4c1966a5fb063b442ea5d69857f45e873222d839b794634d87d252ab9e7"
NORM_ASSET_ID = "physical-intelligence/libero"
EXPECTED_CHECKPOINT_RELATIVE = Path("checkpoints/RLinf-Pi05-LIBERO-SFT")
EXPECTED_DATASET_RELATIVE = Path("task9_recap/data/goal9_sft_r1")
EXPECTED_TRAIN_CONFIG_RELATIVE = Path("task9_recap/configs/train/goal9_cfg_ft_r1.yaml")


class CfgPreflightError(RuntimeError):
    """Raised when a formal CFG input or selection invariant is violated."""


@dataclass(frozen=True)
class SplitSpec:
    """Expected cardinality for one formal Goal-9 split."""

    name: str
    episodes: int


@dataclass(frozen=True)
class Protocol:
    """Frozen protocol constants used for cardinality and update accounting."""

    steps_per_episode: int = 320
    stable_window: int = 25
    advantage_lookahead: int = 50
    action_dim: int = 7
    action_horizon: int = 10
    global_batch_size: int = 64
    epochs: int = 5

    @property
    def filtered_rows_per_episode(self) -> int:
        """Return valid action-window anchors per complete episode."""
        return self.steps_per_episode - self.action_horizon + 1


FORMAL_SPLITS = (
    SplitSpec("value_train", 300),
    SplitSpec("value_val", 50),
    SplitSpec("holdout", 50),
)
FORMAL_PROTOCOL = Protocol()

CHECKPOINT_STEPS = (1943, 3886, 5829, 7772, 9715)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CfgPreflightError(message)


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CfgPreflightError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CfgPreflightError(f"cannot read YAML {path}: {exc}") from exc
    _require(isinstance(value, dict), f"YAML root must be a mapping: {path}")
    return value


def _nested(value: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = value
    for part in dotted_path.split("."):
        _require(
            isinstance(current, Mapping) and part in current,
            f"missing required config field: {dotted_path}",
        )
        current = current[part]
    return current


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of one regular file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: Path, *, hash_contents: bool = True) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    _require(resolved.is_file(), f"expected a regular file: {resolved}")
    stat = resolved.stat()
    identity: dict[str, Any] = {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if hash_contents:
        identity["sha256"] = sha256_file(resolved)
    return identity


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = path.expanduser()
    _require(
        not path.exists() and not path.is_symlink(),
        f"refusing to overwrite output: {path}",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _expected_update_counts(
    splits: Sequence[SplitSpec], protocol: Protocol
) -> dict[str, int]:
    source_rows = sum(split.episodes for split in splits) * protocol.steps_per_episode
    filtered_rows = (
        sum(split.episodes for split in splits) * protocol.filtered_rows_per_episode
    )
    steps_per_epoch = filtered_rows // protocol.global_batch_size
    return {
        "source_rows": source_rows,
        "filtered_rows": filtered_rows,
        "dropped_tail_rows": source_rows - filtered_rows,
        "steps_per_epoch": steps_per_epoch,
        "epochs": protocol.epochs,
        "total_updates": steps_per_epoch * protocol.epochs,
    }


def _validate_training_config(
    config_path: Path,
    *,
    protocol: Protocol,
    expected_counts: Mapping[str, int],
) -> dict[str, Any]:
    config = _read_yaml(config_path)
    expected = {
        "runner.max_epochs": protocol.epochs,
        "runner.max_steps": expected_counts["total_updates"],
        "runner.val_check_interval": -1,
        "runner.save_interval": expected_counts["steps_per_epoch"],
        "actor.global_batch_size": protocol.global_batch_size,
        "actor.model.model_type": "cfg_model",
        "actor.model.model_path": "${oc.env:TASK9_RECAP_SFT_PATH}",
        "actor.model.num_action_chunks": protocol.action_horizon,
        "actor.model.openpi.norm_stats_path": "${oc.env:TASK9_RECAP_SFT_PATH}",
        "actor.model.openpi.unconditional_prob": 0.3,
        "actor.model.openpi.positive_only_conditional": False,
        "actor.model.openpi.guidance_type": "positive",
        "actor.model.openpi.cfgrl_guidance_scale": 1.0,
        "data.advantage_tag": TAG,
        "data.drop_incomplete_action_chunks": True,
        "data.balance_dataset_weights": True,
        "actor.optim.total_training_steps": expected_counts["total_updates"],
    }
    for key, wanted in expected.items():
        actual = _nested(config, key)
        _require(actual == wanted, f"{key}: expected {wanted!r}, got {actual!r}")

    data = _nested(config, "data.train_data_paths")
    _require(isinstance(data, list), "data.train_data_paths must be a list")
    expected_paths = [
        f"${{oc.env:TASK9_RECAP_DATA_ROOT}}/{split.name}" for split in FORMAL_SPLITS
    ]
    actual_paths: list[str] = []
    for entry in data:
        _require(
            isinstance(entry, dict), "each train_data_paths entry must be a mapping"
        )
        _require(entry.get("type") == "rollout", "all policy datasets must be rollout")
        _require(entry.get("weight") == 1.0, "all policy dataset weights must be 1.0")
        actual_paths.append(str(entry.get("dataset_path")))
    _require(
        actual_paths == expected_paths, "training split paths/order are not frozen"
    )
    _require(
        "val_data_paths" not in config.get("data", {}),
        "policy config must not define val_data_paths",
    )
    return {
        "path": str(config_path.resolve(strict=True)),
        "sha256": sha256_file(config_path),
        "worker_entry": "examples/recap/cfg/train_cfg.py:FSDPCfgWorker",
    }


def _validate_base_checkpoint(
    repo_root: Path,
    checkpoint: Path,
    manifest_checkpoint: Mapping[str, Any],
) -> dict[str, Any]:
    expected = (repo_root / EXPECTED_CHECKPOINT_RELATIVE).resolve(strict=True)
    resolved = checkpoint.expanduser().resolve(strict=True)
    _require(resolved == expected, f"checkpoint must be the frozen SFT: {expected}")

    model_file = (resolved / "model.safetensors").resolve(strict=True)
    norm_stats = (resolved / NORM_ASSET_ID / "norm_stats.json").resolve(strict=True)
    _require(model_file.is_file(), f"missing SFT weights: {model_file}")
    _require(norm_stats.is_file(), f"missing SFT norm stats: {norm_stats}")

    norm_payload = _read_json(norm_stats)
    stats = norm_payload.get("norm_stats")
    _require(isinstance(stats, dict), "norm_stats.json has no norm_stats object")
    for key in ("state", "actions"):
        _require(key in stats, f"norm_stats.json is missing {key!r}")

    expected_sha = manifest_checkpoint.get("sha256")
    _require(expected_sha == OFFICIAL_SFT_SHA256, "manifest has the wrong SFT SHA256")
    _require(
        manifest_checkpoint.get("official_sft_sha256_locked") is True,
        "formal conversion did not lock the official SFT SHA256",
    )
    _require(
        manifest_checkpoint.get("full_file_sha256_verified") is True,
        "formal conversion did not fully hash the SFT checkpoint",
    )
    _require(
        "full_file_sha256" in str(manifest_checkpoint.get("verification_mode")),
        "conversion verification_mode lacks full_file_sha256",
    )
    manifest_model = Path(str(manifest_checkpoint.get("model_file"))).resolve()
    _require(manifest_model == model_file, "conversion used a different model file")
    stat = model_file.stat()
    _require(
        manifest_checkpoint.get("size_bytes") == stat.st_size,
        "SFT size changed after conversion",
    )
    _require(
        manifest_checkpoint.get("mtime_epoch_s") == int(stat.st_mtime),
        "SFT mtime changed after conversion",
    )

    cache = Path(str(manifest_checkpoint.get("identity_cache"))).resolve(strict=True)
    _require(cache.is_file(), f"checkpoint identity cache is missing: {cache}")
    cache_sha = cache.read_text(encoding="utf-8").strip().split()[0]
    _require(cache_sha == OFFICIAL_SFT_SHA256, "checkpoint identity cache disagrees")

    actual_sha = sha256_file(model_file)
    _require(actual_sha == OFFICIAL_SFT_SHA256, "current SFT full-file SHA256 changed")
    return {
        "checkpoint_dir": str(resolved),
        "model_file": _file_identity(model_file, hash_contents=False),
        "sha256": actual_sha,
        "norm_stats": _file_identity(norm_stats),
        "norm_stats_asset_id": NORM_ASSET_ID,
    }


def validate_baseline_checkpoint(
    *, repo_root: Path, checkpoint: Path
) -> dict[str, Any]:
    """Verify the official SFT weights and normalization assets for evaluation."""
    repo = repo_root.expanduser().resolve(strict=True)
    expected = (repo / EXPECTED_CHECKPOINT_RELATIVE).resolve(strict=True)
    resolved = checkpoint.expanduser().resolve(strict=True)
    _require(resolved == expected, f"baseline checkpoint must be {expected}")
    weights = (resolved / "model.safetensors").resolve(strict=True)
    norm_stats = (resolved / NORM_ASSET_ID / "norm_stats.json").resolve(strict=True)
    _require(weights.is_file(), f"missing baseline weights: {weights}")
    _require(norm_stats.is_file(), f"missing baseline norm stats: {norm_stats}")
    payload = _read_json(norm_stats)
    stats = payload.get("norm_stats")
    _require(isinstance(stats, dict), "norm_stats.json has no norm_stats object")
    for key in ("state", "actions"):
        _require(key in stats, f"norm_stats.json is missing {key!r}")
    actual_sha = sha256_file(weights)
    _require(actual_sha == OFFICIAL_SFT_SHA256, "baseline full-file SHA256 changed")
    return {
        "schema": PREFLIGHT_SCHEMA,
        "status": "passed",
        "policy": "sft_baseline_assets",
        "checkpoint_dir": str(resolved),
        "weights": _file_identity(weights, hash_contents=False),
        "sha256": actual_sha,
        "norm_stats": _file_identity(norm_stats),
        "norm_stats_asset_id": NORM_ASSET_ID,
    }


def _validate_conversion_manifest(
    dataset_root: Path,
    *,
    splits: Sequence[SplitSpec],
    protocol: Protocol,
) -> Mapping[str, Any]:
    manifest_path = dataset_root / "conversion_manifest.json"
    manifest = _read_json(manifest_path)
    _require(manifest.get("schema") == CONVERTER_SCHEMA, "wrong converter schema")
    _require(manifest.get("tag") == TAG, "wrong dataset tag")
    _require(
        Path(str(manifest.get("output_root"))).resolve() == dataset_root,
        "conversion output_root does not match this dataset",
    )
    expected_episodes = sum(split.episodes for split in splits)
    totals = manifest.get("totals")
    _require(isinstance(totals, dict), "conversion manifest has no totals")
    _require(totals.get("episodes") == expected_episodes, "wrong total episodes")
    _require(
        totals.get("frames") == expected_episodes * protocol.steps_per_episode,
        "wrong total frames",
    )
    frozen_protocol = manifest.get("protocol")
    _require(isinstance(frozen_protocol, dict), "conversion manifest has no protocol")
    expected_protocol = {
        "task": GOAL9_TASK,
        "instruction": GOAL9_INSTRUCTION,
        "low_level_steps_per_episode": protocol.steps_per_episode,
        "stable_window_low_level_steps": protocol.stable_window,
        "action_dim": protocol.action_dim,
        "training_success_label": "strict trailing stable_success",
    }
    for key, expected in expected_protocol.items():
        _require(
            frozen_protocol.get(key) == expected,
            f"conversion protocol.{key} is not frozen",
        )

    manifest_splits = manifest.get("splits")
    _require(isinstance(manifest_splits, dict), "conversion manifest has no splits")
    expected_split_names = {split.name for split in splits}
    _require(
        set(manifest_splits) == expected_split_names, "conversion split set drifted"
    )
    for split in splits:
        value = manifest_splits.get(split.name)
        _require(isinstance(value, dict), f"missing manifest split {split.name}")
        _require(
            value.get("episodes") == split.episodes, f"wrong {split.name} episodes"
        )
        _require(
            value.get("frames") == split.episodes * protocol.steps_per_episode,
            f"wrong {split.name} frames",
        )
        reader = value.get("reader_verification")
        _require(isinstance(reader, dict), f"missing {split.name} reader verification")
        _require(
            reader.get("reader_reload_verified") is True,
            f"{split.name} was not reloaded through the LeRobot reader",
        )
    return manifest


def _validate_sidecar(
    dataset_root: Path,
    split: SplitSpec,
    *,
    protocol: Protocol,
) -> dict[str, Any]:
    split_root = dataset_root / split.name
    meta = split_root / "meta"
    _require(meta.is_dir(), f"missing split metadata: {meta}")
    _require(not meta.is_symlink(), f"refusing symlink metadata directory: {meta}")

    info = _read_json(meta / "info.json")
    _require(
        info.get("total_episodes") == split.episodes,
        f"wrong {split.name} info episodes",
    )
    expected_rows = split.episodes * protocol.steps_per_episode
    _require(
        info.get("total_frames") == expected_rows, f"wrong {split.name} info frames"
    )

    provenance = meta / "rollout_episodes.jsonl"
    try:
        provenance_lines = [
            line for line in provenance.read_text(encoding="utf-8").splitlines() if line
        ]
    except OSError as exc:
        raise CfgPreflightError(f"cannot read provenance {provenance}: {exc}") from exc
    _require(
        len(provenance_lines) == split.episodes,
        f"{split.name} provenance episode count is incomplete",
    )
    for line_number, line in enumerate(provenance_lines, start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CfgPreflightError(
                f"invalid {split.name} provenance line {line_number}: {exc}"
            ) from exc
        _require(isinstance(value, dict), "provenance rows must be objects")

    sidecar = meta / f"advantages_{TAG}.parquet"
    _require(sidecar.is_file(), f"missing advantage sidecar: {sidecar}")
    required_columns = {
        "episode_index",
        "frame_index",
        "advantage_continuous",
        "advantage",
        "return",
        "value_current",
        "value_next",
        "reward_sum",
        "reward_sum_raw",
        "num_valid_rewards",
        "dataset_name",
    }
    try:
        frame = pd.read_parquet(sidecar)
    except Exception as exc:  # pandas/engine errors have no stable common base.
        raise CfgPreflightError(
            f"cannot read advantage sidecar {sidecar}: {exc}"
        ) from exc
    missing = required_columns.difference(frame.columns)
    _require(not missing, f"{split.name} sidecar missing columns: {sorted(missing)}")
    _require(
        len(frame) == expected_rows, f"{split.name} sidecar row count is incomplete"
    )
    _require(
        not frame[list(required_columns)].isnull().any().any(),
        f"{split.name} sidecar contains nulls",
    )

    sorted_frame = frame.sort_values(["episode_index", "frame_index"], kind="stable")
    expected_episode = np.repeat(np.arange(split.episodes), protocol.steps_per_episode)
    expected_frame = np.tile(np.arange(protocol.steps_per_episode), split.episodes)
    actual_episode = sorted_frame["episode_index"].to_numpy(dtype=np.int64)
    actual_frame = sorted_frame["frame_index"].to_numpy(dtype=np.int64)
    _require(
        np.array_equal(actual_episode, expected_episode)
        and np.array_equal(actual_frame, expected_frame),
        f"{split.name} advantage keys are not the exact contiguous episode/frame grid",
    )
    _require(
        not frame.duplicated(["episode_index", "frame_index"]).any(),
        f"{split.name} sidecar contains duplicate keys",
    )

    numeric_columns = (
        "advantage_continuous",
        "return",
        "value_current",
        "value_next",
        "reward_sum",
        "reward_sum_raw",
    )
    for column in numeric_columns:
        values = frame[column].to_numpy(dtype=np.float64)
        _require(np.isfinite(values).all(), f"{split.name}.{column} contains NaN/Inf")
    _require(
        pd.api.types.is_bool_dtype(frame["advantage"].dtype),
        f"{split.name}.advantage must be boolean",
    )
    expected_valid_rewards = np.minimum(
        protocol.advantage_lookahead,
        protocol.steps_per_episode - frame["frame_index"].to_numpy(dtype=np.int64),
    )
    actual_valid_rewards = frame["num_valid_rewards"].to_numpy(dtype=np.int64)
    _require(
        np.array_equal(actual_valid_rewards, expected_valid_rewards),
        f"{split.name} num_valid_rewards does not prove frozen N=50 lookahead",
    )
    dataset_names = set(frame["dataset_name"].astype(str).unique().tolist())
    _require(
        dataset_names == {split.name},
        f"{split.name} sidecar dataset_name mismatch: {sorted(dataset_names)}",
    )

    mixture = _read_yaml(split_root / "mixture_config.yaml")
    tags = mixture.get("tags")
    _require(isinstance(tags, dict), f"{split.name} mixture config has no tags")
    tag_config = tags.get(TAG)
    _require(isinstance(tag_config, dict), f"{split.name} mixture config lacks {TAG}")
    threshold = tag_config.get("unified_threshold")
    quantile = tag_config.get("positive_quantile")
    _require(
        isinstance(threshold, (int, float)) and math.isfinite(float(threshold)),
        f"{split.name} unified threshold is invalid",
    )
    _require(quantile == 0.3, f"{split.name} positive quantile must be 0.3")
    continuous = frame["advantage_continuous"].to_numpy(dtype=np.float64)
    labels = frame["advantage"].to_numpy(dtype=bool)
    _require(
        np.array_equal(labels, continuous >= float(threshold)),
        f"{split.name} boolean labels disagree with the unified threshold",
    )
    _require(labels.any() and (~labels).any(), f"{split.name} needs both label classes")
    return {
        "split": split.name,
        "episodes": split.episodes,
        "source_rows": expected_rows,
        "filtered_rows": split.episodes * protocol.filtered_rows_per_episode,
        "positive_rows": int(labels.sum()),
        "negative_rows": int((~labels).sum()),
        "unified_threshold": float(threshold),
        "sidecar": _file_identity(sidecar),
        "mixture_config": _file_identity(split_root / "mixture_config.yaml"),
    }


def _validate_advantage_manifest(
    dataset_root: Path,
    *,
    sidecars: Sequence[Mapping[str, Any]],
    protocol: Protocol,
) -> dict[str, Any]:
    """Validate the manifest-last commit marker and all referenced provenance."""
    manifest_path = dataset_root / f"advantages_{TAG}_manifest.json"
    _require(
        manifest_path.is_file() and not manifest_path.is_symlink(),
        f"formal advantage commit marker is missing or unsafe: {manifest_path}",
    )
    manifest = _read_json(manifest_path)
    _require(
        manifest.get("schema") == ADVANTAGE_MANIFEST_SCHEMA,
        "wrong advantage commit-marker schema",
    )
    _require(manifest.get("tag") == TAG, "wrong advantage commit-marker tag")
    _require(
        isinstance(manifest.get("run_id"), str) and bool(manifest["run_id"]),
        "advantage commit marker has no run_id",
    )
    _require(
        Path(str(manifest.get("dataset_root"))).resolve() == dataset_root,
        "advantage commit-marker dataset_root mismatch",
    )

    manifest_protocol = manifest.get("protocol")
    _require(
        isinstance(manifest_protocol, Mapping),
        "advantage commit-marker protocol is missing",
    )
    expected_protocol = {
        "lookahead_steps": protocol.advantage_lookahead,
        "gamma": 1.0,
        "threshold_scope": "global_across_all_goal9_splits",
        "positive_quantile": 0.3,
        "return_range": [-639.0, 0.0],
        "dataset_type": "rollout",
    }
    _require(
        dict(manifest_protocol) == expected_protocol,
        "advantage commit-marker protocol is not the frozen Goal-9 protocol",
    )

    threshold = manifest.get("threshold")
    _require(
        isinstance(threshold, (int, float))
        and not isinstance(threshold, bool)
        and math.isfinite(float(threshold)),
        "advantage commit-marker threshold is invalid",
    )
    for sidecar in sidecars:
        _require(
            math.isclose(
                float(sidecar["unified_threshold"]),
                float(threshold),
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            "advantage commit-marker threshold differs from a split threshold",
        )

    current_by_split = {str(item["split"]): item for item in sidecars}
    _require(
        set(current_by_split) == {"value_train", "value_val", "holdout"},
        "formal advantage commit marker requires all three Goal-9 splits",
    )
    outputs = manifest.get("outputs")
    _require(
        isinstance(outputs, Mapping) and set(outputs) == set(current_by_split),
        "advantage commit-marker output split set drifted",
    )

    total_rows = 0
    total_positive = 0
    total_negative = 0
    for split, current in current_by_split.items():
        entry = outputs.get(split)
        _require(isinstance(entry, Mapping), f"manifest output is invalid: {split}")
        rows = int(current["source_rows"])
        positive = int(current["positive_rows"])
        negative = int(current["negative_rows"])
        _require(entry.get("rows") == rows, f"manifest row count mismatch: {split}")
        _require(
            entry.get("positive_count") == positive,
            f"manifest positive count mismatch: {split}",
        )
        positive_rate = entry.get("positive_rate")
        _require(
            isinstance(positive_rate, (int, float))
            and not isinstance(positive_rate, bool)
            and math.isclose(
                float(positive_rate),
                positive / rows,
                rel_tol=0.0,
                abs_tol=1e-15,
            ),
            f"manifest positive rate mismatch: {split}",
        )

        for name, path_field, digest_field in (
            ("sidecar", "sidecar", "sidecar_sha256"),
            ("mixture config", "mixture_config", "mixture_config_sha256"),
        ):
            current_identity = current[path_field]
            current_path = Path(str(current_identity["path"]))
            manifest_path_value = entry.get(path_field)
            _require(
                isinstance(manifest_path_value, str)
                and Path(manifest_path_value).resolve() == current_path,
                f"manifest {name} path mismatch: {split}",
            )
            _require(
                entry.get(digest_field) == current_identity["sha256"],
                f"manifest {name} SHA256 mismatch: {split}",
            )

        total_rows += rows
        total_positive += positive
        total_negative += negative

    totals = manifest.get("totals")
    _require(isinstance(totals, Mapping), "advantage commit marker has no totals")
    expected_totals = {
        "rows": total_rows,
        "positive_count": total_positive,
        "negative_count": total_negative,
    }
    for key, expected in expected_totals.items():
        _require(totals.get(key) == expected, f"manifest totals.{key} mismatch")
    total_positive_rate = totals.get("positive_rate")
    _require(
        isinstance(total_positive_rate, (int, float))
        and not isinstance(total_positive_rate, bool)
        and math.isclose(
            float(total_positive_rate),
            total_positive / total_rows,
            rel_tol=0.0,
            abs_tol=1e-15,
        ),
        "manifest totals.positive_rate mismatch",
    )

    report_specs = (
        (
            "preflight report",
            "preflight_report",
            "preflight_report_sha256",
            ADVANTAGE_PREFLIGHT_SCHEMA,
        ),
        (
            "stage validation",
            "stage_validation",
            "stage_validation_sha256",
            ADVANTAGE_VALIDATION_SCHEMA,
        ),
    )
    reports: dict[str, tuple[dict[str, Any], Mapping[str, Any]]] = {}
    for label, path_field, digest_field, schema in report_specs:
        path_value = manifest.get(path_field)
        _require(isinstance(path_value, str), f"manifest {label} path is invalid")
        report_path = Path(path_value)
        _require(
            report_path.is_file() and not report_path.is_symlink(),
            f"manifest {label} is missing or unsafe: {report_path}",
        )
        identity = _file_identity(report_path)
        _require(
            manifest.get(digest_field) == identity["sha256"],
            f"manifest {label} SHA256 mismatch",
        )
        payload = _read_json(report_path)
        _require(payload.get("schema") == schema, f"wrong {label} schema")
        _require(payload.get("overall_valid") is True, f"{label} did not pass")
        _require(
            Path(str(payload.get("dataset_root"))).resolve() == dataset_root,
            f"{label} dataset_root mismatch",
        )
        reports[path_field] = (identity, payload)

    preflight_identity, preflight = reports["preflight_report"]
    validation_identity, validation = reports["stage_validation"]
    _require(preflight.get("returns_tag") == TAG, "preflight returns tag mismatch")
    _require(preflight.get("final_tag") == TAG, "preflight final tag mismatch")
    stage_tag = preflight.get("stage_tag")
    _require(
        isinstance(stage_tag, str) and bool(stage_tag),
        "preflight stage tag is invalid",
    )
    preflight_protocol = preflight.get("protocol")
    _require(isinstance(preflight_protocol, Mapping), "preflight protocol is missing")
    for key in (
        "locked_threshold_scope",
        "positive_quantile",
        "lookahead_steps",
        "dataset_type",
    ):
        expected_key = "threshold_scope" if key == "locked_threshold_scope" else key
        _require(
            preflight_protocol.get(key) == expected_protocol[expected_key],
            f"preflight protocol.{key} mismatch",
        )

    _require(
        validation.get("advantage_tag") == stage_tag,
        "stage validation tag does not match preflight",
    )
    _require(validation.get("returns_tag") == TAG, "validation returns tag mismatch")
    _require(
        validation.get("protocol") == manifest_protocol,
        "stage-validation protocol differs from the commit marker",
    )
    validation_threshold = validation.get("threshold")
    _require(
        isinstance(validation_threshold, (int, float))
        and not isinstance(validation_threshold, bool)
        and math.isclose(
            float(validation_threshold),
            float(threshold),
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "stage-validation threshold differs from the commit marker",
    )
    _require(
        validation.get("preflight_report_sha256") == preflight_identity["sha256"],
        "stage validation used a different preflight report",
    )
    _require(
        validation.get("manifest_sha256") is None,
        "stage-validation report unexpectedly references a published manifest",
    )

    validation_totals = validation.get("totals")
    validation_splits = validation.get("splits")
    _require(isinstance(validation_totals, Mapping), "validation totals are missing")
    _require(
        isinstance(validation_splits, Mapping)
        and set(validation_splits) == set(current_by_split),
        "validation split set drifted",
    )
    for key in ("rows", "positive_count", "negative_count"):
        _require(
            validation_totals.get(key) == totals.get(key),
            f"stage-validation totals.{key} mismatch",
        )
    _require(
        validation_totals.get("positive_rate") == totals.get("positive_rate"),
        "stage-validation totals.positive_rate mismatch",
    )
    for split, current in current_by_split.items():
        stage_split = validation_splits.get(split)
        _require(isinstance(stage_split, Mapping), f"invalid validation split: {split}")
        _require(
            stage_split.get("rows") == current["source_rows"],
            f"stage-validation row count mismatch: {split}",
        )
        _require(
            stage_split.get("positive_count") == current["positive_rows"],
            f"stage-validation positive count mismatch: {split}",
        )
        _require(
            stage_split.get("negative_count") == current["negative_rows"],
            f"stage-validation negative count mismatch: {split}",
        )
        _require(
            stage_split.get("positive_rate") == outputs[split].get("positive_rate"),
            f"stage-validation positive rate mismatch: {split}",
        )

    value_checkpoint = manifest.get("value_checkpoint")
    _require(
        isinstance(value_checkpoint, Mapping),
        "advantage commit marker has no ValueNet checkpoint identity",
    )
    _require(
        value_checkpoint == preflight.get("value_checkpoint")
        and value_checkpoint == validation.get("value_checkpoint"),
        "ValueNet checkpoint provenance differs across reports",
    )
    try:
        from task9_recap.tools.preflight_advantages import (
            AdvantagePreflightError,
            verify_checkpoint_identity,
        )

        verify_checkpoint_identity(value_checkpoint)
    except (AdvantagePreflightError, FileNotFoundError, OSError, ValueError) as exc:
        raise CfgPreflightError(
            f"ValueNet checkpoint provenance failed: {exc}"
        ) from exc

    for field in ("assets", "source_files"):
        _require(
            manifest.get(field) == preflight.get(field),
            f"advantage {field} provenance differs from preflight",
        )

    return {
        "schema": ADVANTAGE_MANIFEST_SCHEMA,
        "status": "passed",
        "threshold": float(threshold),
        "manifest": _file_identity(manifest_path),
        "preflight_report": preflight_identity,
        "stage_validation": validation_identity,
        "value_checkpoint_aggregate_sha256": value_checkpoint.get("aggregate_sha256"),
    }


def validate_training_inputs(
    *,
    repo_root: Path,
    dataset_root: Path,
    checkpoint: Path,
    config_path: Path,
    splits: Sequence[SplitSpec] = FORMAL_SPLITS,
    protocol: Protocol = FORMAL_PROTOCOL,
) -> dict[str, Any]:
    """Validate all formal CFG inputs and return a content-addressed report."""
    repo = repo_root.expanduser().resolve(strict=True)
    root = dataset_root.expanduser().resolve(strict=True)
    _require(root.is_dir(), f"dataset root is not a directory: {root}")
    if tuple(splits) == FORMAL_SPLITS and protocol == FORMAL_PROTOCOL:
        expected_root = (repo / EXPECTED_DATASET_RELATIVE).resolve()
        _require(root == expected_root, f"formal data root must be {expected_root}")
    config = config_path.expanduser().resolve(strict=True)
    if tuple(splits) == FORMAL_SPLITS and protocol == FORMAL_PROTOCOL:
        expected_config = (repo / EXPECTED_TRAIN_CONFIG_RELATIVE).resolve(strict=True)
        _require(
            config == expected_config,
            f"formal training config must be {expected_config}",
        )
    expected_counts = _expected_update_counts(splits, protocol)
    config_report = _validate_training_config(
        config, protocol=protocol, expected_counts=expected_counts
    )
    manifest = _validate_conversion_manifest(root, splits=splits, protocol=protocol)
    checkpoint_manifest = manifest.get("checkpoint")
    _require(
        isinstance(checkpoint_manifest, Mapping), "conversion checkpoint is missing"
    )
    checkpoint_report = _validate_base_checkpoint(repo, checkpoint, checkpoint_manifest)
    sidecars = [_validate_sidecar(root, split, protocol=protocol) for split in splits]
    thresholds = [value["unified_threshold"] for value in sidecars]
    _require(
        all(
            math.isclose(value, thresholds[0], rel_tol=0.0, abs_tol=1e-12)
            for value in thresholds
        ),
        "advantage splits do not share one unified threshold",
    )
    _require(
        sum(value["source_rows"] for value in sidecars)
        == expected_counts["source_rows"],
        "sidecar total row count is incomplete",
    )
    advantage_commit = _validate_advantage_manifest(
        root,
        sidecars=sidecars,
        protocol=protocol,
    )
    _require(expected_counts["steps_per_epoch"] == 1943, "formal updates/epoch drifted")
    _require(expected_counts["total_updates"] == 9715, "formal total updates drifted")
    return {
        "schema": PREFLIGHT_SCHEMA,
        "status": "passed",
        "tag": TAG,
        "dataset_root": str(root),
        "checkpoint": checkpoint_report,
        "training_config": config_report,
        "protocol": asdict(protocol),
        "split_specs": [asdict(split) for split in splits],
        "update_accounting": expected_counts,
        "unified_threshold": thresholds[0],
        "advantage_commit": advantage_commit,
        "sidecars": sidecars,
        "selection_guard": {
            "policy": "five_epoch_inventory_then_fixed_screen20_top2",
            "holdout_used_for_checkpoint_selection": False,
        },
    }


def publish_checkpoint_inventory(*, run_dir: Path, output: Path) -> dict[str, Any]:
    """Publish content identities for all five epoch checkpoints, without selection."""
    run = run_dir.expanduser().resolve(strict=True)
    preflight = run / "preflight_train.json"
    _require(preflight.is_file(), f"training preflight report is missing: {preflight}")
    preflight_payload = _read_json(preflight)
    _require(
        preflight_payload.get("status") == "passed", "training preflight did not pass"
    )
    base_checkpoint = preflight_payload.get("checkpoint")
    _require(isinstance(base_checkpoint, Mapping), "preflight SFT identity is missing")
    base_sft_path = base_checkpoint.get("checkpoint_dir")
    _require(isinstance(base_sft_path, str), "preflight SFT path is missing")

    checkpoints: list[dict[str, Any]] = []
    for epoch, global_step in enumerate(CHECKPOINT_STEPS, start=1):
        checkpoint = (
            run / f"train/checkpoints/global_step_{global_step}/actor"
        ).resolve(strict=True)
        weights = checkpoint / "model_state_dict/full_weights.pt"
        _require(
            weights.is_file(),
            f"epoch {epoch} checkpoint weights are missing: {weights}",
        )
        checkpoints.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "checkpoint_dir": str(checkpoint),
                "weights": _file_identity(weights),
            }
        )

    inventory = {
        "schema": INVENTORY_SCHEMA,
        "training_run": str(run),
        "selection_performed": False,
        "metrics_read": False,
        "train_metrics_used_for_selection": False,
        "holdout_used_for_checkpoint_selection": False,
        "required_screen_protocol": "fixed_screen20_then_top2",
        "base_sft_checkpoint": base_sft_path,
        "training_preflight": _file_identity(preflight),
        "checkpoints": checkpoints,
    }
    _atomic_write_json(output, inventory)
    return inventory


def _validate_inventory(
    inventory_path: Path,
) -> tuple[Path, Mapping[str, Any], list[Mapping[str, Any]]]:
    inventory_file = inventory_path.expanduser().resolve(strict=True)
    inventory = _read_json(inventory_file)
    _require(inventory.get("schema") == INVENTORY_SCHEMA, "wrong inventory schema")
    _require(
        inventory.get("selection_performed") is False, "inventory selected a model"
    )
    _require(inventory.get("metrics_read") is False, "inventory must not read metrics")
    _require(
        inventory.get("train_metrics_used_for_selection") is False,
        "train metrics must not select policy checkpoints",
    )
    _require(
        inventory.get("holdout_used_for_checkpoint_selection") is False,
        "holdout must not select policy checkpoints",
    )
    checkpoints = inventory.get("checkpoints")
    _require(isinstance(checkpoints, list), "inventory checkpoints must be a list")
    _require(
        len(checkpoints) == len(CHECKPOINT_STEPS), "inventory must contain 5 epochs"
    )
    actual_steps: list[int] = []
    for expected_epoch, item in enumerate(checkpoints, start=1):
        _require(isinstance(item, Mapping), "invalid inventory checkpoint entry")
        _require(item.get("epoch") == expected_epoch, "inventory epoch order drifted")
        actual_steps.append(int(item.get("global_step", -1)))
    _require(tuple(actual_steps) == CHECKPOINT_STEPS, "inventory global steps drifted")
    return inventory_file, inventory, checkpoints


def validate_inventory_checkpoint(
    *,
    inventory_path: Path,
    checkpoint: Path,
    global_step: int,
) -> dict[str, Any]:
    """Verify one checkpoint is an unchanged member of the five-epoch inventory."""
    inventory_file, _, checkpoints = _validate_inventory(inventory_path)
    matches = [item for item in checkpoints if item.get("global_step") == global_step]
    _require(len(matches) == 1, f"global_step {global_step} is not in the inventory")
    member = matches[0]
    requested = checkpoint.expanduser().resolve(strict=True)
    expected = Path(str(member.get("checkpoint_dir"))).resolve(strict=True)
    _require(requested == expected, "requested checkpoint path differs from inventory")
    current = _file_identity(requested / "model_state_dict/full_weights.pt")
    _require(current == member.get("weights"), "inventory checkpoint weights changed")
    return {
        "schema": PREFLIGHT_SCHEMA,
        "status": "passed",
        "policy": "cfg_inventory_member",
        "global_step": global_step,
        "checkpoint_dir": str(requested),
        "checkpoint_inventory": _file_identity(inventory_file),
        "member": member,
    }


def validate_selection(*, selection_path: Path, checkpoint: Path) -> dict[str, Any]:
    """Verify one checkpoint belongs to the frozen screen20 top-two selection."""
    selection_file = selection_path.expanduser().resolve(strict=True)
    selection = _read_json(selection_file)
    _require(
        selection.get("schema") == TOP2_SELECTION_SCHEMA,
        "wrong screen20 top-two selection schema",
    )
    _require(
        selection.get("selection_policy")
        == "stable_success_then_completion_then_earlier_epoch",
        "unexpected checkpoint selection policy",
    )
    _require(
        selection.get("holdout_used_for_checkpoint_selection") is False,
        "holdout must never be used for policy checkpoint selection",
    )
    _require(
        selection.get("train_metrics_used_for_selection") is False,
        "train metrics must never select policy checkpoints",
    )
    screen_protocol = selection.get("screen_protocol")
    _require(isinstance(screen_protocol, Mapping), "screen protocol is missing")
    _require(screen_protocol.get("states") == 20, "selection did not use 20 states")
    _require(
        screen_protocol.get("reset_seed") == 910020
        and screen_protocol.get("policy_noise_seeds") == [20260901],
        "selection used the wrong frozen screen20 seeds",
    )
    _require(
        selection.get("reserved_full_eval_reset_seed") == 910050,
        "selection has the wrong frozen full-eval reset seed",
    )
    _require(
        selection.get("reserved_full_eval_policy_noise_seeds") == [20261001, 20261002],
        "selection has the wrong frozen full-eval seeds",
    )
    selected = selection.get("selected")
    _require(
        isinstance(selected, list) and len(selected) == 2, "selection must contain top2"
    )
    requested = checkpoint.expanduser().resolve(strict=True)
    matches = [
        item
        for item in selected
        if isinstance(item, Mapping)
        and Path(str(item.get("checkpoint_dir"))).resolve() == requested
    ]
    _require(len(matches) == 1, "requested CFG checkpoint is not in selected top2")
    member = matches[0]
    _require(member.get("rank") in (1, 2), "selected CFG rank must be 1 or 2")
    current = _file_identity(requested / "model_state_dict/full_weights.pt")
    _require(current == member.get("weights"), "selected CFG weights changed")

    inventory_identity = selection.get("checkpoint_inventory")
    _require(
        isinstance(inventory_identity, Mapping), "selection inventory identity missing"
    )
    inventory_path = inventory_identity.get("path")
    _require(isinstance(inventory_path, str), "selection inventory path missing")
    _require(
        _file_identity(Path(inventory_path)) == inventory_identity,
        "checkpoint inventory changed after screening",
    )
    _, _, inventory_members = _validate_inventory(Path(inventory_path))
    inventory_matches = [
        item
        for item in inventory_members
        if item.get("global_step") == member.get("global_step")
    ]
    _require(len(inventory_matches) == 1, "selected step is absent from inventory")
    inventory_member = inventory_matches[0]
    _require(
        Path(str(inventory_member.get("checkpoint_dir"))).resolve() == requested
        and inventory_member.get("weights") == member.get("weights"),
        "selected checkpoint does not match its inventory member",
    )
    return {
        "schema": PREFLIGHT_SCHEMA,
        "status": "passed",
        "policy": "cfg_positive",
        "global_step": member.get("global_step"),
        "rank": member.get("rank"),
        "checkpoint_dir": str(requested),
        "selection_manifest": _file_identity(selection_file),
        "selection": selection,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="validate all formal training inputs")
    train.add_argument("--repo-root", required=True, type=Path)
    train.add_argument("--dataset-root", required=True, type=Path)
    train.add_argument("--checkpoint", required=True, type=Path)
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--report", required=True, type=Path)

    inventory = subparsers.add_parser(
        "inventory", help="publish identities for all five epoch checkpoints"
    )
    inventory.add_argument("--run-dir", required=True, type=Path)
    inventory.add_argument("--output", required=True, type=Path)

    checkpoint = subparsers.add_parser("checkpoint", help="verify inventory member")
    checkpoint.add_argument("--inventory", required=True, type=Path)
    checkpoint.add_argument("--checkpoint", required=True, type=Path)
    checkpoint.add_argument("--global-step", required=True, type=int)
    checkpoint.add_argument("--report", required=True, type=Path)

    evaluate = subparsers.add_parser("eval", help="validate a CFG selection for eval")
    evaluate.add_argument("--selection", required=True, type=Path)
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument("--report", required=True, type=Path)

    baseline = subparsers.add_parser(
        "baseline", help="validate official SFT weights and norm stats for eval"
    )
    baseline.add_argument("--repo-root", required=True, type=Path)
    baseline.add_argument("--checkpoint", required=True, type=Path)
    baseline.add_argument("--report", required=True, type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one fail-closed gate and write a new immutable JSON report."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "train":
            report = validate_training_inputs(
                repo_root=args.repo_root,
                dataset_root=args.dataset_root,
                checkpoint=args.checkpoint,
                config_path=args.config,
            )
            _atomic_write_json(args.report, report)
        elif args.command == "inventory":
            report = publish_checkpoint_inventory(
                run_dir=args.run_dir, output=args.output
            )
        elif args.command == "checkpoint":
            report = validate_inventory_checkpoint(
                inventory_path=args.inventory,
                checkpoint=args.checkpoint,
                global_step=args.global_step,
            )
            _atomic_write_json(args.report, report)
        elif args.command == "eval":
            report = validate_selection(
                selection_path=args.selection,
                checkpoint=args.checkpoint,
            )
            _atomic_write_json(args.report, report)
        else:
            report = validate_baseline_checkpoint(
                repo_root=args.repo_root,
                checkpoint=args.checkpoint,
            )
            _atomic_write_json(args.report, report)
    except (CfgPreflightError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
