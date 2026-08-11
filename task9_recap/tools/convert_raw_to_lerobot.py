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

"""Convert trusted Goal-9 raw rollout pickles into LeRobot datasets.

The converter is deliberately experiment-local. It consumes a *completed* and
already validated collection run, rechecks the frozen collection protocol, and
writes three disjoint datasets according to repeat id:

* repeats 0--5: ``value_train``;
* repeat 6: ``value_val``;
* repeat 7: ``holdout``.

Raw ``CollectEpisode`` buffers are state aligned. Transition ``t`` therefore
uses ``observations[t]`` and ``actions[t]``, but its success/done information
comes from ``infos[t + 1]`` and the post-step flags at ``t + 1``. The final
``observations[N]`` terminal observation is retained only in raw data for
termination/alignment auditing and is intentionally not emitted as a policy
training row.

Only load pickle files produced by the trusted task-local collector. Python
pickle is unsafe for untrusted input.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import pickle
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

if __package__ in (None, ""):
    # Direct script execution puts only task9_recap/tools on sys.path. Add the
    # repository root so both task9_recap and rlinf resolve exactly as they do
    # under ``python -m`` and in tests.
    repository_root = Path(__file__).resolve().parents[2]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

from task9_recap.tools.validate_raw_rollouts import (  # noqa: E402, I001
    initial_observation_fingerprint,
)


CONVERTER_SCHEMA = "task9_recap_raw_to_lerobot_v1"
PROVENANCE_SCHEMA = "task9_recap_episode_provenance_v1"
GOAL9_TASK = "libero_goal:9"
GOAL9_INSTRUCTION = "put the wine bottle on the rack"
OFFICIAL_SFT_SHA256 = "4616e4c1966a5fb063b442ea5d69857f45e873222d839b794634d87d252ab9e7"
TASK9_RECAP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_BASE = (TASK9_RECAP_ROOT / "data").resolve()
DEFAULT_TAG = "goal9_sft_r1"
DEFAULT_FPS = 20
DEFAULT_STEPS = 320
DEFAULT_STABLE_STEPS = 25
DEFAULT_ACTION_DIM = 7
DEFAULT_STATE_DIM = 8
DEFAULT_IMAGE_SHAPE = (256, 256, 3)
SPLIT_ORDER = ("value_train", "value_val", "holdout")
MIN_FREE_RESERVE_BYTES = 2 * 1024**3
RAW_TO_OUTPUT_RATIO_NUMERATOR = 1
RAW_TO_OUTPUT_RATIO_DENOMINATOR = 2


class ConversionError(ValueError):
    """Raised when a frozen input or conversion invariant is violated."""


@dataclass(frozen=True)
class ProfileSpec:
    """Expected collection cardinalities for one collector profile."""

    name: str
    episodes: int
    states: int
    repeats: int


PROFILE_SPECS = {
    "smoke": ProfileSpec("smoke", episodes=4, states=4, repeats=1),
    "pilot": ProfileSpec("pilot", episodes=20, states=20, repeats=1),
    "main": ProfileSpec("main", episodes=400, states=50, repeats=8),
}


@dataclass(frozen=True)
class EpisodeSource:
    """One validated raw episode and its deterministic output assignment."""

    path: Path
    repeat_id: int
    rollout_seed: int
    env_idx: int
    rank: int
    episode_id: int
    state_id: str
    split: str
    validation: Mapping[str, Any]


@dataclass(frozen=True)
class ConversionPlan:
    """Fully checked, deterministic conversion plan."""

    run_dir: Path
    validation_json: Path
    validation_sha256: str
    profile: ProfileSpec
    run_manifest: Mapping[str, str]
    checkpoint_verification: Mapping[str, Any]
    repeat_seeds: Mapping[int, int]
    repeat_config_sha256: Mapping[int, str]
    episodes: tuple[EpisodeSource, ...]
    expected_steps: int = DEFAULT_STEPS
    stable_steps: int = DEFAULT_STABLE_STEPS
    action_dim: int = DEFAULT_ACTION_DIM
    state_dim: int = DEFAULT_STATE_DIM
    image_shape: tuple[int, int, int] = DEFAULT_IMAGE_SHAPE
    instruction: str = GOAL9_INSTRUCTION


@dataclass(frozen=True)
class EpisodeConversion:
    """Converted frame rows and recomputed provenance for one episode."""

    frames: list[dict[str, Any]]
    provenance: dict[str, Any]


def _read_text(path: Path) -> str:
    if not path.is_file():
        raise ConversionError(f"required file is missing: {path}")
    return path.read_text(encoding="utf-8")


def _read_status(path: Path, expected: str = "completed") -> None:
    status = _read_text(path).strip()
    if status != expected:
        raise ConversionError(
            f"expected {path} to contain {expected!r}, got {status!r}"
        )


def _parse_key_value_manifest(path: Path) -> dict[str, str]:
    """Parse shell-written ``key=value`` lines and reject duplicate keys."""
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(_read_text(path).splitlines(), start=1):
        if "=" not in raw_line:
            # The run manifest ends with optional human-readable GPU lines.
            continue
        key, value = raw_line.split("=", 1)
        key = key.strip()
        if not key:
            raise ConversionError(f"empty key in {path}:{line_number}")
        if key in values:
            raise ConversionError(f"duplicate key {key!r} in {path}")
        values[key] = value.strip()
    return values


def _require_manifest_value(manifest: Mapping[str, str], key: str) -> str:
    try:
        value = manifest[key]
    except KeyError as exc:
        raise ConversionError(f"run manifest is missing {key!r}") from exc
    if not value:
        raise ConversionError(f"run manifest field {key!r} is empty")
    return value


def _manifest_int(manifest: Mapping[str, str], key: str) -> int:
    value = _require_manifest_value(manifest, key)
    try:
        return int(value)
    except ValueError as exc:
        raise ConversionError(
            f"run manifest field {key!r} is not an integer: {value!r}"
        ) from exc


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(_read_text(path))
    except json.JSONDecodeError as exc:
        raise ConversionError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConversionError(f"expected a JSON object in {path}")
    return value


def _require_equal(actual: Any, expected: Any, field: str) -> None:
    if actual != expected:
        raise ConversionError(f"{field}: expected {expected!r}, got {actual!r}")


def _split_for_repeat(repeat_id: int) -> str:
    if 0 <= repeat_id <= 5:
        return "value_train"
    if repeat_id == 6:
        return "value_val"
    if repeat_id == 7:
        return "holdout"
    raise ConversionError(f"repeat_id {repeat_id} has no frozen split assignment")


def _repeat_id_from_path(path: Path, repeats_root: Path) -> int:
    try:
        relative = path.relative_to(repeats_root)
    except ValueError as exc:
        raise ConversionError(
            f"raw path is outside the run repeats directory: {path}"
        ) from exc
    if len(relative.parts) != 4 or relative.parts[1:3] != ("dataset", "raw"):
        raise ConversionError(
            "raw pickle must be at repeats/repeat_XX/dataset/raw/<file>.pkl, "
            f"got {relative}"
        )
    match = re.fullmatch(r"repeat_(\d{2})", relative.parts[0])
    if match is None:
        raise ConversionError(f"invalid repeat directory name in {relative}")
    return int(match.group(1))


def _validate_raw_filename(
    path: Path,
    *,
    env_idx: int,
    collector_success: bool,
) -> None:
    match = re.fullmatch(
        r"rank_(\d+)_env_(\d+)_episode_(\d+)_step_(\d+)_(success|fail)\.pkl",
        path.name,
    )
    if match is None:
        raise ConversionError(
            f"raw filename does not match collector schema: {path.name}"
        )
    rank, filename_env_idx, episode_id, step = map(int, match.groups()[:4])
    label = match.group(5)
    _require_equal(rank, 0, f"{path.name} filename rank")
    _require_equal(filename_env_idx, env_idx, f"{path.name} filename env_idx")
    _require_equal(episode_id, 0, f"{path.name} filename episode_id")
    _require_equal(step, DEFAULT_STEPS, f"{path.name} filename step")
    expected_label = "success" if collector_success else "fail"
    _require_equal(label, expected_label, f"{path.name} filename success label")


def _load_resolved_config(path: Path) -> dict[str, Any]:

    try:
        config = yaml.safe_load(_read_text(path))
    except yaml.YAMLError as exc:
        raise ConversionError(f"invalid resolved config YAML in {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConversionError(f"resolved config must be a mapping: {path}")
    return config


def _config_value(config: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = config
    for key in dotted_path.split("."):
        if not isinstance(current, Mapping) or key not in current:
            raise ConversionError(f"resolved config is missing {dotted_path!r}")
        current = current[key]
    return current


def _strict_config_equal(actual: Any, expected: Any) -> bool:
    if expected is None:
        return actual is None
    if type(expected) is bool:
        return type(actual) is bool and actual is expected
    if type(expected) is int:
        return type(actual) is int and actual == expected
    if type(expected) is float:
        return type(actual) in (int, float) and float(actual) == expected
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                _strict_config_equal(item, expected_item)
                for item, expected_item in zip(actual, expected, strict=True)
            )
        )
    return type(actual) is type(expected) and actual == expected


def _require_config_value(
    config: Mapping[str, Any], dotted_path: str, expected: Any
) -> None:
    actual = _config_value(config, dotted_path)
    if not _strict_config_equal(actual, expected):
        raise ConversionError(
            f"resolved config {dotted_path}: expected {expected!r}, got {actual!r}"
        )


def _verify_repeat_resolved_config(
    repeat_dir: Path,
    *,
    profile: ProfileSpec,
    repeat_id: int,
    rollout_seed: int,
    checkpoint_dir: Path,
) -> str:
    config_path = repeat_dir / "tensorboard" / "config.yaml"
    config = _load_resolved_config(config_path)
    expected_values = {
        "env.eval.env_type": "libero",
        "env.eval.task_suite_name": "libero_goal",
        "env.eval.total_num_envs": profile.states,
        "env.eval.auto_reset": False,
        "env.eval.ignore_terminations": True,
        "env.eval.max_steps_per_rollout_epoch": DEFAULT_STEPS,
        "env.eval.max_episode_steps": DEFAULT_STEPS,
        "env.eval.is_eval": True,
        "env.eval.seed": 0,
        "env.eval.use_fixed_reset_state_ids": True,
        "env.eval.use_ordered_reset_state_ids": True,
        "env.eval.task_id_filter": [9],
        "env.eval.rollout_epoch": 1,
        "env.eval.data_collection.enabled": True,
        "env.eval.data_collection.export_format": "pickle",
        "env.eval.data_collection.only_success": False,
        "rollout.seed": rollout_seed,
        "rollout.generation_backend": "huggingface",
        "rollout.recompute_logprobs": False,
        "rollout.model.model_type": "openpi",
        "rollout.model.num_action_chunks": 5,
        "rollout.model.num_steps": 5,
        "rollout.model.add_value_head": False,
        "rollout.model.openpi.config_name": "pi05_libero",
        "rollout.model.openpi.action_chunk": 5,
        "rollout.model.openpi.num_steps": 5,
        "rollout.model.openpi.noise_method": "flow_sde",
        "rollout.model.openpi.noise_level": 0.3,
        "rollout.model.openpi.add_value_head": False,
        "rollout.model.openpi.value_after_vlm": False,
        "rollout.model.openpi.use_dsrl": False,
        "runner.task_type": "embodied_eval",
        "runner.only_eval": True,
        "runner.ckpt_path": None,
        "runner.resume_dir": None,
        "runner.logger.logger_backends": ["tensorboard"],
        "cluster.num_nodes": 1,
        "cluster.component_placement.env,rollout": "all",
    }
    for dotted_path, expected in expected_values.items():
        _require_config_value(config, dotted_path, expected)

    if "actor" in config or "algorithm" in config or "reward" in config:
        raise ConversionError(
            f"resolved config unexpectedly contains training components: {config_path}"
        )
    model_path = Path(str(_config_value(config, "rollout.model.model_path"))).resolve()
    _require_equal(model_path, checkpoint_dir, "resolved rollout model_path")
    save_dir = Path(
        str(_config_value(config, "env.eval.data_collection.save_dir"))
    ).resolve()
    _require_equal(save_dir, repeat_dir / "dataset" / "raw", "resolved raw save_dir")
    log_path = Path(str(_config_value(config, "runner.logger.log_path"))).resolve()
    _require_equal(log_path, repeat_dir, "resolved logger log_path")
    _require_config_value(
        config,
        "runner.logger.experiment_name",
        f"goal9_sft_collect_{profile.name}_repeat_{repeat_id:02d}",
    )
    return _sha256_file(config_path)


def _verify_checkpoint_identity(
    manifest: Mapping[str, str], *, verify_file_sha256: bool
) -> dict[str, Any]:
    """Cross-check the frozen checkpoint manifest, identity cache, and file."""
    expected_sha = _require_manifest_value(manifest, "checkpoint_sha256")
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha) is None:
        raise ConversionError(f"invalid checkpoint_sha256: {expected_sha!r}")

    model_path = (
        Path(_require_manifest_value(manifest, "checkpoint_model_file"))
        .expanduser()
        .resolve()
    )
    if not model_path.is_file():
        raise ConversionError(f"frozen checkpoint file is missing: {model_path}")
    expected_size = _manifest_int(manifest, "checkpoint_size_bytes")
    expected_mtime = _manifest_int(manifest, "checkpoint_mtime_epoch_s")
    stat = model_path.stat()
    _require_equal(stat.st_size, expected_size, "checkpoint size")
    _require_equal(int(stat.st_mtime), expected_mtime, "checkpoint mtime")

    checkpoint_dir = (
        Path(_require_manifest_value(manifest, "checkpoint")).expanduser().resolve()
    )
    _require_equal(model_path.parent, checkpoint_dir, "checkpoint directory")

    cache_path = (
        Path(_require_manifest_value(manifest, "checkpoint_identity_cache"))
        .expanduser()
        .resolve()
    )
    cached_sha = _read_text(cache_path).strip().split()[0]
    _require_equal(cached_sha, expected_sha, "checkpoint identity cache SHA256")

    mode = "manifest+identity_cache+size+mtime"
    if verify_file_sha256:
        actual_sha = _sha256_file(model_path)
        _require_equal(actual_sha, expected_sha, "checkpoint file SHA256")
        mode += "+full_file_sha256"

    return {
        "model_file": str(model_path),
        "sha256": expected_sha,
        "size_bytes": expected_size,
        "mtime_epoch_s": expected_mtime,
        "identity_cache": str(cache_path),
        "verification_mode": mode,
    }


def _require_summary_config(summary: Mapping[str, Any], profile: ProfileSpec) -> None:
    config = summary.get("config")
    if not isinstance(config, dict):
        raise ConversionError("validation summary has no config object")
    expected = {
        "expected_action_dim": DEFAULT_ACTION_DIM,
        "expected_steps": DEFAULT_STEPS,
        "stable_steps": DEFAULT_STABLE_STEPS,
        "expected_episodes": profile.episodes,
        "expected_state_repeats": profile.repeats,
        "expected_unique_states": profile.states,
        "state_id_source": "initial_observation_sha256",
    }
    for key, value in expected.items():
        _require_equal(config.get(key), value, f"validation config.{key}")

    required_observation_keys = config.get("required_observation_keys")
    _require_equal(
        required_observation_keys,
        ["main_images", "wrist_images", "states", "task_descriptions"],
        "validation config.required_observation_keys",
    )


def _validate_summary_cardinality(
    summary: Mapping[str, Any], profile: ProfileSpec
) -> list[dict[str, Any]]:
    _require_equal(summary.get("schema"), "rlinf_collect_episode_pickle_v1", "schema")
    _require_equal(summary.get("overall_valid"), True, "validation overall_valid")
    _require_equal(summary.get("episode_count"), profile.episodes, "episode_count")
    _require_equal(
        summary.get("valid_episode_count"), profile.episodes, "valid_episode_count"
    )
    _require_equal(summary.get("invalid_episode_count"), 0, "invalid_episode_count")
    _require_equal(summary.get("global_errors"), [], "global_errors")
    _require_summary_config(summary, profile)

    aggregate = summary.get("aggregate")
    if not isinstance(aggregate, dict):
        raise ConversionError("validation summary has no aggregate object")
    _require_equal(
        aggregate.get("step_count_histogram"),
        {str(DEFAULT_STEPS): profile.episodes},
        "aggregate.step_count_histogram",
    )
    _require_equal(
        aggregate.get("action_dim_histogram"),
        {str(DEFAULT_ACTION_DIM): profile.episodes},
        "aggregate.action_dim_histogram",
    )

    episodes = summary.get("episodes")
    if not isinstance(episodes, list) or not all(
        isinstance(episode, dict) for episode in episodes
    ):
        raise ConversionError("validation summary episodes must be a list of objects")
    _require_equal(len(episodes), profile.episodes, "validation episode rows")
    return episodes


def build_conversion_plan(
    run_dir: str | Path,
    *,
    validation_json: str | Path | None = None,
    profile: str = "main",
    verify_checkpoint_sha256: bool = False,
) -> ConversionPlan:
    """Validate a completed collection and build its deterministic plan.

    This function performs only read-only checks. Raw pickle payloads are
    checked again while streaming the conversion.
    """
    try:
        profile_spec = PROFILE_SPECS[profile]
    except KeyError as exc:
        raise ConversionError(f"unknown collection profile: {profile!r}") from exc

    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise ConversionError(f"collection run directory does not exist: {run_dir}")
    _read_status(run_dir / "STATUS")

    run_manifest = _parse_key_value_manifest(run_dir / "run_manifest.txt")
    _require_equal(run_manifest.get("profile"), profile_spec.name, "run profile")
    _require_equal(
        Path(_require_manifest_value(run_manifest, "run_dir")).resolve(),
        run_dir,
        "run manifest run_dir",
    )
    manifest_expectations = {
        "task": GOAL9_TASK,
        "instruction": GOAL9_INSTRUCTION,
        "collector_policy": "RLinf-Pi05-LIBERO-SFT",
        "official_states": str(profile_spec.states),
        "rollout_base_seed": "20260807",
        "repeats": str(profile_spec.repeats),
        "expected_episodes": str(profile_spec.episodes),
        "action_chunk": "5",
        "episode_horizon": str(DEFAULT_STEPS),
        "stable_window_low_level_steps": str(DEFAULT_STABLE_STEPS),
        "noise_method": "flow_sde",
        "noise_level": "0.3",
        "denoise_steps": "5",
        "env_seed": "0",
    }
    for key, expected in manifest_expectations.items():
        _require_equal(run_manifest.get(key), expected, f"run manifest {key}")
    if profile_spec.name == "main":
        _require_equal(
            run_manifest.get("checkpoint_sha256"),
            OFFICIAL_SFT_SHA256,
            "official Goal-9 SFT checkpoint SHA256",
        )
    checkpoint_verification = _verify_checkpoint_identity(
        run_manifest, verify_file_sha256=verify_checkpoint_sha256
    )
    checkpoint_verification["official_sft_sha256_locked"] = profile_spec.name == "main"
    checkpoint_verification["full_file_sha256_verified"] = verify_checkpoint_sha256

    validation_path = (
        Path(validation_json).expanduser().resolve()
        if validation_json is not None
        else run_dir / "validation" / "validation_summary.json"
    )
    summary = _load_json(validation_path)
    validation_rows = _validate_summary_cardinality(summary, profile_spec)

    repeats_root = (run_dir / "repeats").resolve()
    expected_repeat_ids = set(range(profile_spec.repeats))
    base_seed = _manifest_int(run_manifest, "rollout_base_seed")
    repeat_seeds: dict[int, int] = {}
    repeat_config_sha256: dict[int, str] = {}
    actual_paths: list[Path] = []
    checkpoint_dir = Path(checkpoint_verification["model_file"]).parent
    for repeat_id in sorted(expected_repeat_ids):
        repeat_dir = (repeats_root / f"repeat_{repeat_id:02d}").resolve()
        _read_status(repeat_dir / "STATUS")
        repeat_manifest = _parse_key_value_manifest(repeat_dir / "repeat_manifest.txt")
        _require_equal(
            repeat_manifest.get("repeat_id"), str(repeat_id), "repeat manifest id"
        )
        _require_equal(
            repeat_manifest.get("num_states"),
            str(profile_spec.states),
            f"repeat {repeat_id} num_states",
        )
        expected_seed = base_seed + repeat_id
        _require_equal(
            repeat_manifest.get("rollout_seed"),
            str(expected_seed),
            f"repeat {repeat_id} rollout_seed",
        )
        repeat_seeds[repeat_id] = expected_seed
        repeat_config_sha256[repeat_id] = _verify_repeat_resolved_config(
            repeat_dir,
            profile=profile_spec,
            repeat_id=repeat_id,
            rollout_seed=expected_seed,
            checkpoint_dir=checkpoint_dir,
        )
        raw_dir = repeat_dir / "dataset" / "raw"
        actual_paths.extend(path.resolve() for path in raw_dir.glob("*.pkl"))
    if len(set(repeat_seeds.values())) != len(repeat_seeds):
        raise ConversionError("rollout seeds are not unique across repeats")

    actual_paths.sort(key=str)
    if len(set(actual_paths)) != len(actual_paths):
        raise ConversionError("multiple raw paths resolve to the same pickle")

    sources: list[EpisodeSource] = []
    seen_paths: set[Path] = set()
    seen_repeat_slots: set[tuple[int, int]] = set()
    state_ids_by_slot: defaultdict[int, set[str]] = defaultdict(set)
    state_counter: Counter[str] = Counter()
    slots_by_repeat: defaultdict[int, set[int]] = defaultdict(set)
    for row_index, row in enumerate(validation_rows):
        raw_path_value = row.get("path")
        if not isinstance(raw_path_value, str):
            raise ConversionError(f"validation episodes[{row_index}].path is invalid")
        path = Path(raw_path_value).expanduser().resolve()
        if path in seen_paths:
            raise ConversionError(f"duplicate raw path in validation JSON: {path}")
        if not path.is_file():
            raise ConversionError(f"validated raw pickle is missing: {path}")
        seen_paths.add(path)

        repeat_id = _repeat_id_from_path(path, repeats_root)
        if repeat_id not in expected_repeat_ids:
            raise ConversionError(f"unexpected repeat_id {repeat_id} for {path}")

        required_row_values = {
            "valid": True,
            "errors": [],
            "rank": 0,
            "episode_id": 0,
            "num_steps": DEFAULT_STEPS,
            "action_dim": DEFAULT_ACTION_DIM,
            "collector_step": DEFAULT_STEPS,
        }
        for key, expected in required_row_values.items():
            _require_equal(row.get(key), expected, f"{path.name} validation {key}")

        for key in ("env_idx", "rank", "episode_id"):
            if isinstance(row.get(key), bool) or not isinstance(row.get(key), int):
                raise ConversionError(f"{path.name} validation {key} is not an integer")
        env_idx = int(row["env_idx"])
        if env_idx not in range(profile_spec.states):
            raise ConversionError(f"{path.name} has out-of-range env_idx={env_idx}")
        collector_success = row.get("collector_success")
        if type(collector_success) is not bool:
            raise ConversionError(
                f"{path.name} validation collector_success must be bool"
            )
        for key in (
            "success_once",
            "final_success",
            "stable_success",
            "lost_after_success",
        ):
            if type(row.get(key)) is not bool:
                raise ConversionError(f"{path.name} validation {key} must be bool")
        _validate_raw_filename(
            path,
            env_idx=env_idx,
            collector_success=collector_success,
        )
        repeat_slot = (repeat_id, env_idx)
        if repeat_slot in seen_repeat_slots:
            raise ConversionError(f"duplicate (repeat_id, env_idx)={repeat_slot}")
        seen_repeat_slots.add(repeat_slot)
        slots_by_repeat[repeat_id].add(env_idx)

        state_id = row.get("state_id")
        if not isinstance(state_id, str) or not state_id.startswith("obs_sha256:"):
            raise ConversionError(f"{path.name} has invalid state_id={state_id!r}")
        state_ids_by_slot[env_idx].add(state_id)
        state_counter[state_id] += 1

        sources.append(
            EpisodeSource(
                path=path,
                repeat_id=repeat_id,
                rollout_seed=repeat_seeds[repeat_id],
                env_idx=env_idx,
                rank=int(row["rank"]),
                episode_id=int(row["episode_id"]),
                state_id=state_id,
                split=_split_for_repeat(repeat_id),
                validation=row,
            )
        )

    if set(actual_paths) != seen_paths:
        missing = sorted(set(actual_paths) - seen_paths, key=str)
        extra = sorted(seen_paths - set(actual_paths), key=str)
        raise ConversionError(
            "validation JSON/raw directory mismatch: "
            f"unlisted_raw={missing[:3]}, missing_raw={extra[:3]}"
        )
    expected_slots = set(range(profile_spec.states))
    for repeat_id in sorted(expected_repeat_ids):
        _require_equal(
            slots_by_repeat[repeat_id],
            expected_slots,
            f"repeat {repeat_id} official state slots",
        )
    for env_idx in sorted(expected_slots):
        state_ids = state_ids_by_slot[env_idx]
        if len(state_ids) != 1:
            raise ConversionError(
                f"state fingerprint changed across repeats for env_idx={env_idx}: "
                f"{sorted(state_ids)}"
            )
    if len(state_counter) != profile_spec.states or any(
        count != profile_spec.repeats for count in state_counter.values()
    ):
        raise ConversionError(
            "state fingerprints do not form the required "
            f"{profile_spec.states} states x {profile_spec.repeats} repeats"
        )
    summary_state_counts = summary.get("state_counts")
    _require_equal(
        summary_state_counts,
        dict(sorted(state_counter.items())),
        "validation state_counts",
    )

    sources.sort(
        key=lambda source: (
            source.repeat_id,
            source.env_idx,
            source.rank,
            source.episode_id,
            str(source.path),
        )
    )
    _require_equal(len(sources), profile_spec.episodes, "conversion plan episodes")
    return ConversionPlan(
        run_dir=run_dir,
        validation_json=validation_path,
        validation_sha256=_sha256_file(validation_path),
        profile=profile_spec,
        run_manifest=run_manifest,
        checkpoint_verification=checkpoint_verification,
        repeat_seeds=repeat_seeds,
        repeat_config_sha256=repeat_config_sha256,
        episodes=tuple(sources),
    )


def _as_numpy(value: Any, field: str) -> np.ndarray:
    try:
        if hasattr(value, "detach") and hasattr(value, "cpu"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)
    except Exception as exc:
        raise ConversionError(f"{field} is not CPU array-like: {exc}") from exc


def _scalar(value: Any, field: str) -> Any:
    if isinstance(value, (str, bytes, bool, int, float, np.generic)):
        return value.item() if isinstance(value, np.generic) else value
    array = _as_numpy(value, field)
    if array.size != 1:
        raise ConversionError(f"{field} must be scalar, got shape {array.shape}")
    return array.reshape(-1)[0].item()


def _bool_scalar(value: Any, field: str) -> bool:
    scalar = _scalar(value, field)
    if type(scalar) is bool:
        return scalar
    if type(scalar) is int and scalar in (0, 1):
        return bool(scalar)
    if type(scalar) is float and np.isfinite(scalar) and scalar in (0.0, 1.0):
        return bool(scalar)
    raise ConversionError(
        f"{field} must be bool or numeric 0/1, got {scalar!r} ({type(scalar).__name__})"
    )


def _int_scalar(value: Any, field: str) -> int:
    scalar = _scalar(value, field)
    if isinstance(scalar, bool):
        raise ConversionError(f"{field} must be an integer, got bool")
    try:
        integer = int(scalar)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConversionError(f"{field} must be an integer, got {scalar!r}") from exc
    if isinstance(scalar, (float, np.floating)) and not float(scalar).is_integer():
        raise ConversionError(f"{field} must be an integer, got {scalar!r}")
    return integer


def _sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise ConversionError(f"{field} must be a list or tuple")
    return value


def _image(value: Any, field: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    array = _as_numpy(value, field)
    if array.dtype != np.uint8:
        raise ConversionError(f"{field} must be uint8, got {array.dtype}")
    if array.shape != expected_shape:
        raise ConversionError(
            f"{field} must have shape {expected_shape}, got {array.shape}"
        )
    return np.ascontiguousarray(array)


def _float_vector(value: Any, field: str, size: int) -> np.ndarray:
    array = _as_numpy(value, field)
    if array.dtype.kind not in "biufc":
        raise ConversionError(f"{field} must be numeric, got {array.dtype}")
    flat = np.asarray(array, dtype=np.float32).reshape(-1)
    if flat.shape != (size,):
        raise ConversionError(f"{field} must flatten to ({size},), got {flat.shape}")
    if not np.isfinite(flat).all():
        raise ConversionError(f"{field} contains NaN or Inf")
    return np.ascontiguousarray(flat)


def _success_at_end(info: Any, step: int) -> bool:
    if not isinstance(info, dict):
        raise ConversionError(f"infos[{step}] must be a dictionary")
    episode = info.get("episode")
    if not isinstance(episode, dict) or "success_at_end" not in episode:
        raise ConversionError(
            f"infos[{step}].episode.success_at_end is missing from post-step info"
        )
    return _bool_scalar(
        episode["success_at_end"], f"infos[{step}].episode.success_at_end"
    )


def _compute_success_metrics(
    success_series: Sequence[bool], stable_steps: int
) -> dict[str, Any]:
    success_once = any(success_series)
    first_success_step = success_series.index(True) + 1 if success_once else None
    trailing = 0
    for success in reversed(success_series):
        if not success:
            break
        trailing += 1
    stable_success = trailing >= stable_steps
    stable_success_step = None
    if stable_success:
        trailing_start = len(success_series) - trailing + 1
        stable_success_step = trailing_start + stable_steps - 1
    return {
        "success_once": success_once,
        "first_success_step": first_success_step,
        "final_success": bool(success_series[-1]),
        "stable_success": stable_success,
        "stable_success_step": stable_success_step,
        "lost_after_success": bool(success_once and not stable_success),
        "restricted_completion_steps": (
            stable_success_step if stable_success else len(success_series)
        ),
        "trailing_success_steps": trailing,
    }


def _check_validation_metrics(
    source: EpisodeSource, metrics: Mapping[str, Any]
) -> None:
    for field, actual in metrics.items():
        _require_equal(
            source.validation.get(field), actual, f"{source.path.name} {field}"
        )


def convert_episode(
    source: EpisodeSource,
    *,
    expected_steps: int = DEFAULT_STEPS,
    stable_steps: int = DEFAULT_STABLE_STEPS,
    action_dim: int = DEFAULT_ACTION_DIM,
    state_dim: int = DEFAULT_STATE_DIM,
    image_shape: tuple[int, int, int] = DEFAULT_IMAGE_SHAPE,
    instruction: str = GOAL9_INSTRUCTION,
) -> EpisodeConversion:
    """Load, recheck, and convert one trusted raw episode."""
    try:
        with source.path.open("rb") as file:
            stat_before = os.fstat(file.fileno())
            raw_digest = hashlib.sha256()
            while chunk := file.read(8 * 1024 * 1024):
                raw_digest.update(chunk)
            raw_sha256 = raw_digest.hexdigest()
            file.seek(0)
            episode = pickle.load(file)  # noqa: S301 - trusted collector only.
            if file.read(1):
                raise ConversionError(
                    f"trusted pickle has trailing bytes: {source.path}"
                )
            stat_after = os.fstat(file.fileno())
    except Exception as exc:
        if isinstance(exc, ConversionError):
            raise
        raise ConversionError(
            f"failed to load trusted pickle {source.path}: {type(exc).__name__}: {exc}"
        ) from exc
    if (
        stat_before.st_dev,
        stat_before.st_ino,
        stat_before.st_size,
        stat_before.st_mtime_ns,
    ) != (
        stat_after.st_dev,
        stat_after.st_ino,
        stat_after.st_size,
        stat_after.st_mtime_ns,
    ):
        raise ConversionError(f"raw pickle changed while being read: {source.path}")
    if not isinstance(episode, dict):
        raise ConversionError(f"pickle root is not a dictionary: {source.path}")

    identity_fields = {
        "rank": source.rank,
        "env_idx": source.env_idx,
        "episode_id": source.episode_id,
        "step": expected_steps,
    }
    for field, expected in identity_fields.items():
        if field not in episode:
            raise ConversionError(f"{source.path.name} is missing {field}")
        _require_equal(_int_scalar(episode[field], field), expected, f"raw {field}")

    required_sequences = (
        "observations",
        "actions",
        "rewards",
        "terminated",
        "truncated",
        "infos",
    )
    sequences = {
        field: _sequence(episode.get(field), field) for field in required_sequences
    }
    _require_equal(len(sequences["actions"]), expected_steps, "raw action count")
    for field in ("observations", "rewards", "terminated", "truncated", "infos"):
        _require_equal(len(sequences[field]), expected_steps + 1, f"raw {field} count")

    fingerprint = initial_observation_fingerprint(sequences["observations"][0])
    _require_equal(fingerprint, source.state_id, "reset-state fingerprint")

    success_series = [
        _success_at_end(sequences["infos"][step], step)
        for step in range(1, expected_steps + 1)
    ]
    metrics = _compute_success_metrics(success_series, stable_steps)
    _check_validation_metrics(source, metrics)
    collector_success = _bool_scalar(episode.get("success"), "success")
    _require_equal(
        collector_success,
        source.validation.get("collector_success"),
        "collector_success",
    )
    _require_equal(
        collector_success,
        metrics["success_once"],
        "sticky collector success vs recomputed success_once",
    )

    post_step_done: list[bool] = []
    post_step_terminated: list[bool] = []
    post_step_truncated: list[bool] = []
    for step in range(1, expected_steps + 1):
        terminated = _bool_scalar(sequences["terminated"][step], f"terminated[{step}]")
        truncated = _bool_scalar(sequences["truncated"][step], f"truncated[{step}]")
        post_step_terminated.append(terminated)
        post_step_truncated.append(truncated)
        post_step_done.append(terminated or truncated)
    if any(post_step_done[:-1]) or not post_step_done[-1]:
        done_steps = [index + 1 for index, done in enumerate(post_step_done) if done]
        raise ConversionError(
            "frozen 320-step protocol requires only the final post-step done flag; "
            f"found done at {done_steps}"
        )

    frames: list[dict[str, Any]] = []
    action_digest = hashlib.sha256()
    action_digest.update(b"task9_recap_action_trajectory_f32le_v1\0")
    action_digest.update(expected_steps.to_bytes(8, "little"))
    action_digest.update(action_dim.to_bytes(8, "little"))
    for frame_index in range(expected_steps):
        observation = sequences["observations"][frame_index]
        if not isinstance(observation, dict):
            raise ConversionError(f"observations[{frame_index}] is not a dictionary")
        task = observation.get("task_descriptions")
        if not isinstance(task, str):
            raise ConversionError(
                f"observations[{frame_index}].task_descriptions is not a string"
            )
        _require_equal(task, instruction, f"observations[{frame_index}] task")
        action = _float_vector(
            sequences["actions"][frame_index],
            f"actions[{frame_index}]",
            action_dim,
        )
        action_digest.update(action.astype("<f4", copy=False).tobytes(order="C"))
        frames.append(
            {
                "image": _image(
                    observation.get("main_images"),
                    f"observations[{frame_index}].main_images",
                    image_shape,
                ),
                "wrist_image": _image(
                    observation.get("wrist_images"),
                    f"observations[{frame_index}].wrist_images",
                    image_shape,
                ),
                "state": _float_vector(
                    observation.get("states"),
                    f"observations[{frame_index}].states",
                    state_dim,
                ),
                "actions": action,
                "task": task,
                "is_success": np.array([metrics["stable_success"]], dtype=bool),
                # Done is post-step aligned: flags[t + 1] belong to frame t.
                "done": np.array([post_step_done[frame_index]], dtype=bool),
            }
        )
    _require_equal(len(frames), expected_steps, "converted frame count")

    if post_step_terminated[-1] and post_step_truncated[-1]:
        end_reason = "terminated_and_truncated"
    elif post_step_terminated[-1]:
        end_reason = "terminated"
    else:
        end_reason = "truncated"
    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "raw_path": str(source.path),
        "raw_size_bytes": stat_after.st_size,
        "raw_sha256": raw_sha256,
        "action_trajectory_sha256": action_digest.hexdigest(),
        "action_signature_format": "float32-little-endian-v1",
        "repeat_id": source.repeat_id,
        "rollout_seed": source.rollout_seed,
        "state_slot": source.env_idx,
        "env_idx": source.env_idx,
        "state_id": source.state_id,
        "raw_rank": source.rank,
        "raw_episode_id": source.episode_id,
        "collector_step": expected_steps,
        "collector_success": collector_success,
        **metrics,
        "num_steps": expected_steps,
        "terminal_observation_index_dropped": expected_steps,
        "end_reason": end_reason,
        "final_terminated": post_step_terminated[-1],
        "final_truncated": post_step_truncated[-1],
        "task": instruction,
    }
    return EpisodeConversion(frames=frames, provenance=provenance)


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            file.write("\n")
    temporary.replace(path)


def _default_writer_factory() -> Any:
    try:
        from rlinf.data.lerobot_writer import LeRobotDatasetWriter
    except ImportError as exc:
        raise RuntimeError(
            "LeRobot writer dependencies are unavailable; activate "
            f".venv-openpi-libero before conversion ({exc})"
        ) from exc
    return LeRobotDatasetWriter()


def _release_in_memory_episode_table(writer: Any) -> bool:
    """Drop LeRobot's cumulative Arrow table after each parquet is durable.

    The installed LeRobot v2 writer concatenates every completed episode into
    ``hf_dataset`` even though each episode has already been written to its own
    parquet. Keeping all 300 image episodes resident is not viable. Recreating
    the empty table does not alter metadata or episode parquet files and is
    verified by reloading the completed dataset.
    """
    dataset = getattr(writer, "dataset", None)
    if dataset is None:
        raise ConversionError("writer has no live dataset after add_episode")
    if not hasattr(dataset, "hf_dataset") or not callable(
        getattr(dataset, "create_hf_dataset", None)
    ):
        raise ConversionError(
            "LeRobot writer does not expose the required hf_dataset release hook"
        )
    previous_table = dataset.hf_dataset
    replacement_table = dataset.create_hf_dataset()
    if replacement_table is None:
        raise ConversionError("LeRobot create_hf_dataset returned None")
    try:
        replacement_rows = len(replacement_table)
    except TypeError as exc:
        raise ConversionError("replacement hf_dataset has no row count") from exc
    if replacement_rows != 0:
        raise ConversionError(
            f"replacement hf_dataset must be empty, got {replacement_rows} rows"
        )
    dataset.hf_dataset = replacement_table
    if (
        dataset.hf_dataset is previous_table
        or dataset.hf_dataset is not replacement_table
    ):
        raise ConversionError("hf_dataset release did not replace the cumulative table")
    return True


def _lerobot_version() -> str:
    try:
        return importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _verify_written_split(
    split_root: Path,
    *,
    expected_episodes: int,
    expected_frames: int,
    expected_steps: int,
    action_dim: int,
    state_dim: int,
    image_shape: tuple[int, int, int],
    expected_success_labels: Sequence[bool],
    fps: int,
    instruction: str,
) -> dict[str, Any]:
    try:
        from lerobot.common.datasets.lerobot_dataset import (
            LeRobotDataset,
            LeRobotDatasetMetadata,
        )
    except ImportError as exc:
        raise RuntimeError("LeRobot dataset reader is unavailable") from exc

    _require_equal(
        expected_frames,
        expected_episodes * expected_steps,
        "requested reader verification frame count",
    )
    if len(expected_success_labels) != expected_episodes or any(
        type(label) is not bool for label in expected_success_labels
    ):
        raise ConversionError(
            "expected_success_labels must contain one bool per episode"
        )

    metadata = LeRobotDatasetMetadata(split_root.name, root=split_root)
    _require_equal(metadata.total_episodes, expected_episodes, "written episodes")
    _require_equal(metadata.total_frames, expected_frames, "written frames")
    _require_equal(metadata.fps, fps, "written fps")
    required_features = {
        "image",
        "wrist_image",
        "state",
        "actions",
        "done",
        "is_success",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
    missing = required_features - set(metadata.features)
    if missing:
        raise ConversionError(f"written dataset is missing features: {sorted(missing)}")
    expected_feature_dtypes = {
        "state": "float32",
        "actions": "float32",
        "done": "bool",
        "is_success": "bool",
        "timestamp": "float32",
        "frame_index": "int64",
        "episode_index": "int64",
        "index": "int64",
        "task_index": "int64",
    }
    for feature, expected_dtype in expected_feature_dtypes.items():
        _require_equal(
            metadata.features[feature]["dtype"],
            expected_dtype,
            f"{feature} metadata dtype",
        )
    _require_equal(
        list(metadata.features["actions"]["shape"]),
        [action_dim],
        "action metadata shape",
    )
    _require_equal(
        list(metadata.features["state"]["shape"]),
        [state_dim],
        "state metadata shape",
    )
    for image_key in ("image", "wrist_image"):
        image_dtype = metadata.features[image_key]["dtype"]
        if image_dtype not in ("image", "video"):
            raise ConversionError(
                f"{image_key} metadata dtype must be image/video, got {image_dtype!r}"
            )
        _require_equal(
            list(metadata.features[image_key]["shape"]),
            list(image_shape),
            f"{image_key} metadata shape",
        )

    parquet_files = sorted(split_root.glob("data/chunk-*/episode_*.parquet"))
    _require_equal(len(parquet_files), expected_episodes, "episode parquet count")
    task_rows = []
    for line in _read_text(split_root / "meta" / "tasks.jsonl").splitlines():
        if line.strip():
            task_rows.append(json.loads(line))
    _require_equal(len(task_rows), 1, "written task count")
    _require_equal(task_rows[0].get("task"), instruction, "written task text")

    dataset = LeRobotDataset(split_root.name, root=split_root)
    try:
        _require_equal(len(dataset), expected_frames, "reader dataset rows")
        _require_equal(
            dataset.meta.total_episodes, expected_episodes, "reader episodes"
        )
        _require_equal(dataset.meta.total_frames, expected_frames, "reader frames")
        _require_equal(dataset.meta.fps, fps, "reader fps")
        reader_columns = required_features - {"image", "wrist_image"}
        missing_reader_columns = reader_columns - set(dataset.hf_dataset.column_names)
        if missing_reader_columns:
            raise ConversionError(
                f"reader table is missing columns: {sorted(missing_reader_columns)}"
            )
        table = dataset.hf_dataset.select_columns(sorted(reader_columns))
        batch = table.with_format("numpy")[:]

        def loaded_array(
            key: str,
            dtype: np.dtype[Any],
            shape: tuple[int, ...],
        ) -> np.ndarray:
            array = np.asarray(batch[key])
            _require_equal(array.dtype, dtype, f"reader {key} dtype")
            _require_equal(array.shape, shape, f"reader {key} shape")
            if array.dtype.kind in "fc" and not np.isfinite(array).all():
                raise ConversionError(f"reader {key} contains NaN or Inf")
            return array

        actions = loaded_array(
            "actions", np.dtype(np.float32), (expected_frames, action_dim)
        )
        states = loaded_array(
            "state", np.dtype(np.float32), (expected_frames, state_dim)
        )
        episode_index = loaded_array(
            "episode_index", np.dtype(np.int64), (expected_frames,)
        )
        frame_index = loaded_array(
            "frame_index", np.dtype(np.int64), (expected_frames,)
        )
        global_index = loaded_array("index", np.dtype(np.int64), (expected_frames,))
        task_index = loaded_array("task_index", np.dtype(np.int64), (expected_frames,))
        timestamp = loaded_array("timestamp", np.dtype(np.float32), (expected_frames,))
        done = np.asarray(batch["done"])
        success = np.asarray(batch["is_success"])
        _require_equal(done.dtype, np.dtype(bool), "reader done dtype")
        _require_equal(success.dtype, np.dtype(bool), "reader is_success dtype")
        if done.size != expected_frames or success.size != expected_frames:
            raise ConversionError("reader bool columns have unexpected row cardinality")
        done = done.reshape(-1)
        success = success.reshape(-1)

        expected_episode_index = np.repeat(
            np.arange(expected_episodes, dtype=np.int64), expected_steps
        )
        expected_frame_index = np.tile(
            np.arange(expected_steps, dtype=np.int64), expected_episodes
        )
        expected_global_index = np.arange(expected_frames, dtype=np.int64)
        expected_timestamp = expected_frame_index.astype(np.float32) / fps
        expected_done = np.zeros((expected_episodes, expected_steps), dtype=bool)
        expected_done[:, -1] = True
        expected_success = np.repeat(
            np.asarray(expected_success_labels, dtype=bool), expected_steps
        )
        exact_arrays = {
            "episode_index": (episode_index, expected_episode_index),
            "frame_index": (frame_index, expected_frame_index),
            "index": (global_index, expected_global_index),
            "task_index": (task_index, np.zeros(expected_frames, dtype=np.int64)),
            "done": (done, expected_done.reshape(-1)),
            "is_success": (success, expected_success),
        }
        for key, (actual, expected) in exact_arrays.items():
            if not np.array_equal(actual, expected):
                raise ConversionError(f"reader {key} values violate frozen protocol")
        if not np.allclose(timestamp, expected_timestamp, rtol=0.0, atol=1e-6):
            raise ConversionError("reader timestamps violate fps=20 frame alignment")
        if not np.isfinite(actions).all() or not np.isfinite(states).all():
            raise ConversionError("reader action/state values contain NaN or Inf")

        sample_indices = [0, expected_frames - 1]
        expected_image_tensor_shape = (
            image_shape[2],
            image_shape[0],
            image_shape[1],
        )
        for sample_index in sample_indices:
            sample = dataset[sample_index]
            for key, expected_shape in {
                "actions": (action_dim,),
                "state": (state_dim,),
                "image": expected_image_tensor_shape,
                "wrist_image": expected_image_tensor_shape,
            }.items():
                value = sample[key]
                _require_equal(
                    str(value.dtype), "torch.float32", f"reader sample {key} dtype"
                )
                _require_equal(
                    tuple(value.shape),
                    expected_shape,
                    f"reader sample {key} shape",
                )
            for key in ("done", "is_success"):
                _require_equal(
                    str(sample[key].dtype),
                    "torch.bool",
                    f"reader sample {key} dtype",
                )
    finally:
        del dataset
        gc.collect()

    return {
        "reader": "lerobot.common.datasets.lerobot_dataset.LeRobotDataset",
        "reader_reload_verified": True,
        "schema_dtype_verified": True,
        "episodes": expected_episodes,
        "rows": expected_frames,
        "fps": fps,
        "sample_indices": [0, expected_frames - 1],
    }


def _ensure_disjoint_paths(run_dir: Path, output_root: Path) -> None:
    try:
        output_root.relative_to(run_dir)
    except ValueError:
        pass
    else:
        raise ConversionError(
            "output_root must not be inside the immutable run directory"
        )
    try:
        run_dir.relative_to(output_root)
    except ValueError:
        pass
    else:
        raise ConversionError(
            "output_root must not contain the immutable run directory"
        )


def _ensure_output_scope(
    output_root: Path, *, allow_output_outside_task_data: bool
) -> None:
    if allow_output_outside_task_data:
        return
    try:
        relative = output_root.relative_to(DEFAULT_OUTPUT_BASE)
    except ValueError as exc:
        raise ConversionError(
            "output_root must be inside task9_recap/data; "
            "tests may opt in with allow_output_outside_task_data=True"
        ) from exc
    if not relative.parts:
        raise ConversionError("output_root must be a child of task9_recap/data")


def _nearest_existing_ancestor(path: Path) -> Path:
    candidate = path
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise ConversionError(f"no existing ancestor for output path: {path}")
        candidate = parent
    if not candidate.is_dir():
        raise ConversionError(f"output ancestor is not a directory: {candidate}")
    return candidate


def _check_disk_capacity(
    plan: ConversionPlan, output_root: Path
) -> dict[str, int | str]:
    raw_bytes = 0
    for source in plan.episodes:
        try:
            raw_bytes += source.path.stat().st_size
        except FileNotFoundError as exc:
            raise ConversionError(f"raw pickle disappeared: {source.path}") from exc
    estimated_output_bytes = (
        raw_bytes * RAW_TO_OUTPUT_RATIO_NUMERATOR + RAW_TO_OUTPUT_RATIO_DENOMINATOR - 1
    ) // RAW_TO_OUTPUT_RATIO_DENOMINATOR
    required_free_bytes = estimated_output_bytes + MIN_FREE_RESERVE_BYTES
    disk_root = _nearest_existing_ancestor(output_root.parent)
    free_bytes = shutil.disk_usage(disk_root).free
    if free_bytes < required_free_bytes:
        raise ConversionError(
            "insufficient free disk for conversion: "
            f"free={free_bytes}, required={required_free_bytes}, "
            f"raw={raw_bytes}, output_ancestor={disk_root}"
        )
    return {
        "output_ancestor": str(disk_root),
        "raw_bytes": raw_bytes,
        "estimated_output_bytes": estimated_output_bytes,
        "minimum_reserve_bytes": MIN_FREE_RESERVE_BYTES,
        "required_free_bytes": required_free_bytes,
        "free_bytes_before_conversion": free_bytes,
    }


def convert_plan(
    plan: ConversionPlan,
    output_root: str | Path,
    *,
    tag: str = DEFAULT_TAG,
    fps: int = DEFAULT_FPS,
    image_writer_threads: int = 4,
    image_writer_processes: int = 0,
    writer_factory: Callable[[], Any] = _default_writer_factory,
    verify_written: bool = True,
    allow_output_outside_task_data: bool = False,
) -> Path:
    """Execute a checked plan into an atomic, non-overwriting output root."""
    requested_output_root = Path(output_root).expanduser()
    if requested_output_root.is_symlink():
        raise FileExistsError(f"refusing symlink output: {requested_output_root}")
    output_root = requested_output_root.resolve()
    _ensure_output_scope(
        output_root, allow_output_outside_task_data=allow_output_outside_task_data
    )
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(f"refusing to reuse existing output: {output_root}")
    _ensure_disjoint_paths(plan.run_dir, output_root)
    if fps != DEFAULT_FPS:
        raise ConversionError(f"Goal-9 frozen protocol requires fps=20, got {fps}")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag) is None:
        raise ConversionError(f"invalid dataset tag: {tag!r}")
    if image_writer_threads < 0 or image_writer_processes < 0:
        raise ConversionError("image writer worker counts must be non-negative")
    if image_writer_processes > 0 and image_writer_threads == 0:
        raise ConversionError(
            "image_writer_threads must be positive when processes are enabled"
        )
    _require_equal(
        _sha256_file(plan.validation_json),
        plan.validation_sha256,
        "validation JSON changed after plan construction",
    )
    for repeat_id, config_sha256 in plan.repeat_config_sha256.items():
        if re.fullmatch(r"[0-9a-f]{64}", config_sha256) is None:
            raise ConversionError(
                f"repeat {repeat_id} has invalid resolved config SHA256"
            )
    if plan.profile.name == "main":
        _require_equal(
            plan.checkpoint_verification.get("sha256"),
            OFFICIAL_SFT_SHA256,
            "formal conversion official SFT SHA256",
        )
        _require_equal(
            set(plan.repeat_config_sha256),
            set(range(8)),
            "formal conversion resolved config ids",
        )
        if not verify_written:
            raise ConversionError(
                "formal conversion cannot disable LeRobot reader verification"
            )
        expected_split_counts = {
            "value_train": 300,
            "value_val": 50,
            "holdout": 50,
        }
        actual_split_counts = Counter(source.split for source in plan.episodes)
        _require_equal(
            dict(actual_split_counts),
            expected_split_counts,
            "formal conversion split cardinalities",
        )
    disk_gate = _check_disk_capacity(plan, output_root)

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.partial-", dir=output_root.parent)
    )
    try:
        sources_by_split = {
            split: [source for source in plan.episodes if source.split == split]
            for split in SPLIT_ORDER
        }
        action_signatures_by_state: defaultdict[str, set[str]] = defaultdict(set)
        hf_table_release_count = 0
        split_summaries: dict[str, dict[str, Any]] = {}
        total_frames = 0
        for split in SPLIT_ORDER:
            sources = sources_by_split[split]
            if not sources:
                split_summaries[split] = {
                    "dataset_root": split,
                    "repeat_ids": [],
                    "episodes": 0,
                    "frames": 0,
                    "stable_success_count": 0,
                    "reader_verification": {
                        "reader_reload_verified": False,
                        "reason": "empty split",
                        "rows": 0,
                    },
                }
                continue
            split_root = staging_root / split
            writer = writer_factory()
            finalized = False
            provenance_rows: list[dict[str, Any]] = []
            try:
                writer.create(
                    repo_id=str(split_root),
                    robot_type="libero",
                    fps=fps,
                    image_writer_threads=image_writer_threads,
                    image_writer_processes=image_writer_processes,
                    image_shape=plan.image_shape,
                    state_dim=plan.state_dim,
                    action_dim=plan.action_dim,
                    has_image=True,
                    wrist_image_keys={"wrist_image": plan.image_shape},
                    extra_view_image_keys=None,
                    has_intervene_flag=False,
                    has_segment_id=False,
                )
                for local_episode_index, source in enumerate(sources):
                    converted = convert_episode(
                        source,
                        expected_steps=plan.expected_steps,
                        stable_steps=plan.stable_steps,
                        action_dim=plan.action_dim,
                        state_dim=plan.state_dim,
                        image_shape=plan.image_shape,
                        instruction=plan.instruction,
                    )
                    action_signature = converted.provenance["action_trajectory_sha256"]
                    signatures = action_signatures_by_state[source.state_id]
                    if action_signature in signatures:
                        raise ConversionError(
                            "duplicate action trajectory for the same reset state: "
                            f"state_id={source.state_id}, repeat_id={source.repeat_id}"
                        )
                    signatures.add(action_signature)
                    writer.add_episode(converted.frames)
                    if not _release_in_memory_episode_table(writer):
                        raise ConversionError("hf_dataset release was not confirmed")
                    hf_table_release_count += 1
                    provenance = {
                        **converted.provenance,
                        "split": split,
                        "episode_index": local_episode_index,
                        "fps": fps,
                        "checkpoint_sha256": plan.checkpoint_verification["sha256"],
                        "validation_sha256": plan.validation_sha256,
                        "repeat_resolved_config_sha256": (
                            plan.repeat_config_sha256[source.repeat_id]
                        ),
                    }
                    provenance_rows.append(provenance)
                    if (local_episode_index + 1) % 10 == 0 or (
                        local_episode_index + 1 == len(sources)
                    ):
                        print(
                            f"[{split}] converted {local_episode_index + 1}/"
                            f"{len(sources)} episodes",
                            flush=True,
                        )
                    del converted
                    gc.collect()
                writer.finalize()
                finalized = True
            finally:
                if not finalized and getattr(writer, "dataset", None) is not None:
                    writer.finalize()

            split_frames = len(sources) * plan.expected_steps
            if verify_written:
                reader_verification = _verify_written_split(
                    split_root,
                    expected_episodes=len(sources),
                    expected_frames=split_frames,
                    expected_steps=plan.expected_steps,
                    action_dim=plan.action_dim,
                    state_dim=plan.state_dim,
                    image_shape=plan.image_shape,
                    expected_success_labels=[
                        bool(row["stable_success"]) for row in provenance_rows
                    ],
                    fps=fps,
                    instruction=plan.instruction,
                )
            else:
                reader_verification = {
                    "reader_reload_verified": False,
                    "reason": "explicitly disabled for a non-main test conversion",
                    "rows": split_frames,
                }
            _write_jsonl(
                split_root / "meta" / "rollout_episodes.jsonl", provenance_rows
            )
            stable_success_count = sum(
                bool(row["stable_success"]) for row in provenance_rows
            )
            split_summaries[split] = {
                "dataset_root": split,
                "repeat_ids": sorted({source.repeat_id for source in sources}),
                "episodes": len(sources),
                "frames": split_frames,
                "stable_success_count": stable_success_count,
                "stable_success_rate": stable_success_count / len(sources),
                "provenance": f"{split}/meta/rollout_episodes.jsonl",
                "reader_verification": reader_verification,
            }
            total_frames += split_frames

        _require_equal(
            len(action_signatures_by_state),
            plan.profile.states,
            "action signature reset-state count",
        )
        bad_signature_counts = {
            state_id: len(signatures)
            for state_id, signatures in action_signatures_by_state.items()
            if len(signatures) != plan.profile.repeats
        }
        if bad_signature_counts:
            raise ConversionError(
                "each reset state must have one unique action trajectory per repeat: "
                f"{bad_signature_counts}"
            )
        _require_equal(
            hf_table_release_count,
            len(plan.episodes),
            "hf_dataset release count",
        )

        manifest = {
            "schema": CONVERTER_SCHEMA,
            "tag": tag,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "output_root": str(output_root),
            "source": {
                "run_dir": str(plan.run_dir),
                "validation_json": str(plan.validation_json),
                "validation_sha256": plan.validation_sha256,
                "profile": plan.profile.name,
                "repeat_resolved_config_sha256": {
                    str(key): value
                    for key, value in sorted(plan.repeat_config_sha256.items())
                },
            },
            "checkpoint": dict(plan.checkpoint_verification),
            "disk_gate": disk_gate,
            "protocol": {
                "task": GOAL9_TASK,
                "instruction": plan.instruction,
                "fps": fps,
                "fps_provenance": (
                    "explicit frozen Goal-9 protocol; standard LIBERO control_freq=20"
                ),
                "low_level_steps_per_episode": plan.expected_steps,
                "stable_window_low_level_steps": plan.stable_steps,
                "action_dim": plan.action_dim,
                "state_dim": plan.state_dim,
                "image_shape_hwc": list(plan.image_shape),
                "transition_alignment": "observation[t], action[t], info/done[t+1]",
                "terminal_observation_emitted": False,
                "training_success_label": "strict trailing stable_success",
                "raw_content_sha256_in_provenance": True,
                "action_trajectory_signature": "sha256(float32-little-endian-v1)",
                "action_trajectory_uniqueness_per_state": plan.profile.repeats,
            },
            "split_policy": {
                "value_train": "repeat_id in [0, 5]",
                "value_val": "repeat_id == 6",
                "holdout": "repeat_id == 7",
            },
            "repeat_seeds": {
                str(key): value for key, value in sorted(plan.repeat_seeds.items())
            },
            "lerobot": {
                "version": _lerobot_version(),
                "writer": "rlinf.data.lerobot_writer.LeRobotDatasetWriter",
                "robot_type": "libero",
                "image_writer_threads": image_writer_threads,
                "image_writer_processes": image_writer_processes,
                "reader_reload_verification_enabled": verify_written,
                "cumulative_hf_table_released_per_episode": (
                    hf_table_release_count == len(plan.episodes)
                ),
                "hf_table_release_count": hf_table_release_count,
            },
            "splits": split_summaries,
            "totals": {
                "episodes": len(plan.episodes),
                "frames": total_frames,
            },
        }
        _require_equal(
            manifest["totals"]["episodes"],
            plan.profile.episodes,
            "output total episodes",
        )
        _require_equal(
            manifest["totals"]["frames"],
            plan.profile.episodes * plan.expected_steps,
            "output total frames",
        )
        _atomic_write_json(staging_root / "conversion_manifest.json", manifest)

        if output_root.exists() or output_root.is_symlink():
            raise FileExistsError(
                f"output appeared during conversion; refusing to overwrite: {output_root}"
            )
        staging_root.rename(output_root)
        return output_root
    except BaseException:
        if staging_root.exists():
            shutil.rmtree(staging_root)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a completed, trusted Goal-9 raw rollout run to three "
            "episode-disjoint LeRobot datasets."
        )
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--validation-json",
        default=None,
        help="Defaults to <run-dir>/validation/validation_summary.json.",
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--profile", choices=sorted(PROFILE_SPECS), default="main")
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--fps", type=int, choices=(DEFAULT_FPS,), default=DEFAULT_FPS)
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--image-writer-processes", type=int, default=0)
    parser.add_argument(
        "--allow-output-outside-task-data",
        action="store_true",
        help="Test/debug only: allow output outside task9_recap/data.",
    )
    parser.add_argument(
        "--verify-checkpoint-sha256",
        action="store_true",
        help=(
            "Rehash the multi-GB checkpoint (recommended before a formal main "
            "conversion). By default the converter verifies the collection's "
            "SHA cache plus file size and mtime."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        output_root = Path(args.output_root).expanduser()
        if output_root.exists() or output_root.is_symlink():
            raise FileExistsError(f"refusing to reuse existing output: {output_root}")
        plan = build_conversion_plan(
            args.run_dir,
            validation_json=args.validation_json,
            profile=args.profile,
            verify_checkpoint_sha256=args.verify_checkpoint_sha256,
        )
        result = convert_plan(
            plan,
            output_root,
            tag=args.tag,
            fps=args.fps,
            image_writer_threads=args.image_writer_threads,
            image_writer_processes=args.image_writer_processes,
            allow_output_outside_task_data=args.allow_output_outside_task_data,
        )
    except (ConversionError, FileExistsError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"conversion complete: {result}")
    print(f"manifest: {result / 'conversion_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
