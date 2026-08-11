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

"""Validate raw Goal-9 rollout pickles produced by ``CollectEpisode``.

The current RLinf ``CollectEpisode`` pickle schema is state aligned: an
episode with ``N`` actions contains ``N + 1`` observations, rewards,
termination flags, truncation flags, and info dictionaries. Index zero is the
reset state; transition ``i`` uses observation ``i`` and the post-step info at
``i + 1``.

This tool deliberately treats ``info[\"episode\"][\"success_at_end\"]`` as
the source of truth. The pickle's top-level ``success`` is sticky
``success_once`` and therefore cannot distinguish a stable terminal placement
from a placement that is later broken.

Only load pickle files produced by a trusted collector. Python pickle is not a
safe interchange format for untrusted input.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - RLinf environments include torch.
    torch = None


REQUIRED_EPISODE_FIELDS = (
    "rank",
    "env_idx",
    "episode_id",
    "step",
    "success",
    "observations",
    "actions",
    "rewards",
    "terminated",
    "truncated",
    "infos",
)
DEFAULT_OBSERVATION_KEYS = (
    "main_images",
    "wrist_images",
    "states",
    "task_descriptions",
)
STATE_ALIGNED_FIELDS = (
    "observations",
    "rewards",
    "terminated",
    "truncated",
    "infos",
)


@dataclass
class EpisodeValidation:
    """Validation result for one raw episode file."""

    path: str
    valid: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rank: int | None = None
    env_idx: int | None = None
    episode_id: int | None = None
    collector_step: int | None = None
    num_steps: int | None = None
    action_dim: int | None = None
    collector_success: bool | None = None
    success_once: bool | None = None
    first_success_step: int | None = None
    final_success: bool | None = None
    stable_success: bool | None = None
    stable_success_step: int | None = None
    lost_after_success: bool | None = None
    restricted_completion_steps: int | None = None
    trailing_success_steps: int | None = None
    state_id: str | None = None

    def csv_row(self) -> dict[str, Any]:
        """Return a flat representation suitable for a CSV report."""
        row = asdict(self)
        row["errors"] = " | ".join(self.errors)
        row["warnings"] = " | ".join(self.warnings)
        return row


def _is_torch_tensor(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def _as_numpy(value: Any) -> np.ndarray:
    if _is_torch_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(value)


def _scalar(value: Any, *, field_name: str) -> Any:
    """Convert a numpy/torch/Python scalar and reject non-scalar values."""
    if isinstance(value, (str, bytes, bool, int, float, np.generic)):
        return value.item() if isinstance(value, np.generic) else value
    array = _as_numpy(value)
    if array.size != 1:
        raise ValueError(f"{field_name} must be scalar, got shape {array.shape}")
    return array.reshape(-1)[0].item()


def _bool_scalar(value: Any, *, field_name: str) -> bool:
    return bool(_scalar(value, field_name=field_name))


def _int_scalar(value: Any, *, field_name: str) -> int:
    scalar = _scalar(value, field_name=field_name)
    if isinstance(scalar, bool):
        raise ValueError(f"{field_name} must be an integer, got bool")
    try:
        integer = int(scalar)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be an integer, got {scalar!r}") from exc
    if isinstance(scalar, (float, np.floating)) and not float(scalar).is_integer():
        raise ValueError(f"{field_name} must be an integer, got {scalar!r}")
    return integer


def _sequence(value: Any, *, field_name: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{field_name} must be a list or tuple, got {type(value).__name__}"
        )
    return value


def _nonfinite_messages(
    value: Any,
    path: str,
    *,
    max_messages: int = 4,
) -> list[str]:
    """Return concise paths/counts for floating NaN or Inf values."""
    messages: list[str] = []

    def visit(item: Any, item_path: str) -> None:
        if len(messages) >= max_messages:
            return
        if _is_torch_tensor(item):
            if item.is_floating_point() or item.is_complex():
                finite = torch.isfinite(item)
                if not bool(finite.all().item()):
                    count = int((~finite).sum().item())
                    messages.append(f"{item_path} contains {count} NaN/Inf value(s)")
            return
        if isinstance(item, np.ndarray):
            if item.dtype.kind in "fc" and not np.isfinite(item).all():
                count = int((~np.isfinite(item)).sum())
                messages.append(f"{item_path} contains {count} NaN/Inf value(s)")
            elif item.dtype.kind == "O":
                for index, nested in enumerate(item.reshape(-1).tolist()):
                    visit(nested, f"{item_path}[{index}]")
                    if len(messages) >= max_messages:
                        break
            return
        if isinstance(item, dict):
            for key, nested in item.items():
                visit(nested, f"{item_path}.{key}")
                if len(messages) >= max_messages:
                    break
            return
        if isinstance(item, (list, tuple)):
            for index, nested in enumerate(item):
                visit(nested, f"{item_path}[{index}]")
                if len(messages) >= max_messages:
                    break
            return
        if isinstance(item, (float, np.floating)) and not math.isfinite(float(item)):
            messages.append(f"{item_path} is NaN/Inf")

    visit(value, path)
    return messages


def _resolve_path(value: Any, dotted_path: str) -> Any:
    current = value
    for part in dotted_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, (list, tuple)) and part.isdigit():
            current = current[int(part)]
        else:
            raise KeyError(dotted_path)
    return current


def _find_named_value(value: Any, key: str) -> Any:
    """Find the first named value in nested dictionaries/lists."""
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for nested in value.values():
            try:
                return _find_named_value(nested, key)
            except KeyError:
                continue
    elif isinstance(value, (list, tuple)):
        for nested in value:
            try:
                return _find_named_value(nested, key)
            except KeyError:
                continue
    raise KeyError(key)


def _extract_named_bool(info: Any, key: str) -> bool | None:
    if not isinstance(info, dict):
        return None

    preferred_paths = (
        f"episode.{key}",
        f"final_info.episode.{key}",
        f"final_info.{key}",
        key,
    )
    for path in preferred_paths:
        try:
            value = _resolve_path(info, path)
        except (KeyError, IndexError):
            continue
        try:
            return _bool_scalar(value, field_name=path)
        except (TypeError, ValueError):
            return None

    try:
        value = _find_named_value(info, key)
        return _bool_scalar(value, field_name=key)
    except (KeyError, TypeError, ValueError):
        return None


def _update_hash(hasher: Any, value: Any) -> None:
    """Hash nested observation values with explicit type/shape boundaries."""
    if _is_torch_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        hasher.update(b"array\0")
        hasher.update(str(array.dtype).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(json.dumps(array.shape).encode("ascii"))
        hasher.update(b"\0")
        if array.dtype.kind == "O":
            _update_hash(hasher, array.tolist())
        else:
            hasher.update(array.tobytes())
        return
    if isinstance(value, dict):
        hasher.update(b"dict\0")
        for key in sorted(value, key=str):
            _update_hash(hasher, str(key))
            _update_hash(hasher, value[key])
        return
    if isinstance(value, (list, tuple)):
        hasher.update(b"list\0")
        for nested in value:
            _update_hash(hasher, nested)
        return
    if isinstance(value, bytes):
        hasher.update(b"bytes\0" + value)
        return
    if isinstance(value, np.generic):
        value = value.item()
    hasher.update(type(value).__name__.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(repr(value).encode("utf-8"))
    hasher.update(b"\0")


def initial_observation_fingerprint(observation: Any) -> str:
    """Return the canonical reset-state fingerprint used by Goal-9 tools."""
    if not isinstance(observation, dict):
        raise ValueError("initial observation is not a dictionary")
    selected = {
        key: observation[key]
        for key in (
            "main_images",
            "wrist_images",
            "extra_view_images",
            "states",
            "task_descriptions",
        )
        if key in observation
    }
    if not selected:
        raise ValueError("initial observation has no fingerprintable fields")
    hasher = hashlib.sha256()
    _update_hash(hasher, selected)
    return f"obs_sha256:{hasher.hexdigest()}"


def _explicit_state_id(episode: dict[str, Any], state_id_key: str) -> str:
    scopes: list[Any] = [episode]
    observations = episode.get("observations")
    infos = episode.get("infos")
    if isinstance(observations, (list, tuple)) and observations:
        scopes.append(observations[0])
    if isinstance(infos, (list, tuple)):
        scopes.extend(infos[:2])

    for scope in scopes:
        try:
            value = (
                _resolve_path(scope, state_id_key)
                if "." in state_id_key
                else _find_named_value(scope, state_id_key)
            )
        except (KeyError, IndexError):
            continue
        scalar = _scalar(value, field_name=state_id_key)
        return str(scalar)
    raise ValueError(f"state id key {state_id_key!r} was not found")


def _trailing_true_count(values: Sequence[bool]) -> int:
    count = 0
    for value in reversed(values):
        if not value:
            break
        count += 1
    return count


def validate_episode(
    path: str | Path,
    *,
    expected_action_dim: int = 7,
    expected_steps: int | None = None,
    stable_steps: int = 25,
    required_observation_keys: Sequence[str] = DEFAULT_OBSERVATION_KEYS,
    state_id_key: str | None = None,
) -> EpisodeValidation:
    """Validate one trusted ``CollectEpisode`` pickle.

    Args:
        path: Pickle file to validate.
        expected_action_dim: Required flattened low-level action dimension.
        expected_steps: Optional exact episode length in low-level steps.
        stable_steps: Number of final consecutive successful low-level steps
            required for ``stable_success``.
        required_observation_keys: Keys required in every observation.
        state_id_key: Optional explicit state-id key. If omitted, an exact hash
            of the initial observation is used.

    Returns:
        Per-episode validation and recomputed success metrics.
    """
    path = Path(path)
    result = EpisodeValidation(path=str(path))
    if stable_steps <= 0:
        result.errors.append(f"stable_steps must be positive, got {stable_steps}")
        return result

    try:
        with path.open("rb") as file:
            episode = pickle.load(file)  # noqa: S301 - input must be trusted.
    except Exception as exc:  # Keep one corrupt file from aborting the audit.
        result.errors.append(f"failed to load pickle: {type(exc).__name__}: {exc}")
        return result

    if not isinstance(episode, dict):
        result.errors.append(
            f"pickle root must be a dictionary, got {type(episode).__name__}"
        )
        return result

    missing_fields = [key for key in REQUIRED_EPISODE_FIELDS if key not in episode]
    if missing_fields:
        result.errors.append(f"missing required field(s): {', '.join(missing_fields)}")

    for key, attr in (
        ("rank", "rank"),
        ("env_idx", "env_idx"),
        ("episode_id", "episode_id"),
        ("step", "collector_step"),
    ):
        if key not in episode:
            continue
        try:
            setattr(result, attr, _int_scalar(episode[key], field_name=key))
        except (TypeError, ValueError) as exc:
            result.errors.append(str(exc))

    if "success" in episode:
        try:
            result.collector_success = _bool_scalar(
                episode["success"], field_name="success"
            )
        except (TypeError, ValueError) as exc:
            result.errors.append(str(exc))

    sequences: dict[str, Sequence[Any]] = {}
    for field_name in ("actions", *STATE_ALIGNED_FIELDS):
        if field_name not in episode:
            continue
        try:
            sequences[field_name] = _sequence(
                episode[field_name], field_name=field_name
            )
        except ValueError as exc:
            result.errors.append(str(exc))

    actions = sequences.get("actions")
    if actions is None:
        result.valid = False
        return result
    result.num_steps = len(actions)
    if not actions:
        result.errors.append("actions must contain at least one transition")
    if expected_steps is not None and len(actions) != expected_steps:
        result.errors.append(
            f"expected {expected_steps} low-level steps, found {len(actions)}"
        )

    expected_state_length = len(actions) + 1
    for field_name in STATE_ALIGNED_FIELDS:
        sequence = sequences.get(field_name)
        if sequence is not None and len(sequence) != expected_state_length:
            result.errors.append(
                f"{field_name} length must be actions + 1 "
                f"({expected_state_length}), found {len(sequence)}"
            )

    action_dims: set[int] = set()
    for index, action in enumerate(actions):
        try:
            array = _as_numpy(action)
        except Exception as exc:
            result.errors.append(f"actions[{index}] is not array-like: {exc}")
            continue
        if array.dtype.kind not in "biufc":
            result.errors.append(
                f"actions[{index}] must be numeric, got dtype {array.dtype}"
            )
            continue
        action_dims.add(int(array.size))
        result.errors.extend(_nonfinite_messages(action, f"actions[{index}]"))
    if len(action_dims) == 1:
        result.action_dim = next(iter(action_dims))
    elif action_dims:
        result.errors.append(f"inconsistent action dimensions: {sorted(action_dims)}")
    if result.action_dim is not None and result.action_dim != expected_action_dim:
        result.errors.append(
            f"expected action_dim={expected_action_dim}, found {result.action_dim}"
        )

    observations = sequences.get("observations")
    if observations is not None:
        missing_obs: dict[str, list[int]] = {
            key: [] for key in required_observation_keys
        }
        for index, observation in enumerate(observations):
            if not isinstance(observation, dict):
                result.errors.append(
                    f"observations[{index}] must be a dictionary, "
                    f"got {type(observation).__name__}"
                )
                continue
            for key in required_observation_keys:
                if key not in observation or observation[key] is None:
                    missing_obs[key].append(index)
            result.errors.extend(
                _nonfinite_messages(observation, f"observations[{index}]")
            )
        for key, indices in missing_obs.items():
            if indices:
                preview = ",".join(str(index) for index in indices[:5])
                suffix = "..." if len(indices) > 5 else ""
                result.errors.append(
                    f"observation key {key!r} missing at indices {preview}{suffix}"
                )

    rewards = sequences.get("rewards")
    if rewards is not None:
        for index, reward in enumerate(rewards):
            try:
                _scalar(reward, field_name=f"rewards[{index}]")
            except (TypeError, ValueError) as exc:
                result.errors.append(str(exc))
            result.errors.extend(_nonfinite_messages(reward, f"rewards[{index}]"))

    for field_name in ("terminated", "truncated"):
        flags = sequences.get(field_name)
        if flags is None:
            continue
        for index, flag_value in enumerate(flags):
            try:
                _bool_scalar(flag_value, field_name=f"{field_name}[{index}]")
            except (TypeError, ValueError) as exc:
                result.errors.append(str(exc))

    infos = sequences.get("infos")
    if infos is not None:
        result.errors.extend(_nonfinite_messages(infos, "infos"))

    if (
        sequences.get("terminated") is not None
        and sequences.get("truncated") is not None
        and len(sequences["terminated"]) == expected_state_length
        and len(sequences["truncated"]) == expected_state_length
        and actions
    ):
        try:
            terminal_flag = _bool_scalar(
                sequences["terminated"][-1], field_name="terminated[-1]"
            )
            truncation_flag = _bool_scalar(
                sequences["truncated"][-1], field_name="truncated[-1]"
            )
            if not (terminal_flag or truncation_flag):
                result.errors.append(
                    "final transition is neither terminated nor truncated"
                )
        except (TypeError, ValueError):
            pass

    success_series: list[bool] = []
    if infos is not None and len(infos) == expected_state_length:
        missing_success_steps: list[int] = []
        inconsistent_once_steps: list[int] = []
        running_success = False
        for action_index, info in enumerate(infos[1:]):
            success = _extract_named_bool(info, "success_at_end")
            if success is None:
                missing_success_steps.append(action_index + 1)
                continue
            success_series.append(success)
            running_success = running_success or success
            recorded_once = _extract_named_bool(info, "success_once")
            if recorded_once is not None and recorded_once != running_success:
                inconsistent_once_steps.append(action_index + 1)
        if missing_success_steps:
            preview = ",".join(str(step) for step in missing_success_steps[:8])
            suffix = "..." if len(missing_success_steps) > 8 else ""
            result.errors.append(
                "missing scalar infos[*].episode.success_at_end at low-level "
                f"step(s) {preview}{suffix}"
            )
        if inconsistent_once_steps:
            preview = ",".join(str(step) for step in inconsistent_once_steps[:8])
            suffix = "..." if len(inconsistent_once_steps) > 8 else ""
            result.warnings.append(
                "recorded success_once disagrees with cumulative success_at_end "
                f"at step(s) {preview}{suffix}"
            )

    if len(success_series) == len(actions) and actions:
        result.success_once = any(success_series)
        result.first_success_step = (
            success_series.index(True) + 1 if result.success_once else None
        )
        result.final_success = success_series[-1]
        result.trailing_success_steps = _trailing_true_count(success_series)
        result.stable_success = result.trailing_success_steps >= stable_steps
        if result.stable_success:
            trailing_start_step = (
                len(success_series) - result.trailing_success_steps + 1
            )
            result.stable_success_step = trailing_start_step + stable_steps - 1
        result.lost_after_success = bool(
            result.success_once and not result.stable_success
        )
        result.restricted_completion_steps = (
            result.stable_success_step if result.stable_success else len(actions)
        )
        if (
            result.collector_success is not None
            and result.collector_success != result.success_once
        ):
            result.warnings.append(
                "top-level collector success disagrees with recomputed success_once"
            )

    if observations is not None and observations:
        try:
            result.state_id = (
                _explicit_state_id(episode, state_id_key)
                if state_id_key
                else initial_observation_fingerprint(observations[0])
            )
        except (TypeError, ValueError) as exc:
            result.warnings.append(f"could not determine state_id: {exc}")

    result.valid = not result.errors
    return result


def discover_pickles(inputs: Iterable[str | Path]) -> list[Path]:
    """Resolve input files/directories to a deterministic pickle list."""
    paths: set[Path] = set()
    for raw_path in inputs:
        path = Path(raw_path)
        if path.is_file():
            if path.suffix == ".pkl":
                paths.add(path.resolve())
        elif path.is_dir():
            paths.update(candidate.resolve() for candidate in path.rglob("*.pkl"))
    return sorted(paths, key=lambda item: str(item))


def _mean(values: Iterable[int | float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def validate_rollouts(
    inputs: Iterable[str | Path],
    *,
    expected_action_dim: int = 7,
    expected_steps: int | None = None,
    stable_steps: int = 25,
    required_observation_keys: Sequence[str] = DEFAULT_OBSERVATION_KEYS,
    state_id_key: str | None = None,
    expected_episodes: int | None = None,
    expected_state_repeats: int | None = None,
    expected_unique_states: int | None = None,
) -> dict[str, Any]:
    """Validate a collection and return a JSON-serializable summary."""
    files = discover_pickles(inputs)
    results = [
        validate_episode(
            path,
            expected_action_dim=expected_action_dim,
            expected_steps=expected_steps,
            stable_steps=stable_steps,
            required_observation_keys=required_observation_keys,
            state_id_key=state_id_key,
        )
        for path in files
    ]

    global_errors: list[str] = []
    global_warnings: list[str] = []
    if not files:
        global_errors.append("no .pkl rollout files were found")
    if expected_episodes is not None and len(files) != expected_episodes:
        global_errors.append(
            f"expected {expected_episodes} episode file(s), found {len(files)}"
        )

    state_counts = Counter(
        result.state_id for result in results if result.state_id is not None
    )
    missing_state_ids = sum(result.state_id is None for result in results)
    if expected_state_repeats is not None:
        if expected_state_repeats <= 0:
            global_errors.append("expected_state_repeats must be positive")
        if missing_state_ids:
            global_errors.append(
                f"cannot verify state repeats: {missing_state_ids} episode(s) "
                "have no state_id"
            )
        mismatched = {
            state_id: count
            for state_id, count in state_counts.items()
            if count != expected_state_repeats
        }
        if mismatched:
            preview = ", ".join(
                f"{state_id}={count}"
                for state_id, count in sorted(mismatched.items())[:8]
            )
            suffix = " ..." if len(mismatched) > 8 else ""
            global_errors.append(
                f"expected every state to repeat {expected_state_repeats} time(s); "
                f"mismatches: {preview}{suffix}"
            )
        if (
            expected_episodes is not None
            and expected_state_repeats > 0
            and expected_episodes % expected_state_repeats != 0
        ):
            global_warnings.append(
                "expected_episodes is not divisible by expected_state_repeats"
            )

    if (
        expected_unique_states is not None
        and len(state_counts) != expected_unique_states
    ):
        global_errors.append(
            f"expected {expected_unique_states} unique state(s), "
            f"found {len(state_counts)}"
        )

    metric_results = [result for result in results if result.success_once is not None]

    def count_true(attribute: str) -> int:
        return sum(bool(getattr(result, attribute)) for result in metric_results)

    metric_count = len(metric_results)
    success_once_count = count_true("success_once")
    final_success_count = count_true("final_success")
    stable_success_count = count_true("stable_success")
    lost_after_success_count = count_true("lost_after_success")
    aggregate = {
        "metric_episode_count": metric_count,
        "success_once_count": success_once_count,
        "success_once_rate": success_once_count / metric_count
        if metric_count
        else None,
        "final_success_count": final_success_count,
        "final_success_rate": final_success_count / metric_count
        if metric_count
        else None,
        "stable_success_count": stable_success_count,
        "stable_success_rate": stable_success_count / metric_count
        if metric_count
        else None,
        "lost_after_success_count": lost_after_success_count,
        "lost_after_success_rate": lost_after_success_count / metric_count
        if metric_count
        else None,
        "mean_first_success_step": _mean(
            result.first_success_step for result in metric_results
        ),
        "mean_stable_success_step": _mean(
            result.stable_success_step for result in metric_results
        ),
        "mean_restricted_completion_steps": _mean(
            result.restricted_completion_steps for result in metric_results
        ),
        "step_count_histogram": dict(
            sorted(
                Counter(
                    result.num_steps
                    for result in results
                    if result.num_steps is not None
                ).items()
            )
        ),
        "action_dim_histogram": dict(
            sorted(
                Counter(
                    result.action_dim
                    for result in results
                    if result.action_dim is not None
                ).items()
            )
        ),
    }

    invalid_count = sum(not result.valid for result in results)
    summary = {
        "schema": "rlinf_collect_episode_pickle_v1",
        "config": {
            "expected_action_dim": expected_action_dim,
            "expected_steps": expected_steps,
            "stable_steps": stable_steps,
            "required_observation_keys": list(required_observation_keys),
            "state_id_source": state_id_key or "initial_observation_sha256",
            "expected_episodes": expected_episodes,
            "expected_state_repeats": expected_state_repeats,
            "expected_unique_states": expected_unique_states,
        },
        "overall_valid": invalid_count == 0 and not global_errors,
        "episode_count": len(results),
        "valid_episode_count": len(results) - invalid_count,
        "invalid_episode_count": invalid_count,
        "global_errors": global_errors,
        "global_warnings": global_warnings,
        "aggregate": aggregate,
        "state_counts": dict(sorted(state_counts.items())),
        "episodes": [asdict(result) for result in results],
    }
    return summary


def write_reports(
    summary: dict[str, Any],
    *,
    json_path: str | Path,
    csv_path: str | Path,
) -> None:
    """Write collection and per-episode reports."""
    json_path = Path(json_path)
    csv_path = Path(csv_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_tmp_path = json_path.with_suffix(json_path.suffix + ".tmp")
    csv_tmp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with json_tmp_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")
    json_tmp_path.replace(json_path)

    fieldnames = [
        field.name for field in EpisodeValidation.__dataclass_fields__.values()
    ]
    with csv_tmp_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for episode in summary["episodes"]:
            result = EpisodeValidation(**episode)
            writer.writerow(result.csv_row())
    csv_tmp_path.replace(csv_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate trusted RLinf CollectEpisode rollout pickles."
    )
    parser.add_argument("inputs", nargs="+", help="Pickle files or directories.")
    parser.add_argument(
        "--output-dir",
        default="validation",
        help="Report directory (default: ./validation).",
    )
    parser.add_argument("--expected-action-dim", type=int, default=7)
    parser.add_argument(
        "--expected-steps",
        type=int,
        default=None,
        help="Optional exact low-level episode length, e.g. 320.",
    )
    parser.add_argument("--stable-steps", type=int, default=25)
    parser.add_argument("--expected-episodes", type=int, default=None)
    parser.add_argument("--expected-state-repeats", type=int, default=None)
    parser.add_argument("--expected-unique-states", type=int, default=None)
    parser.add_argument(
        "--state-id-key",
        default=None,
        help=(
            "Optional scalar key/dotted path for reset-state identity. "
            "Without it, the initial observation is hashed exactly."
        ),
    )
    parser.add_argument(
        "--required-observation-key",
        action="append",
        dest="observation_keys",
        default=None,
        help="Repeat to override required observation keys.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    summary = validate_rollouts(
        args.inputs,
        expected_action_dim=args.expected_action_dim,
        expected_steps=args.expected_steps,
        stable_steps=args.stable_steps,
        required_observation_keys=args.observation_keys or DEFAULT_OBSERVATION_KEYS,
        state_id_key=args.state_id_key,
        expected_episodes=args.expected_episodes,
        expected_state_repeats=args.expected_state_repeats,
        expected_unique_states=args.expected_unique_states,
    )
    json_path = output_dir / "validation_summary.json"
    csv_path = output_dir / "validation_episodes.csv"
    write_reports(summary, json_path=json_path, csv_path=csv_path)

    aggregate = summary["aggregate"]
    print(
        "rollout validation: "
        f"episodes={summary['episode_count']} "
        f"valid={summary['valid_episode_count']} "
        f"invalid={summary['invalid_episode_count']} "
        f"success_once={aggregate['success_once_rate']} "
        f"final_success={aggregate['final_success_rate']} "
        f"stable_success={aggregate['stable_success_rate']}"
    )
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    if summary["global_errors"]:
        for error in summary["global_errors"]:
            print(f"ERROR: {error}", file=sys.stderr)
    return 0 if summary["overall_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
