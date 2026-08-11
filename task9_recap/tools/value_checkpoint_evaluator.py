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
"""Strict offline protocol for Goal-9 ValueNet checkpoint evaluation.

This module never loads a model, decodes an image, touches Ray, or reads the
holdout split. It validates prediction sidecars produced by a separate
inference adapter and computes value_val-only selection metrics.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    from task9_recap.tools.preflight_value_goal9 import (
        CHECKPOINT_INTERVAL,
        MAX_STEPS,
        PreflightError,
        PreflightSpec,
        _sha256,
        default_spec,
        validate_config,
        validate_gemma,
        validate_siglip,
    )
except ModuleNotFoundError:
    from preflight_value_goal9 import (
        CHECKPOINT_INTERVAL,
        MAX_STEPS,
        PreflightError,
        PreflightSpec,
        _sha256,
        default_spec,
        validate_config,
        validate_gemma,
        validate_siglip,
    )

TAG = "goal9_sft_r1"
PREDICTION_SCHEMA = "task9_recap_goal9_value_predictions_v1"
REPORT_SCHEMA = "task9_recap_goal9_value_checkpoint_evaluation_v1"
ADAPTER_NAME = "task9_recap_goal9_value_prediction_adapter_v1"
PREDICTION_FILE = "predictions.parquet"
PREDICTION_MANIFEST = "prediction_manifest.json"
RETURN_MIN = -639.0
RETURN_MAX = 0.0
MAE_IMPROVEMENT_GATE = 0.10
FORMAL_CANDIDATE_STEPS = tuple(
    range(CHECKPOINT_INTERVAL, MAX_STEPS + 1, CHECKPOINT_INTERVAL)
)

FORMAL_CONVERSION_MANIFEST_SHA256 = (
    "e837473dee534c388a748cd2b386ae5e12cc2a6d838b8da9ebdd2c2c2ab704e5"
)
FORMAL_TRAIN_RETURNS_SHA256 = (
    "f4570b171884bc2ddd0b76778ec3e2ec57474d9d29d2a80932b29a03779112a2"
)
FORMAL_VALUE_VAL_RETURNS_SHA256 = (
    "5c13a1f211fccd769c0484660c2f158a09f9e53629a3174f9d7d1957994aeccb"
)
FORMAL_VALUE_VAL_PROVENANCE_SHA256 = (
    "63c626fd74906050cec919b79ccae938c9598f9e69d6773462658e86ea3b765f"
)


class ValueEvaluationError(RuntimeError):
    """Raised when an evaluator input or metric contract is invalid."""


@dataclass(frozen=True)
class EvaluationSpec:
    """Frozen filesystem, data, and identity contract."""

    repo_root: Path
    config_path: Path
    dataset_root: Path
    siglip_dir: Path
    gemma_dir: Path
    training_runs_root: Path
    predictions_root: Path
    reports_root: Path
    train_episodes: int = 300
    train_rows: int = 96_000
    val_episodes: int = 50
    val_rows: int = 16_000
    val_stable_successes: int = 32
    steps_per_episode: int = 320
    conversion_manifest_sha256: str = FORMAL_CONVERSION_MANIFEST_SHA256
    train_returns_sha256: str = FORMAL_TRAIN_RETURNS_SHA256
    val_returns_sha256: str = FORMAL_VALUE_VAL_RETURNS_SHA256
    val_provenance_sha256: str = FORMAL_VALUE_VAL_PROVENANCE_SHA256


@dataclass
class EvaluationContext:
    """Validated formal inputs used by every candidate."""

    spec: EvaluationSpec
    train_targets: np.ndarray
    value_val: pd.DataFrame
    config_summary: dict[str, Any]
    data_identity: dict[str, Any]
    model_identity: dict[str, Any]


@dataclass
class PredictionBundle:
    """Validated prediction bundle tied to one checkpoint."""

    directory: Path
    manifest_sha256: str
    prediction_sha256: str
    checkpoint: dict[str, Any]
    predictions: pd.DataFrame
    producer: dict[str, Any]


def default_evaluation_spec() -> EvaluationSpec:
    """Return the formal Goal-9 evaluator contract."""
    preflight = default_spec()
    task_root = preflight.repo_root / "task9_recap"
    return EvaluationSpec(
        repo_root=preflight.repo_root,
        config_path=preflight.config_path,
        dataset_root=preflight.dataset_root,
        siglip_dir=preflight.siglip_dir,
        gemma_dir=preflight.gemma_dir,
        training_runs_root=preflight.runs_root,
        predictions_root=task_root / "runs/value_predictions",
        reports_root=task_root / "runs/value_evaluations",
    )


def approved_adapter_code_sha256() -> str:
    """Return the SHA256 of the only adapter accepted by this protocol."""
    path = Path(__file__).with_name("generate_value_predictions.py")
    _require(
        path.is_file() and not path.is_symlink(),
        "approved inference adapter is missing",
    )
    return _sha256(path)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueEvaluationError(message)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueEvaluationError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _inside(path: Path, root: Path, *, label: str) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueEvaluationError(f"{label} does not exist: {path}") from exc
    root_resolved = root.resolve()
    _require(
        root_resolved in resolved.parents,
        f"{label} must be a child of {root_resolved}: {resolved}",
    )
    return resolved


def _assert_exact_keys(
    frame: pd.DataFrame,
    *,
    episodes: int,
    steps: int,
    label: str,
) -> pd.DataFrame:
    required = {"episode_index", "frame_index"}
    _require(required.issubset(frame.columns), f"{label} is missing key columns")
    _require(
        not frame[["episode_index", "frame_index"]].isna().any().any(),
        f"{label} has null keys",
    )
    _require(
        all(
            pd.api.types.is_integer_dtype(frame[column])
            for column in ("episode_index", "frame_index")
        ),
        f"{label} key columns must be integer dtype",
    )
    ordered = frame.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    _require(
        not ordered.duplicated(["episode_index", "frame_index"]).any(),
        f"{label} has duplicate episode/frame keys",
    )
    expected_episode = np.repeat(np.arange(episodes, dtype=np.int64), steps)
    expected_frame = np.tile(np.arange(steps, dtype=np.int64), episodes)
    _require(
        np.array_equal(
            ordered["episode_index"].to_numpy(dtype=np.int64),
            expected_episode,
        ),
        f"{label} episode indices are not contiguous and complete",
    )
    _require(
        np.array_equal(
            ordered["frame_index"].to_numpy(dtype=np.int64),
            expected_frame,
        ),
        f"{label} frame indices are not 0..{steps - 1} per episode",
    )
    return ordered


def _normalize_returns(raw_returns: np.ndarray) -> np.ndarray:
    scale = RETURN_MAX - RETURN_MIN
    _require(scale > 0.0, "invalid frozen return range")
    return (raw_returns.astype(np.float64) - RETURN_MIN) / scale - 1.0


def _read_return_targets(
    path: Path,
    *,
    episodes: int,
    steps: int,
    expected_rows: int,
    label: str,
) -> pd.DataFrame:
    try:
        frame = pq.read_table(
            path,
            columns=["episode_index", "frame_index", "return"],
        ).to_pandas()
    except Exception as exc:
        raise ValueEvaluationError(f"cannot read {label}: {path}: {exc}") from exc
    _require(len(frame) == expected_rows, f"{label} row count mismatch")
    frame = _assert_exact_keys(
        frame,
        episodes=episodes,
        steps=steps,
        label=label,
    )
    _require(
        pd.api.types.is_float_dtype(frame["return"]),
        f"{label} return must be floating dtype",
    )
    raw = frame["return"].to_numpy(dtype=np.float64)
    _require(np.isfinite(raw).all(), f"{label} return contains NaN/Inf")
    target = _normalize_returns(raw)
    _require(
        np.all(target >= -1.0 - 1e-12) and np.all(target <= 1e-12),
        f"{label} normalized targets escape [-1, 0]",
    )
    frame["target_value"] = target
    return frame


def _read_stable_success(
    path: Path,
    *,
    episodes: int,
    expected_successes: int,
) -> np.ndarray:
    rows: list[dict[str, Any]] = []
    try:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue
            value = json.loads(line)
            _require(
                isinstance(value, dict),
                f"value_val provenance line {line_number} is not an object",
            )
            rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueEvaluationError(f"cannot read value_val provenance: {exc}") from exc
    _require(len(rows) == episodes, "value_val provenance episode count mismatch")
    labels = np.zeros(episodes, dtype=bool)
    seen: set[int] = set()
    for row in rows:
        episode_index = row.get("episode_index")
        stable_success = row.get("stable_success")
        _require(
            isinstance(episode_index, int) and not isinstance(episode_index, bool),
            "value_val provenance has invalid episode_index",
        )
        _require(episode_index not in seen, "duplicate value_val provenance episode")
        _require(
            0 <= episode_index < episodes,
            "value_val provenance episode_index is out of range",
        )
        _require(
            isinstance(stable_success, bool),
            "value_val stable_success is not strict bool",
        )
        _require(row.get("split") == "value_val", "provenance split leakage detected")
        seen.add(episode_index)
        labels[episode_index] = stable_success
    _require(
        seen == set(range(episodes)), "value_val provenance indices are incomplete"
    )
    _require(
        int(labels.sum()) == expected_successes,
        "value_val provenance stable-success count mismatch",
    )
    return labels


def _gemma_weight_files(model_dir: Path) -> list[Path]:
    direct = model_dir / "model.safetensors"
    index_path = model_dir / "model.safetensors.index.json"
    if direct.is_file() and not index_path.is_file():
        return [direct]
    _require(
        index_path.is_file() and not direct.is_file(),
        "Gemma weight layout is ambiguous",
    )
    index = _load_json(index_path)
    weight_map = index.get("weight_map")
    _require(isinstance(weight_map, dict) and weight_map, "Gemma weight_map is empty")
    names = sorted(set(weight_map.values()))
    _require(
        all(isinstance(name, str) and name for name in names),
        "Gemma weight_map has an invalid shard name",
    )
    root = model_dir.resolve()
    files = []
    for name in names:
        path = (model_dir / name).resolve()
        _require(root in path.parents, f"Gemma shard escapes model directory: {name}")
        _require(path.is_file(), f"Gemma shard is missing: {path}")
        files.append(path)
    return files


def build_model_identity(
    spec: EvaluationSpec,
    *,
    preflight_spec: PreflightSpec | None = None,
) -> dict[str, Any]:
    """Hash the exact local backbones used by the inference adapter."""
    gate_spec = preflight_spec or PreflightSpec(
        repo_root=spec.repo_root,
        config_path=spec.config_path,
        dataset_root=spec.dataset_root,
        siglip_dir=spec.siglip_dir,
        gemma_dir=spec.gemma_dir,
        runs_root=spec.training_runs_root,
    )
    try:
        siglip = validate_siglip(gate_spec)
        gemma = validate_gemma(gate_spec)
    except PreflightError as exc:
        raise ValueEvaluationError(str(exc)) from exc

    gemma_files = []
    for path in _gemma_weight_files(spec.gemma_dir):
        gemma_files.append(
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    tokenizer_files = []
    for name in ("tokenizer_config.json", "tokenizer.json", "tokenizer.model"):
        path = spec.gemma_dir / name
        if path.is_file():
            tokenizer_files.append(
                {
                    "name": name,
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    _require(bool(tokenizer_files), "Gemma tokenizer identity is empty")
    identity = {
        "siglip2": {
            "path": siglip["path"],
            "size_bytes": siglip["size_bytes"],
            "sha256": siglip["sha256"],
            "tensor_count": siglip["tensor_count"],
        },
        "gemma3_270m": {
            "path": gemma["path"],
            "model_type": gemma["model_type"],
            "hidden_size": gemma["hidden_size"],
            "head_dim": gemma["head_dim"],
            "config_sha256": _sha256(spec.gemma_dir / "config.json"),
            "weight_files": gemma_files,
            "tokenizer_files": tokenizer_files,
        },
    }
    identity["combined_sha256"] = _json_sha256(identity)
    return identity


def build_evaluation_context(
    spec: EvaluationSpec | None = None,
) -> EvaluationContext:
    """Validate formal config/data/models and load train/value_val targets."""
    spec = spec or default_evaluation_spec()
    gate_spec = PreflightSpec(
        repo_root=spec.repo_root,
        config_path=spec.config_path,
        dataset_root=spec.dataset_root,
        siglip_dir=spec.siglip_dir,
        gemma_dir=spec.gemma_dir,
        runs_root=spec.training_runs_root,
    )
    try:
        config_summary = validate_config(spec.config_path)
    except PreflightError as exc:
        raise ValueEvaluationError(str(exc)) from exc

    conversion_manifest = spec.dataset_root / "conversion_manifest.json"
    train_returns = spec.dataset_root / "value_train/meta" / f"returns_{TAG}.parquet"
    val_returns = spec.dataset_root / "value_val/meta" / f"returns_{TAG}.parquet"
    val_provenance = spec.dataset_root / "value_val/meta/rollout_episodes.jsonl"
    for label, path in (
        ("conversion manifest", conversion_manifest),
        ("value_train returns", train_returns),
        ("value_val returns", val_returns),
        ("value_val provenance", val_provenance),
    ):
        _require(path.is_file(), f"{label} is missing: {path}")
        _require(not path.is_symlink(), f"{label} must not be a symlink: {path}")
    identities = {
        "conversion_manifest_sha256": _sha256(conversion_manifest),
        "value_train_returns_sha256": _sha256(train_returns),
        "value_val_returns_sha256": _sha256(val_returns),
        "value_val_provenance_sha256": _sha256(val_provenance),
    }
    expected_identities = {
        "conversion_manifest_sha256": spec.conversion_manifest_sha256,
        "value_train_returns_sha256": spec.train_returns_sha256,
        "value_val_returns_sha256": spec.val_returns_sha256,
        "value_val_provenance_sha256": spec.val_provenance_sha256,
    }
    _require(
        identities == expected_identities,
        f"formal data identity mismatch: {identities} != {expected_identities}",
    )

    train = _read_return_targets(
        train_returns,
        episodes=spec.train_episodes,
        steps=spec.steps_per_episode,
        expected_rows=spec.train_rows,
        label="value_train returns",
    )
    value_val = _read_return_targets(
        val_returns,
        episodes=spec.val_episodes,
        steps=spec.steps_per_episode,
        expected_rows=spec.val_rows,
        label="value_val returns",
    )
    labels = _read_stable_success(
        val_provenance,
        episodes=spec.val_episodes,
        expected_successes=spec.val_stable_successes,
    )
    value_val["stable_success"] = np.repeat(labels, spec.steps_per_episode)
    model_identity = build_model_identity(spec, preflight_spec=gate_spec)
    data_identity = {
        **identities,
        "dataset_root": str(spec.dataset_root.resolve()),
        "split": "value_val",
        "tag": TAG,
        "episodes": spec.val_episodes,
        "rows": spec.val_rows,
        "steps_per_episode": spec.steps_per_episode,
        "holdout_opened": False,
    }
    return EvaluationContext(
        spec=spec,
        train_targets=train["target_value"].to_numpy(dtype=np.float64),
        value_val=value_val,
        config_summary=config_summary,
        data_identity=data_identity,
        model_identity=model_identity,
    )


def validate_candidate_checkpoint(
    checkpoint_dir: Path,
    *,
    spec: EvaluationSpec,
    config_sha256: str,
) -> dict[str, Any]:
    """Validate a saved epoch checkpoint used for sidecar inference."""
    checkpoint = _inside(
        checkpoint_dir,
        spec.training_runs_root,
        label="candidate checkpoint",
    )
    _require(checkpoint.is_dir(), "candidate checkpoint is not a directory")
    match = re.fullmatch(r"global_step_([0-9]+)", checkpoint.name)
    _require(match is not None, "checkpoint must end in global_step_<N>")
    global_step = int(match.group(1))
    _require(
        CHECKPOINT_INTERVAL <= global_step <= MAX_STEPS
        and global_step % CHECKPOINT_INTERVAL == 0,
        "candidate checkpoint is not a formal epoch boundary",
    )
    _require(checkpoint.parent.name == "checkpoints", "invalid checkpoint layout")
    experiment_dir = checkpoint.parent.parent
    _require(
        experiment_dir.name == "goal9_value_sft",
        "checkpoint is not from goal9_value_sft",
    )
    run_dir = experiment_dir.parent
    run_config = run_dir / "config.yaml"
    _require(run_config.is_file(), f"run config is missing: {run_config}")
    try:
        run_summary = validate_config(run_config)
    except PreflightError as exc:
        raise ValueEvaluationError(f"run config failed: {exc}") from exc
    _require(
        run_summary["config_sha256"] == config_sha256,
        "checkpoint run config differs from formal evaluator config",
    )
    actor = checkpoint / "actor"
    dcp = actor / "dcp_checkpoint"
    full_weights = actor / "model_state_dict/full_weights.pt"
    _require((dcp / ".metadata").is_file(), "checkpoint DCP .metadata is missing")
    _require(any(dcp.glob("*.distcp")), "checkpoint DCP shard is missing")
    _require(
        full_weights.is_file() and full_weights.stat().st_size > 0,
        "checkpoint full_weights.pt is missing or empty",
    )
    return {
        "path": str(checkpoint),
        "run_dir": str(run_dir.resolve()),
        "global_step": global_step,
        "full_weights_path": str(full_weights.resolve()),
        "full_weights_size_bytes": full_weights.stat().st_size,
        "full_weights_sha256": _sha256(full_weights),
        "run_config_sha256": run_summary["config_sha256"],
        "dcp_present": True,
    }


def build_prediction_contract_template(
    checkpoint_dir: Path,
    *,
    context: EvaluationContext,
) -> dict[str, Any]:
    """Build a non-runnable template for a future strict inference adapter."""
    checkpoint = validate_candidate_checkpoint(
        checkpoint_dir,
        spec=context.spec,
        config_sha256=context.config_summary["config_sha256"],
    )
    return {
        "schema": PREDICTION_SCHEMA,
        "split": "value_val",
        "tag": TAG,
        "episodes": context.spec.val_episodes,
        "rows": context.spec.val_rows,
        "steps_per_episode": context.spec.steps_per_episode,
        "producer": {
            "adapter": ADAPTER_NAME,
            "status": "not_run_template",
            "adapter_code_sha256": approved_adapter_code_sha256(),
            "holdout_accessed": False,
        },
        "checkpoint": checkpoint,
        "data_identity": context.data_identity,
        "model_identity": context.model_identity,
        "normalization": {
            "prediction_scale": "normalized_return_minus_one_zero",
            "return_min": RETURN_MIN,
            "return_max": RETURN_MAX,
            "v_min": -1.0,
            "v_max": 0.0,
        },
        "predictions": {
            "file": PREDICTION_FILE,
            "sha256": "REPLACE_WITH_64_HEX",
            "columns": [
                "episode_index",
                "frame_index",
                "predicted_value",
            ],
        },
    }


def _validate_manifest(
    manifest: Mapping[str, Any],
    *,
    checkpoint: Mapping[str, Any],
    context: EvaluationContext,
) -> tuple[dict[str, Any], dict[str, Any]]:
    expected_top_keys = {
        "schema",
        "split",
        "tag",
        "episodes",
        "rows",
        "steps_per_episode",
        "producer",
        "checkpoint",
        "data_identity",
        "model_identity",
        "normalization",
        "predictions",
    }
    _require(
        set(manifest) == expected_top_keys,
        "prediction manifest top-level keys mismatch",
    )
    _require(manifest.get("schema") == PREDICTION_SCHEMA, "prediction schema mismatch")
    _require(manifest.get("split") == "value_val", "only value_val is permitted")
    _require(manifest.get("tag") == TAG, "prediction tag mismatch")
    _require(
        manifest.get("episodes") == context.spec.val_episodes
        and manifest.get("rows") == context.spec.val_rows
        and manifest.get("steps_per_episode") == context.spec.steps_per_episode,
        "prediction cardinality declaration mismatch",
    )

    producer = manifest.get("producer")
    _require(isinstance(producer, dict), "prediction producer must be an object")
    _require(
        set(producer)
        == {
            "adapter",
            "status",
            "adapter_code_sha256",
            "holdout_accessed",
        },
        "prediction producer keys mismatch",
    )
    _require(producer.get("adapter") == ADAPTER_NAME, "inference adapter mismatch")
    _require(
        producer.get("adapter_code_sha256") == approved_adapter_code_sha256(),
        "prediction was not produced by the approved adapter revision",
    )
    _require(
        producer.get("status") == "completed", "inference adapter did not complete"
    )
    _require(
        _is_sha256(producer.get("adapter_code_sha256")),
        "adapter_code_sha256 must be lowercase SHA256",
    )
    _require(
        producer.get("holdout_accessed") is False,
        "holdout access is forbidden for checkpoint selection",
    )

    _require(manifest.get("checkpoint") == checkpoint, "checkpoint identity mismatch")
    _require(
        manifest.get("data_identity") == context.data_identity,
        "formal data identity mismatch in prediction manifest",
    )
    _require(
        manifest.get("model_identity") == context.model_identity,
        "backbone identity mismatch in prediction manifest",
    )
    expected_normalization = {
        "prediction_scale": "normalized_return_minus_one_zero",
        "return_min": RETURN_MIN,
        "return_max": RETURN_MAX,
        "v_min": -1.0,
        "v_max": 0.0,
    }
    _require(
        manifest.get("normalization") == expected_normalization,
        "prediction normalization contract mismatch",
    )
    prediction_spec = manifest.get("predictions")
    _require(isinstance(prediction_spec, dict), "predictions entry must be an object")
    _require(
        set(prediction_spec) == {"file", "sha256", "columns"},
        "predictions entry keys mismatch",
    )
    _require(
        prediction_spec.get("file") == PREDICTION_FILE,
        "prediction filename must be predictions.parquet",
    )
    _require(
        _is_sha256(prediction_spec.get("sha256")),
        "prediction SHA256 is invalid",
    )
    _require(
        prediction_spec.get("columns")
        == ["episode_index", "frame_index", "predicted_value"],
        "prediction column declaration mismatch",
    )
    return dict(producer), dict(prediction_spec)


def validate_prediction_bundle(
    prediction_dir: Path,
    *,
    context: EvaluationContext,
) -> PredictionBundle:
    """Validate one value_val prediction sidecar and all provenance."""
    directory = _inside(
        prediction_dir,
        context.spec.predictions_root,
        label="prediction directory",
    )
    _require(directory.is_dir(), "prediction path is not a directory")
    _require(
        all("holdout" not in part.lower() for part in directory.parts),
        "prediction path contains forbidden holdout component",
    )
    manifest_path = directory / PREDICTION_MANIFEST
    prediction_path = directory / PREDICTION_FILE
    _require(
        manifest_path.is_file() and not manifest_path.is_symlink(),
        "prediction manifest is missing or a symlink",
    )
    _require(
        prediction_path.is_file() and not prediction_path.is_symlink(),
        "prediction parquet is missing or a symlink",
    )
    manifest = _load_json(manifest_path)
    checkpoint_value = manifest.get("checkpoint")
    _require(
        isinstance(checkpoint_value, dict)
        and isinstance(checkpoint_value.get("path"), str),
        "prediction checkpoint declaration is invalid",
    )
    checkpoint = validate_candidate_checkpoint(
        Path(checkpoint_value["path"]),
        spec=context.spec,
        config_sha256=context.config_summary["config_sha256"],
    )
    producer, prediction_spec = _validate_manifest(
        manifest,
        checkpoint=checkpoint,
        context=context,
    )
    prediction_sha = _sha256(prediction_path)
    _require(
        prediction_sha == prediction_spec["sha256"],
        "prediction parquet SHA256 mismatch",
    )
    try:
        predictions = pq.read_table(prediction_path).to_pandas()
    except Exception as exc:
        raise ValueEvaluationError(
            f"cannot read prediction parquet {prediction_path}: {exc}"
        ) from exc
    _require(
        list(predictions.columns)
        == ["episode_index", "frame_index", "predicted_value"],
        "prediction parquet must have exactly the declared ordered columns",
    )
    _require(
        len(predictions) == context.spec.val_rows,
        "prediction parquet row count mismatch",
    )
    predictions = _assert_exact_keys(
        predictions,
        episodes=context.spec.val_episodes,
        steps=context.spec.steps_per_episode,
        label="value_val predictions",
    )
    _require(
        pd.api.types.is_float_dtype(predictions["predicted_value"]),
        "predicted_value must be floating dtype",
    )
    values = predictions["predicted_value"].to_numpy(dtype=np.float64)
    _require(np.isfinite(values).all(), "predicted_value contains NaN/Inf")
    _require(
        np.all(values >= -1.0 - 1e-6) and np.all(values <= 1e-6),
        "predicted_value escapes categorical support [-1, 0]",
    )
    return PredictionBundle(
        directory=directory,
        manifest_sha256=_sha256(manifest_path),
        prediction_sha256=prediction_sha,
        checkpoint=checkpoint,
        predictions=predictions,
        producer=producer,
    )


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks, including exact-tie handling."""
    values = np.asarray(values, dtype=np.float64)
    _require(values.ndim == 1 and values.size > 0, "rank input must be non-empty 1-D")
    _require(np.isfinite(values).all(), "rank input contains NaN/Inf")
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return ranks


def _spearman(frame_indices: np.ndarray, predictions: np.ndarray) -> float:
    """Compute tie-aware Spearman; define a constant prediction series as zero."""
    x_rank = _average_ranks(frame_indices)
    y_rank = _average_ranks(predictions)
    if np.all(y_rank == y_rank[0]):
        return 0.0
    coefficient = float(np.corrcoef(x_rank, y_rank)[0, 1])
    _require(math.isfinite(coefficient), "Spearman coefficient is not finite")
    return coefficient


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute binary ROC-AUC using the tie-aware Mann-Whitney statistic."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    _require(labels.ndim == scores.ndim == 1, "ROC-AUC inputs must be one-dimensional")
    _require(
        labels.size == scores.size and labels.size > 0, "ROC-AUC input size mismatch"
    )
    _require(np.isfinite(scores).all(), "ROC-AUC scores contain NaN/Inf")
    _require(
        np.isin(labels, [False, True, 0, 1]).all(), "ROC-AUC labels are not binary"
    )
    positive = labels.astype(bool)
    positive_count = int(positive.sum())
    negative_count = int((~positive).sum())
    _require(positive_count > 0 and negative_count > 0, "ROC-AUC needs both classes")
    rank_sum = float(_average_ranks(scores)[positive].sum())
    statistic = rank_sum - positive_count * (positive_count + 1) / 2.0
    auc = statistic / (positive_count * negative_count)
    _require(0.0 <= auc <= 1.0 and math.isfinite(auc), "ROC-AUC is invalid")
    return float(auc)


def compute_value_metrics(
    *,
    train_targets: np.ndarray,
    value_val: pd.DataFrame,
    predictions: pd.DataFrame,
    terminal_window_frames: int = 25,
) -> dict[str, Any]:
    """Compute frozen Goal-9 final-checkpoint metrics and hard gates."""
    train_targets = np.asarray(train_targets, dtype=np.float64)
    _require(train_targets.ndim == 1 and train_targets.size > 0, "empty train targets")
    _require(np.isfinite(train_targets).all(), "train targets contain NaN/Inf")
    _require(
        terminal_window_frames == 25, "terminal trend window is frozen at 25 frames"
    )
    required_val = {"episode_index", "frame_index", "target_value", "stable_success"}
    required_pred = {"episode_index", "frame_index", "predicted_value"}
    _require(
        required_val.issubset(value_val.columns), "value_val metric columns missing"
    )
    _require(
        required_pred.issubset(predictions.columns), "prediction metric columns missing"
    )
    _require(
        len(value_val) == len(predictions) and len(value_val) > 0, "metric row mismatch"
    )

    targets = value_val.sort_values(["episode_index", "frame_index"]).reset_index(
        drop=True
    )
    predicted = predictions.sort_values(["episode_index", "frame_index"]).reset_index(
        drop=True
    )
    _require(
        targets[["episode_index", "frame_index"]].equals(
            predicted[["episode_index", "frame_index"]]
        ),
        "metric episode/frame keys do not match",
    )
    target_values = targets["target_value"].to_numpy(dtype=np.float64)
    predicted_values = predicted["predicted_value"].to_numpy(dtype=np.float64)
    _require(np.isfinite(target_values).all(), "value_val targets contain NaN/Inf")
    _require(np.isfinite(predicted_values).all(), "predictions contain NaN/Inf")

    model_mae = float(np.mean(np.abs(predicted_values - target_values)))
    train_mean = float(np.mean(train_targets))
    train_median = float(np.median(train_targets))
    mean_baseline_mae = float(np.mean(np.abs(target_values - train_mean)))
    median_baseline_mae = float(np.mean(np.abs(target_values - train_median)))
    _require(mean_baseline_mae > 0.0, "train-mean baseline MAE is zero")
    _require(median_baseline_mae > 0.0, "train-median baseline MAE is zero")
    improvement_mean = (mean_baseline_mae - model_mae) / mean_baseline_mae
    improvement_median = (median_baseline_mae - model_mae) / median_baseline_mae

    frame_zero = targets["frame_index"].to_numpy(dtype=np.int64) == 0
    labels = targets.loc[frame_zero, "stable_success"].to_numpy()
    _require(
        pd.api.types.is_bool_dtype(targets["stable_success"]),
        "stable_success must be strict bool",
    )
    frame_zero_scores = predicted_values[frame_zero]
    auc = _roc_auc(labels, frame_zero_scores)

    episode_metrics: list[dict[str, Any]] = []
    for episode_index, episode_targets in targets.groupby("episode_index", sort=True):
        row_indices = episode_targets.index.to_numpy(dtype=np.int64)
        frames = episode_targets["frame_index"].to_numpy(dtype=np.float64)
        values = predicted_values[row_indices]
        _require(
            values.size >= 2 * terminal_window_frames,
            f"episode {episode_index} is shorter than two terminal windows",
        )
        episode_labels = episode_targets["stable_success"].to_numpy()
        _require(
            np.all(episode_labels == episode_labels[0]),
            f"episode {episode_index} stable_success changes within episode",
        )
        episode_metrics.append(
            {
                "episode_index": int(episode_index),
                "stable_success": bool(episode_labels[0]),
                "spearman_prediction_vs_frame": _spearman(frames, values),
                "delta_last_minus_first": float(values[-1] - values[0]),
                "terminal_window_delta": float(
                    np.mean(values[-terminal_window_frames:])
                    - np.mean(values[:terminal_window_frames])
                ),
            }
        )
    _require(bool(episode_metrics), "no episodes available for temporal metrics")
    successful = [item for item in episode_metrics if item["stable_success"]]
    _require(bool(successful), "no stable-success episodes for terminal trend gate")
    mean_spearman = float(
        np.mean([item["spearman_prediction_vs_frame"] for item in episode_metrics])
    )
    mean_delta = float(
        np.mean([item["delta_last_minus_first"] for item in episode_metrics])
    )
    success_window_delta = float(
        np.mean([item["terminal_window_delta"] for item in successful])
    )

    gates = {
        "mae_vs_train_mean": {
            "requirement": "relative_improvement_gte",
            "threshold": MAE_IMPROVEMENT_GATE,
            "observed": float(improvement_mean),
            "passed": bool(improvement_mean >= MAE_IMPROVEMENT_GATE),
        },
        "mae_vs_train_median": {
            "requirement": "relative_improvement_gte",
            "threshold": MAE_IMPROVEMENT_GATE,
            "observed": float(improvement_median),
            "passed": bool(improvement_median >= MAE_IMPROVEMENT_GATE),
        },
        "frame0_stable_success_roc_auc": {
            "requirement": "roc_auc_gte",
            "threshold": 0.65,
            "observed": auc,
            "passed": bool(auc >= 0.65),
        },
        "stable_success_terminal_window_trend": {
            "requirement": "mean_last_25_minus_first_25_gt",
            "threshold": 0.0,
            "observed": success_window_delta,
            "window_frames": terminal_window_frames,
            "passed": bool(success_window_delta > 0.0),
        },
    }
    return {
        "all_frame_mae": model_mae,
        "constant_baselines_from_value_train": {
            "train_target_mean": train_mean,
            "train_target_median": train_median,
            "train_mean_constant_mae": mean_baseline_mae,
            "train_median_constant_mae": median_baseline_mae,
            "model_relative_improvement_vs_mean": float(improvement_mean),
            "model_relative_improvement_vs_median": float(improvement_median),
        },
        "frame0_stable_success_roc_auc": auc,
        "temporal_diagnostics": {
            "constant_prediction_spearman_policy": "zero",
            "mean_episode_spearman_prediction_vs_frame": mean_spearman,
            "mean_episode_delta_last_minus_first": mean_delta,
            "stable_success_mean_last_25_minus_first_25": success_window_delta,
            "stable_success_episode_count": len(successful),
            "episode_metrics": episode_metrics,
        },
        "gates": gates,
        "all_gates_passed": all(item["passed"] for item in gates.values()),
    }


def evaluate_prediction_bundle(
    bundle: PredictionBundle,
    *,
    context: EvaluationContext,
) -> dict[str, Any]:
    """Evaluate one already-validated candidate bundle."""
    metrics = compute_value_metrics(
        train_targets=context.train_targets,
        value_val=context.value_val,
        predictions=bundle.predictions,
    )
    return {
        "checkpoint": bundle.checkpoint,
        "prediction_bundle": {
            "path": str(bundle.directory),
            "manifest_sha256": bundle.manifest_sha256,
            "predictions_sha256": bundle.prediction_sha256,
            "producer": bundle.producer,
        },
        "metrics": metrics,
        "all_gates_passed": metrics["all_gates_passed"],
    }


def validate_complete_candidate_set(candidates: Sequence[Mapping[str, Any]]) -> str:
    """Require every frozen epoch boundary from one formal training run."""
    _require(
        len(candidates) == len(FORMAL_CANDIDATE_STEPS),
        "final selection requires all five formal epoch checkpoints",
    )
    checkpoints = [item.get("checkpoint") for item in candidates]
    _require(
        all(isinstance(checkpoint, Mapping) for checkpoint in checkpoints),
        "candidate checkpoint identity is missing",
    )
    checkpoint_paths = [checkpoint.get("path") for checkpoint in checkpoints]
    checkpoint_steps = [checkpoint.get("global_step") for checkpoint in checkpoints]
    _require(
        len(checkpoint_paths) == len(set(checkpoint_paths)),
        "duplicate checkpoint candidates are forbidden",
    )
    _require(
        tuple(sorted(checkpoint_steps)) == FORMAL_CANDIDATE_STEPS,
        "final candidate steps must be exactly 1500,3000,4500,6000,7500",
    )
    run_dirs = {checkpoint.get("run_dir") for checkpoint in checkpoints}
    _require(
        len(run_dirs) == 1 and None not in run_dirs,
        "all candidates must come from the same formal run",
    )
    return str(next(iter(run_dirs)))


def build_evaluation_report(
    prediction_dirs: Sequence[Path],
    *,
    context: EvaluationContext,
) -> dict[str, Any]:
    """Evaluate distinct candidates and select only among all-gate passes."""
    _require(bool(prediction_dirs), "at least one prediction bundle is required")
    candidates = [
        evaluate_prediction_bundle(
            validate_prediction_bundle(path, context=context),
            context=context,
        )
        for path in prediction_dirs
    ]
    run_dir = validate_complete_candidate_set(candidates)
    candidates.sort(key=lambda item: item["checkpoint"]["global_step"])
    eligible = [item for item in candidates if item["all_gates_passed"]]
    if eligible:
        selected = min(
            eligible,
            key=lambda item: (
                item["metrics"]["all_frame_mae"],
                -item["metrics"]["frame0_stable_success_roc_auc"],
                -item["metrics"]["temporal_diagnostics"][
                    "stable_success_mean_last_25_minus_first_25"
                ],
                item["checkpoint"]["global_step"],
            ),
        )
        final_selection = {
            "status": "final_value_val_checkpoint_selected",
            "selection_rule": (
                "among candidates passing every frozen gate: minimum all-frame MAE; "
                "ties use higher frame-0 AUC, stronger stable-success terminal-window "
                "trend, then earlier global step"
            ),
            "checkpoint": selected["checkpoint"],
            "all_gates_passed": True,
        }
    else:
        final_selection = {
            "status": "no_checkpoint_passed_all_gates",
            "selection_rule": "no checkpoint may be selected unless every frozen gate passes",
            "checkpoint": None,
            "all_gates_passed": False,
        }
    return {
        "schema": REPORT_SCHEMA,
        "protocol": {
            "selection_split": "value_val",
            "constant_baseline_source_split": "value_train",
            "holdout_evaluated": False,
            "tensorboard_selection_is_provisional": True,
            "inference_adapter_executed_by_evaluator": False,
            "candidate_count": len(candidates),
            "required_global_steps": list(FORMAL_CANDIDATE_STEPS),
        },
        "data_identity": context.data_identity,
        "model_identity": context.model_identity,
        "formal_config": context.config_summary,
        "run_dir": run_dir,
        "candidates": candidates,
        "final_selection": final_selection,
        "all_gates_passed": final_selection["all_gates_passed"],
    }
