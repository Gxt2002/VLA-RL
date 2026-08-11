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
"""Read-only preflight and result gates for the Goal-9 ValueNet overfit smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

try:
    from task9_recap.tools.preflight_value_goal9 import (
        PreflightError,
        validate_cache,
        validate_gemma,
        validate_siglip,
    )
    from task9_recap.tools.preflight_value_goal9 import (
        default_spec as formal_spec,
    )
    from task9_recap.tools.validate_returns import (
        ReturnValidationError,
        validate_split,
    )
except ModuleNotFoundError:
    from preflight_value_goal9 import (  # type: ignore[no-redef]
        PreflightError,
        validate_cache,
        validate_gemma,
        validate_siglip,
    )
    from preflight_value_goal9 import (
        default_spec as formal_spec,
    )
    from validate_returns import (  # type: ignore[no-redef]
        ReturnValidationError,
        validate_split,
    )

TAG = "goal9_sft_r1"
SUBSET_SAMPLES = 16
MICRO_BATCH_SIZE = 2
GLOBAL_BATCH_SIZE = 8
MAX_STEPS = 64
EVAL_INTERVAL = 8
CHECKPOINT_STEP = 64
WINDOW_SIZE = 8
EXPERIMENT_NAME = "goal9_value_overfit_smoke"
EVAL_NAME = "goal9_value_smoke_train_subset"
SAMPLE_EPISODE_FRAMES = (
    (0, 0),
    (0, 80),
    (0, 160),
    (0, 319),
    (1, 0),
    (1, 80),
    (1, 160),
    (1, 319),
    (3, 0),
    (3, 80),
    (3, 160),
    (3, 319),
    (4, 0),
    (4, 80),
    (4, 160),
    (4, 319),
)
EXPECTED_SAMPLE_IDENTITY_SHA256 = (
    "f6622128b2e3cb34bc2820ac31b9cb424b1b4029ad5a5e81bc2b145db96b886b"
)
MIN_EVAL_RELATIVE_DECREASE = 0.10


TRAIN_LOSS_TAG = "train/loss"
TRAIN_MAE_TAG = "train/expected_value_mae"
TRAIN_GRAD_NORM_TAG = "train/grad_norm"
TRAIN_PRED_MEAN_TAG = "train/predicted_value_mean"
TRAIN_PRED_STD_TAG = "train/predicted_value_std"
EVAL_LOSS_TAG = f"eval/{EVAL_NAME}/loss"
EVAL_MAE_TAG = f"eval/{EVAL_NAME}/expected_value_mae"


class SmokeGateError(RuntimeError):
    """Raised when the isolated ValueNet smoke violates its frozen contract."""


@dataclass(frozen=True)
class ScalarPoint:
    """One TensorBoard scalar used by the overfit gate."""

    step: int
    value: float


def default_paths() -> dict[str, Path]:
    """Return task-local paths without inspecting or creating them."""
    repo_root = Path(__file__).resolve().parents[2]
    task_root = repo_root / "task9_recap"
    return {
        "repo_root": repo_root,
        "config": task_root / "configs/value/goal9_value_overfit_smoke.yaml",
        "dataset": task_root / "data" / TAG / "value_train",
        "runs_root": task_root / "runs/value_smoke",
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeGateError(message)


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SmokeGateError(f"cannot read YAML {path}: {exc}") from exc
    _require(isinstance(value, dict), f"expected a YAML mapping: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as file:
            while chunk := file.read(8 * 1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise SmokeGateError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _nested(mapping: Mapping[str, Any], dotted_key: str) -> Any:
    value: Any = mapping
    for key in dotted_key.split("."):
        _require(
            isinstance(value, Mapping),
            f"config path is not a mapping: {dotted_key}",
        )
        _require(key in value, f"config is missing required key: {dotted_key}")
        value = value[key]
    return value


def _expect(config: Mapping[str, Any], key: str, expected: Any) -> None:
    actual = _nested(config, key)
    _require(actual == expected, f"config drift at {key}: {actual!r} != {expected!r}")


def validate_config(path: Path) -> dict[str, Any]:
    """Validate the raw smoke preset without composing or mutating it."""
    config = _load_yaml(path)
    repo_resolver = "$" + "{oc.env:REPO_PATH}"
    run_resolver = "$" + "{oc.env:TASK9_RECAP_VALUE_SMOKE_RUN_DIR}"
    cache_resolver = "$" + "{oc.env:TASK9_RECAP_VALUE_CACHE_DIR}"
    ipc_tmp_resolver = "$" + "{oc.env:TASK9_RECAP_VALUE_IPC_TMPDIR}"
    dataset_path = f"{repo_resolver}/task9_recap/data/{TAG}/value_train"

    expected = {
        "cluster.num_nodes": 1,
        "cluster.component_placement.actor,env,rollout": {
            "node_group": "value_cache",
            "placement": 0,
        },
        "cluster.node_groups": [
            {
                "label": "value_cache",
                "node_ranks": "all",
                "env_configs": [
                    {
                        "node_ranks": "all",
                        "env_vars": [
                            {"HF_HOME": f"{cache_resolver}/huggingface"},
                            {
                                "HF_DATASETS_CACHE": (
                                    f"{cache_resolver}/huggingface/datasets"
                                )
                            },
                            {"TMPDIR": ipc_tmp_resolver},
                        ],
                    }
                ],
            }
        ],
        "runner.task_type": "sft",
        "runner.logger.log_path": run_resolver,
        "runner.logger.experiment_name": EXPERIMENT_NAME,
        "runner.logger.logger_backends": ["tensorboard"],
        "runner.max_epochs": -1,
        "runner.max_steps": MAX_STEPS,
        "runner.val_check_interval": EVAL_INTERVAL,
        "runner.save_interval": CHECKPOINT_STEP,
        "runner.resume_dir": None,
        "data.tag": TAG,
        "data.train_num_workers": 0,
        "data.eval_num_workers": 0,
        "data.prefetch_factor": None,
        "data.persistent_workers": False,
        "data.pin_memory": False,
        "data.do_augment": False,
        "data.gamma": 1.0,
        "data.action_horizon": 5,
        "data.normalize_to_minus_one_zero": True,
        "data.include_next_obs": False,
        "data.action_dim": 7,
        "data.robot_type": "libero",
        "data.model_type": "pi05",
        "data.balance_weights": False,
        "actor.training_backend": "fsdp",
        "actor.micro_batch_size": MICRO_BATCH_SIZE,
        "actor.global_batch_size": GLOBAL_BATCH_SIZE,
        "actor.enable_offload": False,
        "actor.model.precision": "bf16",
        "actor.model.siglip_path": (
            f"{repo_resolver}/task9_recap/artifacts/pretrained/"
            "siglip2-so400m-patch14-224"
        ),
        "actor.model.gemma3_path": (
            f"{repo_resolver}/task9_recap/artifacts/pretrained/gemma-3-270m"
        ),
        "actor.model.tokenizer_path": (
            f"{repo_resolver}/task9_recap/artifacts/pretrained/gemma-3-270m"
        ),
        "actor.model.critic_expert_variant": "gemma_1m",
        "actor.model.num_bins": 201,
        "actor.model.v_min": -1.0,
        "actor.model.v_max": 0.0,
        "actor.model.value_dropout": 0.0,
        "actor.model.freeze_vision_encoder": True,
        "actor.model.freeze_vlm": False,
        "actor.model.stop_gradient_to_vlm": False,
        "actor.model.action_dim": 7,
        "actor.model.action_horizon": 5,
        "actor.optim.lr": 5.0e-5,
        "actor.optim.value_lr": 1.0e-4,
        "actor.optim.lr_scheduler": "constant",
        "actor.optim.lr_warmup_steps": 0,
        "actor.optim.total_training_steps": MAX_STEPS,
        "actor.fsdp_config.strategy": "fsdp",
        "actor.fsdp_config.sharding_strategy": "full_shard",
        "actor.fsdp_config.use_orig_params": True,
        "actor.fsdp_config.gradient_checkpointing": False,
        "actor.fsdp_config.cpu_offload": False,
        "reward.use_reward_model": False,
        "critic.use_critic_model": False,
    }
    for key, expected_value in expected.items():
        _expect(config, key, expected_value)

    train_entries = _nested(config, "data.train_data_paths")
    eval_entries = _nested(config, "data.eval_data_paths")
    _require(
        isinstance(train_entries, list) and len(train_entries) == 1,
        "smoke must contain exactly one training entry",
    )
    _require(
        isinstance(eval_entries, list) and len(eval_entries) == 1,
        "smoke must contain exactly one evaluation entry",
    )
    sample_keys = [list(key) for key in SAMPLE_EPISODE_FRAMES]
    _require(
        train_entries[0]
        == {
            "dataset_path": dataset_path,
            "type": "rollout",
            "weight": 1.0,
            "robot_type": "libero",
            "model_type": "pi05",
            "sample_episode_frames": sample_keys,
        },
        "smoke training entry drifted from the fixed value_train subset",
    )
    _require(
        eval_entries[0]
        == {
            "name": EVAL_NAME,
            "dataset_path": dataset_path,
            "sample_episode_frames": sample_keys,
            "robot_type": "libero",
            "model_type": "pi05",
        },
        "smoke evaluation entry drifted from the fixed value_train subset",
    )

    serialized = json.dumps(config, sort_keys=True).lower()
    _require("value_val" not in serialized, "value_val must not appear in smoke config")
    _require("holdout" not in serialized, "holdout must not appear in smoke config")
    defaults = config.get("defaults")
    _require(isinstance(defaults, list), "smoke config defaults must be a list")
    _require(
        "model/value@actor.model" in defaults,
        "smoke config must inherit the ValueNet model schema",
    )
    _require(
        "training_backend/fsdp@actor.fsdp_config" in defaults,
        "smoke config must inherit the FSDP schema",
    )
    _require(
        SUBSET_SAMPLES % GLOBAL_BATCH_SIZE == 0,
        "smoke subset must be divisible by global batch size",
    )
    _require(
        GLOBAL_BATCH_SIZE % MICRO_BATCH_SIZE == 0,
        "smoke global batch must be divisible by one-GPU micro batch",
    )
    _require(
        CHECKPOINT_STEP == MAX_STEPS and CHECKPOINT_STEP % EVAL_INTERVAL == 0,
        "smoke must save only at its final evaluation boundary",
    )

    return {
        "config_path": str(path.resolve()),
        "config_sha256": _sha256(path),
        "training_split": "value_train",
        "evaluation_split": "same_fixed_value_train_subset",
        "subset_policy": "explicit_episode_frame_keys",
        "sample_episode_frames": sample_keys,
        "subset_samples": SUBSET_SAMPLES,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "global_batch_size": GLOBAL_BATCH_SIZE,
        "optimizer_updates": MAX_STEPS,
        "subset_passes": MAX_STEPS * GLOBAL_BATCH_SIZE // SUBSET_SAMPLES,
        "augmentation": False,
        "checkpoint_step": CHECKPOINT_STEP,
        "single_gpu_placement": True,
    }


def validate_sample_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate and content-address the frozen smoke subset identity."""
    _require(len(records) == SUBSET_SAMPLES, "smoke sample record count mismatch")
    expected_keys = list(SAMPLE_EPISODE_FRAMES)
    actual_keys = [
        (int(record["episode_index"]), int(record["frame_index"])) for record in records
    ]
    _require(actual_keys == expected_keys, "smoke episode/frame identity drifted")

    episode_labels: dict[int, bool] = {}
    episode_frames: dict[int, set[int]] = {}
    normalized_records: list[dict[str, Any]] = []
    for record in records:
        episode_index = int(record["episode_index"])
        frame_index = int(record["frame_index"])
        dataset_index = int(record["dataset_index"])
        stable_success = bool(record["stable_success"])
        raw_return = float(record["raw_return"])
        normalized_return = float(record["normalized_return"])
        _require(
            dataset_index == episode_index * 320 + frame_index,
            "smoke dataset-index identity drifted",
        )
        prior_label = episode_labels.setdefault(episode_index, stable_success)
        _require(
            prior_label == stable_success,
            f"episode {episode_index} has inconsistent success labels",
        )
        episode_frames.setdefault(episode_index, set()).add(frame_index)
        expected_return = (
            float(frame_index - 319) if stable_success else float(frame_index - 639)
        )
        _require(
            raw_return == expected_return,
            f"smoke return drift at {(episode_index, frame_index)}",
        )
        _require(
            math.isclose(
                normalized_return,
                raw_return / 639.0,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            ),
            f"smoke normalized return drift at {(episode_index, frame_index)}",
        )
        normalized_records.append(
            {
                "dataset_index": dataset_index,
                "episode_index": episode_index,
                "frame_index": frame_index,
                "normalized_return": normalized_return,
                "raw_return": raw_return,
                "stable_success": stable_success,
            }
        )

    success_episodes = sorted(ep for ep, label in episode_labels.items() if label)
    failure_episodes = sorted(ep for ep, label in episode_labels.items() if not label)
    _require(len(success_episodes) >= 2, "smoke needs at least two success episodes")
    _require(len(failure_episodes) >= 2, "smoke needs at least two failure episodes")
    required_frames = {0, 80, 160, 319}
    _require(
        all(frames == required_frames for frames in episode_frames.values()),
        "every smoke episode must include frozen early/mid/terminal frames",
    )
    _require(
        min(item["normalized_return"] for item in normalized_records) == -1.0
        and max(item["normalized_return"] for item in normalized_records) == 0.0,
        "smoke targets must span the full normalized support [-1, 0]",
    )

    canonical = json.dumps(
        normalized_records,
        sort_keys=True,
        separators=(",", ":"),
    )
    identity_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    _require(
        identity_sha256 == EXPECTED_SAMPLE_IDENTITY_SHA256,
        "smoke sample content identity drifted",
    )
    return {
        "identity_sha256": identity_sha256,
        "records": normalized_records,
        "success_episodes": success_episodes,
        "failure_episodes": failure_episodes,
        "frame_coverage_per_episode": sorted(required_frames),
        "normalized_target_range": [-1.0, 0.0],
    }


def validate_sample_identity(dataset_root: Path) -> dict[str, Any]:
    """Resolve the frozen keys from value_train base/return parquet only."""
    requested_episodes = sorted({episode for episode, _ in SAMPLE_EPISODE_FRAMES})
    base_by_key: dict[tuple[int, int], Mapping[str, Any]] = {}
    for episode_index in requested_episodes:
        matches = sorted(
            dataset_root.glob(f"data/chunk-*/episode_{episode_index:06d}.parquet")
        )
        _require(
            len(matches) == 1,
            f"expected exactly one base parquet for episode {episode_index}",
        )
        rows = pq.read_table(
            matches[0],
            columns=["episode_index", "frame_index", "index", "is_success"],
        ).to_pylist()
        for row in rows:
            key = (int(row["episode_index"]), int(row["frame_index"]))
            base_by_key[key] = row

    sidecar_path = dataset_root / "meta" / f"returns_{TAG}.parquet"
    _require(sidecar_path.is_file(), f"smoke return sidecar is missing: {sidecar_path}")
    wanted = set(SAMPLE_EPISODE_FRAMES)
    returns_by_key = {
        (int(row["episode_index"]), int(row["frame_index"])): float(row["return"])
        for row in pq.read_table(
            sidecar_path,
            columns=["episode_index", "frame_index", "return"],
        ).to_pylist()
        if (int(row["episode_index"]), int(row["frame_index"])) in wanted
    }

    records = []
    for key in SAMPLE_EPISODE_FRAMES:
        _require(key in base_by_key, f"smoke base key is missing: {key}")
        _require(key in returns_by_key, f"smoke return key is missing: {key}")
        base = base_by_key[key]
        raw_return = returns_by_key[key]
        records.append(
            {
                "dataset_index": int(base["index"]),
                "episode_index": key[0],
                "frame_index": key[1],
                "normalized_return": raw_return / 639.0,
                "raw_return": raw_return,
                "stable_success": bool(base["is_success"]),
            }
        )
    return validate_sample_records(records)


def run_preflight() -> dict[str, Any]:
    """Validate config, exact local models, and value_train without GPU or Ray."""
    paths = default_paths()
    checks: dict[str, Any] = {}
    failures: list[str] = []

    try:
        checks["config"] = validate_config(paths["config"])
    except SmokeGateError as exc:
        failures.append(f"config: {exc}")

    try:
        checks["cache"] = validate_cache(paths["repo_root"])
    except PreflightError as exc:
        failures.append(f"cache: {exc}")

    shared_spec = formal_spec()
    for name, validator in (
        ("siglip2", validate_siglip),
        ("gemma3", validate_gemma),
    ):
        try:
            checks[name] = validator(shared_spec)
        except PreflightError as exc:
            failures.append(f"{name}: {exc}")

    try:
        checks["value_train"] = validate_split(
            paths["dataset"],
            split="value_train",
            tag=TAG,
            expected_episodes=300,
            expected_rows=96_000,
            expected_successes=200,
            expected_steps=320,
        ).to_dict()
    except (OSError, ReturnValidationError) as exc:
        failures.append(f"value_train: {exc}")

    try:
        checks["smoke_subset"] = validate_sample_identity(paths["dataset"])
    except (
        OSError,
        pa.ArrowException,
        SmokeGateError,
    ) as exc:
        failures.append(f"smoke_subset: {exc}")

    if failures:
        raise SmokeGateError(
            "Goal-9 ValueNet overfit-smoke preflight failed:\n"
            + "\n".join(f"  - {failure}" for failure in failures)
        )

    return {
        "schema": "task9_recap_goal9_value_overfit_smoke_preflight_v1",
        "overall_valid": True,
        "read_only": True,
        "offline": True,
        "ray_or_gpu_started": False,
        "checks": checks,
        "data_boundary": {
            "opened": ["value_train"],
            "forbidden": ["value_val", "holdout"],
        },
    }


def _unique_series(
    points: Sequence[ScalarPoint],
    *,
    tag: str,
    expected_steps: Sequence[int],
) -> list[ScalarPoint]:
    by_step: dict[int, ScalarPoint] = {}
    for point in points:
        _require(point.step >= 0, f"{tag} has a negative step: {point.step}")
        _require(
            math.isfinite(point.value),
            f"{tag} has NaN/Inf at TensorBoard step {point.step}",
        )
        previous = by_step.get(point.step)
        if previous is not None:
            _require(
                math.isclose(previous.value, point.value, rel_tol=0.0, abs_tol=0.0),
                f"{tag} has conflicting values at TensorBoard step {point.step}",
            )
            # SFTRunner emits training metrics twice at each step today.
            continue
        by_step[point.step] = point
    actual_steps = sorted(by_step)
    _require(
        actual_steps == list(expected_steps),
        f"{tag} steps mismatch: {actual_steps} != {list(expected_steps)}",
    )
    return [by_step[step] for step in actual_steps]


def evaluate_metric_series(
    series: Mapping[str, Sequence[ScalarPoint]],
) -> dict[str, Any]:
    """Apply finite-gradient and loss/MAE-decrease gates to scalar series."""
    train_steps = list(range(MAX_STEPS))
    eval_steps = list(range(EVAL_INTERVAL - 1, MAX_STEPS, EVAL_INTERVAL))
    required = (
        TRAIN_LOSS_TAG,
        TRAIN_MAE_TAG,
        TRAIN_GRAD_NORM_TAG,
        TRAIN_PRED_MEAN_TAG,
        TRAIN_PRED_STD_TAG,
        EVAL_LOSS_TAG,
        EVAL_MAE_TAG,
    )
    for tag in required:
        _require(tag in series, f"required smoke scalar is missing: {tag}")

    checked = {
        tag: _unique_series(
            series[tag],
            tag=tag,
            expected_steps=(eval_steps if tag.startswith("eval/") else train_steps),
        )
        for tag in required
    }
    values = {tag: [point.value for point in points] for tag, points in checked.items()}

    grad_norms = values[TRAIN_GRAD_NORM_TAG]
    _require(all(value >= 0.0 for value in grad_norms), "gradient norm is negative")
    _require(any(value > 0.0 for value in grad_norms), "all gradient norms are zero")
    pred_means = values[TRAIN_PRED_MEAN_TAG]
    _require(
        all(-1.0001 <= value <= 0.0001 for value in pred_means),
        "predicted expected value escaped categorical support [-1, 0]",
    )
    _require(
        all(value >= 0.0 for value in values[TRAIN_PRED_STD_TAG]),
        "predicted-value standard deviation is negative",
    )

    train_loss_initial = fmean(values[TRAIN_LOSS_TAG][:WINDOW_SIZE])
    train_loss_final = fmean(values[TRAIN_LOSS_TAG][-WINDOW_SIZE:])
    train_mae_initial = fmean(values[TRAIN_MAE_TAG][:WINDOW_SIZE])
    train_mae_final = fmean(values[TRAIN_MAE_TAG][-WINDOW_SIZE:])
    eval_loss_initial = values[EVAL_LOSS_TAG][0]
    eval_loss_final = values[EVAL_LOSS_TAG][-1]
    eval_mae_initial = values[EVAL_MAE_TAG][0]
    eval_mae_final = values[EVAL_MAE_TAG][-1]

    comparisons = {
        "train_loss_window": (train_loss_initial, train_loss_final),
        "train_mae_window": (train_mae_initial, train_mae_final),
        "same_subset_eval_loss": (eval_loss_initial, eval_loss_final),
        "same_subset_eval_mae": (eval_mae_initial, eval_mae_final),
    }
    relative_decreases: dict[str, float] = {}
    for name, (initial, final) in comparisons.items():
        _require(final < initial, f"{name} did not decrease: {final} >= {initial}")
        relative_decrease = (initial - final) / max(abs(initial), 1.0e-12)
        relative_decreases[name] = relative_decrease
        if name.startswith("same_subset_eval_"):
            _require(
                relative_decrease >= MIN_EVAL_RELATIVE_DECREASE,
                f"{name} decreased by less than 10%: {relative_decrease:.6f}",
            )

    return {
        "finite_train_steps": MAX_STEPS,
        "finite_eval_points": len(eval_steps),
        "gradient_norm": {
            "min": min(grad_norms),
            "max": max(grad_norms),
            "all_finite": True,
            "any_nonzero": True,
        },
        "decrease_gates": {
            name: {
                "initial": initial,
                "final": final,
                "relative_decrease": relative_decreases[name],
                "required_relative_decrease": (
                    MIN_EVAL_RELATIVE_DECREASE
                    if name.startswith("same_subset_eval_")
                    else 0.0
                ),
                "passed": True,
            }
            for name, (initial, final) in comparisons.items()
        },
        "minimum_eval_relative_decrease": MIN_EVAL_RELATIVE_DECREASE,
        "predicted_value_support": [-1.0, 0.0],
    }


def _event_accumulator(log_dir: Path) -> Any:
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError as exc:
        raise SmokeGateError(
            "tensorboard is required for the smoke metric gate"
        ) from exc
    accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    try:
        accumulator.Reload()
    except Exception as exc:
        raise SmokeGateError(
            f"cannot read TensorBoard events in {log_dir}: {exc}"
        ) from exc
    return accumulator


def _read_points(accumulator: Any, tag: str) -> list[ScalarPoint]:
    try:
        events = accumulator.Scalars(tag)
    except KeyError:
        return []
    return [
        ScalarPoint(step=int(event.step), value=float(event.value)) for event in events
    ]


def validate_checkpoint(checkpoint: Path) -> dict[str, Any]:
    """Validate the checkpoint files required for full-state reload and inference."""
    _require(checkpoint.is_dir(), f"smoke checkpoint is missing: {checkpoint}")
    _require(
        checkpoint.name == f"global_step_{CHECKPOINT_STEP}",
        f"unexpected smoke checkpoint step: {checkpoint.name}",
    )
    _require(checkpoint.parent.name == "checkpoints", "invalid checkpoint layout")
    _require(
        checkpoint.parent.parent.name == EXPERIMENT_NAME,
        "checkpoint is not from the isolated smoke experiment",
    )
    actor = checkpoint / "actor"
    dcp = actor / "dcp_checkpoint"
    metadata = dcp / ".metadata"
    shards = sorted(dcp.glob("*.distcp"))
    full_weights = actor / "model_state_dict/full_weights.pt"
    _require(metadata.is_file(), "smoke DCP .metadata is missing")
    _require(bool(shards), "smoke DCP checkpoint has no direct *.distcp shard")
    _require(
        full_weights.is_file() and full_weights.stat().st_size > 0,
        "smoke full_weights.pt is missing or empty",
    )
    return {
        "checkpoint": str(checkpoint.resolve()),
        "global_step": CHECKPOINT_STEP,
        "dcp_metadata": str(metadata.resolve()),
        "dcp_shards": [str(path.resolve()) for path in shards],
        "full_weights": str(full_weights.resolve()),
        "reload_contents": ["model", "optimizer", "lr_scheduler", "rng"],
    }


def assess_run(run_dir: Path) -> dict[str, Any]:
    """Assess actual smoke metrics and its final saved checkpoint read-only."""
    paths = default_paths()
    try:
        run_dir = run_dir.resolve(strict=True)
    except OSError as exc:
        raise SmokeGateError(f"smoke run directory does not exist: {run_dir}") from exc
    _require(run_dir.is_dir(), f"smoke run path is not a directory: {run_dir}")
    allowed_root = paths["runs_root"].resolve()
    _require(
        allowed_root in run_dir.parents,
        f"smoke run must be a child of {allowed_root}",
    )

    run_config = run_dir / "config.yaml"
    _require(run_config.is_file(), f"smoke run config is missing: {run_config}")
    current_summary = validate_config(paths["config"])
    run_summary = validate_config(run_config)
    _require(
        run_summary["config_sha256"] == current_summary["config_sha256"],
        "smoke run config differs from the current isolated smoke preset",
    )

    try:
        subset_summary = validate_sample_identity(paths["dataset"])
    except (OSError, pa.ArrowException, SmokeGateError) as exc:
        raise SmokeGateError(f"cannot revalidate smoke subset: {exc}") from exc

    tensorboard_dir = run_dir / "tensorboard"
    _require(
        tensorboard_dir.is_dir(),
        f"smoke TensorBoard directory is missing: {tensorboard_dir}",
    )
    accumulator = _event_accumulator(tensorboard_dir)
    scalar_tags = list(accumulator.Tags().get("scalars", []))
    contaminated = [
        tag
        for tag in scalar_tags
        if "value_val" in tag.lower() or "holdout" in tag.lower()
    ]
    _require(
        not contaminated,
        f"forbidden split metric contamination detected: {contaminated}",
    )
    series = {
        tag: _read_points(accumulator, tag)
        for tag in (
            TRAIN_LOSS_TAG,
            TRAIN_MAE_TAG,
            TRAIN_GRAD_NORM_TAG,
            TRAIN_PRED_MEAN_TAG,
            TRAIN_PRED_STD_TAG,
            EVAL_LOSS_TAG,
            EVAL_MAE_TAG,
        )
    }
    metric_summary = evaluate_metric_series(series)
    checkpoint = (
        run_dir / EXPERIMENT_NAME / "checkpoints" / f"global_step_{CHECKPOINT_STEP}"
    )
    checkpoint_summary = validate_checkpoint(checkpoint)
    event_files = sorted(
        str(path.resolve())
        for path in tensorboard_dir.rglob("events.out.tfevents.*")
        if path.is_file()
    )
    _require(bool(event_files), "smoke run contains no TensorBoard event file")

    return {
        "schema": "task9_recap_goal9_value_overfit_smoke_assessment_v1",
        "overall_valid": True,
        "read_only": True,
        "run_dir": str(run_dir),
        "config_sha256": run_summary["config_sha256"],
        "data_boundary": {
            "split": "value_train",
            "subset_policy": "four_episodes_by_four_explicit_frames",
            "subset_identity": subset_summary,
            "forbidden": ["value_val", "holdout"],
        },
        "event_files": event_files,
        "metrics": metric_summary,
        "checkpoint": checkpoint_summary,
        "remaining_gate": (
            "launch a fresh process with runner.resume_dir set to this checkpoint "
            "and runner.max_steps unchanged; exit 0 proves DCP full-state reload"
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight", help="Validate config, assets, and value_train")
    assess = subparsers.add_parser("assess", help="Gate actual metrics/checkpoint")
    assess.add_argument("--run-dir", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "preflight":
            summary = run_preflight()
        else:
            summary = assess_run(args.run_dir)
    except SmokeGateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
