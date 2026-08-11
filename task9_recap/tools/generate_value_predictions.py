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
"""Generate a strict, holdout-free five-checkpoint Goal-9 prediction set."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

try:
    from task9_recap.tools.value_checkpoint_evaluator import (
        ADAPTER_NAME,
        FORMAL_CANDIDATE_STEPS,
        PREDICTION_FILE,
        PREDICTION_MANIFEST,
        PREDICTION_SCHEMA,
        RETURN_MAX,
        RETURN_MIN,
        TAG,
        EvaluationContext,
        ValueEvaluationError,
        _assert_exact_keys,
        _sha256,
        build_evaluation_context,
        default_evaluation_spec,
        validate_candidate_checkpoint,
        validate_complete_candidate_set,
        validate_prediction_bundle,
    )
except ModuleNotFoundError:
    from value_checkpoint_evaluator import (
        ADAPTER_NAME,
        FORMAL_CANDIDATE_STEPS,
        PREDICTION_FILE,
        PREDICTION_MANIFEST,
        PREDICTION_SCHEMA,
        RETURN_MAX,
        RETURN_MIN,
        TAG,
        EvaluationContext,
        ValueEvaluationError,
        _assert_exact_keys,
        _sha256,
        build_evaluation_context,
        default_evaluation_spec,
        validate_candidate_checkpoint,
        validate_complete_candidate_set,
        validate_prediction_bundle,
    )

PREDICTION_SET_SCHEMA = "task9_recap_goal9_value_prediction_set_v1"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class PredictionGenerationError(RuntimeError):
    """Raised when strict ValueNet inference or publication fails."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PredictionGenerationError(message)


def adapter_code_sha256() -> str:
    """Return the identity of this approved task-local inference adapter."""
    return _sha256(Path(__file__).resolve())


def _write_new(path: Path, data: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def normalize_and_validate_state_dict(
    checkpoint_state: Mapping[str, Any],
    model_state: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Normalize an optional wrapper prefix and require exact keys and shapes."""
    _require(bool(checkpoint_state), "checkpoint state dict is empty")
    _require(
        all(isinstance(key, str) for key in checkpoint_state),
        "checkpoint state dict contains non-string keys",
    )
    _require(
        all(isinstance(value, torch.Tensor) for value in checkpoint_state.values()),
        "checkpoint state dict contains non-tensor values",
    )
    state = dict(checkpoint_state)
    model_keys = set(model_state)
    if not (model_keys & set(state)):
        _require(
            all(key.startswith("model.") for key in state),
            "checkpoint keys have no overlap with the model and no uniform model. prefix",
        )
        stripped = {key.removeprefix("model."): value for key, value in state.items()}
        _require(
            len(stripped) == len(state), "model. prefix stripping caused collisions"
        )
        state = stripped
    state_keys = set(state)
    missing = sorted(model_keys - state_keys)
    unexpected = sorted(state_keys - model_keys)
    _require(not missing, f"strict checkpoint has missing keys: {missing[:20]}")
    _require(
        not unexpected, f"strict checkpoint has unexpected keys: {unexpected[:20]}"
    )
    shape_mismatches = [
        {
            "key": key,
            "checkpoint": list(state[key].shape),
            "model": list(model_state[key].shape),
        }
        for key in sorted(model_keys)
        if state[key].shape != model_state[key].shape
    ]
    _require(
        not shape_mismatches,
        f"strict checkpoint has shape mismatches: {shape_mismatches[:10]}",
    )
    return state, {
        "strict": True,
        "tensor_count": len(state),
        "missing_key_count": 0,
        "unexpected_key_count": 0,
        "shape_mismatch_count": 0,
    }


def load_value_model_strict(
    checkpoint: Mapping[str, Any],
    *,
    context: EvaluationContext,
    device: str,
) -> tuple[Any, dict[str, Any]]:
    """Build the formal ValueNet and load full_weights.pt with strict=True."""
    from omegaconf import OmegaConf
    from openpi.transforms import compose
    from transformers import AutoTokenizer

    from rlinf.models.embodiment.value_model import get_model
    from rlinf.models.embodiment.value_model.checkpoint_utils import (
        build_input_transforms,
    )
    from rlinf.models.embodiment.value_model.processing import ValueProcessor

    _require(torch.cuda.is_available(), "CUDA is required for ValueNet inference")
    _require(
        re.fullmatch(r"cuda(?::[0-9]+)?", device) is not None, "device must be CUDA"
    )
    torch.cuda.set_device(torch.device(device))
    cfg = OmegaConf.create(
        {
            "model_path": None,
            "critic_expert_variant": "gemma_1m",
            "num_bins": 201,
            "v_min": -1.0,
            "v_max": 0.0,
            "value_dropout": 0.0,
            "precision": "bf16",
            "siglip_path": str(context.spec.siglip_dir),
            "gemma3_path": str(context.spec.gemma_dir),
            "freeze_vision_encoder": True,
            "freeze_vlm": False,
            "stop_gradient_to_vlm": False,
            "action_dim": 7,
            "action_horizon": 5,
            "max_token_len": 200,
        }
    )
    model = get_model(cfg)
    weight_path = Path(str(checkpoint["full_weights_path"]))
    try:
        checkpoint_state = torch.load(
            weight_path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise PredictionGenerationError(
            f"cannot safely load checkpoint weights {weight_path}: {exc}"
        ) from exc
    _require(
        isinstance(checkpoint_state, Mapping), "checkpoint payload is not a state dict"
    )
    normalized_state, strict_summary = normalize_and_validate_state_dict(
        checkpoint_state,
        model.state_dict(),
    )
    model.load_state_dict(normalized_state, strict=True)
    del checkpoint_state, normalized_state

    tokenizer = AutoTokenizer.from_pretrained(
        str(context.spec.gemma_dir),
        add_bos_token=True,
        local_files_only=True,
    )
    model.processor = ValueProcessor(tokenizer=tokenizer, max_token_len=200)
    transforms = build_input_transforms(
        env_type="libero",
        model_type="pi05",
        action_dim=7,
        default_prompt=None,
        norm_stats={},
        use_quantile_norm=True,
    )
    model._input_transform = compose(transforms)
    model._device = device
    model = model.to(device)
    model.eval()
    strict_summary.update(
        {
            "loader": "task_local_weights_only_plus_strict_true",
            "checkpoint_sha256": checkpoint["full_weights_sha256"],
            "observation_norm_stats": "explicit_empty_state_not_consumed_by_value_model",
        }
    )
    return model, strict_summary


def collect_predictions(
    batches: Iterable[tuple[list[dict], list[dict]]],
    *,
    value_model: Any,
    batch_size: int,
    episodes: int,
    steps_per_episode: int,
    expected_rows: int,
) -> pd.DataFrame:
    """Run batch inference and return one validated prediction for every frame."""
    records: list[dict[str, Any]] = []
    for observations, metadata in batches:
        outputs = value_model.infer_batch(
            observations,
            batch_size=batch_size,
            pretransformed=False,
            already_cpu_prepared=False,
        )
        _require(
            len(outputs) == len(metadata), "inference output/metadata size mismatch"
        )
        for output, item in zip(outputs, metadata, strict=True):
            value = output.get("value") if isinstance(output, Mapping) else None
            _require(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and np.isfinite(value),
                "ValueNet emitted a non-finite or non-numeric prediction",
            )
            records.append(
                {
                    "episode_index": int(item["episode_index"]),
                    "frame_index": int(item["frame_index"]),
                    "predicted_value": float(value),
                }
            )
    _require(len(records) == expected_rows, "ValueNet prediction row count mismatch")
    frame = pd.DataFrame.from_records(
        records,
        columns=["episode_index", "frame_index", "predicted_value"],
    )
    frame["episode_index"] = frame["episode_index"].astype(np.int64)
    frame["frame_index"] = frame["frame_index"].astype(np.int64)
    frame["predicted_value"] = frame["predicted_value"].astype(np.float64)
    frame = _assert_exact_keys(
        frame,
        episodes=episodes,
        steps=steps_per_episode,
        label="generated value_val predictions",
    )
    values = frame["predicted_value"].to_numpy(dtype=np.float64)
    _require(np.isfinite(values).all(), "ValueNet predictions contain NaN/Inf")
    _require(
        np.all(values >= -1.0 - 1e-6) and np.all(values <= 1e-6),
        "ValueNet predictions escape categorical support [-1, 0]",
    )
    return frame[["episode_index", "frame_index", "predicted_value"]]


def infer_value_val(
    value_model: Any,
    *,
    context: EvaluationContext,
    batch_size: int,
    num_workers: int,
) -> pd.DataFrame:
    """Decode and infer exactly the frozen value_val split."""
    from examples.recap.process.compute_advantages import (
        ValueInferenceDataset,
        advantage_collate_fn,
        load_lerobot_dataset,
    )

    dataset_path = context.spec.dataset_root / "value_val"
    _require(
        dataset_path.is_dir() and not dataset_path.is_symlink(), "value_val is invalid"
    )
    _require(
        all("holdout" not in part.lower() for part in dataset_path.resolve().parts),
        "holdout path is forbidden",
    )
    dataset, tasks, metadata, returns_sidecar = load_lerobot_dataset(
        dataset_path,
        returns_tag=TAG,
    )
    _require(
        len(dataset) == context.spec.val_rows, "value_val dataset row count mismatch"
    )
    _require(
        metadata.total_episodes == context.spec.val_episodes,
        "value_val dataset episode count mismatch",
    )
    inference_dataset = ValueInferenceDataset(
        dataset,
        "libero",
        tasks,
        input_transform=None,
        prepare_observation_cpu=None,
        returns_sidecar=returns_sidecar,
    )
    dataloader = torch.utils.data.DataLoader(
        inference_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        collate_fn=advantage_collate_fn,
        shuffle=False,
        pin_memory=True,
    )
    return collect_predictions(
        dataloader,
        value_model=value_model,
        batch_size=batch_size,
        episodes=context.spec.val_episodes,
        steps_per_episode=context.spec.steps_per_episode,
        expected_rows=context.spec.val_rows,
    )


def build_prediction_manifest(
    *,
    checkpoint: Mapping[str, Any],
    context: EvaluationContext,
    prediction_sha256: str,
) -> dict[str, Any]:
    """Build the exact completed prediction-sidecar manifest."""
    return {
        "schema": PREDICTION_SCHEMA,
        "split": "value_val",
        "tag": TAG,
        "episodes": context.spec.val_episodes,
        "rows": context.spec.val_rows,
        "steps_per_episode": context.spec.steps_per_episode,
        "producer": {
            "adapter": ADAPTER_NAME,
            "status": "completed",
            "adapter_code_sha256": adapter_code_sha256(),
            "holdout_accessed": False,
        },
        "checkpoint": dict(checkpoint),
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
            "sha256": prediction_sha256,
            "columns": ["episode_index", "frame_index", "predicted_value"],
        },
    }


def write_prediction_sidecar(
    directory: Path,
    *,
    predictions: pd.DataFrame,
    checkpoint: Mapping[str, Any],
    context: EvaluationContext,
) -> dict[str, Any]:
    """Write and immediately validate one sidecar inside a staging set."""
    directory.mkdir(mode=0o700)
    prediction_path = directory / PREDICTION_FILE
    table = pa.table(
        {
            "episode_index": pa.array(predictions["episode_index"], type=pa.int64()),
            "frame_index": pa.array(predictions["frame_index"], type=pa.int64()),
            "predicted_value": pa.array(
                predictions["predicted_value"], type=pa.float64()
            ),
        }
    )
    pq.write_table(table, prediction_path, compression="zstd")
    prediction_sha256 = _sha256(prediction_path)
    manifest = build_prediction_manifest(
        checkpoint=checkpoint,
        context=context,
        prediction_sha256=prediction_sha256,
    )
    _write_new(
        directory / PREDICTION_MANIFEST,
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    validated = validate_prediction_bundle(directory, context=context)
    return {
        "relative_directory": directory.name,
        "global_step": checkpoint["global_step"],
        "checkpoint_sha256": checkpoint["full_weights_sha256"],
        "prediction_sha256": validated.prediction_sha256,
        "manifest_sha256": validated.manifest_sha256,
    }


def resolve_formal_checkpoints(
    training_run: Path,
    *,
    context: EvaluationContext,
) -> list[dict[str, Any]]:
    """Resolve exactly the five frozen epoch checkpoints under one run."""
    requested = training_run.expanduser()
    _require(not requested.is_symlink(), "training run must not be a symlink")
    run = requested.resolve(strict=True)
    runs_root = context.spec.training_runs_root.resolve()
    _require(
        run.parent == runs_root, "training run must be one direct formal run child"
    )
    checkpoints = [
        validate_candidate_checkpoint(
            run / "goal9_value_sft/checkpoints" / f"global_step_{step}",
            spec=context.spec,
            config_sha256=context.config_summary["config_sha256"],
        )
        for step in FORMAL_CANDIDATE_STEPS
    ]
    validate_complete_candidate_set(
        [{"checkpoint": checkpoint} for checkpoint in checkpoints]
    )
    return checkpoints


def generate_prediction_set(
    *,
    training_run: Path,
    prediction_set_id: str,
    batch_size: int,
    num_workers: int,
    device: str,
) -> dict[str, Any]:
    """Infer all five checkpoints and atomically publish one prediction set."""
    _require(
        SAFE_ID.fullmatch(prediction_set_id) is not None, "unsafe prediction set id"
    )
    _require(batch_size > 0, "batch size must be positive")
    _require(0 <= num_workers <= 32, "num_workers must be in [0, 32]")
    context = build_evaluation_context(default_evaluation_spec())
    checkpoints = resolve_formal_checkpoints(training_run, context=context)
    predictions_root = context.spec.predictions_root.resolve()
    predictions_root.mkdir(parents=True, exist_ok=True)
    _require(
        not predictions_root.is_symlink(), "predictions root must not be a symlink"
    )
    destination = predictions_root / prediction_set_id
    _require(
        not destination.exists() and not destination.is_symlink(),
        f"refusing to overwrite prediction set: {destination}",
    )
    staging = Path(
        tempfile.mkdtemp(prefix=f".{prediction_set_id}.staging-", dir=predictions_root)
    )
    candidate_summaries = []
    try:
        for checkpoint in checkpoints:
            model = None
            try:
                model, strict_load = load_value_model_strict(
                    checkpoint,
                    context=context,
                    device=device,
                )
                predictions = infer_value_val(
                    model,
                    context=context,
                    batch_size=batch_size,
                    num_workers=num_workers,
                )
                summary = write_prediction_sidecar(
                    staging / f"global_step_{checkpoint['global_step']}",
                    predictions=predictions,
                    checkpoint=checkpoint,
                    context=context,
                )
                summary["strict_load"] = strict_load
                candidate_summaries.append(summary)
            finally:
                if model is not None:
                    del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        set_manifest = {
            "schema": PREDICTION_SET_SCHEMA,
            "status": "completed",
            "split": "value_val",
            "holdout_accessed": False,
            "adapter": ADAPTER_NAME,
            "adapter_code_sha256": adapter_code_sha256(),
            "training_run": checkpoints[0]["run_dir"],
            "required_global_steps": list(FORMAL_CANDIDATE_STEPS),
            "candidate_count": len(candidate_summaries),
            "candidates": candidate_summaries,
            "data_identity": context.data_identity,
            "model_identity": context.model_identity,
        }
        _write_new(
            staging / "prediction_set_manifest.json",
            json.dumps(
                set_manifest,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
        )
        _write_new(staging / "STATUS", "completed\n")
        staging.rename(destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return {
        "prediction_set": str(destination),
        "status": "completed",
        "candidate_count": len(candidate_summaries),
        "required_global_steps": list(FORMAL_CANDIDATE_STEPS),
        "prediction_dirs": [
            str(destination / f"global_step_{step}") for step in FORMAL_CANDIDATE_STEPS
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the formal five-checkpoint adapter CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", required=True, type=Path)
    parser.add_argument("--prediction-set-id", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main() -> int:
    """Generate and atomically publish one complete five-checkpoint set."""
    args = build_parser().parse_args()
    try:
        result = generate_prediction_set(
            training_run=args.training_run,
            prediction_set_id=args.prediction_set_id,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
        )
    except (
        OSError,
        ValueError,
        ValueEvaluationError,
        PredictionGenerationError,
    ) as exc:
        raise SystemExit(f"value prediction generation failed: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
