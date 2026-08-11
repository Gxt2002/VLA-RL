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
"""Read-only, offline preflight for formal Goal-9 ValueNet training."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

try:
    from task9_recap.tools.validate_returns import (
        ReturnValidationError,
        validate_split,
    )
    from task9_recap.tools.value_cache_goal9 import (
        CacheContractError,
        validate_cache_environment,
    )
except ModuleNotFoundError:
    from validate_returns import ReturnValidationError, validate_split
    from value_cache_goal9 import (
        CacheContractError,
        validate_cache_environment,
    )

TAG = "goal9_sft_r1"
EXPECTED_STEPS = 320
GLOBAL_BATCH_SIZE = 64
UPDATES_PER_EPOCH = 1_500
MAX_EPOCHS = 5
MAX_STEPS = 7_500
CHECKPOINT_INTERVAL = 1_500
SELECTION_MAE_TAG = "eval/goal9_value_val/expected_value_mae"
SIGLIP_SIZE = 4_541_963_488
SIGLIP_SHA256 = "2041e5330b3db96299b26bc3a6506c7fa8d5e61d5c94f267dd8aa4cfb12c1050"
SIGLIP_TENSOR_COUNT = 888
SPLIT_SPECS = (
    ("value_train", 300, 96_000),
    ("value_val", 50, 16_000),
    ("holdout", 50, 16_000),
)


class PreflightError(RuntimeError):
    """Raised when one or more formal-training gates fail."""


@dataclass(frozen=True)
class PreflightSpec:
    """Filesystem and identity contract used by the preflight."""

    repo_root: Path
    config_path: Path
    dataset_root: Path
    siglip_dir: Path
    gemma_dir: Path
    runs_root: Path
    siglip_size: int = SIGLIP_SIZE
    siglip_sha256: str = SIGLIP_SHA256
    siglip_tensor_count: int = SIGLIP_TENSOR_COUNT
    split_specs: tuple[tuple[str, int, int], ...] = SPLIT_SPECS
    expected_steps: int = EXPECTED_STEPS


def default_spec() -> PreflightSpec:
    """Return the frozen Goal-9 ValueNet filesystem contract."""
    repo_root = Path(__file__).resolve().parents[2]
    task_root = repo_root / "task9_recap"
    return PreflightSpec(
        repo_root=repo_root,
        config_path=task_root / "configs/value/goal9_value_sft.yaml",
        dataset_root=task_root / "data" / TAG,
        siglip_dir=task_root / "artifacts/pretrained/siglip2-so400m-patch14-224",
        gemma_dir=task_root / "artifacts/pretrained/gemma-3-270m",
        runs_root=task_root / "runs/value",
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PreflightError(message)


def validate_cache(repo_root: Path) -> dict[str, Any]:
    """Validate fixed worker cache paths without creating directories."""
    try:
        return validate_cache_environment(repo_root)
    except CacheContractError as exc:
        raise PreflightError(str(exc)) from exc


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise PreflightError(f"cannot read YAML {path}: {exc}") from exc
    _require(isinstance(value, dict), f"expected a YAML mapping: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as file:
            while chunk := file.read(8 * 1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise PreflightError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _nested(mapping: Mapping[str, Any], dotted_key: str) -> Any:
    value: Any = mapping
    for key in dotted_key.split("."):
        _require(
            isinstance(value, Mapping), f"config path is not a mapping: {dotted_key}"
        )
        _require(key in value, f"config is missing required key: {dotted_key}")
        value = value[key]
    return value


def _expect_config(config: Mapping[str, Any], key: str, expected: Any) -> None:
    actual = _nested(config, key)
    _require(actual == expected, f"config drift at {key}: {actual!r} != {expected!r}")


def validate_config(path: Path) -> dict[str, Any]:
    """Validate the raw Hydra preset without resolving or mutating it."""
    config = _load_yaml(path)
    resolver = "$" + "{oc.env:REPO_PATH}"
    run_resolver = "$" + "{oc.env:TASK9_RECAP_VALUE_RUN_DIR}"
    cache_resolver = "$" + "{oc.env:TASK9_RECAP_VALUE_CACHE_DIR}"
    ipc_tmp_resolver = "$" + "{oc.env:TASK9_RECAP_VALUE_IPC_TMPDIR}"
    expected = {
        "cluster.component_placement.actor,env,rollout": {
            "node_group": "value_cache",
            "placement": "all",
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
                                "HF_DATASETS_CACHE": f"{cache_resolver}/huggingface/datasets"
                            },
                            {"TMPDIR": ipc_tmp_resolver},
                        ],
                    }
                ],
            }
        ],
        "cluster.num_nodes": 1,
        "runner.task_type": "sft",
        "runner.logger.log_path": run_resolver,
        "runner.logger.experiment_name": "goal9_value_sft",
        "runner.logger.logger_backends": ["tensorboard"],
        "runner.max_epochs": MAX_EPOCHS,
        "runner.max_steps": MAX_STEPS,
        "runner.val_check_interval": CHECKPOINT_INTERVAL,
        "runner.save_interval": CHECKPOINT_INTERVAL,
        "runner.resume_dir": None,
        "data.tag": TAG,
        "data.do_augment": True,
        "data.gamma": 1.0,
        "data.action_horizon": 5,
        "data.normalize_to_minus_one_zero": True,
        "data.include_next_obs": False,
        "data.action_dim": 7,
        "data.robot_type": "libero",
        "data.model_type": "pi05",
        "actor.training_backend": "fsdp",
        "actor.micro_batch_size": 4,
        "actor.global_batch_size": GLOBAL_BATCH_SIZE,
        "actor.enable_offload": False,
        "actor.model.precision": "bf16",
        "actor.model.siglip_path": (
            f"{resolver}/task9_recap/artifacts/pretrained/siglip2-so400m-patch14-224"
        ),
        "actor.model.gemma3_path": (
            f"{resolver}/task9_recap/artifacts/pretrained/gemma-3-270m"
        ),
        "actor.model.tokenizer_path": (
            f"{resolver}/task9_recap/artifacts/pretrained/gemma-3-270m"
        ),
        "actor.model.critic_expert_variant": "gemma_1m",
        "actor.model.num_bins": 201,
        "actor.model.v_min": -1.0,
        "actor.model.v_max": 0.0,
        "actor.model.freeze_vision_encoder": True,
        "actor.model.freeze_vlm": False,
        "actor.model.stop_gradient_to_vlm": False,
        "actor.model.action_dim": 7,
        "actor.model.action_horizon": 5,
        "actor.optim.lr": 5.0e-5,
        "actor.optim.value_lr": 1.0e-4,
        "actor.optim.lr_scheduler": "constant",
        "actor.optim.lr_warmup_steps": 375,
        "actor.optim.total_training_steps": MAX_STEPS,
        "actor.fsdp_config.strategy": "fsdp",
        "actor.fsdp_config.sharding_strategy": "full_shard",
        "actor.fsdp_config.use_orig_params": True,
        "actor.fsdp_config.gradient_checkpointing": False,
        "actor.fsdp_config.cpu_offload": False,
        "reward.use_reward_model": False,
        "critic.use_critic_model": False,
    }
    for key, value in expected.items():
        _expect_config(config, key, value)

    train_entries = _nested(config, "data.train_data_paths")
    eval_entries = _nested(config, "data.eval_data_paths")
    _require(
        isinstance(train_entries, list) and len(train_entries) == 1,
        "formal config must contain exactly one training dataset",
    )
    _require(
        isinstance(eval_entries, list) and len(eval_entries) == 1,
        "formal config must contain exactly one validation dataset",
    )
    expected_train = {
        "dataset_path": f"{resolver}/task9_recap/data/{TAG}/value_train",
        "type": "rollout",
        "weight": 1.0,
        "robot_type": "libero",
        "model_type": "pi05",
    }
    expected_eval = {
        "name": "goal9_value_val",
        "dataset_path": f"{resolver}/task9_recap/data/{TAG}/value_val",
        "max_samples": None,
        "robot_type": "libero",
        "model_type": "pi05",
    }
    _require(train_entries[0] == expected_train, "formal train dataset entry drifted")
    _require(eval_entries[0] == expected_eval, "formal validation entry drifted")
    serialized = json.dumps(config, sort_keys=True).lower()
    _require("holdout" not in serialized, "holdout must not appear in training config")

    defaults = config.get("defaults")
    _require(isinstance(defaults, list), "config defaults must be a list")
    _require(
        "model/value@actor.model" in defaults,
        "config must inherit the ValueNet model schema",
    )
    _require(
        "training_backend/fsdp@actor.fsdp_config" in defaults,
        "config must inherit the FSDP schema",
    )
    _require(
        96_000 % GLOBAL_BATCH_SIZE == 0
        and 96_000 // GLOBAL_BATCH_SIZE == UPDATES_PER_EPOCH,
        "frozen optimizer-step arithmetic is inconsistent",
    )
    _require(
        UPDATES_PER_EPOCH * MAX_EPOCHS == MAX_STEPS,
        "five-epoch optimizer-step arithmetic is inconsistent",
    )
    return {
        "config_path": str(path.resolve()),
        "config_sha256": _sha256(path),
        "epochs": MAX_EPOCHS,
        "global_batch_size": GLOBAL_BATCH_SIZE,
        "optimizer_updates_per_epoch": UPDATES_PER_EPOCH,
        "total_optimizer_updates": MAX_STEPS,
        "validation_interval_updates": CHECKPOINT_INTERVAL,
        "save_interval_updates": CHECKPOINT_INTERVAL,
        "freeze_strategy": {
            "status": "r1_requires_overfit_smoke",
            "freeze_vision_encoder": True,
            "freeze_vlm": False,
            "trainable": [
                "gemma3_270m",
                "fresh_multimodal_projection",
                "gemma_1m_value_expert",
                "value_head",
            ],
        },
    }


def _safetensor_keys(path: Path) -> list[str]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise PreflightError(
            "safetensors is required for offline model-header validation"
        ) from exc
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            return list(handle.keys())
    except Exception as exc:
        raise PreflightError(f"cannot read safetensors header {path}: {exc}") from exc


def validate_siglip(spec: PreflightSpec) -> dict[str, Any]:
    """Validate the exact approved SigLIP2 local artifact."""
    model_dir = spec.siglip_dir
    _require(model_dir.is_dir(), f"SigLIP2 directory is missing: {model_dir}")
    weights = model_dir / "model.safetensors"
    _require(weights.is_file(), f"SigLIP2 weights are missing: {weights}")
    actual_size = weights.stat().st_size
    _require(
        actual_size == spec.siglip_size,
        f"SigLIP2 size mismatch: {actual_size} != {spec.siglip_size}",
    )
    actual_sha = _sha256(weights)
    _require(
        actual_sha == spec.siglip_sha256,
        f"SigLIP2 SHA256 mismatch: {actual_sha} != {spec.siglip_sha256}",
    )
    keys = _safetensor_keys(weights)
    _require(
        len(keys) == spec.siglip_tensor_count,
        "SigLIP2 safetensors tensor-count mismatch: "
        f"{len(keys)} != {spec.siglip_tensor_count}",
    )
    config = _load_json(model_dir / "config.json")
    vision = config.get("vision_config")
    _require(isinstance(vision, dict), "SigLIP2 config has no vision_config")
    _require(vision.get("hidden_size") == 1152, "SigLIP2 hidden_size is not 1152")
    _require(vision.get("patch_size") == 14, "SigLIP2 patch_size is not 14")
    return {
        "path": str(model_dir.resolve()),
        "weights": str(weights.resolve()),
        "size_bytes": actual_size,
        "sha256": actual_sha,
        "tensor_count": len(keys),
        "header_readable": True,
    }


def _safe_model_file(model_dir: Path, relative_name: str) -> Path:
    candidate = (model_dir / relative_name).resolve()
    root = model_dir.resolve()
    _require(
        candidate == root or root in candidate.parents,
        f"model index escapes fixed local directory: {relative_name}",
    )
    _require(candidate.is_file(), f"model shard is missing: {candidate}")
    return candidate


def _gemma_weight_files(model_dir: Path) -> list[Path]:
    direct = model_dir / "model.safetensors"
    index_path = model_dir / "model.safetensors.index.json"
    _require(
        direct.is_file() ^ index_path.is_file(),
        "Gemma must contain exactly one of model.safetensors or "
        "model.safetensors.index.json",
    )
    if direct.is_file():
        return [direct]
    index = _load_json(index_path)
    weight_map = index.get("weight_map")
    _require(isinstance(weight_map, dict) and weight_map, "Gemma weight_map is empty")
    shard_names = sorted(set(weight_map.values()))
    _require(
        all(isinstance(name, str) and name for name in shard_names),
        "Gemma weight_map contains an invalid shard name",
    )
    return [_safe_model_file(model_dir, name) for name in shard_names]


def validate_gemma(spec: PreflightSpec) -> dict[str, Any]:
    """Validate Gemma 3 270M strictly from the fixed local directory."""
    model_dir = spec.gemma_dir
    _require(
        model_dir.is_dir(),
        "Gemma 3 270M is missing at the fixed offline path "
        f"{model_dir}. Downloading, alternative models, and quantized substitutes "
        "are forbidden during preflight.",
    )
    config = _load_json(model_dir / "config.json")
    _require(
        config.get("model_type") == "gemma3_text",
        f"Gemma model_type mismatch: {config.get('model_type')!r}",
    )
    _require(config.get("hidden_size") == 640, "Gemma hidden_size is not 640")
    _require(config.get("head_dim") == 256, "Gemma head_dim is not 256")
    architectures = config.get("architectures")
    if architectures is not None:
        _require(
            isinstance(architectures, list) and "Gemma3ForCausalLM" in architectures,
            "Gemma architectures does not contain Gemma3ForCausalLM",
        )

    tokenizer_config = model_dir / "tokenizer_config.json"
    _require(
        tokenizer_config.is_file(),
        f"Gemma tokenizer_config.json is missing: {tokenizer_config}",
    )
    _require(
        (model_dir / "tokenizer.json").is_file()
        or (model_dir / "tokenizer.model").is_file(),
        "Gemma tokenizer.json/tokenizer.model is missing",
    )
    weight_files = _gemma_weight_files(model_dir)
    total_tensors = 0
    for weight_file in weight_files:
        _require(weight_file.stat().st_size > 0, f"empty Gemma shard: {weight_file}")
        total_tensors += len(_safetensor_keys(weight_file))
    _require(total_tensors > 0, "Gemma safetensors contains no tensors")
    return {
        "path": str(model_dir.resolve()),
        "model_type": config["model_type"],
        "hidden_size": config["hidden_size"],
        "head_dim": config["head_dim"],
        "weight_files": [path.name for path in weight_files],
        "tensor_count": total_tensors,
        "headers_readable": True,
        "network_access": False,
    }


def validate_data(spec: PreflightSpec) -> dict[str, Any]:
    """Validate train/value_val while inspecting holdout cardinality only."""
    dataset_root = spec.dataset_root
    _require(dataset_root.is_dir(), f"Goal-9 dataset root is missing: {dataset_root}")
    manifest_path = dataset_root / "conversion_manifest.json"
    manifest = _load_json(manifest_path)
    _require(manifest.get("tag") == TAG, "conversion manifest tag mismatch")
    _require(
        manifest.get("totals") == {"episodes": 400, "frames": 128_000},
        "conversion manifest totals mismatch",
    )
    manifest_splits = manifest.get("splits")
    _require(isinstance(manifest_splits, dict), "conversion manifest has no splits")

    split_lookup = {name: (episodes, rows) for name, episodes, rows in spec.split_specs}
    validations: dict[str, Any] = {}
    stable_total = 0
    for split, (episodes, rows) in split_lookup.items():
        split_manifest = manifest_splits.get(split)
        _require(isinstance(split_manifest, dict), f"manifest missing split {split}")
        _require(
            split_manifest.get("episodes") == episodes,
            f"{split} manifest episode count mismatch",
        )
        _require(
            split_manifest.get("frames") == rows,
            f"{split} manifest frame count mismatch",
        )
        successes = split_manifest.get("stable_success_count")
        _require(
            isinstance(successes, int) and not isinstance(successes, bool),
            f"{split} stable_success_count is not an int",
        )
        stable_total += successes
        if split == "holdout":
            validations[split] = {
                "episodes": episodes,
                "rows": rows,
                "inspection": "manifest_cardinality_only",
                "opened_for_training_preflight": False,
            }
            continue
        reader = split_manifest.get("reader_verification")
        _require(
            isinstance(reader, dict) and reader.get("reader_reload_verified") is True,
            f"{split} was not verified by an actual LeRobot reader reload",
        )
        try:
            result = validate_split(
                dataset_root / split,
                split=split,
                tag=TAG,
                expected_episodes=episodes,
                expected_rows=rows,
                expected_successes=successes,
                expected_steps=spec.expected_steps,
            )
        except ReturnValidationError as exc:
            raise PreflightError(str(exc)) from exc
        validations[split] = result.to_dict()

    _require(
        stable_total == 268, f"global stable-success count mismatch: {stable_total}"
    )
    train = validations["value_train"]
    _require(
        train["return_min"] == -639.0 and train["return_max"] == 0.0,
        "value_train must contain the full normalization range [-639, 0]",
    )
    return {
        "dataset_root": str(dataset_root.resolve()),
        "manifest_sha256": _sha256(manifest_path),
        "tag": TAG,
        "splits": validations,
        "holdout_policy": (
            "manifest cardinality only; never loaded by training, validation, "
            "or checkpoint selection"
        ),
    }


def validate_resume(
    resume_dir: Path,
    *,
    runs_root: Path,
    config_sha256: str,
) -> dict[str, Any]:
    """Validate an epoch-boundary DCP checkpoint without loading it."""
    try:
        checkpoint = resume_dir.resolve(strict=True)
    except OSError as exc:
        raise PreflightError(f"resume checkpoint does not exist: {resume_dir}") from exc
    allowed_root = runs_root.resolve()
    _require(
        allowed_root in checkpoint.parents,
        f"resume checkpoint must be under {allowed_root}",
    )
    _require(checkpoint.is_dir(), f"resume checkpoint is not a directory: {checkpoint}")
    match = re.fullmatch(r"global_step_([0-9]+)", checkpoint.name)
    _require(match is not None, "resume directory must end in global_step_<N>")
    step = int(match.group(1))
    _require(0 < step < MAX_STEPS, f"resume step must be in (0, {MAX_STEPS})")
    _require(
        step % CHECKPOINT_INTERVAL == 0,
        "resume is allowed only at a saved epoch boundary",
    )
    _require(checkpoint.parent.name == "checkpoints", "invalid checkpoint layout")
    later_steps = []
    for sibling in checkpoint.parent.glob("global_step_*"):
        sibling_match = re.fullmatch(r"global_step_([0-9]+)", sibling.name)
        if sibling_match is not None and int(sibling_match.group(1)) > step:
            later_steps.append(int(sibling_match.group(1)))
    _require(
        not later_steps,
        "resume checkpoint is not the newest saved checkpoint; later steps exist: "
        f"{sorted(later_steps)}",
    )
    experiment_dir = checkpoint.parent.parent
    _require(
        experiment_dir.name == "goal9_value_sft",
        "resume checkpoint is not from goal9_value_sft",
    )
    run_root = experiment_dir.parent
    run_config = run_root / "config.yaml"
    _require(run_config.is_file(), f"resume run config is missing: {run_config}")
    run_config_sha = _sha256(run_config)
    _require(
        run_config_sha == config_sha256,
        "resume config SHA256 differs from the current formal config",
    )

    actor = checkpoint / "actor"
    dcp = actor / "dcp_checkpoint"
    full_weights = actor / "model_state_dict/full_weights.pt"
    _require((dcp / ".metadata").is_file(), "resume DCP .metadata is missing")
    _require(
        any(dcp.glob("*.distcp")),
        "resume DCP checkpoint has no direct *.distcp shard",
    )
    _require(
        full_weights.is_file() and full_weights.stat().st_size > 0,
        "resume full_weights.pt is missing or empty",
    )
    return {
        "enabled": True,
        "checkpoint": str(checkpoint),
        "global_step": step,
        "remaining_optimizer_updates": MAX_STEPS - step,
        "run_root": str(run_root),
        "restores": ["model", "optimizer", "lr_scheduler"],
        "max_steps_semantics": "absolute_total_not_additional",
    }


def run_preflight(
    spec: PreflightSpec | None = None,
    *,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all independent gates and aggregate failures."""
    spec = spec or default_spec()
    checks: dict[str, Any] = {}
    failures: list[str] = []

    stages = (
        ("config", lambda: validate_config(spec.config_path)),
        ("cache", lambda: validate_cache(spec.repo_root)),
        ("siglip2", lambda: validate_siglip(spec)),
        ("gemma3", lambda: validate_gemma(spec)),
        ("data", lambda: validate_data(spec)),
    )
    for name, stage in stages:
        try:
            checks[name] = stage()
        except PreflightError as exc:
            failures.append(f"{name}: {exc}")

    if resume_dir is not None:
        config_summary = checks.get("config")
        if config_summary is None:
            failures.append("resume: cannot validate resume before config passes")
        else:
            try:
                checks["resume"] = validate_resume(
                    resume_dir,
                    runs_root=spec.runs_root,
                    config_sha256=config_summary["config_sha256"],
                )
            except PreflightError as exc:
                failures.append(f"resume: {exc}")
    else:
        checks["resume"] = {
            "enabled": False,
            "start_global_step": 0,
            "initialization": "pretrained_backbones_plus_fresh_projection_expert_head",
        }

    if failures:
        message = "Goal-9 ValueNet preflight failed:\n" + "\n".join(
            f"  - {failure}" for failure in failures
        )
        raise PreflightError(message)

    return {
        "schema": "task9_recap_goal9_value_preflight_v1",
        "overall_valid": True,
        "read_only": True,
        "offline": True,
        "ray_or_gpu_started": False,
        "checks": checks,
        "selection_protocol": {
            "training_split": "value_train",
            "selection_split": "value_val",
            "selection_metric": SELECTION_MAE_TAG,
            "selection_status": "provisional_until_read_only_gate_evaluator",
            "required_value_val_gates": {
                "frame_mae": (
                    "at least 10% lower than both constant-mean and "
                    "constant-median baselines over all value_val frames"
                ),
                "success_auc": (
                    "episode frame-0 prediction versus stable_success; "
                    "all-frame AUC is forbidden"
                ),
                "temporal_trend": (
                    "within-episode prediction-vs-frame Spearman and mean delta-V"
                ),
            },
            "holdout": (
                "evaluate exactly once after final checkpoint selection; never "
                "use for training or model selection"
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume-dir",
        type=Path,
        default=None,
        help="Optional existing global_step_N directory to validate for resume.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = run_preflight(resume_dir=args.resume_dir)
    except PreflightError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
