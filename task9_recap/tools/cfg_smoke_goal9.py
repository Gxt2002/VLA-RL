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
"""Fail-closed launch and post-run gates for the Goal-9 CFG one-step smoke.

This module never launches training.  It validates the NAS-only caches, records
the immutable command/provenance contract, and assesses the resulting
TensorBoard events after the launcher has exited successfully.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

CACHE_PREFLIGHT_SCHEMA = "task9_recap_cfg_cache_preflight_v1"
COMMAND_SCHEMA = "task9_recap_goal9_cfg_smoke_command_v1"
FORMAL_PREFLIGHT_SCHEMA = "task9_recap_cfg_preflight_v1"
POSTCHECK_SCHEMA = "task9_recap_goal9_cfg_smoke_postcheck_v1"
PROVENANCE_SCHEMA = "task9_recap_goal9_cfg_smoke_provenance_v1"

TOKENIZER_RELATIVE = Path("big_vision/paligemma_tokenizer.model")
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
FORMAL_CONFIG_RELATIVE = Path("task9_recap/configs/train/goal9_cfg_ft_r1.yaml")
WORKER_RELATIVE = Path("rlinf/workers/sft/fsdp_cfg_worker.py")
ENTRYPOINT_RELATIVE = Path("examples/recap/cfg/train_cfg.py")
FIXED_PYTHON_RELATIVE = Path(".venv-openpi-libero/bin/python")

SMOKE_OVERRIDES = (
    "runner.max_epochs=1",
    "runner.max_steps=1",
    "runner.save_interval=-1",
    "actor.global_batch_size=8",
    "actor.optim.lr_warmup_steps=0",
    "data.num_workers=1",
)
SMOKE_RESOLVED_FIELDS: Mapping[str, Any] = {
    "runner.max_epochs": 1,
    "runner.max_steps": 1,
    "runner.save_interval": -1,
    "actor.global_batch_size": 8,
    "actor.optim.lr_warmup_steps": 0,
    "data.num_workers": 1,
}
REQUIRED_SCALAR_TAGS = (
    "train/loss",
    "train/grad_norm",
    "train/learning_rate",
    "time/step",
)
GRADIENT_CHECKPOINT_DISABLE_MARKER = "self.model.gradient_checkpointing_disable()"


class CfgSmokeError(RuntimeError):
    """Raised when a Goal-9 CFG smoke invariant is violated."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CfgSmokeError(message)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    _require(resolved.is_file(), f"expected a regular file: {resolved}")
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(resolved),
    }


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CfgSmokeError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CfgSmokeError(f"cannot read YAML {path}: {exc}") from exc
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


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    target = path.expanduser()
    _require(
        not target.exists() and not target.is_symlink(),
        f"refusing to overwrite output: {target}",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _expected_paths(repo_root: Path) -> dict[str, Path]:
    repo = repo_root.expanduser().resolve(strict=True)
    return {
        "repo": repo,
        "cache_root": repo / "task9_recap/cache",
        "openpi_home": repo / "task9_recap/cache/openpi",
        "hf_home": repo / "task9_recap/cache/huggingface",
        "hf_datasets": repo / "task9_recap/cache/huggingface/datasets",
        "tmpdir": Path("/tmp/t9c"),
        "formal_config": repo / FORMAL_CONFIG_RELATIVE,
        "worker": repo / WORKER_RELATIVE,
        "entrypoint": repo / ENTRYPOINT_RELATIVE,
        "python": repo / FIXED_PYTHON_RELATIVE,
        "runs_root": repo / "task9_recap/runs/cfg_smoke",
    }


def validate_cache_environment(repo_root: Path) -> dict[str, Any]:
    """Validate that CFG launch assets are local, fixed, and NAS-backed."""
    paths = _expected_paths(repo_root)
    expected_env = {
        "OPENPI_DATA_HOME": paths["openpi_home"],
        "HF_HOME": paths["hf_home"],
        "HF_DATASETS_CACHE": paths["hf_datasets"],
        "TMPDIR": paths["tmpdir"],
    }
    resolved_environment: dict[str, str] = {}
    for name, expected in expected_env.items():
        raw = os.environ.get(name)
        _require(raw is not None, f"{name} must be exported by the launcher")
        actual = Path(raw).expanduser().resolve(strict=True)
        wanted = expected.resolve(strict=True)
        _require(actual == wanted, f"{name} must be fixed to {wanted}, got {actual}")
        _require(actual.is_dir(), f"{name} is not a directory: {actual}")
        resolved_environment[name] = str(actual)

    openpi_home = paths["openpi_home"]
    _require(
        not openpi_home.is_symlink(),
        f"OpenPI cache may not be a symlink: {openpi_home}",
    )
    tokenizer = openpi_home / TOKENIZER_RELATIVE
    _require(tokenizer.is_file(), f"offline OpenPI tokenizer is missing: {tokenizer}")
    _require(
        not tokenizer.is_symlink(),
        f"OpenPI tokenizer may not be a symlink: {tokenizer}",
    )
    tokenizer_identity = _file_identity(tokenizer)
    _require(
        tokenizer_identity["sha256"] == TOKENIZER_SHA256,
        "offline OpenPI tokenizer SHA256 does not match the frozen asset",
    )
    return {
        "schema": CACHE_PREFLIGHT_SCHEMA,
        "status": "passed",
        "checked_at": _now(),
        "network_download_allowed": False,
        "environment": resolved_environment,
        "tokenizer": tokenizer_identity,
    }


def expected_training_command(repo_root: Path) -> list[str]:
    """Return the only training argv accepted by the one-step launcher."""
    paths = _expected_paths(repo_root)
    python_bin = paths["python"]
    _require(python_bin.is_file(), f"fixed Python environment is missing: {python_bin}")
    _require(
        os.access(python_bin, os.X_OK), f"fixed Python is not executable: {python_bin}"
    )
    _require(
        paths["entrypoint"].is_file(),
        f"CFG entrypoint is missing: {paths['entrypoint']}",
    )
    return [
        str(python_bin),
        str(paths["entrypoint"]),
        "--config-path",
        str(paths["formal_config"].parent),
        "--config-name",
        "goal9_cfg_ft_r1",
        *SMOKE_OVERRIDES,
    ]


def _validate_formal_preflight(
    report_path: Path, formal_config: Path
) -> Mapping[str, Any]:
    report = _read_json(report_path)
    _require(
        report.get("schema") == FORMAL_PREFLIGHT_SCHEMA, "wrong formal preflight schema"
    )
    _require(report.get("status") == "passed", "formal training preflight did not pass")
    training_config = report.get("training_config")
    _require(
        isinstance(training_config, Mapping), "formal preflight has no config identity"
    )
    actual_config = Path(str(training_config.get("path"))).resolve(strict=True)
    expected_config = formal_config.resolve(strict=True)
    _require(
        actual_config == expected_config,
        "formal preflight validated a different config",
    )
    _require(
        training_config.get("sha256") == _sha256(expected_config),
        "formal config changed after preflight",
    )
    return report


def _validate_run_dir(
    run_dir: Path,
    *,
    repo_root: Path,
    allowed_runs_root: Path | None = None,
) -> Path:
    raw_run = run_dir.expanduser().absolute()
    _require(
        not raw_run.is_symlink(), f"smoke run directory may not be a symlink: {raw_run}"
    )
    run = raw_run.resolve(strict=True)
    _require(run.is_dir(), f"smoke run is not a directory: {run}")
    allowed = (
        allowed_runs_root.expanduser().resolve(strict=True)
        if allowed_runs_root is not None
        else _expected_paths(repo_root)["runs_root"].resolve(strict=True)
    )
    _require(run.parent == allowed, f"smoke run must be a direct child of {allowed}")
    return run


def write_launch_metadata(
    *,
    repo_root: Path,
    run_dir: Path,
    cache_preflight: Path,
    formal_preflight: Path,
    launcher: Path,
    formal_launcher: Path,
    command_args: Sequence[str],
    command_output: Path,
    provenance_output: Path,
    allowed_runs_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and record the immutable one-step command and provenance."""
    paths = _expected_paths(repo_root)
    run = _validate_run_dir(
        run_dir, repo_root=repo_root, allowed_runs_root=allowed_runs_root
    )
    expected_command = expected_training_command(repo_root)
    _require(
        list(command_args) == expected_command,
        "launcher command differs from the fixed one-step smoke contract",
    )
    _require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
        "one-step smoke must fix CUDA_VISIBLE_DEVICES=0",
    )
    _require(
        command_output.parent.resolve() == run,
        "command JSON must be inside the smoke run",
    )
    _require(
        provenance_output.parent.resolve() == run,
        "provenance JSON must be inside the smoke run",
    )

    cache_report = _read_json(cache_preflight)
    _require(
        cache_report.get("schema") == CACHE_PREFLIGHT_SCHEMA,
        "wrong cache preflight schema",
    )
    _require(cache_report.get("status") == "passed", "cache preflight did not pass")
    current_cache = validate_cache_environment(repo_root)
    _require(
        cache_report.get("tokenizer", {}).get("sha256")
        == current_cache["tokenizer"]["sha256"],
        "cache changed after preflight",
    )
    _validate_formal_preflight(formal_preflight, paths["formal_config"])

    command_payload = {
        "schema": COMMAND_SCHEMA,
        "fixed_optimizer_steps": 1,
        "cuda_visible_devices": "0",
        "user_arguments_accepted": False,
        "base_config": _file_identity(paths["formal_config"]),
        "hydra_overrides": list(SMOKE_OVERRIDES),
        "argv": expected_command,
    }
    _atomic_write_json(command_output, command_payload)

    formal_config = _read_yaml(paths["formal_config"])
    worker_source = paths["worker"].read_text(encoding="utf-8")
    requested = bool(_nested(formal_config, "actor.fsdp_config.gradient_checkpointing"))
    runtime_disable = GRADIENT_CHECKPOINT_DISABLE_MARKER in worker_source
    risk = {
        "id": "cfg_gradient_checkpointing_runtime_semantics",
        "formal_config_requested": requested,
        "worker_disables_before_each_training_update": runtime_disable,
        "status": (
            "known_unresolved_runtime_risk"
            if requested and runtime_disable
            else "marker_not_currently_detected"
        ),
        "smoke_changes_worker_semantics": False,
        "marker": GRADIENT_CHECKPOINT_DISABLE_MARKER,
        "worker": _file_identity(paths["worker"]),
    }
    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "created_at": _now(),
        "run_dir": str(run),
        "optimizer_step_budget": 1,
        "cuda_visible_devices": "0",
        "checkpoint_writes_expected": False,
        "network_download_allowed": False,
        "cache_preflight": _file_identity(cache_preflight),
        "formal_preflight": _file_identity(formal_preflight),
        "command": _file_identity(command_output),
        "launcher": _file_identity(launcher),
        "formal_launcher": _file_identity(formal_launcher),
        "entrypoint": _file_identity(paths["entrypoint"]),
        "cache": current_cache,
        "gradient_checkpointing_runtime_risk": risk,
    }
    _atomic_write_json(provenance_output, provenance)
    return provenance


def _read_scalar_events(
    log_dir: Path,
) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError as exc:
        raise CfgSmokeError(
            "tensorboard is required for the CFG smoke postcheck"
        ) from exc
    accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    try:
        accumulator.Reload()
    except Exception as exc:
        raise CfgSmokeError(
            f"cannot read TensorBoard events in {log_dir}: {exc}"
        ) from exc
    tags = sorted(accumulator.Tags().get("scalars", []))
    events = {
        tag: [
            {
                "step": int(point.step),
                "value": float(point.value),
                "wall_time": float(point.wall_time),
            }
            for point in accumulator.Scalars(tag)
        ]
        for tag in tags
    }
    return tags, events


def _validate_resolved_config(config_path: Path, run_dir: Path) -> dict[str, Any]:
    config = _read_yaml(config_path)
    for dotted_path, expected in SMOKE_RESOLVED_FIELDS.items():
        actual = _nested(config, dotted_path)
        _require(
            actual == expected,
            f"resolved smoke config {dotted_path}: expected {expected!r}, got {actual!r}",
        )
    log_path = Path(str(_nested(config, "runner.logger.log_path"))).resolve(strict=True)
    _require(
        log_path == run_dir,
        "resolved logger path does not target the isolated smoke run",
    )
    return {
        "identity": _file_identity(config_path),
        "fixed_fields": dict(SMOKE_RESOLVED_FIELDS),
    }


def _validate_metrics(tensorboard_dir: Path) -> dict[str, Any]:
    tags, events = _read_scalar_events(tensorboard_dir)
    _require(bool(tags), "smoke TensorBoard directory contains no scalar tags")
    _require(
        not any(tag.startswith("eval/") for tag in tags),
        "one-step smoke emitted eval metrics",
    )

    step_tags = [tag for tag in tags if tag.startswith(("train/", "time/"))]
    _require(bool(step_tags), "smoke emitted no train/time metrics")
    for tag in step_tags:
        points = events[tag]
        _require(len(points) == 1, f"{tag} must contain exactly one scalar event")
        _require(points[0]["step"] == 0, f"{tag} must be logged only at runner step 0")
        _require(math.isfinite(points[0]["value"]), f"{tag} is non-finite")

    required: dict[str, dict[str, Any]] = {}
    for tag in REQUIRED_SCALAR_TAGS:
        _require(tag in events, f"required smoke scalar is missing: {tag}")
        required[tag] = events[tag][0]
    return {
        "optimizer_steps": 1,
        "runner_event_steps": [0],
        "required_scalars": required,
        "all_scalar_tags": tags,
        "all_train_and_time_scalars_single_step": True,
    }


def _scan_training_log(log_path: Path) -> dict[str, Any]:
    _require(log_path.is_file(), f"smoke training log is missing: {log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    _require(bool(text.strip()), "smoke training log is empty")
    patterns = {
        "oom": re.compile(
            r"cuda\s+out\s+of\s+memory|outofmemoryerror|cudnn_status_alloc_failed",
            re.IGNORECASE,
        ),
        "nan_or_inf": re.compile(
            r"(?<![A-Za-z0-9_])(?:nan|[+-]?inf(?:inity)?)(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ),
        "traceback": re.compile(r"traceback \(most recent call last\)", re.IGNORECASE),
    }
    matches = {name: bool(pattern.search(text)) for name, pattern in patterns.items()}
    _require(
        not any(matches.values()),
        f"fatal/non-finite marker found in train.log: {matches}",
    )
    return {
        "identity": _file_identity(log_path),
        "oom_detected": False,
        "nan_or_inf_detected": False,
        "traceback_detected": False,
    }


def _optional_float(value: str) -> float | None:
    stripped = value.strip()
    if stripped.upper() in {"N/A", "[N/A]"}:
        return None
    number = float(stripped)
    _require(math.isfinite(number), f"non-finite nvidia-smi value: {value!r}")
    return number


def _parse_gpu_monitor(csv_path: Path, stderr_path: Path) -> dict[str, Any]:
    _require(csv_path.is_file(), f"GPU monitor CSV is missing: {csv_path}")
    _require(stderr_path.is_file(), f"GPU monitor stderr is missing: {stderr_path}")
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    _require(not stderr.strip(), f"nvidia-smi monitor wrote stderr: {stderr.strip()}")

    samples: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        csv_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        parts = [part.strip() for part in raw_line.split(",")]
        _require(
            len(parts) == 4, f"malformed GPU monitor row {line_number}: {raw_line!r}"
        )
        try:
            index = int(parts[0])
            memory_used = _optional_float(parts[1])
            memory_total = _optional_float(parts[2])
            utilization = _optional_float(parts[3])
        except ValueError as exc:
            raise CfgSmokeError(
                f"malformed numeric GPU monitor row {line_number}: {raw_line!r}"
            ) from exc
        _require(memory_used is not None, "GPU memory.used may not be N/A")
        _require(memory_total is not None, "GPU memory.total may not be N/A")
        _require(0.0 <= memory_used <= memory_total, "invalid GPU memory usage sample")
        samples.append(
            {
                "gpu_index": index,
                "memory_used_mib": memory_used,
                "memory_total_mib": memory_total,
                "utilization_percent": utilization,
            }
        )
    _require(bool(samples), "GPU monitor produced no samples")
    _require(
        {sample["gpu_index"] for sample in samples} == {0},
        "GPU monitor must contain only physical GPU 0",
    )

    per_gpu: dict[str, dict[str, Any]] = {}
    for sample in samples:
        key = str(sample["gpu_index"])
        current = per_gpu.setdefault(
            key,
            {
                "sample_count": 0,
                "peak_memory_used_mib": 0.0,
                "memory_total_mib": sample["memory_total_mib"],
            },
        )
        current["sample_count"] += 1
        current["peak_memory_used_mib"] = max(
            current["peak_memory_used_mib"], sample["memory_used_mib"]
        )
    global_peak = max(item["memory_used_mib"] for item in samples)
    return {
        "csv": _file_identity(csv_path),
        "stderr": _file_identity(stderr_path),
        "sample_count": len(samples),
        "peak_memory_used_mib": global_peak,
        "peak_memory_used_gib": global_peak / 1024.0,
        "per_gpu": per_gpu,
    }


def _checkpoint_artifacts(run_dir: Path) -> list[str]:
    artifacts = []
    for path in run_dir.rglob("*"):
        if (
            path.name == "checkpoints"
            or path.name.startswith("global_step_")
            or path.name == "full_weights.pt"
            or path.suffix == ".distcp"
        ):
            artifacts.append(str(path.relative_to(run_dir)))
    return sorted(artifacts)


def assess_smoke_run(
    *,
    repo_root: Path,
    run_dir: Path,
    allowed_runs_root: Path | None = None,
) -> dict[str, Any]:
    """Assess one completed training process without launching new work."""
    paths = _expected_paths(repo_root)
    run = _validate_run_dir(
        run_dir, repo_root=repo_root, allowed_runs_root=allowed_runs_root
    )
    command_path = run / "command.json"
    provenance_path = run / "provenance.json"
    formal_preflight_path = run / "preflight_train.json"
    command = _read_json(command_path)
    provenance = _read_json(provenance_path)
    _require(command.get("schema") == COMMAND_SCHEMA, "wrong smoke command schema")
    _require(
        command.get("argv") == expected_training_command(repo_root),
        "smoke argv drifted",
    )
    _require(
        command.get("hydra_overrides") == list(SMOKE_OVERRIDES),
        "smoke overrides drifted",
    )
    _require(command.get("fixed_optimizer_steps") == 1, "smoke command is not one step")
    _require(
        command.get("cuda_visible_devices") == "0",
        "smoke command did not lock CUDA_VISIBLE_DEVICES=0",
    )
    _require(
        provenance.get("schema") == PROVENANCE_SCHEMA, "wrong smoke provenance schema"
    )
    _require(
        Path(str(provenance.get("run_dir"))).resolve() == run, "provenance run mismatch"
    )
    _require(
        provenance.get("cuda_visible_devices") == "0",
        "smoke provenance did not lock CUDA_VISIBLE_DEVICES=0",
    )
    _require(
        provenance.get("command", {}).get("sha256") == _sha256(command_path),
        "command changed after provenance capture",
    )
    _validate_formal_preflight(formal_preflight_path, paths["formal_config"])

    tensorboard_dir = run / "tensorboard"
    _require(tensorboard_dir.is_dir(), "smoke TensorBoard directory is missing")
    resolved_config = _validate_resolved_config(tensorboard_dir / "config.yaml", run)
    metrics = _validate_metrics(tensorboard_dir)
    event_files = sorted(
        str(path.resolve())
        for path in tensorboard_dir.glob("events.out.tfevents.*")
        if path.is_file()
    )
    _require(bool(event_files), "smoke contains no TensorBoard event file")

    artifacts = _checkpoint_artifacts(run)
    _require(
        not artifacts, f"one-step smoke unexpectedly wrote checkpoints: {artifacts}"
    )
    log_summary = _scan_training_log(run / "train.log")
    gpu = _parse_gpu_monitor(run / "gpu_monitor.csv", run / "gpu_monitor.stderr")
    return {
        "schema": POSTCHECK_SCHEMA,
        "overall_valid": True,
        "read_only_assessment": True,
        "assessed_at": _now(),
        "run_dir": str(run),
        "fixed_training_contract": {
            "base_config": _file_identity(paths["formal_config"]),
            "hydra_overrides": list(SMOKE_OVERRIDES),
            "optimizer_steps": 1,
            "checkpoint_artifacts": artifacts,
        },
        "resolved_config": resolved_config,
        "tensorboard": {"event_files": event_files, "metrics": metrics},
        "train_log": log_summary,
        "gpu_monitor": gpu,
        "gradient_checkpointing_runtime_risk": provenance.get(
            "gradient_checkpointing_runtime_risk"
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    cache = subparsers.add_parser("cache", help="validate fixed offline caches")
    cache.add_argument("--repo-root", required=True, type=Path)
    cache.add_argument("--report", required=True, type=Path)

    metadata = subparsers.add_parser("metadata", help="record fixed launch metadata")
    metadata.add_argument("--repo-root", required=True, type=Path)
    metadata.add_argument("--run-dir", required=True, type=Path)
    metadata.add_argument("--cache-preflight", required=True, type=Path)
    metadata.add_argument("--formal-preflight", required=True, type=Path)
    metadata.add_argument("--launcher", required=True, type=Path)
    metadata.add_argument("--formal-launcher", required=True, type=Path)
    metadata.add_argument("--command-output", required=True, type=Path)
    metadata.add_argument("--provenance-output", required=True, type=Path)
    metadata.add_argument("--command-arg", action="append", default=[])

    postcheck = subparsers.add_parser("postcheck", help="assess one actual smoke run")
    postcheck.add_argument("--repo-root", required=True, type=Path)
    postcheck.add_argument("--run-dir", required=True, type=Path)
    postcheck.add_argument("--report", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one CPU-only CFG smoke gate."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "cache":
            report = validate_cache_environment(args.repo_root)
            _atomic_write_json(args.report, report)
        elif args.command == "metadata":
            report = write_launch_metadata(
                repo_root=args.repo_root,
                run_dir=args.run_dir,
                cache_preflight=args.cache_preflight,
                formal_preflight=args.formal_preflight,
                launcher=args.launcher,
                formal_launcher=args.formal_launcher,
                command_args=args.command_arg,
                command_output=args.command_output,
                provenance_output=args.provenance_output,
            )
        else:
            report = assess_smoke_run(repo_root=args.repo_root, run_dir=args.run_dir)
            _atomic_write_json(args.report, report)
    except (CfgSmokeError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=os.sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
