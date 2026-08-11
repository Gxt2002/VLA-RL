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
"""Read-only preflight for formal Goal-9 N=50 advantage generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from task9_recap.tools.validate_returns import (
    ReturnValidationError,
    validate_dataset_root,
)

SPLITS = ("value_train", "value_val", "holdout")
EXPECTED_ROWS = {
    "value_train": 96_000,
    "value_val": 16_000,
    "holdout": 16_000,
}
SAFE_TAG = re.compile(r"^[A-Za-z0-9._-]+$")


class AdvantagePreflightError(RuntimeError):
    """Raised when formal advantage inputs are incomplete or unsafe."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AdvantagePreflightError(message)


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of one regular file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: Path, *, hash_contents: bool) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    _require(resolved.is_file(), f"expected a regular file: {resolved}")
    stat = resolved.stat()
    result: dict[str, Any] = {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if hash_contents:
        result["sha256"] = sha256_file(resolved)
    return result


def resolve_checkpoint_weight_files(checkpoint: Path) -> tuple[Path, tuple[Path, ...]]:
    """Resolve exactly the weight files used by ValueCriticModel.get_model()."""
    try:
        resolved = checkpoint.expanduser().resolve(strict=True)
    except FileNotFoundError as exc:
        raise AdvantagePreflightError(
            f"ValueNet checkpoint does not exist: {checkpoint.expanduser()}"
        ) from exc
    if resolved.is_file():
        _require(
            resolved.suffix in {".safetensors", ".pt", ".pth"},
            f"unsupported ValueNet checkpoint file: {resolved}",
        )
        return resolved, (resolved,)

    _require(resolved.is_dir(), f"ValueNet checkpoint is not a directory: {resolved}")
    for candidate in (
        resolved / "model_state_dict" / "full_weights.pt",
        resolved / "actor" / "model_state_dict" / "full_weights.pt",
    ):
        if candidate.is_file():
            return resolved, (candidate.resolve(strict=True),)

    # This mirrors value_model._load_state_dict: a directory prefers all
    # top-level safetensors files, then all top-level .pt files.
    weights = tuple(sorted(resolved.glob("*.safetensors")))
    if not weights:
        weights = tuple(sorted(resolved.glob("*.pt")))
    _require(bool(weights), f"no ValueNet weights loadable from {resolved}")
    return resolved, tuple(path.resolve(strict=True) for path in weights)


def resolve_checkpoint_norm_stats_file(checkpoint_root: Path) -> Path | None:
    """Resolve the normalization file consumed by ValueCriticModel inference."""
    if not checkpoint_root.is_dir():
        return None
    candidates = [
        checkpoint_root / "norm_stats" / "libero" / "norm_stats.json",
        checkpoint_root / "stats" / "libero" / "norm_stats.json",
        checkpoint_root / "norm_stats.json",
    ]
    norm_stats_dir = checkpoint_root / "norm_stats"
    if norm_stats_dir.is_dir():
        for subdir in norm_stats_dir.iterdir():
            candidate = subdir / "norm_stats.json"
            if subdir.is_dir() and candidate.is_file() and candidate not in candidates:
                candidates.append(candidate)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve(strict=True)
    return None


def checkpoint_identity(checkpoint: Path) -> dict[str, Any]:
    """Build a content-addressed identity for the frozen ValueNet checkpoint."""
    resolved, weights = resolve_checkpoint_weight_files(checkpoint)
    files = [_file_identity(path, hash_contents=True) for path in weights]
    norm_stats_path = resolve_checkpoint_norm_stats_file(resolved)
    norm_stats = (
        _file_identity(norm_stats_path, hash_contents=True)
        if norm_stats_path is not None
        else None
    )
    identity_payload = {"weight_files": files, "normalization_file": norm_stats}
    digest = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "input_path": str(resolved),
        **identity_payload,
        "aggregate_sha256": digest,
    }


def verify_checkpoint_identity(identity: Mapping[str, Any]) -> None:
    """Rehash a checkpoint and fail if it changed after preflight."""
    input_path = identity.get("input_path")
    _require(isinstance(input_path, str), "preflight checkpoint input_path is invalid")
    current = checkpoint_identity(Path(input_path))
    _require(
        current == dict(identity),
        "frozen ValueNet checkpoint identity changed after preflight",
    )


def _asset_identity(path: Path, *, kind: str) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    _require(resolved.is_dir(), f"{kind} asset is not a directory: {resolved}")

    if kind == "tokenizer":
        _require(
            (resolved / "tokenizer_config.json").is_file(),
            f"tokenizer_config.json is missing under {resolved}",
        )
        token_files = [
            resolved / name
            for name in ("tokenizer.json", "tokenizer.model", "spiece.model")
            if (resolved / name).is_file()
        ]
        _require(
            bool(token_files), f"tokenizer vocabulary/model is missing under {resolved}"
        )
        metadata = [resolved / "tokenizer_config.json", *token_files]
    else:
        _require(
            (resolved / "config.json").is_file(),
            f"{kind} config.json is missing under {resolved}",
        )
        weight_files = sorted(resolved.glob("*.safetensors"))
        weight_files.extend(sorted(resolved.glob("*.bin")))
        _require(
            bool(weight_files), f"{kind} model weights are missing under {resolved}"
        )
        metadata = [resolved / "config.json"]
        metadata.extend(sorted(resolved.glob("*.index.json")))

    return {
        "path": str(resolved),
        "metadata_files": [
            _file_identity(item, hash_contents=True) for item in metadata
        ],
        "weight_files": [
            _file_identity(item, hash_contents=False)
            for item in (weight_files if kind != "tokenizer" else token_files)
        ],
    }


def _validate_protocol_config(
    config_path: Path,
    *,
    final_tag: str,
    returns_tag: str,
) -> dict[str, Any]:
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise AdvantagePreflightError(
            f"cannot read config {config_path}: {exc}"
        ) from exc
    _require(isinstance(config, dict), "advantage config must be a mapping")
    advantage = config.get("advantage")
    data = config.get("data")
    _require(isinstance(advantage, dict), "config.advantage must be a mapping")
    _require(isinstance(data, dict), "config.data must be a mapping")

    locked = {
        "advantage.positive_quantile": (advantage.get("positive_quantile"), 0.3),
        "advantage.returns_tag": (advantage.get("returns_tag"), returns_tag),
        "advantage.tag": (advantage.get("tag"), final_tag),
        "advantage.discount_next_value": (
            advantage.get("discount_next_value"),
            True,
        ),
        "advantage.max_samples": (advantage.get("max_samples"), None),
        "data.advantage_lookahead_step": (
            data.get("advantage_lookahead_step"),
            50,
        ),
        "data.gamma": (data.get("gamma"), 1.0),
        "data.return_min": (data.get("return_min"), -639.0),
        "data.return_max": (data.get("return_max"), 0.0),
        "data.model_type": (data.get("model_type"), "pi05"),
        "data.robot_type": (data.get("robot_type"), "libero"),
    }
    for field, (actual, expected) in locked.items():
        _require(
            actual == expected, f"{field} is not frozen to {expected!r}: {actual!r}"
        )

    model = advantage.get("model")
    _require(isinstance(model, dict), "config.advantage.model must be a mapping")
    for field, expected in (
        ("critic_expert_variant", "gemma_1m"),
        ("num_bins", 201),
        ("v_min", -1.0),
        ("v_max", 0.0),
    ):
        _require(
            model.get(field) == expected,
            f"advantage.model.{field} is not frozen to {expected!r}",
        )

    entries = data.get("train_data_paths")
    _require(isinstance(entries, list), "data.train_data_paths must be a list")
    _require(len(entries) == len(SPLITS), "all three Goal-9 splits are required")
    seen_splits = []
    for entry in entries:
        _require(isinstance(entry, dict), "dataset entry must be a mapping")
        _require(entry.get("type") == "rollout", "every dataset type must be rollout")
        _require(entry.get("robot_type") == "libero", "every robot_type must be libero")
        dataset_path = str(entry.get("dataset_path", ""))
        split = dataset_path.rsplit("/", maxsplit=1)[-1]
        seen_splits.append(split)
    _require(tuple(seen_splits) == SPLITS, f"split order drifted: {seen_splits}")

    return {
        "sha256": sha256_file(config_path),
        "locked_threshold_scope": "global_across_all_goal9_splits",
        "positive_quantile": 0.3,
        "lookahead_steps": 50,
        "dataset_type": "rollout",
    }


def ensure_output_absent(
    dataset_root: Path,
    *,
    final_tag: str,
    stage_tag: str,
) -> None:
    """Reject final, staging, shared mixture, or commit-marker collisions."""
    for tag in (final_tag, stage_tag):
        _require(bool(SAFE_TAG.fullmatch(tag)), f"unsafe advantage tag: {tag!r}")
    _require(final_tag != stage_tag, "stage tag must differ from final tag")

    manifest = dataset_root / f"advantages_{final_tag}_manifest.json"
    _require(
        not manifest.exists() and not manifest.is_symlink(),
        f"refusing to overwrite advantage manifest: {manifest}",
    )
    for split in SPLITS:
        meta_dir = dataset_root / split / "meta"
        _require(meta_dir.is_dir(), f"missing split metadata directory: {meta_dir}")
        _require(
            not meta_dir.is_symlink(),
            f"refusing symlink metadata directory: {meta_dir}",
        )
        for tag in (final_tag, stage_tag):
            output = meta_dir / f"advantages_{tag}.parquet"
            _require(
                not output.exists() and not output.is_symlink(),
                f"refusing to overwrite advantage sidecar: {output}",
            )
        stale = sorted(meta_dir.glob(f"advantages_{final_tag}__staging_*.parquet"))
        _require(not stale, f"stale advantage staging outputs exist: {stale}")
        mixture = dataset_root / split / "mixture_config.yaml"
        _require(
            not mixture.exists() and not mixture.is_symlink(),
            f"refusing to overwrite shared mixture config: {mixture}",
        )


def validate_value_selection_report(
    report_path: Path,
    *,
    value_checkpoint: Path,
    reports_root: Path | None = None,
) -> dict[str, Any]:
    """Require a content-addressed, all-gate final value_val selection report."""
    requested_report = report_path.expanduser()
    _require(
        not requested_report.is_symlink(),
        f"value-selection report must not be a symlink: {requested_report}",
    )
    try:
        resolved_report = requested_report.resolve(strict=True)
    except FileNotFoundError as exc:
        raise AdvantagePreflightError(
            f"value-selection report does not exist: {requested_report}"
        ) from exc
    _require(
        resolved_report.is_file() and resolved_report.name == "report.json",
        "value-selection report must be an immutable report.json",
    )
    allowed_root = (
        reports_root
        if reports_root is not None
        else Path(__file__).resolve().parents[1] / "runs/value_evaluations"
    ).resolve()
    _require(
        allowed_root in resolved_report.parents,
        f"value-selection report is outside {allowed_root}",
    )
    _require(
        resolved_report.parent.parent == allowed_root,
        "value-selection report must be one direct report-id child",
    )
    status_path = resolved_report.parent / "STATUS"
    digest_path = resolved_report.parent / "report.sha256"
    _require(
        status_path.is_file() and not status_path.is_symlink(),
        "value-selection STATUS is missing or a symlink",
    )
    _require(
        status_path.read_text(encoding="utf-8") == "completed\n",
        "selection report is incomplete",
    )
    _require(
        digest_path.is_file() and not digest_path.is_symlink(),
        "value-selection report.sha256 is missing or a symlink",
    )
    digest_fields = digest_path.read_text(encoding="utf-8").strip().split()
    _require(
        len(digest_fields) == 2
        and re.fullmatch(r"[0-9a-f]{64}", digest_fields[0]) is not None
        and digest_fields[1] == "report.json",
        "value-selection report.sha256 format is invalid",
    )
    report_sha256 = sha256_file(resolved_report)
    _require(
        digest_fields[0] == report_sha256, "value-selection report SHA256 mismatch"
    )
    try:
        report = json.loads(resolved_report.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AdvantagePreflightError(
            f"invalid value-selection report JSON: {exc}"
        ) from exc
    _require(isinstance(report, dict), "value-selection report must be an object")
    _require(
        report.get("schema") == "task9_recap_goal9_value_checkpoint_evaluation_v1",
        "value-selection report schema mismatch",
    )
    protocol = report.get("protocol")
    _require(isinstance(protocol, dict), "value-selection protocol is missing")
    _require(
        protocol.get("selection_split") == "value_val",
        "selection was not value_val-only",
    )
    _require(
        protocol.get("constant_baseline_source_split") == "value_train",
        "selection baseline did not come from value_train",
    )
    _require(protocol.get("holdout_evaluated") is False, "selection opened holdout")
    _require(
        protocol.get("tensorboard_selection_is_provisional") is True,
        "selection report does not mark TensorBoard selection as provisional",
    )
    data_identity = report.get("data_identity")
    _require(isinstance(data_identity, dict), "selection data identity is missing")
    _require(
        data_identity.get("split") == "value_val",
        "selection data identity leaked split",
    )
    _require(
        data_identity.get("holdout_opened") is False, "selection data opened holdout"
    )
    expected_data_hashes = {
        "conversion_manifest_sha256": "e837473dee534c388a748cd2b386ae5e12cc2a6d838b8da9ebdd2c2c2ab704e5",
        "value_train_returns_sha256": "f4570b171884bc2ddd0b76778ec3e2ec57474d9d29d2a80932b29a03779112a2",
        "value_val_returns_sha256": "5c13a1f211fccd769c0484660c2f158a09f9e53629a3174f9d7d1957994aeccb",
        "value_val_provenance_sha256": "63c626fd74906050cec919b79ccae938c9598f9e69d6773462658e86ea3b765f",
    }
    for field, expected in expected_data_hashes.items():
        _require(
            data_identity.get(field) == expected,
            f"selection data hash mismatch: {field}",
        )

    final_selection = report.get("final_selection")
    _require(isinstance(final_selection, dict), "final value selection is missing")
    _require(
        final_selection.get("status") == "final_value_val_checkpoint_selected",
        "no final value_val checkpoint was selected",
    )
    _require(
        report.get("all_gates_passed") is True, "report-level value gates did not pass"
    )
    _require(
        final_selection.get("all_gates_passed") is True,
        "selected checkpoint did not pass all gates",
    )
    selected_checkpoint = final_selection.get("checkpoint")
    _require(
        isinstance(selected_checkpoint, dict), "selected checkpoint identity is missing"
    )
    selected_path = selected_checkpoint.get("path")
    _require(isinstance(selected_path, str), "selected checkpoint path is invalid")
    _require(
        not value_checkpoint.expanduser().is_symlink(),
        "ValueNet checkpoint must not be a symlink",
    )
    requested_checkpoint = value_checkpoint.expanduser().resolve(strict=True)
    _require(
        requested_checkpoint == Path(selected_path).resolve(strict=True),
        "requested ValueNet checkpoint is not the final selected checkpoint",
    )
    current_identity = checkpoint_identity(requested_checkpoint)
    weight_files = current_identity["weight_files"]
    _require(
        len(weight_files) == 1,
        "selected checkpoint must resolve to one full_weights.pt",
    )
    selected_weight = weight_files[0]
    _require(
        selected_weight["path"] == selected_checkpoint.get("full_weights_path"),
        "selected full_weights path mismatch",
    )
    _require(
        selected_weight["sha256"] == selected_checkpoint.get("full_weights_sha256"),
        "selected full_weights SHA256 mismatch",
    )
    _require(
        selected_weight["size_bytes"]
        == selected_checkpoint.get("full_weights_size_bytes"),
        "selected full_weights size mismatch",
    )

    candidates = report.get("candidates")
    _require(
        isinstance(candidates, list) and candidates, "selection candidates are missing"
    )
    _require(
        protocol.get("candidate_count") == len(candidates), "candidate count mismatch"
    )
    required_steps = [1500, 3000, 4500, 6000, 7500]
    _require(
        len(candidates) == 5
        and protocol.get("candidate_count") == 5
        and protocol.get("required_global_steps") == required_steps,
        "final selection requires all five formal epoch checkpoints",
    )
    candidate_steps = []
    task_root = Path(__file__).resolve().parents[1]
    approved_adapter_sha256 = sha256_file(
        task_root / "tools/generate_value_predictions.py"
    )
    for evaluated_candidate in candidates:
        evaluated_checkpoint = evaluated_candidate.get("checkpoint")
        _require(
            isinstance(evaluated_checkpoint, dict),
            "evaluated candidate checkpoint identity is missing",
        )
        candidate_steps.append(evaluated_checkpoint.get("global_step"))
        evaluated_bundle = evaluated_candidate.get("prediction_bundle")
        evaluated_producer = (
            evaluated_bundle.get("producer")
            if isinstance(evaluated_bundle, dict)
            else None
        )
        _require(
            isinstance(evaluated_producer, dict)
            and evaluated_producer.get("status") == "completed"
            and evaluated_producer.get("holdout_accessed") is False,
            "an evaluated candidate lacks completed holdout-free predictions",
        )
        _require(
            evaluated_producer.get("adapter_code_sha256") == approved_adapter_sha256,
            "an evaluated candidate used an unapproved adapter revision",
        )
    _require(
        sorted(candidate_steps) == required_steps,
        "final candidate steps must be exactly 1500,3000,4500,6000,7500",
    )
    matches = [
        item for item in candidates if item.get("checkpoint") == selected_checkpoint
    ]
    _require(
        len(matches) == 1, "selected checkpoint is not a unique evaluated candidate"
    )
    candidate = matches[0]
    _require(
        candidate.get("all_gates_passed") is True, "candidate gate summary is false"
    )
    prediction_bundle = candidate.get("prediction_bundle")
    _require(
        isinstance(prediction_bundle, dict),
        "candidate prediction provenance is missing",
    )
    producer = prediction_bundle.get("producer")
    _require(
        isinstance(producer, dict) and producer.get("holdout_accessed") is False,
        "candidate prediction adapter accessed holdout",
    )
    metrics = candidate.get("metrics")
    _require(isinstance(metrics, dict), "candidate metrics are missing")
    _require(
        metrics.get("all_gates_passed") is True, "candidate metric gates are false"
    )
    gates = metrics.get("gates")
    expected_gates = {
        "mae_vs_train_mean": (0.10, lambda value: value >= 0.10),
        "mae_vs_train_median": (0.10, lambda value: value >= 0.10),
        "frame0_stable_success_roc_auc": (0.65, lambda value: value >= 0.65),
        "stable_success_terminal_window_trend": (0.0, lambda value: value > 0.0),
    }
    _require(
        isinstance(gates, dict) and set(gates) == set(expected_gates),
        "frozen gate set mismatch",
    )
    for name, (threshold, predicate) in expected_gates.items():
        gate = gates[name]
        _require(
            isinstance(gate, dict) and gate.get("passed") is True,
            f"gate did not pass: {name}",
        )
        _require(gate.get("threshold") == threshold, f"gate threshold drifted: {name}")
        observed = gate.get("observed")
        _require(
            isinstance(observed, (int, float))
            and not isinstance(observed, bool)
            and math.isfinite(observed)
            and predicate(float(observed)),
            f"gate observation is invalid: {name}",
        )
    trend_gate = gates["stable_success_terminal_window_trend"]
    _require(trend_gate.get("window_frames") == 25, "terminal trend window drifted")

    publication = report.get("publication")
    _require(
        isinstance(publication, dict),
        "selection report publication identity is missing",
    )
    code_identity = publication.get("code_identity")
    expected_code_identity = {
        "cli_sha256": sha256_file(task_root / "tools/evaluate_value_checkpoints.py"),
        "protocol_sha256": sha256_file(
            task_root / "tools/value_checkpoint_evaluator.py"
        ),
        "adapter_sha256": approved_adapter_sha256,
    }
    _require(
        code_identity == expected_code_identity,
        "selection report code identity no longer matches the approved protocol",
    )
    _require(
        publication.get("report_path") == str(resolved_report),
        "selection publication path mismatch",
    )
    return {
        "path": str(resolved_report),
        "sha256": report_sha256,
        "report_id": resolved_report.parent.name,
        "all_gates_passed": True,
        "selected_checkpoint": selected_checkpoint,
        "selected_checkpoint_identity": current_identity,
    }


def build_preflight_report(
    *,
    dataset_root: Path,
    returns_tag: str,
    final_tag: str,
    stage_tag: str,
    value_checkpoint: Path,
    value_selection_report: Path,
    tokenizer_path: Path,
    siglip_path: Path,
    gemma3_path: Path,
    config_path: Path,
    source_files: Sequence[Path] = (),
) -> dict[str, Any]:
    """Validate all formal inputs without writing to datasets or checkpoints."""
    root = dataset_root.expanduser().resolve(strict=True)
    _require(root.is_dir(), f"dataset root is not a directory: {root}")
    ensure_output_absent(root, final_tag=final_tag, stage_tag=stage_tag)

    returns_summary = validate_dataset_root(root, returns_tag)
    _require(
        returns_summary["totals"]["rows"] == sum(EXPECTED_ROWS.values()),
        "formal return row count is not 128000",
    )
    selection_identity = validate_value_selection_report(
        value_selection_report,
        value_checkpoint=value_checkpoint,
    )
    value_checkpoint_identity = checkpoint_identity(value_checkpoint)
    source_identity = []
    for path in source_files:
        source_identity.append(_file_identity(path, hash_contents=True))

    return {
        "schema": "task9_recap_advantage_preflight_v1",
        "overall_valid": True,
        "dataset_root": str(root),
        "returns_tag": returns_tag,
        "final_tag": final_tag,
        "stage_tag": stage_tag,
        "protocol": _validate_protocol_config(
            config_path,
            final_tag=final_tag,
            returns_tag=returns_tag,
        ),
        "returns_validation": returns_summary,
        "value_checkpoint": value_checkpoint_identity,
        "value_selection_report": selection_identity,
        "assets": {
            "tokenizer": _asset_identity(tokenizer_path, kind="tokenizer"),
            "siglip2": _asset_identity(siglip_path, kind="siglip2"),
            "gemma3": _asset_identity(gemma3_path, kind="gemma3"),
        },
        "source_files": source_identity,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--returns-tag", required=True)
    parser.add_argument("--final-tag", required=True)
    parser.add_argument("--stage-tag", required=True)
    parser.add_argument("--value-checkpoint", required=True, type=Path)
    parser.add_argument("--value-selection-report", required=True, type=Path)
    parser.add_argument("--tokenizer-path", required=True, type=Path)
    parser.add_argument("--siglip-path", required=True, type=Path)
    parser.add_argument("--gemma3-path", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source-file", action="append", default=[], type=Path)
    return parser


def main() -> int:
    """Run preflight and print its report to stdout."""
    args = build_parser().parse_args()
    try:
        report = build_preflight_report(
            dataset_root=args.dataset_root,
            returns_tag=args.returns_tag,
            final_tag=args.final_tag,
            stage_tag=args.stage_tag,
            value_checkpoint=args.value_checkpoint,
            value_selection_report=args.value_selection_report,
            tokenizer_path=args.tokenizer_path,
            siglip_path=args.siglip_path,
            gemma3_path=args.gemma3_path,
            config_path=args.config,
            source_files=args.source_file,
        )
    except (
        AdvantagePreflightError,
        FileNotFoundError,
        ReturnValidationError,
        ValueError,
    ) as exc:
        raise SystemExit(f"advantage preflight failed: {exc}") from exc
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
