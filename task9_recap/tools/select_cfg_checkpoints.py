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
"""Select Goal-9 CFG checkpoints from frozen screen20 validator summaries.

Inputs are read-only.  The only writes are new, immutable protocol/selection
reports.  Training loss, rollout-training success, ValueNet holdout, and final
50-state evaluation results are intentionally outside this selector's input
surface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from task9_recap.tools.preflight_cfg_ft import (
    CHECKPOINT_STEPS,
    INVENTORY_SCHEMA,
    TOP2_SELECTION_SCHEMA,
)

SCREEN_PROTOCOL_SCHEMA = "task9_recap_cfg_screen20_protocol_v1"
FULL_PROTOCOL_SCHEMA = "task9_recap_cfg_full50_protocol_v1"
PAIRED_REPORT_SCHEMA = "task9_recap_cfg_full50_paired_validation_v1"

COLLECTION_POLICY_NOISE_SEEDS = tuple(range(20260807, 20260815))
SCREEN_RESET_SEED = 910020
SCREEN_POLICY_NOISE_SEEDS = (20260901,)
FULL_RESET_SEED = 910050
FULL_POLICY_NOISE_SEEDS = (20261001, 20261002)
PAIRED_BOOTSTRAP_SEED = 910051
PAIRED_BOOTSTRAP_RESAMPLES = 20_000
PAIRED_CONFIDENCE_LEVEL = 0.95


class SelectionProtocolError(RuntimeError):
    """Raised when screening or paired-evaluation evidence is incomplete."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SelectionProtocolError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=True)
    _require(resolved.is_file(), f"expected a regular file: {resolved}")
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256_file(resolved),
    }


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionProtocolError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SelectionProtocolError(f"cannot read YAML {path}: {exc}") from exc
    _require(isinstance(value, dict), f"YAML root must be a mapping: {path}")
    return value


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


def _nested(value: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = value
    for part in dotted_path.split("."):
        _require(
            isinstance(current, Mapping) and part in current,
            f"missing resolved config field: {dotted_path}",
        )
        current = current[part]
    return current


def _validate_seed_domains() -> None:
    collection = set(COLLECTION_POLICY_NOISE_SEEDS)
    screen = set(SCREEN_POLICY_NOISE_SEEDS)
    full = set(FULL_POLICY_NOISE_SEEDS)
    _require(not collection & screen, "screen seeds overlap collection seeds")
    _require(not collection & full, "full-eval seeds overlap collection seeds")
    _require(not screen & full, "screen seeds overlap full-eval seeds")


def frozen_paired_analysis_protocol() -> dict[str, Any]:
    """Return the statistics protocol frozen before formal rollouts start."""
    return {
        "primary_metric": "stable_success",
        "project_target_cfg_minus_sft_percentage_points": 10.0,
        "paired_bootstrap": {
            "seed": PAIRED_BOOTSTRAP_SEED,
            "resamples": PAIRED_BOOTSTRAP_RESAMPLES,
            "confidence_level": PAIRED_CONFIDENCE_LEVEL,
            "interval": "percentile",
            "resampling_unit": "(repeat_index,state_id)",
        },
        "mcnemar": {
            "method": "exact_binomial",
            "alternative": "two_sided",
            "n01_definition": "baseline_false_cfg_true",
            "n10_definition": "baseline_true_cfg_false",
        },
    }


def _load_inventory(
    inventory_path: Path,
) -> tuple[Path, Mapping[str, Any], list[Mapping[str, Any]]]:
    path = inventory_path.expanduser().resolve(strict=True)
    inventory = _read_json(path)
    _require(inventory.get("schema") == INVENTORY_SCHEMA, "wrong inventory schema")
    _require(
        inventory.get("selection_performed") is False, "inventory selected a model"
    )
    _require(inventory.get("metrics_read") is False, "inventory read metrics")
    _require(
        inventory.get("holdout_used_for_checkpoint_selection") is False,
        "inventory used holdout",
    )
    checkpoints = inventory.get("checkpoints")
    _require(isinstance(checkpoints, list), "inventory checkpoints must be a list")
    _require(len(checkpoints) == 5, "inventory must contain five checkpoints")
    _require(
        all(isinstance(item, Mapping) for item in checkpoints),
        "inventory contains a non-mapping checkpoint entry",
    )
    _require(
        tuple(int(item.get("global_step", -1)) for item in checkpoints)
        == CHECKPOINT_STEPS,
        "inventory checkpoint steps drifted",
    )
    _require(
        [item.get("epoch") for item in checkpoints] == [1, 2, 3, 4, 5],
        "inventory epoch order drifted",
    )
    return path, inventory, checkpoints


def initialize_screen_protocol(*, inventory_path: Path, output: Path) -> dict[str, Any]:
    """Freeze screen20 inputs before any screening rollout is launched."""
    _validate_seed_domains()
    inventory_file, _, _ = _load_inventory(inventory_path)
    protocol = {
        "schema": SCREEN_PROTOCOL_SCHEMA,
        "checkpoint_inventory": _identity(inventory_file),
        "task": "libero_goal:9",
        "states": 20,
        "repeats": 1,
        "reset_seed": SCREEN_RESET_SEED,
        "policy_noise_seeds": list(SCREEN_POLICY_NOISE_SEEDS),
        "excluded_collection_policy_noise_seeds": list(COLLECTION_POLICY_NOISE_SEEDS),
        "reserved_full_eval_reset_seed": FULL_RESET_SEED,
        "reserved_full_eval_policy_noise_seeds": list(FULL_POLICY_NOISE_SEEDS),
        "horizon": 320,
        "stable_window": 25,
        "action_chunk_k": 5,
        "denoise_steps": 5,
        "noise_method": "flow_sde",
        "noise_level": 0.3,
        "guidance_type": "positive",
        "guidance_scale": 1.0,
        "holdout_used_for_checkpoint_selection": False,
        "train_metrics_used_for_selection": False,
    }
    _atomic_write_json(output, protocol)
    return protocol


def _validate_screen_protocol(
    protocol_path: Path, inventory_file: Path
) -> tuple[Path, Mapping[str, Any]]:
    _validate_seed_domains()
    path = protocol_path.expanduser().resolve(strict=True)
    protocol = _read_json(path)
    expected = {
        "schema": SCREEN_PROTOCOL_SCHEMA,
        "task": "libero_goal:9",
        "states": 20,
        "repeats": 1,
        "reset_seed": SCREEN_RESET_SEED,
        "policy_noise_seeds": list(SCREEN_POLICY_NOISE_SEEDS),
        "excluded_collection_policy_noise_seeds": list(COLLECTION_POLICY_NOISE_SEEDS),
        "reserved_full_eval_reset_seed": FULL_RESET_SEED,
        "reserved_full_eval_policy_noise_seeds": list(FULL_POLICY_NOISE_SEEDS),
        "horizon": 320,
        "stable_window": 25,
        "action_chunk_k": 5,
        "denoise_steps": 5,
        "noise_method": "flow_sde",
        "noise_level": 0.3,
        "guidance_type": "positive",
        "guidance_scale": 1.0,
        "holdout_used_for_checkpoint_selection": False,
        "train_metrics_used_for_selection": False,
    }
    for key, wanted in expected.items():
        _require(protocol.get(key) == wanted, f"screen protocol {key} drifted")
    _require(
        protocol.get("checkpoint_inventory") == _identity(inventory_file),
        "screen protocol inventory identity changed",
    )
    return path, protocol


def _validate_resolved_config(
    config_path: Path,
    *,
    repeat_dir: Path,
    states: int,
    reset_seed: int,
    policy_seed: int,
    checkpoint: Path,
    base_sft_checkpoint: Path,
    cfg_policy: bool,
) -> None:
    config = _read_yaml(config_path)
    expected = {
        "runner.logger.log_path": str(repeat_dir),
        "env.eval.task_id_filter": [9],
        "env.eval.total_num_envs": states,
        "env.eval.rollout_epoch": 1,
        "env.eval.auto_reset": False,
        "env.eval.ignore_terminations": True,
        "env.eval.max_episode_steps": 320,
        "env.eval.max_steps_per_rollout_epoch": 320,
        "env.eval.seed": reset_seed,
        "env.eval.use_fixed_reset_state_ids": True,
        "env.eval.use_ordered_reset_state_ids": True,
        "env.eval.data_collection.save_dir": str(repeat_dir / "dataset/raw"),
        "rollout.seed": policy_seed,
        "rollout.unnorm_key": "libero_10",
        "rollout.model.model_path": str(checkpoint),
        "rollout.model.model_type": "cfg_model" if cfg_policy else "openpi",
        "rollout.model.num_action_chunks": 5,
        "rollout.model.num_steps": 5,
        "rollout.model.openpi.noise_method": "flow_sde",
        "rollout.model.openpi.noise_level": 0.3,
    }
    if cfg_policy:
        expected.update(
            {
                "rollout.model.openpi.norm_stats_path": str(base_sft_checkpoint),
                "rollout.model.openpi.guidance_type": "positive",
                "rollout.model.openpi.cfgrl_guidance_scale": 1.0,
                "rollout.model.openpi.positive_only_conditional": False,
                "rollout.model.openpi.unconditional_prob": 0.3,
            }
        )
    for key, wanted in expected.items():
        actual = _nested(config, key)
        _require(actual == wanted, f"{config_path} {key}: {actual!r} != {wanted!r}")


def _validate_summary(
    summary_path: Path,
    *,
    states: int,
    repeats: int,
) -> tuple[Mapping[str, Any], frozenset[str]]:
    summary = _read_json(summary_path)
    _require(
        summary.get("schema") == "rlinf_collect_episode_pickle_v1", "wrong raw schema"
    )
    _require(
        summary.get("overall_valid") is True, f"invalid rollout summary: {summary_path}"
    )
    expected_episodes = states * repeats
    _require(summary.get("episode_count") == expected_episodes, "episode count drifted")
    _require(
        summary.get("valid_episode_count") == expected_episodes, "valid count drifted"
    )
    _require(summary.get("invalid_episode_count") == 0, "invalid episodes present")
    config = summary.get("config")
    _require(isinstance(config, Mapping), "validator config is missing")
    expected_config = {
        "expected_action_dim": 7,
        "expected_steps": 320,
        "stable_steps": 25,
        "expected_episodes": expected_episodes,
        "expected_state_repeats": repeats,
        "expected_unique_states": states,
        "state_id_source": "initial_observation_sha256",
    }
    for key, wanted in expected_config.items():
        _require(config.get(key) == wanted, f"validator config.{key} drifted")
    state_counts = summary.get("state_counts")
    _require(isinstance(state_counts, Mapping), "validator state_counts is missing")
    _require(len(state_counts) == states, "validator unique-state count drifted")
    _require(set(state_counts.values()) == {repeats}, "validator state repeats drifted")
    return summary, frozenset(str(key) for key in state_counts)


def select_top2(
    *,
    inventory_path: Path,
    screen_root: Path,
    protocol_path: Path,
    output: Path,
) -> dict[str, Any]:
    """Rank five complete screen20 summaries and publish the frozen top two."""
    inventory_file, inventory, checkpoints = _load_inventory(inventory_path)
    protocol_file, protocol = _validate_screen_protocol(protocol_path, inventory_file)
    root = screen_root.expanduser().resolve(strict=True)
    base_sft = Path(str(inventory.get("base_sft_checkpoint"))).resolve(strict=True)
    _require(base_sft.is_dir(), "inventory base SFT checkpoint is missing")

    candidates: list[dict[str, Any]] = []
    reference_states: frozenset[str] | None = None
    for item in checkpoints:
        epoch = int(item["epoch"])
        step = int(item["global_step"])
        checkpoint = Path(str(item["checkpoint_dir"])).resolve(strict=True)
        candidate_root = root / f"epoch_{epoch:02d}_step_{step}"
        _require(
            (candidate_root / "STATUS").read_text(encoding="utf-8").strip()
            == "COMPLETED",
            f"screen candidate is incomplete: {candidate_root}",
        )
        checkpoint_report_path = candidate_root / "preflight_checkpoint.json"
        checkpoint_report = _read_json(checkpoint_report_path)
        _require(
            checkpoint_report.get("status") == "passed", "checkpoint preflight failed"
        )
        _require(
            checkpoint_report.get("global_step") == step,
            "checkpoint report step drifted",
        )
        _require(
            Path(str(checkpoint_report.get("checkpoint_dir"))).resolve() == checkpoint,
            "checkpoint report path drifted",
        )
        _require(
            checkpoint_report.get("checkpoint_inventory") == _identity(inventory_file),
            "checkpoint report inventory identity drifted",
        )
        _require(
            checkpoint_report.get("member") == item,
            "checkpoint report member identity drifted",
        )

        repeat_dir = candidate_root / "repeat_00"
        config_path = repeat_dir / "tensorboard/config.yaml"
        _require(
            protocol_file.stat().st_mtime_ns <= config_path.stat().st_mtime_ns,
            "screen protocol was not frozen before rollout config",
        )
        _validate_resolved_config(
            repeat_dir / "tensorboard/config.yaml",
            repeat_dir=repeat_dir,
            states=20,
            reset_seed=SCREEN_RESET_SEED,
            policy_seed=SCREEN_POLICY_NOISE_SEEDS[0],
            checkpoint=checkpoint,
            base_sft_checkpoint=base_sft,
            cfg_policy=True,
        )
        summary_path = candidate_root / "validation/validation_summary.json"
        _require(
            protocol_file.stat().st_mtime_ns <= summary_path.stat().st_mtime_ns,
            "screen protocol was not frozen before validation summary",
        )
        summary, states = _validate_summary(summary_path, states=20, repeats=1)
        if reference_states is None:
            reference_states = states
        _require(
            states == reference_states, "screen checkpoints used different reset states"
        )
        aggregate = summary.get("aggregate")
        _require(isinstance(aggregate, Mapping), "screen aggregate is missing")
        stable_count = aggregate.get("stable_success_count")
        completion = aggregate.get("mean_restricted_completion_steps")
        _require(
            isinstance(stable_count, int) and 0 <= stable_count <= 20,
            "invalid stable-success count",
        )
        _require(
            isinstance(completion, (int, float)) and math.isfinite(float(completion)),
            "invalid restricted completion metric",
        )
        candidates.append(
            {
                **dict(item),
                "screen_stable_success_count": stable_count,
                "screen_stable_success_rate": stable_count / 20.0,
                "screen_mean_restricted_completion_steps": float(completion),
                "screen_summary": _identity(summary_path),
                "checkpoint_preflight": _identity(checkpoint_report_path),
            }
        )

    ranked = sorted(
        candidates,
        key=lambda item: (
            -item["screen_stable_success_count"],
            item["screen_mean_restricted_completion_steps"],
            item["epoch"],
        ),
    )
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    selection = {
        "schema": TOP2_SELECTION_SCHEMA,
        "selection_policy": "stable_success_then_completion_then_earlier_epoch",
        "selection_inputs": "screen20_validator_summaries_only",
        "holdout_used_for_checkpoint_selection": False,
        "train_metrics_used_for_selection": False,
        "checkpoint_inventory": _identity(inventory_file),
        "screen_protocol_manifest": _identity(protocol_file),
        "screen_protocol": {
            "states": protocol["states"],
            "repeats": protocol["repeats"],
            "reset_seed": protocol["reset_seed"],
            "policy_noise_seeds": protocol["policy_noise_seeds"],
        },
        "reserved_full_eval_reset_seed": FULL_RESET_SEED,
        "reserved_full_eval_policy_noise_seeds": list(FULL_POLICY_NOISE_SEEDS),
        "screen_state_ids": sorted(reference_states or ()),
        "ranked": ranked,
        "selected": ranked[:2],
    }
    _atomic_write_json(output, selection)
    return selection


def initialize_full_protocol(*, selection_path: Path, output: Path) -> dict[str, Any]:
    """Freeze the formal 50-state paired-evaluation seeds before rollout."""
    _validate_seed_domains()
    selection_file = selection_path.expanduser().resolve(strict=True)
    selection = _read_json(selection_file)
    _require(selection.get("schema") == TOP2_SELECTION_SCHEMA, "wrong top2 schema")
    _require(len(selection.get("selected", [])) == 2, "formal evaluation needs top2")
    protocol = {
        "schema": FULL_PROTOCOL_SCHEMA,
        "selection_manifest": _identity(selection_file),
        "task": "libero_goal:9",
        "states": 50,
        "repeats": 2,
        "reset_seed": FULL_RESET_SEED,
        "policy_noise_seeds": list(FULL_POLICY_NOISE_SEEDS),
        "excluded_collection_policy_noise_seeds": list(COLLECTION_POLICY_NOISE_SEEDS),
        "excluded_screen_policy_noise_seeds": list(SCREEN_POLICY_NOISE_SEEDS),
        "horizon": 320,
        "stable_window": 25,
        "action_chunk_k": 5,
        "denoise_steps": 5,
        "noise_method": "flow_sde",
        "noise_level": 0.3,
        "paired_models": ["baseline", "cfg_rank1", "cfg_rank2"],
        "analysis": frozen_paired_analysis_protocol(),
    }
    _atomic_write_json(output, protocol)
    return protocol


def _episode_pair_keys(summary: Mapping[str, Any]) -> frozenset[tuple[int, str]]:
    episodes = summary.get("episodes")
    _require(isinstance(episodes, list), "validator episode rows are missing")
    keys: set[tuple[int, str]] = set()
    for episode in episodes:
        _require(isinstance(episode, Mapping), "invalid validator episode row")
        state_id = episode.get("state_id")
        raw_path = Path(str(episode.get("path")))
        repeat_parts = [part for part in raw_path.parts if part.startswith("repeat_")]
        _require(len(repeat_parts) == 1, f"cannot identify repeat from {raw_path}")
        repeat_index = int(repeat_parts[0].split("_", maxsplit=1)[1])
        _require(isinstance(state_id, str), "episode state_id is missing")
        key = (repeat_index, state_id)
        _require(key not in keys, f"duplicate paired episode key: {key}")
        keys.add(key)
    return frozenset(keys)


def build_full_pairing_report(
    *,
    selection_path: Path,
    eval_root: Path,
    protocol_path: Path,
) -> dict[str, Any]:
    """Build a read-only proof that all formal policies used identical pairs."""
    _validate_seed_domains()
    selection_file = selection_path.expanduser().resolve(strict=True)
    selection = _read_json(selection_file)
    _require(selection.get("schema") == TOP2_SELECTION_SCHEMA, "wrong top2 schema")
    selected = selection.get("selected")
    _require(isinstance(selected, list) and len(selected) == 2, "top2 is incomplete")
    ranked = selection.get("ranked")
    _require(isinstance(ranked, list) and len(ranked) == 5, "ranking is incomplete")
    _require(
        all(isinstance(item, Mapping) for item in selected),
        "selected checkpoint entry is invalid",
    )
    _require(selected == ranked[:2], "selected checkpoints are not ranking top2")
    _require(
        [item.get("rank") for item in selected] == [1, 2],
        "selected checkpoint ranks drifted",
    )

    protocol_file = protocol_path.expanduser().resolve(strict=True)
    protocol = _read_json(protocol_file)
    expected_protocol = {
        "schema": FULL_PROTOCOL_SCHEMA,
        "task": "libero_goal:9",
        "states": 50,
        "repeats": 2,
        "reset_seed": FULL_RESET_SEED,
        "policy_noise_seeds": list(FULL_POLICY_NOISE_SEEDS),
        "excluded_collection_policy_noise_seeds": list(COLLECTION_POLICY_NOISE_SEEDS),
        "excluded_screen_policy_noise_seeds": list(SCREEN_POLICY_NOISE_SEEDS),
        "horizon": 320,
        "stable_window": 25,
        "action_chunk_k": 5,
        "denoise_steps": 5,
        "noise_method": "flow_sde",
        "noise_level": 0.3,
        "paired_models": ["baseline", "cfg_rank1", "cfg_rank2"],
        "analysis": frozen_paired_analysis_protocol(),
    }
    for key, wanted in expected_protocol.items():
        _require(protocol.get(key) == wanted, f"full protocol {key} drifted")
    _require(
        protocol.get("selection_manifest") == _identity(selection_file),
        "full protocol selection identity changed",
    )

    root = eval_root.expanduser().resolve(strict=True)
    inventory_identity = selection.get("checkpoint_inventory")
    _require(
        isinstance(inventory_identity, Mapping),
        "selection checkpoint inventory identity is missing",
    )
    inventory_path = Path(str(inventory_identity.get("path")))
    _require(
        inventory_identity == _identity(inventory_path),
        "selection inventory identity changed",
    )
    _, inventory, _ = _load_inventory(inventory_path)
    base_sft = Path(str(inventory["base_sft_checkpoint"])).resolve(strict=True)
    policies = [("baseline", base_sft, False)]
    for rank, item in enumerate(selected, start=1):
        policies.append(
            (
                f"cfg_rank{rank}_step_{item['global_step']}",
                Path(str(item["checkpoint_dir"])).resolve(strict=True),
                True,
            )
        )

    reference_pairs: frozenset[tuple[int, str]] | None = None
    reports: dict[str, Any] = {}
    for policy_name, checkpoint, cfg_policy in policies:
        policy_root = root / policy_name
        summary_path = policy_root / "validation/validation_summary.json"
        _require(
            protocol_file.stat().st_mtime_ns <= summary_path.stat().st_mtime_ns,
            "full protocol was not frozen before validation summary",
        )
        summary, _ = _validate_summary(summary_path, states=50, repeats=2)
        for repeat_index, policy_seed in enumerate(FULL_POLICY_NOISE_SEEDS):
            repeat_dir = policy_root / f"repeat_{repeat_index:02d}"
            config_path = repeat_dir / "tensorboard/config.yaml"
            _require(
                protocol_file.stat().st_mtime_ns <= config_path.stat().st_mtime_ns,
                "full protocol was not frozen before rollout config",
            )
            _validate_resolved_config(
                config_path,
                repeat_dir=repeat_dir,
                states=50,
                reset_seed=FULL_RESET_SEED,
                policy_seed=policy_seed,
                checkpoint=checkpoint,
                base_sft_checkpoint=base_sft,
                cfg_policy=cfg_policy,
            )
        pairs = _episode_pair_keys(summary)
        _require(len(pairs) == 100, f"{policy_name} pair count drifted")
        if reference_pairs is None:
            reference_pairs = pairs
        _require(pairs == reference_pairs, f"{policy_name} is not paired to baseline")
        reports[policy_name] = {
            "summary": _identity(summary_path),
            "aggregate": summary["aggregate"],
        }

    return {
        "schema": PAIRED_REPORT_SCHEMA,
        "overall_valid": True,
        "selection_manifest": _identity(selection_file),
        "full_protocol_manifest": _identity(protocol_file),
        "paired_episode_count_per_policy": 100,
        "paired_key_count": len(reference_pairs or ()),
        "policies": reports,
    }


def validate_full_pairing(
    *,
    selection_path: Path,
    eval_root: Path,
    protocol_path: Path,
    output: Path,
) -> dict[str, Any]:
    """Verify and publish proof that all formal policies used identical pairs."""
    report = build_full_pairing_report(
        selection_path=selection_path,
        eval_root=eval_root,
        protocol_path=protocol_path,
    )
    _atomic_write_json(output, report)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_screen = subparsers.add_parser("init-screen")
    init_screen.add_argument("--inventory", required=True, type=Path)
    init_screen.add_argument("--output", required=True, type=Path)

    select = subparsers.add_parser("select")
    select.add_argument("--inventory", required=True, type=Path)
    select.add_argument("--screen-root", required=True, type=Path)
    select.add_argument("--protocol", required=True, type=Path)
    select.add_argument("--output", required=True, type=Path)

    init_full = subparsers.add_parser("init-full")
    init_full.add_argument("--selection", required=True, type=Path)
    init_full.add_argument("--output", required=True, type=Path)

    validate_full = subparsers.add_parser("validate-full")
    validate_full.add_argument("--selection", required=True, type=Path)
    validate_full.add_argument("--eval-root", required=True, type=Path)
    validate_full.add_argument("--protocol", required=True, type=Path)
    validate_full.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "init-screen":
            report = initialize_screen_protocol(
                inventory_path=args.inventory, output=args.output
            )
        elif args.command == "select":
            report = select_top2(
                inventory_path=args.inventory,
                screen_root=args.screen_root,
                protocol_path=args.protocol,
                output=args.output,
            )
        elif args.command == "init-full":
            report = initialize_full_protocol(
                selection_path=args.selection, output=args.output
            )
        else:
            report = validate_full_pairing(
                selection_path=args.selection,
                eval_root=args.eval_root,
                protocol_path=args.protocol,
                output=args.output,
            )
    except (SelectionProtocolError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
