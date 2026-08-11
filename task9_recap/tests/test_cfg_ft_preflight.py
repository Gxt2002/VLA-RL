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
"""Lightweight tests for the isolated Goal-9 CFG formal gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from task9_recap.tools.preflight_advantages import checkpoint_identity
from task9_recap.tools.preflight_cfg_ft import (
    CHECKPOINT_STEPS,
    FORMAL_PROTOCOL,
    FORMAL_SPLITS,
    TAG,
    CfgPreflightError,
    Protocol,
    SplitSpec,
    _expected_update_counts,
    _validate_advantage_manifest,
    _validate_sidecar,
    _validate_training_config,
    main,
    publish_checkpoint_inventory,
    sha256_file,
    validate_inventory_checkpoint,
)
from task9_recap.tools.select_cfg_checkpoints import (
    COLLECTION_POLICY_NOISE_SEEDS,
    FULL_POLICY_NOISE_SEEDS,
    SCREEN_POLICY_NOISE_SEEDS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_small_split(root: Path) -> tuple[SplitSpec, Protocol, Path]:
    split = SplitSpec("tiny", 2)
    protocol = Protocol(
        steps_per_episode=4,
        stable_window=2,
        advantage_lookahead=2,
        action_dim=2,
        action_horizon=2,
        global_batch_size=2,
        epochs=1,
    )
    split_root = root / split.name
    meta = split_root / "meta"
    meta.mkdir(parents=True)
    _write_json(
        meta / "info.json",
        {"total_episodes": split.episodes, "total_frames": 8},
    )
    provenance = "".join(
        json.dumps({"episode_index": episode}) + "\n"
        for episode in range(split.episodes)
    )
    (meta / "rollout_episodes.jsonl").write_text(provenance, encoding="utf-8")

    frame_index = np.tile(np.arange(4), 2)
    continuous = np.array([-1.0, -0.5, 0.2, 0.4, -0.2, 0.1, 0.5, -0.7])
    sidecar = pd.DataFrame(
        {
            "episode_index": np.repeat(np.arange(2), 4),
            "frame_index": frame_index,
            "advantage_continuous": continuous,
            "advantage": continuous >= 0.0,
            "return": np.linspace(-1.0, -0.1, 8),
            "value_current": np.linspace(-0.9, -0.2, 8),
            "value_next": np.linspace(-0.8, -0.1, 8),
            "reward_sum": np.linspace(-2.0, -1.0, 8),
            "reward_sum_raw": np.linspace(-2.0, -1.0, 8),
            "num_valid_rewards": np.minimum(2, 4 - frame_index),
            "dataset_name": [split.name] * 8,
        }
    )
    sidecar_path = meta / f"advantages_{TAG}.parquet"
    sidecar.to_parquet(sidecar_path, index=False)
    (split_root / "mixture_config.yaml").write_text(
        yaml.safe_dump(
            {
                "tags": {
                    TAG: {
                        "unified_threshold": 0.0,
                        "positive_quantile": 0.3,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return split, protocol, sidecar_path


def _write_commit_split(
    root: Path,
    split: SplitSpec,
    *,
    protocol: Protocol,
) -> None:
    split_root = root / split.name
    meta = split_root / "meta"
    meta.mkdir(parents=True)
    _write_json(
        meta / "info.json",
        {
            "total_episodes": split.episodes,
            "total_frames": split.episodes * protocol.steps_per_episode,
        },
    )
    (meta / "rollout_episodes.jsonl").write_text(
        json.dumps({"episode_index": 0}) + "\n",
        encoding="utf-8",
    )
    frame_index = np.arange(protocol.steps_per_episode)
    continuous = np.array([-1.0, -0.2, 0.2, 0.4])
    sidecar = pd.DataFrame(
        {
            "episode_index": np.zeros(protocol.steps_per_episode, dtype=np.int64),
            "frame_index": frame_index,
            "advantage_continuous": continuous,
            "advantage": continuous >= 0.0,
            "return": np.linspace(-1.0, -0.1, protocol.steps_per_episode),
            "value_current": np.linspace(-0.9, -0.2, protocol.steps_per_episode),
            "value_next": np.linspace(-0.8, 0.0, protocol.steps_per_episode),
            "reward_sum": np.linspace(-0.5, -0.1, protocol.steps_per_episode),
            "reward_sum_raw": np.linspace(-2.0, -1.0, protocol.steps_per_episode),
            "num_valid_rewards": np.minimum(
                protocol.advantage_lookahead,
                protocol.steps_per_episode - frame_index,
            ),
            "dataset_name": [split.name] * protocol.steps_per_episode,
        }
    )
    sidecar.to_parquet(meta / f"advantages_{TAG}.parquet", index=False)
    (split_root / "mixture_config.yaml").write_text(
        yaml.safe_dump(
            {
                "tags": {
                    TAG: {
                        "unified_threshold": 0.0,
                        "positive_quantile": 0.3,
                    }
                }
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _current_commit_sidecars(
    root: Path,
    splits: tuple[SplitSpec, ...],
    protocol: Protocol,
) -> list[dict[str, object]]:
    return [_validate_sidecar(root, split, protocol=protocol) for split in splits]


def _write_advantage_commit_fixture(
    tmp_path: Path,
) -> tuple[
    Path,
    Protocol,
    tuple[SplitSpec, ...],
    list[dict[str, object]],
    Path,
    Path,
    Path,
]:
    root = tmp_path / "goal9"
    root.mkdir()
    protocol = Protocol(
        steps_per_episode=4,
        stable_window=2,
        advantage_lookahead=2,
        action_dim=2,
        action_horizon=2,
        global_batch_size=2,
        epochs=1,
    )
    splits = tuple(
        SplitSpec(name, 1) for name in ("value_train", "value_val", "holdout")
    )
    for split in splits:
        _write_commit_split(root, split, protocol=protocol)
    sidecars = _current_commit_sidecars(root, splits, protocol)

    value_weights = tmp_path / "value_checkpoint/model_state_dict/full_weights.pt"
    value_weights.parent.mkdir(parents=True)
    value_weights.write_bytes(b"frozen-value-checkpoint")
    value_checkpoint = checkpoint_identity(value_weights.parents[1])
    stage_tag = f"{TAG}__staging_test"
    assets = {
        "tokenizer": {"path": "/assets/tokenizer"},
        "siglip2": {"path": "/assets/siglip2"},
        "gemma3": {"path": "/assets/gemma3"},
    }
    source_files: list[object] = []
    reports_root = tmp_path / "reports"
    preflight_path = reports_root / "advantage_preflight.json"
    preflight = {
        "schema": "task9_recap_advantage_preflight_v1",
        "overall_valid": True,
        "dataset_root": str(root.resolve()),
        "returns_tag": TAG,
        "final_tag": TAG,
        "stage_tag": stage_tag,
        "protocol": {
            "sha256": "fixture-config-digest",
            "locked_threshold_scope": "global_across_all_goal9_splits",
            "positive_quantile": 0.3,
            "lookahead_steps": protocol.advantage_lookahead,
            "dataset_type": "rollout",
        },
        "returns_validation": {"overall_valid": True},
        "value_checkpoint": value_checkpoint,
        "assets": assets,
        "source_files": source_files,
    }
    _write_json(preflight_path, preflight)

    total_rows = sum(int(item["source_rows"]) for item in sidecars)
    total_positive = sum(int(item["positive_rows"]) for item in sidecars)
    total_negative = total_rows - total_positive
    totals = {
        "rows": total_rows,
        "positive_count": total_positive,
        "negative_count": total_negative,
        "positive_rate": total_positive / total_rows,
        "target_positive_count": 0.3 * total_rows,
        "positive_count_deviation_from_target": total_positive - 0.3 * total_rows,
        "strict_above_threshold_count": total_positive,
        "threshold_tie_count": 0,
    }
    manifest_protocol = {
        "lookahead_steps": protocol.advantage_lookahead,
        "gamma": 1.0,
        "threshold_scope": "global_across_all_goal9_splits",
        "positive_quantile": 0.3,
        "return_range": [-639.0, 0.0],
        "dataset_type": "rollout",
    }
    stage_validation_path = reports_root / "advantage_stage_validation.json"
    stage_validation = {
        "schema": "task9_recap_advantages_validation_v1",
        "overall_valid": True,
        "dataset_root": str(root.resolve()),
        "advantage_tag": stage_tag,
        "returns_tag": TAG,
        "protocol": manifest_protocol,
        "threshold": 0.0,
        "totals": totals,
        "splits": {
            str(item["split"]): {
                "episodes": 1,
                "rows": item["source_rows"],
                "positive_count": item["positive_rows"],
                "negative_count": item["negative_rows"],
                "positive_rate": int(item["positive_rows"]) / int(item["source_rows"]),
                "continuous_min": -1.0,
                "continuous_max": 0.4,
                "continuous_mean": -0.15,
                "sidecar_sha256": f"staging-{item['split']}",
            }
            for item in sidecars
        },
        "preflight_report_sha256": sha256_file(preflight_path),
        "value_checkpoint": value_checkpoint,
        "manifest_sha256": None,
    }
    _write_json(stage_validation_path, stage_validation)

    outputs = {}
    for item in sidecars:
        split = str(item["split"])
        outputs[split] = {
            "rows": item["source_rows"],
            "positive_count": item["positive_rows"],
            "positive_rate": int(item["positive_rows"]) / int(item["source_rows"]),
            "sidecar": item["sidecar"]["path"],
            "sidecar_sha256": item["sidecar"]["sha256"],
            "mixture_config": item["mixture_config"]["path"],
            "mixture_config_sha256": item["mixture_config"]["sha256"],
        }
    manifest_path = root / f"advantages_{TAG}_manifest.json"
    manifest = {
        "schema": "task9_recap_advantages_manifest_v1",
        "created_at_utc": "2026-08-07T00:00:00+00:00",
        "dataset_root": str(root.resolve()),
        "tag": TAG,
        "run_id": "fixture-run",
        "protocol": manifest_protocol,
        "threshold": 0.0,
        "totals": totals,
        "outputs": outputs,
        "preflight_report": str(preflight_path.resolve()),
        "preflight_report_sha256": sha256_file(preflight_path),
        "stage_validation": str(stage_validation_path.resolve()),
        "stage_validation_sha256": sha256_file(stage_validation_path),
        "value_checkpoint": value_checkpoint,
        "assets": assets,
        "source_files": source_files,
    }
    _write_json(manifest_path, manifest)
    return (
        root.resolve(),
        protocol,
        splits,
        sidecars,
        manifest_path,
        preflight_path,
        stage_validation_path,
    )


def test_formal_update_accounting_and_training_config_are_locked() -> None:
    counts = _expected_update_counts(FORMAL_SPLITS, FORMAL_PROTOCOL)
    assert counts == {
        "source_rows": 128_000,
        "filtered_rows": 124_400,
        "dropped_tail_rows": 3_600,
        "steps_per_epoch": 1_943,
        "epochs": 5,
        "total_updates": 9_715,
    }
    report = _validate_training_config(
        REPO_ROOT / "task9_recap/configs/train/goal9_cfg_ft_r1.yaml",
        protocol=FORMAL_PROTOCOL,
        expected_counts=counts,
    )
    assert report["worker_entry"].endswith(":FSDPCfgWorker")


def test_sidecar_requires_complete_n50_style_grid(tmp_path: Path) -> None:
    split, protocol, sidecar = _write_small_split(tmp_path)
    report = _validate_sidecar(tmp_path, split, protocol=protocol)
    assert report["source_rows"] == 8
    assert report["filtered_rows"] == 6
    assert report["positive_rows"] == 4

    frame = pd.read_parquet(sidecar).iloc[:-1]
    frame.to_parquet(sidecar, index=False)
    with pytest.raises(CfgPreflightError, match="row count is incomplete"):
        _validate_sidecar(tmp_path, split, protocol=protocol)


def test_sidecar_rejects_wrong_lookahead_evidence(tmp_path: Path) -> None:
    split, protocol, sidecar = _write_small_split(tmp_path)
    frame = pd.read_parquet(sidecar)
    frame.loc[0, "num_valid_rewards"] = 1
    frame.to_parquet(sidecar, index=False)
    with pytest.raises(CfgPreflightError, match="num_valid_rewards"):
        _validate_sidecar(tmp_path, split, protocol=protocol)


def test_advantage_commit_marker_accepts_publisher_schema(tmp_path: Path) -> None:
    root, protocol, _, sidecars, _, _, _ = _write_advantage_commit_fixture(tmp_path)
    report = _validate_advantage_manifest(
        root,
        sidecars=sidecars,
        protocol=protocol,
    )
    assert report["status"] == "passed"
    assert report["schema"] == "task9_recap_advantages_manifest_v1"


def test_advantage_commit_marker_is_required(tmp_path: Path) -> None:
    root, protocol, _, sidecars, manifest, _, _ = _write_advantage_commit_fixture(
        tmp_path
    )
    manifest.unlink()
    with pytest.raises(CfgPreflightError, match="commit marker"):
        _validate_advantage_manifest(root, sidecars=sidecars, protocol=protocol)


def test_advantage_commit_marker_rejects_sidecar_tamper(tmp_path: Path) -> None:
    root, protocol, splits, _, _, _, _ = _write_advantage_commit_fixture(tmp_path)
    sidecar_path = root / "value_train/meta" / f"advantages_{TAG}.parquet"
    frame = pd.read_parquet(sidecar_path)
    frame.loc[0, "value_current"] += 0.01
    frame.to_parquet(sidecar_path, index=False)
    sidecars = _current_commit_sidecars(root, splits, protocol)
    with pytest.raises(CfgPreflightError, match="sidecar SHA256 mismatch"):
        _validate_advantage_manifest(root, sidecars=sidecars, protocol=protocol)


def test_advantage_commit_marker_rejects_mixture_tamper(tmp_path: Path) -> None:
    root, protocol, splits, _, _, _, _ = _write_advantage_commit_fixture(tmp_path)
    mixture_path = root / "holdout/mixture_config.yaml"
    mixture = yaml.safe_load(mixture_path.read_text(encoding="utf-8"))
    mixture["tampered"] = True
    mixture_path.write_text(yaml.safe_dump(mixture), encoding="utf-8")
    sidecars = _current_commit_sidecars(root, splits, protocol)
    with pytest.raises(CfgPreflightError, match="mixture config SHA256 mismatch"):
        _validate_advantage_manifest(root, sidecars=sidecars, protocol=protocol)


def test_advantage_commit_marker_rejects_report_tamper(tmp_path: Path) -> None:
    root, protocol, _, sidecars, _, _, validation = _write_advantage_commit_fixture(
        tmp_path
    )
    payload = json.loads(validation.read_text(encoding="utf-8"))
    payload["tampered"] = True
    _write_json(validation, payload)
    with pytest.raises(CfgPreflightError, match="stage validation SHA256 mismatch"):
        _validate_advantage_manifest(root, sidecars=sidecars, protocol=protocol)


def test_advantage_commit_marker_rejects_value_checkpoint_tamper(
    tmp_path: Path,
) -> None:
    root, protocol, _, sidecars, manifest, _, _ = _write_advantage_commit_fixture(
        tmp_path
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    checkpoint = Path(payload["value_checkpoint"]["input_path"])
    (checkpoint / "model_state_dict/full_weights.pt").write_bytes(b"tampered")
    with pytest.raises(
        CfgPreflightError, match="ValueNet checkpoint provenance failed"
    ):
        _validate_advantage_manifest(root, sidecars=sidecars, protocol=protocol)


def test_inventory_contains_all_epochs_without_selecting_one(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    base_sft = tmp_path / "base_sft"
    base_sft.mkdir()
    _write_json(
        run_dir / "preflight_train.json",
        {
            "status": "passed",
            "checkpoint": {"checkpoint_dir": str(base_sft)},
        },
    )
    for step in CHECKPOINT_STEPS:
        weights = (
            run_dir
            / f"train/checkpoints/global_step_{step}/actor/model_state_dict/full_weights.pt"
        )
        weights.parent.mkdir(parents=True)
        weights.write_bytes(f"cfg-weights-{step}".encode())

    inventory_path = run_dir / "checkpoint_inventory.json"
    inventory = publish_checkpoint_inventory(run_dir=run_dir, output=inventory_path)
    assert inventory["selection_performed"] is False
    assert inventory["metrics_read"] is False
    assert [item["global_step"] for item in inventory["checkpoints"]] == list(
        CHECKPOINT_STEPS
    )

    member = inventory["checkpoints"][1]
    checkpoint = Path(member["checkpoint_dir"])
    assert (
        validate_inventory_checkpoint(
            inventory_path=inventory_path,
            checkpoint=checkpoint,
            global_step=3886,
        )["status"]
        == "passed"
    )
    (checkpoint / "model_state_dict/full_weights.pt").write_bytes(b"tampered")
    with pytest.raises(CfgPreflightError, match="weights changed"):
        validate_inventory_checkpoint(
            inventory_path=inventory_path,
            checkpoint=checkpoint,
            global_step=3886,
        )


def test_checkpoint_cli_writes_requested_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    base_sft = tmp_path / "base_sft"
    base_sft.mkdir()
    _write_json(
        run_dir / "preflight_train.json",
        {
            "status": "passed",
            "checkpoint": {"checkpoint_dir": str(base_sft)},
        },
    )
    for step in CHECKPOINT_STEPS:
        weights = (
            run_dir
            / f"train/checkpoints/global_step_{step}/actor/model_state_dict/full_weights.pt"
        )
        weights.parent.mkdir(parents=True)
        weights.write_bytes(f"cfg-weights-{step}".encode())

    inventory_path = run_dir / "checkpoint_inventory.json"
    inventory = publish_checkpoint_inventory(run_dir=run_dir, output=inventory_path)
    member = inventory["checkpoints"][0]
    report_path = tmp_path / "preflight_checkpoint.json"

    assert (
        main(
            [
                "checkpoint",
                "--inventory",
                str(inventory_path),
                "--checkpoint",
                member["checkpoint_dir"],
                "--global-step",
                str(member["global_step"]),
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["global_step"] == member["global_step"]
    assert report["member"] == member


def test_eval_configs_share_protocol_and_cfg_positive_contract() -> None:
    config_dir = REPO_ROOT / "task9_recap/configs/eval"
    baseline = yaml.safe_load(
        (config_dir / "goal9_sft_baseline_eval.yaml").read_text(encoding="utf-8")
    )
    cfg = yaml.safe_load(
        (config_dir / "goal9_cfg_positive_eval.yaml").read_text(encoding="utf-8")
    )
    screen = yaml.safe_load(
        (config_dir / "goal9_cfg_positive_screen20.yaml").read_text(encoding="utf-8")
    )
    for dotted in (
        "env.eval.task_id_filter",
        "env.eval.total_num_envs",
        "env.eval.max_episode_steps",
        "env.eval.max_steps_per_rollout_epoch",
        "env.eval.use_fixed_reset_state_ids",
        "env.eval.use_ordered_reset_state_ids",
        "rollout.unnorm_key",
        "rollout.model.num_action_chunks",
        "rollout.model.num_steps",
        "rollout.model.openpi.noise_method",
        "rollout.model.openpi.noise_level",
    ):
        current_baseline: object = baseline
        current_cfg: object = cfg
        for part in dotted.split("."):
            assert isinstance(current_baseline, dict)
            assert isinstance(current_cfg, dict)
            current_baseline = current_baseline[part]
            current_cfg = current_cfg[part]
        assert current_baseline == current_cfg, dotted

    model = cfg["rollout"]["model"]
    assert model["model_type"] == "cfg_model"
    assert model["openpi"]["norm_stats_path"] == "${oc.env:TASK9_RECAP_SFT_PATH}"
    assert model["openpi"]["guidance_type"] == "positive"
    assert model["openpi"]["cfgrl_guidance_scale"] == 1.0
    assert model["openpi"]["positive_only_conditional"] is False
    assert model["openpi"]["unconditional_prob"] == 0.3
    assert baseline["env"]["eval"]["seed"] == 910050
    assert cfg["env"]["eval"]["seed"] == 910050
    assert baseline["rollout"]["seed"] == FULL_POLICY_NOISE_SEEDS[0]
    assert cfg["rollout"]["seed"] == FULL_POLICY_NOISE_SEEDS[0]
    assert screen["env"]["eval"]["total_num_envs"] == 20
    assert screen["env"]["eval"]["seed"] == 910020
    assert screen["rollout"]["seed"] == SCREEN_POLICY_NOISE_SEEDS[0]

    collection = set(COLLECTION_POLICY_NOISE_SEEDS)
    screening = set(SCREEN_POLICY_NOISE_SEEDS)
    full = set(FULL_POLICY_NOISE_SEEDS)
    assert not collection & screening
    assert not collection & full
