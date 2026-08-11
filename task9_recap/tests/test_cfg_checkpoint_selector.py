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
"""Tests for frozen screen20 selection and full50 pairing validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from task9_recap.tools.preflight_cfg_ft import (
    CHECKPOINT_STEPS,
    CfgPreflightError,
    publish_checkpoint_inventory,
    validate_inventory_checkpoint,
    validate_selection,
)
from task9_recap.tools.select_cfg_checkpoints import (
    FULL_POLICY_NOISE_SEEDS,
    FULL_RESET_SEED,
    SCREEN_POLICY_NOISE_SEEDS,
    SCREEN_RESET_SEED,
    SelectionProtocolError,
    initialize_full_protocol,
    initialize_screen_protocol,
    select_top2,
    validate_full_pairing,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _make_inventory(tmp_path: Path) -> tuple[Path, dict, Path]:
    run_dir = tmp_path / "train_run"
    base_sft = tmp_path / "base_sft"
    base_sft.mkdir()
    _write_json(
        run_dir / "preflight_train.json",
        {"status": "passed", "checkpoint": {"checkpoint_dir": str(base_sft)}},
    )
    for step in CHECKPOINT_STEPS:
        weights = (
            run_dir
            / f"train/checkpoints/global_step_{step}/actor/model_state_dict/full_weights.pt"
        )
        weights.parent.mkdir(parents=True)
        weights.write_bytes(f"weights-{step}".encode())
    inventory_path = run_dir / "checkpoint_inventory.json"
    inventory = publish_checkpoint_inventory(run_dir=run_dir, output=inventory_path)
    return inventory_path, inventory, base_sft


def _resolved_config(
    repeat_dir: Path,
    *,
    states: int,
    reset_seed: int,
    policy_seed: int,
    checkpoint: Path,
    base_sft: Path,
    cfg_policy: bool,
) -> dict:
    openpi = {"noise_method": "flow_sde", "noise_level": 0.3}
    if cfg_policy:
        openpi.update(
            {
                "norm_stats_path": str(base_sft),
                "guidance_type": "positive",
                "cfgrl_guidance_scale": 1.0,
                "positive_only_conditional": False,
                "unconditional_prob": 0.3,
            }
        )
    return {
        "runner": {"logger": {"log_path": str(repeat_dir)}},
        "env": {
            "eval": {
                "task_id_filter": [9],
                "total_num_envs": states,
                "rollout_epoch": 1,
                "auto_reset": False,
                "ignore_terminations": True,
                "max_episode_steps": 320,
                "max_steps_per_rollout_epoch": 320,
                "seed": reset_seed,
                "use_fixed_reset_state_ids": True,
                "use_ordered_reset_state_ids": True,
                "data_collection": {"save_dir": str(repeat_dir / "dataset/raw")},
            }
        },
        "rollout": {
            "seed": policy_seed,
            "unnorm_key": "libero_10",
            "model": {
                "model_path": str(checkpoint),
                "model_type": "cfg_model" if cfg_policy else "openpi",
                "num_action_chunks": 5,
                "num_steps": 5,
                "openpi": openpi,
            },
        },
    }


def _write_config(repeat_dir: Path, value: dict) -> None:
    path = repeat_dir / "tensorboard/config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value), encoding="utf-8")


def _write_summary(
    policy_root: Path,
    *,
    states: int,
    repeats: int,
    stable_count: int,
    completion: float,
) -> Path:
    state_ids = [f"state-{index:02d}" for index in range(states)]
    episode_count = states * repeats
    stable_completion_total = (
        round(completion * episode_count) - (episode_count - stable_count) * 320
    )
    if stable_count:
        base_stable_step, extra_steps = divmod(stable_completion_total, stable_count)
        assert 25 <= base_stable_step <= 320
    else:
        assert stable_completion_total == 0
        base_stable_step = 320
        extra_steps = 0

    episodes = []
    stable_index = 0
    for repeat_index in range(repeats):
        for state_id in state_ids:
            episode_index = len(episodes)
            stable_success = episode_index < stable_count
            success_once = stable_success or episode_index % 7 == 0
            restricted_completion_steps = 320
            if stable_success:
                restricted_completion_steps = base_stable_step + int(
                    stable_index < extra_steps
                )
                stable_index += 1
            episodes.append(
                {
                    "path": str(
                        policy_root
                        / f"repeat_{repeat_index:02d}/dataset/raw/{state_id}.pkl"
                    ),
                    "valid": True,
                    "errors": [],
                    "warnings": [],
                    "state_id": state_id,
                    "success_once": success_once,
                    "final_success": stable_success,
                    "stable_success": stable_success,
                    "lost_after_success": success_once and not stable_success,
                    "restricted_completion_steps": restricted_completion_steps,
                }
            )

    def count(metric: str) -> int:
        return sum(bool(episode[metric]) for episode in episodes)

    aggregate = {"metric_episode_count": episode_count}
    for metric in (
        "success_once",
        "final_success",
        "stable_success",
        "lost_after_success",
    ):
        metric_count = count(metric)
        aggregate[f"{metric}_count"] = metric_count
        aggregate[f"{metric}_rate"] = metric_count / episode_count
    aggregate["mean_restricted_completion_steps"] = (
        sum(episode["restricted_completion_steps"] for episode in episodes)
        / episode_count
    )

    summary = {
        "schema": "rlinf_collect_episode_pickle_v1",
        "overall_valid": True,
        "episode_count": episode_count,
        "valid_episode_count": episode_count,
        "invalid_episode_count": 0,
        "config": {
            "expected_action_dim": 7,
            "expected_steps": 320,
            "stable_steps": 25,
            "expected_episodes": episode_count,
            "expected_state_repeats": repeats,
            "expected_unique_states": states,
            "state_id_source": "initial_observation_sha256",
        },
        "state_counts": dict.fromkeys(state_ids, repeats),
        "aggregate": aggregate,
        "episodes": episodes,
    }
    path = policy_root / "validation/validation_summary.json"
    _write_json(path, summary)
    return path


def _make_screen(
    tmp_path: Path,
    inventory_path: Path,
    inventory: dict,
    base_sft: Path,
) -> tuple[Path, Path]:
    screen_root = tmp_path / "screen"
    screen_root.mkdir()
    protocol_path = screen_root / "screen_protocol.json"
    initialize_screen_protocol(inventory_path=inventory_path, output=protocol_path)
    stable_counts = [5, 8, 8, 8, 3]
    completion_steps = [300.0, 250.0, 240.0, 240.0, 310.0]
    for item, stable, completion in zip(
        inventory["checkpoints"], stable_counts, completion_steps, strict=True
    ):
        epoch = item["epoch"]
        step = item["global_step"]
        checkpoint = Path(item["checkpoint_dir"])
        candidate = screen_root / f"epoch_{epoch:02d}_step_{step}"
        candidate.mkdir()
        (candidate / "STATUS").write_text("COMPLETED\n", encoding="utf-8")
        preflight = validate_inventory_checkpoint(
            inventory_path=inventory_path,
            checkpoint=checkpoint,
            global_step=step,
        )
        _write_json(candidate / "preflight_checkpoint.json", preflight)
        repeat = candidate / "repeat_00"
        _write_config(
            repeat,
            _resolved_config(
                repeat,
                states=20,
                reset_seed=SCREEN_RESET_SEED,
                policy_seed=SCREEN_POLICY_NOISE_SEEDS[0],
                checkpoint=checkpoint,
                base_sft=base_sft,
                cfg_policy=True,
            ),
        )
        _write_summary(
            candidate,
            states=20,
            repeats=1,
            stable_count=stable,
            completion=completion,
        )
    return screen_root, protocol_path


def test_screen_selector_ranks_top2_and_rejects_seed_drift(tmp_path: Path) -> None:
    inventory_path, inventory, base_sft = _make_inventory(tmp_path)
    screen_root, protocol_path = _make_screen(
        tmp_path, inventory_path, inventory, base_sft
    )
    selection_path = screen_root / "top2_selection.json"
    selection = select_top2(
        inventory_path=inventory_path,
        screen_root=screen_root,
        protocol_path=protocol_path,
        output=selection_path,
    )
    assert [item["global_step"] for item in selection["selected"]] == [5829, 7772]
    assert selection["holdout_used_for_checkpoint_selection"] is False
    assert selection["train_metrics_used_for_selection"] is False

    first = selection["selected"][0]
    assert (
        validate_selection(
            selection_path=selection_path,
            checkpoint=Path(first["checkpoint_dir"]),
        )["rank"]
        == 1
    )

    repeat_config = screen_root / "epoch_01_step_1943/repeat_00/tensorboard/config.yaml"
    config = yaml.safe_load(repeat_config.read_text(encoding="utf-8"))
    config["rollout"]["seed"] = 20260807
    repeat_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(SelectionProtocolError, match="rollout.seed"):
        select_top2(
            inventory_path=inventory_path,
            screen_root=screen_root,
            protocol_path=protocol_path,
            output=screen_root / "should_not_exist.json",
        )


def test_full_validator_requires_identical_baseline_top2_pairs(tmp_path: Path) -> None:
    inventory_path, inventory, base_sft = _make_inventory(tmp_path)
    screen_root, protocol_path = _make_screen(
        tmp_path, inventory_path, inventory, base_sft
    )
    selection_path = screen_root / "top2_selection.json"
    selection = select_top2(
        inventory_path=inventory_path,
        screen_root=screen_root,
        protocol_path=protocol_path,
        output=selection_path,
    )
    eval_root = tmp_path / "full_eval"
    eval_root.mkdir()
    full_protocol = eval_root / "full50_protocol.json"
    initialize_full_protocol(selection_path=selection_path, output=full_protocol)

    policies = [("baseline", base_sft, False)]
    for rank, item in enumerate(selection["selected"], start=1):
        policies.append(
            (
                f"cfg_rank{rank}_step_{item['global_step']}",
                Path(item["checkpoint_dir"]),
                True,
            )
        )
    for policy_name, checkpoint, cfg_policy in policies:
        policy_root = eval_root / policy_name
        for repeat_index, policy_seed in enumerate(FULL_POLICY_NOISE_SEEDS):
            repeat = policy_root / f"repeat_{repeat_index:02d}"
            _write_config(
                repeat,
                _resolved_config(
                    repeat,
                    states=50,
                    reset_seed=FULL_RESET_SEED,
                    policy_seed=policy_seed,
                    checkpoint=checkpoint,
                    base_sft=base_sft,
                    cfg_policy=cfg_policy,
                ),
            )
        _write_summary(
            policy_root,
            states=50,
            repeats=2,
            stable_count=60,
            completion=250.0,
        )

    report = validate_full_pairing(
        selection_path=selection_path,
        eval_root=eval_root,
        protocol_path=full_protocol,
        output=eval_root / "paired_validation.json",
    )
    assert report["overall_valid"] is True
    assert report["paired_key_count"] == 100

    cfg_two = eval_root / policies[2][0] / "validation/validation_summary.json"
    summary = json.loads(cfg_two.read_text(encoding="utf-8"))
    summary["episodes"][0]["state_id"] = summary["episodes"][1]["state_id"]
    cfg_two.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(SelectionProtocolError, match="duplicate paired episode"):
        validate_full_pairing(
            selection_path=selection_path,
            eval_root=eval_root,
            protocol_path=full_protocol,
            output=eval_root / "should_not_exist.json",
        )


def test_selection_rejects_holdout_tampering(tmp_path: Path) -> None:
    inventory_path, inventory, base_sft = _make_inventory(tmp_path)
    screen_root, protocol_path = _make_screen(
        tmp_path, inventory_path, inventory, base_sft
    )
    selection_path = screen_root / "top2_selection.json"
    select_top2(
        inventory_path=inventory_path,
        screen_root=screen_root,
        protocol_path=protocol_path,
        output=selection_path,
    )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selection["holdout_used_for_checkpoint_selection"] = True
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    checkpoint = Path(selection["selected"][0]["checkpoint_dir"])
    with pytest.raises(CfgPreflightError, match="holdout"):
        validate_selection(selection_path=selection_path, checkpoint=checkpoint)
