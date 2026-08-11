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
"""Tests for isolated Goal-9 ValueNet training infrastructure."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from safetensors.torch import save_file

from task9_recap.tools.preflight_value_goal9 import (
    CHECKPOINT_INTERVAL,
    PreflightError,
    PreflightSpec,
    _sha256,
    validate_config,
    validate_data,
    validate_gemma,
    validate_resume,
    validate_siglip,
)
from task9_recap.tools.select_value_checkpoint import (
    Candidate,
    ScalarPoint,
    SelectionError,
    build_candidates,
    choose_candidate,
    select_from_run,
)
from task9_recap.tools.value_cache_goal9 import (
    expected_value_cache_paths,
    validate_cache_environment,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "task9_recap/configs/value/goal9_value_sft.yaml"
LAUNCHER_PATH = REPO_ROOT / "task9_recap/scripts/train_value_goal9.sh"


def _spec(root: Path, *, siglip_tensor_count: int = 2) -> PreflightSpec:
    return PreflightSpec(
        repo_root=root,
        config_path=CONFIG_PATH,
        dataset_root=root / "data",
        siglip_dir=root / "siglip",
        gemma_dir=root / "gemma",
        runs_root=root / "runs",
        siglip_size=0,
        siglip_sha256="",
        siglip_tensor_count=siglip_tensor_count,
    )


def _make_complete_checkpoint(checkpoint: Path) -> None:
    dcp = checkpoint / "actor/dcp_checkpoint"
    model_state = checkpoint / "actor/model_state_dict"
    dcp.mkdir(parents=True)
    model_state.mkdir(parents=True)
    (dcp / ".metadata").write_bytes(b"metadata")
    (dcp / "__0_0.distcp").write_bytes(b"dcp")
    (model_state / "full_weights.pt").write_bytes(b"weights")


class ConfigContractTest(unittest.TestCase):
    def test_raw_config_contract_and_update_arithmetic(self) -> None:
        summary = validate_config(CONFIG_PATH)
        self.assertEqual(summary["epochs"], 5)
        self.assertEqual(summary["optimizer_updates_per_epoch"], 1_500)
        self.assertEqual(summary["total_optimizer_updates"], 7_500)
        self.assertTrue(summary["freeze_strategy"]["freeze_vision_encoder"])
        self.assertFalse(summary["freeze_strategy"]["freeze_vlm"])

    def test_hydra_defaults_compose_without_rlinf_cluster_validation(self) -> None:
        env = {
            "REPO_PATH": str(REPO_ROOT),
            "TASK9_RECAP_VALUE_RUN_DIR": "/tmp/task9-value-test",
            "TASK9_RECAP_VALUE_CACHE_DIR": str(REPO_ROOT / "task9_recap/cache"),
            "TASK9_RECAP_VALUE_IPC_TMPDIR": "/tmp/t9v",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            with initialize_config_dir(
                version_base="1.1",
                config_dir=str(CONFIG_PATH.parent),
            ):
                config = compose(config_name="goal9_value_sft")
                OmegaConf.resolve(config)
        self.assertEqual(config.actor.model.model_type, "value_model")
        self.assertTrue(config.actor.model.freeze_vision_encoder)
        self.assertFalse(config.actor.model.freeze_vlm)
        self.assertTrue(config.actor.fsdp_config.use_orig_params)
        self.assertEqual(config.data.eval_data_paths[0].name, "goal9_value_val")
        self.assertNotIn("holdout", str(config).lower())
        worker_env = config.cluster.node_groups[0].env_configs[0].env_vars
        self.assertEqual(
            worker_env[1].HF_DATASETS_CACHE,
            str(REPO_ROOT / "task9_recap/cache/huggingface/datasets"),
        )
        self.assertEqual(worker_env[2].TMPDIR, "/tmp/t9v")

    def test_launcher_is_attach_only_and_preflights_before_writes(self) -> None:
        script = LAUNCHER_PATH.read_text(encoding="utf-8")
        dollar = "$"
        self.assertIn("HF_HUB_OFFLINE=1", script)
        self.assertIn("TRANSFORMERS_OFFLINE=1", script)
        self.assertIn(
            f'status --address="{dollar}{{RAY_ADDRESS}}"',
            script,
        )
        self.assertNotRegex(script, r"(?m)^\s*(?:ray|\"\$\{RAY_BIN\}\")\s+start\b")
        self.assertNotIn('"$@"', script)
        self.assertIn(
            'TASK9_RECAP_VALUE_CACHE_DIR="${REPO_PATH}/task9_recap/cache"',
            script,
        )
        self.assertIn('TASK9_RECAP_VALUE_IPC_TMPDIR="/tmp/t9v"', script)
        self.assertIn("--probe-ipc", script)
        self.assertIn(
            'mkdir -p -- "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TMPDIR}"',
            script,
        )
        self.assertLess(
            script.index('PREFLIGHT_JSON="$('),
            script.index(f'mkdir -p -- "{dollar}{{RUNS_ROOT}}"'),
        )

    def test_cache_contract_is_fixed_below_task9(self) -> None:
        expected = expected_value_cache_paths(REPO_ROOT)
        env = {name: str(path) for name, path in expected.items()}
        with mock.patch.dict(os.environ, env, clear=False):
            summary = validate_cache_environment(REPO_ROOT)
        self.assertTrue(summary["task_local"])
        self.assertEqual(
            summary["worker_env"]["HF_DATASETS_CACHE"],
            str(REPO_ROOT / "task9_recap/cache/huggingface/datasets"),
        )
        self.assertEqual(summary["worker_env"]["TMPDIR"], "/tmp/t9v")
        self.assertLessEqual(
            summary["ipc_socket_probe_bytes"],
            summary["ipc_socket_path_limit_bytes"],
        )

        env["HF_DATASETS_CACHE"] = "/root/.cache/huggingface/datasets"
        with mock.patch.dict(os.environ, env, clear=False):
            with self.assertRaisesRegex(Exception, "must resolve"):
                validate_cache_environment(REPO_ROOT)

    def test_short_tmpdir_supports_multiprocess_tensor_batches(self) -> None:
        ipc_tmpdir = Path("/tmp/t9v")
        ipc_tmpdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        child = """
import torch
from torch.utils.data import DataLoader, TensorDataset

loader = DataLoader(
    TensorDataset(torch.arange(8)),
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
)
batch = next(iter(loader))[0]
assert batch.tolist() == [0, 1]
"""
        env = os.environ.copy()
        env["TMPDIR"] = str(ipc_tmpdir)
        completed = subprocess.run(
            [sys.executable, "-c", child],
            check=False,
            capture_output=True,
            env=env,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout={completed.stdout}\nstderr={completed.stderr}",
        )


class ModelIdentityTest(unittest.TestCase):
    def test_siglip_size_hash_and_header_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec = _spec(root)
            spec.siglip_dir.mkdir()
            weights = spec.siglip_dir / "model.safetensors"
            save_file(
                {
                    "vision.weight": torch.ones(2, 2),
                    "vision.bias": torch.zeros(2),
                },
                weights,
            )
            (spec.siglip_dir / "config.json").write_text(
                json.dumps(
                    {
                        "vision_config": {
                            "hidden_size": 1152,
                            "patch_size": 14,
                        }
                    }
                ),
                encoding="utf-8",
            )
            spec = PreflightSpec(
                **{
                    **spec.__dict__,
                    "siglip_size": weights.stat().st_size,
                    "siglip_sha256": _sha256(weights),
                }
            )
            summary = validate_siglip(spec)
            self.assertEqual(summary["tensor_count"], 2)
            self.assertTrue(summary["header_readable"])

    def test_missing_gemma_fails_with_fixed_offline_blocker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            spec = _spec(Path(temporary))
            with self.assertRaisesRegex(
                PreflightError,
                "fixed offline path.*alternative models.*forbidden",
            ):
                validate_gemma(spec)


class DataIsolationTest(unittest.TestCase):
    def test_preflight_never_opens_holdout_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec = _spec(root)
            spec.dataset_root.mkdir()
            manifest = {
                "tag": "goal9_sft_r1",
                "totals": {"episodes": 400, "frames": 128_000},
                "splits": {
                    "value_train": {
                        "episodes": 300,
                        "frames": 96_000,
                        "stable_success_count": 200,
                        "reader_verification": {"reader_reload_verified": True},
                    },
                    "value_val": {
                        "episodes": 50,
                        "frames": 16_000,
                        "stable_success_count": 34,
                        "reader_verification": {"reader_reload_verified": True},
                    },
                    "holdout": {
                        "episodes": 50,
                        "frames": 16_000,
                        "stable_success_count": 34,
                    },
                },
            }
            (spec.dataset_root / "conversion_manifest.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )

            train_result = SimpleNamespace(
                to_dict=lambda: {
                    "split": "value_train",
                    "return_min": -639.0,
                    "return_max": 0.0,
                }
            )
            val_result = SimpleNamespace(
                to_dict=lambda: {
                    "split": "value_val",
                    "return_min": -639.0,
                    "return_max": 0.0,
                }
            )
            with mock.patch(
                "task9_recap.tools.preflight_value_goal9.validate_split",
                side_effect=[train_result, val_result],
            ) as validator:
                summary = validate_data(spec)

            self.assertEqual(validator.call_count, 2)
            seen_splits = [call.kwargs["split"] for call in validator.call_args_list]
            self.assertEqual(seen_splits, ["value_train", "value_val"])
            holdout = summary["splits"]["holdout"]
            self.assertFalse(holdout["opened_for_training_preflight"])
            self.assertFalse((spec.dataset_root / "holdout").exists())


class ResumeContractTest(unittest.TestCase):
    def test_resume_restores_full_state_at_newest_epoch_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            runs_root = Path(temporary) / "runs"
            run_root = runs_root / "run-a"
            checkpoint = (
                run_root
                / "goal9_value_sft/checkpoints"
                / f"global_step_{CHECKPOINT_INTERVAL}"
            )
            _make_complete_checkpoint(checkpoint)
            run_root.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(CONFIG_PATH, run_root / "config.yaml")

            summary = validate_resume(
                checkpoint,
                runs_root=runs_root,
                config_sha256=_sha256(CONFIG_PATH),
            )
            self.assertEqual(summary["global_step"], CHECKPOINT_INTERVAL)
            self.assertEqual(
                summary["restores"],
                ["model", "optimizer", "lr_scheduler"],
            )
            self.assertEqual(
                summary["max_steps_semantics"],
                "absolute_total_not_additional",
            )

            later = checkpoint.parent / "global_step_3000"
            later.mkdir()
            with self.assertRaisesRegex(PreflightError, "not the newest"):
                validate_resume(
                    checkpoint,
                    runs_root=runs_root,
                    config_sha256=_sha256(CONFIG_PATH),
                )


class CheckpointSelectionTest(unittest.TestCase):
    def test_actual_event_mapping_and_tie_break(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_root = Path(temporary) / "checkpoints"
            _make_complete_checkpoint(checkpoint_root / "global_step_1500")
            _make_complete_checkpoint(checkpoint_root / "global_step_3000")
            candidates = build_candidates(
                mae_events=[
                    ScalarPoint(step=1499, value=0.20, wall_time=1.0),
                    ScalarPoint(step=2999, value=0.20, wall_time=2.0),
                ],
                spearman_events=[
                    ScalarPoint(step=1499, value=0.30, wall_time=1.0),
                    ScalarPoint(step=2999, value=0.50, wall_time=2.0),
                ],
                checkpoint_root=checkpoint_root,
            )
            self.assertEqual([item.global_step for item in candidates], [1500, 3000])
            self.assertEqual(choose_candidate(candidates).global_step, 3000)

    def test_selector_reads_events_and_rejects_holdout_tags(self) -> None:
        from torch.utils.tensorboard import SummaryWriter

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs_root = root / "runs"
            run_root = runs_root / "run-a"
            checkpoint_root = run_root / "goal9_value_sft/checkpoints"
            _make_complete_checkpoint(checkpoint_root / "global_step_1500")
            _make_complete_checkpoint(checkpoint_root / "global_step_3000")
            run_root.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(CONFIG_PATH, run_root / "config.yaml")

            writer = SummaryWriter(log_dir=str(run_root / "tensorboard"))
            # The old argmax-bin MAE deliberately ranks step 1500 first;
            # the expected-value MAE used downstream ranks step 3000 first.
            writer.add_scalar("eval/goal9_value_val/mae", 0.1, 1499)
            writer.add_scalar("eval/goal9_value_val/mae", 0.9, 2999)
            writer.add_scalar("eval/goal9_value_val/expected_value_mae", 0.2, 1499)
            writer.add_scalar("eval/goal9_value_val/expected_value_mae", 0.1, 2999)
            writer.add_scalar("eval/goal9_value_val/value_spearman", 0.4, 1499)
            writer.add_scalar("eval/goal9_value_val/value_spearman", 0.5, 2999)
            writer.close()

            spec = PreflightSpec(
                **{
                    **_spec(root).__dict__,
                    "config_path": CONFIG_PATH,
                    "runs_root": runs_root,
                }
            )
            with mock.patch(
                "task9_recap.tools.select_value_checkpoint.default_spec",
                return_value=spec,
            ):
                summary = select_from_run(run_root)
            self.assertEqual(
                summary["provisional_selected"]["global_step"],
                3000,
            )
            self.assertEqual(
                summary["metric_source"]["mae_tag"],
                "eval/goal9_value_val/expected_value_mae",
            )
            self.assertEqual(
                summary["selection_status"],
                "provisional_requires_value_val_gate_evaluator",
            )
            self.assertFalse(summary["best_model_directory_used"])

            writer = SummaryWriter(log_dir=str(run_root / "tensorboard"))
            writer.add_scalar("eval/holdout/mae", 0.1, 1499)
            writer.close()
            with mock.patch(
                "task9_recap.tools.select_value_checkpoint.default_spec",
                return_value=spec,
            ):
                with self.assertRaisesRegex(SelectionError, "contamination"):
                    select_from_run(run_root)

    def test_duplicate_events_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_root = Path(temporary) / "checkpoints"
            _make_complete_checkpoint(checkpoint_root / "global_step_1500")
            duplicate = ScalarPoint(step=1499, value=0.20, wall_time=1.0)
            with self.assertRaisesRegex(SelectionError, "duplicate events"):
                build_candidates(
                    mae_events=[duplicate, duplicate],
                    spearman_events=[],
                    checkpoint_root=checkpoint_root,
                )

    def test_earliest_step_breaks_exact_tie_without_spearman(self) -> None:
        candidates = [
            Candidate(1500, 1499, 0.2, None, "/a", 1.0),
            Candidate(3000, 2999, 0.2, None, "/b", 2.0),
        ]
        self.assertEqual(choose_candidate(candidates).global_step, 1500)


if __name__ == "__main__":
    unittest.main()
