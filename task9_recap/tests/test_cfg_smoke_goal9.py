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
"""CPU-only tests for the Goal-9 CFG one-step smoke infrastructure."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from task9_recap.tools.cfg_smoke_goal9 import (
    FORMAL_PREFLIGHT_SCHEMA,
    SMOKE_OVERRIDES,
    TOKENIZER_SHA256,
    CfgSmokeError,
    assess_smoke_run,
    expected_training_command,
    validate_cache_environment,
    write_launch_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_LAUNCHER = REPO_ROOT / "task9_recap/scripts/smoke_goal9_cfg_r1.sh"
FORMAL_LAUNCHER = REPO_ROOT / "task9_recap/scripts/train_goal9_cfg_r1.sh"
FORMAL_CONFIG = REPO_ROOT / "task9_recap/configs/train/goal9_cfg_ft_r1.yaml"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cache_environment() -> dict[str, str]:
    return {
        "OPENPI_DATA_HOME": str(REPO_ROOT / "task9_recap/cache/openpi"),
        "HF_HOME": str(REPO_ROOT / "task9_recap/cache/huggingface"),
        "HF_DATASETS_CACHE": str(REPO_ROOT / "task9_recap/cache/huggingface/datasets"),
        "TMPDIR": "/tmp/t9c",
        "CUDA_VISIBLE_DEVICES": "0",
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


class CfgSmokeLauncherContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        Path("/tmp/t9c").mkdir(parents=True, exist_ok=True)

    def test_command_is_exactly_one_step_and_has_no_forwarded_args(self) -> None:
        command = expected_training_command(REPO_ROOT)
        self.assertEqual(tuple(command[-len(SMOKE_OVERRIDES) :]), SMOKE_OVERRIDES)
        self.assertEqual(command.count("runner.max_steps=1"), 1)
        self.assertNotIn("runner.max_steps=9715", command)

        smoke_source = SMOKE_LAUNCHER.read_text(encoding="utf-8")
        formal_source = FORMAL_LAUNCHER.read_text(encoding="utf-8")
        for override in SMOKE_OVERRIDES:
            self.assertEqual(smoke_source.count(override), 1)
        for source in (smoke_source, formal_source):
            self.assertIn("if (( $# != 0 )); then", source)
            self.assertNotIn('"$@"', source)
            self.assertNotIn('"${@}"', source)
        self.assertIn('export OPENPI_DATA_HOME="${CACHE_ROOT}/openpi"', smoke_source)
        self.assertIn('export TMPDIR="/tmp/t9c"', smoke_source)
        self.assertIn("export CUDA_VISIBLE_DEVICES=0", smoke_source)
        self.assertIn('OPENPI_CACHE="${CACHE_ROOT}/openpi"', formal_source)
        self.assertIn('export OPENPI_DATA_HOME="${OPENPI_CACHE}"', formal_source)
        self.assertIn('IPC_TMPDIR="/tmp/t9c"', formal_source)
        self.assertIn('export TMPDIR="${IPC_TMPDIR}"', formal_source)

        formal = yaml.safe_load(FORMAL_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(formal["runner"]["max_steps"], 9_715)
        self.assertEqual(formal["runner"]["save_interval"], 1_943)

    def test_both_launchers_reject_override_before_side_effects(self) -> None:
        for launcher in (SMOKE_LAUNCHER, FORMAL_LAUNCHER):
            result = subprocess.run(
                ["bash", str(launcher), "runner.max_steps=999999"],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("accepts no arguments", result.stderr)

    def test_cache_guard_rejects_system_disk_openpi_home(self) -> None:
        with mock.patch.dict(os.environ, _cache_environment(), clear=False):
            summary = validate_cache_environment(REPO_ROOT)
        self.assertEqual(summary["tokenizer"]["sha256"], TOKENIZER_SHA256)
        bad = {**_cache_environment(), "OPENPI_DATA_HOME": "/root/.cache/openpi"}
        with mock.patch.dict(os.environ, bad, clear=False):
            with self.assertRaisesRegex(CfgSmokeError, "must be fixed"):
                validate_cache_environment(REPO_ROOT)


class CfgSmokePostcheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        Path("/tmp/t9c").mkdir(parents=True, exist_ok=True)

    def _make_run(
        self,
        temporary: str,
        *,
        duplicate_loss: bool = False,
        nan_grad: bool = False,
    ) -> tuple[Path, Path]:
        from torch.utils.tensorboard import SummaryWriter

        root = Path(temporary)
        runs_root = root / "cfg_smoke"
        run = runs_root / "run-a"
        run.mkdir(parents=True)

        with mock.patch.dict(os.environ, _cache_environment(), clear=False):
            cache_report = validate_cache_environment(REPO_ROOT)
        cache_preflight = run / "preflight_cache.json"
        _write_json(cache_preflight, cache_report)
        formal_preflight = run / "preflight_train.json"
        _write_json(
            formal_preflight,
            {
                "schema": FORMAL_PREFLIGHT_SCHEMA,
                "status": "passed",
                "training_config": {
                    "path": str(FORMAL_CONFIG.resolve()),
                    "sha256": _sha256(FORMAL_CONFIG),
                },
            },
        )
        with mock.patch.dict(os.environ, _cache_environment(), clear=False):
            write_launch_metadata(
                repo_root=REPO_ROOT,
                run_dir=run,
                cache_preflight=cache_preflight,
                formal_preflight=formal_preflight,
                launcher=SMOKE_LAUNCHER,
                formal_launcher=FORMAL_LAUNCHER,
                command_args=expected_training_command(REPO_ROOT),
                command_output=run / "command.json",
                provenance_output=run / "provenance.json",
                allowed_runs_root=runs_root,
            )

        tensorboard = run / "tensorboard"
        writer = SummaryWriter(log_dir=str(tensorboard))
        writer.add_scalar("train/loss", 1.25, 0)
        if duplicate_loss:
            writer.add_scalar("train/loss", 1.20, 0)
        writer.add_scalar("train/grad_norm", float("nan") if nan_grad else 0.75, 0)
        writer.add_scalar("train/learning_rate", 1.0e-5, 0)
        writer.add_scalar("train/conditional_ratio", 0.7, 0)
        writer.add_scalar("time/step", 4.0, 0)
        writer.close()
        resolved_config = {
            "runner": {
                "max_epochs": 1,
                "max_steps": 1,
                "save_interval": -1,
                "logger": {"log_path": str(run)},
            },
            "actor": {
                "global_batch_size": 8,
                "optim": {"lr_warmup_steps": 0},
            },
            "data": {"num_workers": 1},
        }
        (tensorboard / "config.yaml").write_text(
            yaml.safe_dump(resolved_config), encoding="utf-8"
        )
        (run / "train.log").write_text("one update completed\n", encoding="utf-8")
        (run / "gpu_monitor.csv").write_text(
            "0, 1024, 97871, 25\n0, 2048, 97871, 50\n", encoding="utf-8"
        )
        (run / "gpu_monitor.stderr").write_text("", encoding="utf-8")
        (run / "STATUS").write_text("POSTCHECK\n", encoding="utf-8")
        return run, runs_root

    def test_valid_run_reports_one_step_and_peak_gpu_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run, runs_root = self._make_run(temporary)
            report = assess_smoke_run(
                repo_root=REPO_ROOT,
                run_dir=run,
                allowed_runs_root=runs_root,
            )
            self.assertTrue(report["overall_valid"])
            self.assertEqual(report["tensorboard"]["metrics"]["optimizer_steps"], 1)
            self.assertEqual(report["gpu_monitor"]["peak_memory_used_mib"], 2048)
            risk = report["gradient_checkpointing_runtime_risk"]
            self.assertEqual(risk["status"], "known_unresolved_runtime_risk")
            self.assertFalse(risk["smoke_changes_worker_semantics"])

            (run / "train/checkpoints").mkdir(parents=True)
            with self.assertRaisesRegex(
                CfgSmokeError, "unexpectedly wrote checkpoints"
            ):
                assess_smoke_run(
                    repo_root=REPO_ROOT,
                    run_dir=run,
                    allowed_runs_root=runs_root,
                )

    def test_duplicate_or_nonfinite_events_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run, runs_root = self._make_run(temporary, duplicate_loss=True)
            with self.assertRaisesRegex(CfgSmokeError, "exactly one scalar event"):
                assess_smoke_run(
                    repo_root=REPO_ROOT,
                    run_dir=run,
                    allowed_runs_root=runs_root,
                )
        with tempfile.TemporaryDirectory() as temporary:
            run, runs_root = self._make_run(temporary, nan_grad=True)
            with self.assertRaisesRegex(CfgSmokeError, "non-finite"):
                assess_smoke_run(
                    repo_root=REPO_ROOT,
                    run_dir=run,
                    allowed_runs_root=runs_root,
                )


if __name__ == "__main__":
    unittest.main()
