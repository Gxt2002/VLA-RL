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

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SOURCE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_goal9.sh"
OLD_FINISHED_AT = "2000-01-01T00:00:00+00:00\n"
BASE_SEED = 20260807


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _snapshot(root: Path) -> dict[str, tuple[object, ...]]:
    """Capture metadata and contents without following symlinks."""
    result: dict[str, tuple[object, ...]] = {}
    paths = [root, *sorted(root.rglob("*"), key=lambda item: str(item))]
    for path in paths:
        metadata = path.lstat()
        relative = "." if path == root else str(path.relative_to(root))
        mode = stat.S_IMODE(metadata.st_mode)
        if stat.S_ISLNK(metadata.st_mode):
            payload = ("symlink", os.readlink(path))
        elif stat.S_ISREG(metadata.st_mode):
            payload = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
        elif stat.S_ISDIR(metadata.st_mode):
            payload = ("directory", "")
        else:
            payload = ("other", "")
        result[relative] = (
            stat.S_IFMT(metadata.st_mode),
            mode,
            metadata.st_size,
            metadata.st_mtime_ns,
            *payload,
        )
    return result


class ShadowFixture:
    """Minimal filesystem protocol fixture; it never imports or runs RLinf."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.project = base / "shadow"
        self.task_dir = self.project / "task9_recap"
        self.run_root = self.project / "run-root"
        self.checkpoint_dir = self.project / "checkpoint"
        self.checkpoint = self.checkpoint_dir / "model.safetensors"
        self.script = self.task_dir / "scripts" / "collect_goal9.sh"

        self.script.parent.mkdir(parents=True)
        shutil.copy2(SOURCE_SCRIPT, self.script)
        self.script.chmod(0o755)
        _write_text(
            self.project / ".venv-openpi-libero" / "bin" / "activate",
            "# shadow activation\n",
        )
        _write_text(
            self.task_dir / "collect_goal9.py",
            "raise SystemExit(7)\n",
        )
        (self.task_dir / "configs" / "collect").mkdir(parents=True)
        self.run_root.mkdir(parents=True)
        self.checkpoint_dir.mkdir(parents=True)
        self.checkpoint.write_bytes(b"checkpoint-v1")
        self.checkpoint_mtime = 1_700_000_000
        os.utime(
            self.checkpoint,
            (self.checkpoint_mtime, self.checkpoint_mtime),
        )

        fake_bin = self.project / "fake-bin"
        _write_text(
            fake_bin / "nvidia-smi",
            "#!/usr/bin/env bash\nprintf 'shadow-gpu,0,0\\n'\n",
        )
        _write_text(
            fake_bin / "git",
            (
                "#!/usr/bin/env bash\n"
                'if [[ " $* " == *" rev-parse "* ]]; then\n'
                "  printf 'shadow-commit\\n'\n"
                "fi\n"
                "exit 0\n"
            ),
        )
        for executable in fake_bin.iterdir():
            executable.chmod(0o755)

        self.env = os.environ.copy()
        self.env.update(
            {
                "PATH": f"{fake_bin}:{self.env.get('PATH', '')}",
                "SKIP_SPACE_CHECK": "1",
                "TASK9_RECAP_RUN_ROOT": str(self.run_root),
                "TASK9_RECAP_SFT_PATH": str(self.checkpoint_dir),
                "TASK9_RECAP_BASE_SEED": str(BASE_SEED),
            }
        )
        for name in ("TASK9_RECAP_COLLECT_DIR", "TASK9_RECAP_RESUME", "DRY_RUN"):
            self.env.pop(name, None)

    def make_failed_main_run(self) -> Path:
        run = self.run_root / "failed-main"
        repeats = run / "repeats"
        repeats.mkdir(parents=True)
        _write_text(run / "STATUS", "failed:repeat_01:7\n")
        _write_text(run / "started_at.txt", "1999-01-01T00:00:00+00:00\n")
        _write_text(run / "finished_at.txt", OLD_FINISHED_AT)

        checkpoint_sha = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        checkpoint_stat = self.checkpoint.stat()
        manifest = [
            "profile=main",
            f"run_dir={run.resolve()}",
            f"checkpoint={self.checkpoint_dir.resolve()}",
            f"checkpoint_model_file={self.checkpoint.resolve()}",
            f"checkpoint_size_bytes={checkpoint_stat.st_size}",
            f"checkpoint_mtime_epoch_s={int(checkpoint_stat.st_mtime)}",
            f"checkpoint_sha256={checkpoint_sha}",
            "checkpoint_identity_cache=shadow",
            "collector_policy=RLinf-Pi05-LIBERO-SFT",
            "task=libero_goal:9",
            "instruction=put the wine bottle on the rack",
            "official_states=50",
            "repeats=8",
            "expected_episodes=400",
            "action_chunk=5",
            "episode_horizon=320",
            "stable_window_low_level_steps=25",
            "noise_method=flow_sde",
            "noise_level=0.3",
            "denoise_steps=5",
            "env_seed=0",
            f"rollout_base_seed={BASE_SEED}",
        ]
        _write_text(run / "run_manifest.txt", "\n".join(manifest) + "\n")

        completed = repeats / "repeat_00"
        raw = completed / "dataset" / "raw"
        raw.mkdir(parents=True)
        _write_text(completed / "STATUS", "completed\n")
        _write_text(
            completed / "repeat_manifest.txt",
            (f"repeat_id=0\nrollout_seed={BASE_SEED}\nnum_states=50\n"),
        )
        for episode_id in range(50):
            (raw / f"episode_{episode_id:03d}.pkl").touch()

        failed = repeats / "repeat_01"
        (failed / "dataset" / "raw").mkdir(parents=True)
        _write_text(failed / "STATUS", "failed:7\n")
        _write_text(failed / "finished_at.txt", OLD_FINISHED_AT)
        return run

    def run(
        self,
        *,
        collect_dir: str | Path,
        dry_run: bool,
        resume: bool,
    ) -> subprocess.CompletedProcess[str]:
        env = self.env.copy()
        env["TASK9_RECAP_COLLECT_DIR"] = str(collect_dir)
        env["TASK9_RECAP_RESUME"] = "1" if resume else "0"
        env["DRY_RUN"] = "1" if dry_run else "0"
        return subprocess.run(
            [str(self.script), "main"],
            cwd=self.base,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )


class CollectGoal9ResumeSafetyTest(unittest.TestCase):
    def test_resume_dry_run_is_byte_for_byte_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ShadowFixture(Path(tmp))
            run = fixture.make_failed_main_run()
            before = _snapshot(run)

            result = fixture.run(
                collect_dir=run,
                dry_run=True,
                resume=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(_snapshot(run), before)
            self.assertIn("keeping completed repeat_00", result.stdout)
            self.assertIn("would archive zero-episode repeat_01", result.stdout)
            self.assertIn("No files were changed", result.stdout)
            self.assertFalse((run / "resume_history").exists())
            self.assertFalse((run / "failed_attempts").exists())

    def test_resume_uses_full_checkpoint_sha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ShadowFixture(Path(tmp))
            run = fixture.make_failed_main_run()
            fixture.checkpoint.write_bytes(b"checkpoint-v2")
            os.utime(
                fixture.checkpoint,
                (fixture.checkpoint_mtime, fixture.checkpoint_mtime),
            )
            before = _snapshot(run)

            result = fixture.run(
                collect_dir=run,
                dry_run=True,
                resume=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("checkpoint_sha256", result.stderr)
            self.assertEqual(_snapshot(run), before)

    def test_failed_resume_refreshes_finished_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ShadowFixture(Path(tmp))
            run = fixture.make_failed_main_run()

            result = fixture.run(
                collect_dir=run,
                dry_run=False,
                resume=True,
            )

            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertEqual(
                (run / "STATUS").read_text(encoding="utf-8"),
                "failed:repeat_01:7\n",
            )
            self.assertNotEqual(
                (run / "finished_at.txt").read_text(encoding="utf-8"),
                OLD_FINISHED_AT,
            )
            self.assertTrue(list((run / "resume_history").glob("*.txt")))
            self.assertTrue(list((run / "failed_attempts").glob("repeat_01-*")))
            self.assertEqual(
                (run / "repeats" / "repeat_01" / "STATUS").read_text(encoding="utf-8"),
                "failed:7\n",
            )

    def test_new_run_override_is_canonical_and_confined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ShadowFixture(Path(tmp))
            outside = fixture.base / "outside-run"

            rejected = fixture.run(
                collect_dir=outside,
                dry_run=True,
                resume=False,
            )

            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("must be a child", rejected.stderr)
            self.assertFalse(outside.exists())

            inside = fixture.run_root / "inside"
            relative_inside = os.path.relpath(inside, fixture.base)
            accepted = fixture.run(
                collect_dir=relative_inside,
                dry_run=True,
                resume=False,
            )

            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            manifest = (inside / "run_manifest.txt").read_text(encoding="utf-8")
            self.assertIn(f"run_dir={inside.resolve()}\n", manifest)
            self.assertEqual(
                (inside / "STATUS").read_text(encoding="utf-8"),
                "planned\n",
            )

    def test_duplicate_manifest_key_is_rejected_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ShadowFixture(Path(tmp))
            run = fixture.make_failed_main_run()
            with (run / "run_manifest.txt").open(
                "a",
                encoding="utf-8",
            ) as manifest:
                manifest.write("profile=main\n")
            before = _snapshot(run)

            result = fixture.run(
                collect_dir=run,
                dry_run=True,
                resume=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate/invalid key 'profile'", result.stderr)
            self.assertEqual(_snapshot(run), before)

    def test_completed_count_is_limited_to_dataset_raw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ShadowFixture(Path(tmp))
            run = fixture.make_failed_main_run()
            completed = run / "repeats" / "repeat_00"
            (completed / "dataset" / "raw" / "episode_049.pkl").unlink()
            (completed / "outside-raw.pkl").touch()
            before = _snapshot(run)

            result = fixture.run(
                collect_dir=run,
                dry_run=True,
                resume=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("failed resume integrity checks", result.stderr)
            self.assertEqual(_snapshot(run), before)

    def test_required_file_symlink_is_rejected_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ShadowFixture(Path(tmp))
            run = fixture.make_failed_main_run()
            external_status = fixture.base / "external-status"
            _write_text(external_status, "failed:external\n")
            (run / "STATUS").unlink()
            (run / "STATUS").symlink_to(external_status)
            before = _snapshot(run)
            external_before = external_status.read_bytes()

            result = fixture.run(
                collect_dir=run,
                dry_run=True,
                resume=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Refusing resume symlink", result.stderr)
            self.assertEqual(_snapshot(run), before)
            self.assertEqual(external_status.read_bytes(), external_before)

    def test_repeat_dataset_symlink_is_rejected_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ShadowFixture(Path(tmp))
            run = fixture.make_failed_main_run()
            repeat = run / "repeats" / "repeat_00"
            external_dataset = fixture.base / "external-dataset"
            shutil.move(repeat / "dataset", external_dataset)
            (repeat / "dataset").symlink_to(
                external_dataset,
                target_is_directory=True,
            )
            before = _snapshot(run)
            external_before = _snapshot(external_dataset)

            result = fixture.run(
                collect_dir=run,
                dry_run=True,
                resume=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("symlink for repeat dataset", result.stderr)
            self.assertEqual(_snapshot(run), before)
            self.assertEqual(_snapshot(external_dataset), external_before)


if __name__ == "__main__":
    unittest.main()
