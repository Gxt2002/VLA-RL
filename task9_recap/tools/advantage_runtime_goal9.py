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
"""Runtime-path and multiprocessing probe for Goal-9 Advantage inference."""

from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
from pathlib import Path
from typing import Any

CACHE_ENV_VAR = "TASK9_RECAP_ADVANTAGE_CACHE_DIR"
IPC_TMP_ENV_VAR = "TASK9_RECAP_ADVANTAGE_IPC_TMPDIR"
WORK_TMP_ENV_VAR = "TASK9_RECAP_ADVANTAGE_WORK_TMPDIR"
IPC_TMPDIR = Path("/tmp/t9a")
UNIX_SOCKET_PATH_MAX_BYTES = 107
IPC_SOCKET_PROBE_SUFFIX = "pymp-12345678/listener-1234567890abcdef"


class AdvantageRuntimeContractError(RuntimeError):
    """Raised when the formal Advantage runtime contract is unsafe."""


class _ProbeDataset:
    """Tiny picklable dataset used to start real DataLoader workers."""

    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int) -> int:
        return index


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AdvantageRuntimeContractError(message)


def expected_runtime_paths(repo_root: Path, run_dir: Path) -> dict[str, Path]:
    """Return the fixed cache, IPC, and NAS work paths."""
    cache_root = (repo_root / "task9_recap/cache").resolve()
    return {
        CACHE_ENV_VAR: cache_root,
        IPC_TMP_ENV_VAR: IPC_TMPDIR,
        WORK_TMP_ENV_VAR: (run_dir / "tmp").resolve(),
        "HF_HOME": cache_root / "huggingface",
        "HF_DATASETS_CACHE": cache_root / "huggingface/datasets",
        "TMPDIR": IPC_TMPDIR,
    }


def validate_runtime_environment(repo_root: Path, run_dir: Path) -> dict[str, Any]:
    """Validate that sockets stay local while caches and work files stay on NAS."""
    resolved_repo = repo_root.resolve(strict=True)
    resolved_run = run_dir.resolve(strict=True)
    task_root = (resolved_repo / "task9_recap").resolve(strict=True)
    runs_root = (task_root / "runs/advantages").resolve(strict=True)
    _require(
        resolved_run.parent == runs_root,
        f"Advantage run must be one direct child of {runs_root}: {resolved_run}",
    )

    expected = expected_runtime_paths(resolved_repo, resolved_run)
    socket_probe_path = expected["TMPDIR"] / IPC_SOCKET_PROBE_SUFFIX
    socket_probe_bytes = len(os.fsencode(socket_probe_path))
    _require(
        socket_probe_bytes <= UNIX_SOCKET_PATH_MAX_BYTES,
        "fixed Advantage IPC path exceeds the AF_UNIX byte limit: "
        f"{socket_probe_bytes} > {UNIX_SOCKET_PATH_MAX_BYTES}",
    )

    resolved: dict[str, str] = {}
    for name, expected_path in expected.items():
        configured = os.environ.get(name)
        _require(configured is not None, f"required runtime variable is unset: {name}")
        configured_path = Path(configured)
        _require(configured_path.is_absolute(), f"{name} must be an absolute path")
        actual_path = configured_path.resolve()
        _require(
            actual_path == expected_path,
            f"{name} must resolve to {expected_path}, got {actual_path}",
        )
        _require(actual_path.is_dir(), f"runtime directory is missing: {actual_path}")
        resolved[name] = str(actual_path)

    _require(
        not Path(resolved[IPC_TMP_ENV_VAR]).is_symlink(),
        f"IPC temp must not be a symlink: {resolved[IPC_TMP_ENV_VAR]}",
    )
    _require(
        task_root in Path(resolved[CACHE_ENV_VAR]).parents,
        f"Hugging Face cache escapes task9: {resolved[CACHE_ENV_VAR]}",
    )
    _require(
        resolved_run in Path(resolved[WORK_TMP_ENV_VAR]).parents,
        f"Advantage work temp escapes its run: {resolved[WORK_TMP_ENV_VAR]}",
    )
    return {
        "cache_root": resolved[CACHE_ENV_VAR],
        "ipc_tmpdir": resolved[IPC_TMP_ENV_VAR],
        "work_tmpdir": resolved[WORK_TMP_ENV_VAR],
        "hf_home": resolved["HF_HOME"],
        "hf_datasets_cache": resolved["HF_DATASETS_CACHE"],
        "ipc_socket_probe_bytes": socket_probe_bytes,
        "ipc_socket_path_limit_bytes": UNIX_SOCKET_PATH_MAX_BYTES,
    }


def probe_runtime(
    repo_root: Path,
    run_dir: Path,
    *,
    num_workers: int,
    nproc: int,
) -> dict[str, Any]:
    """Exercise AF_UNIX, NAS writes, and a real multi-worker DataLoader."""
    summary = validate_runtime_environment(repo_root, run_dir)
    ipc_tmpdir = Path(summary["ipc_tmpdir"])
    work_tmpdir = Path(summary["work_tmpdir"])

    probe_dir = Path(tempfile.mkdtemp(prefix="pymp-", dir=ipc_tmpdir))
    socket_path = probe_dir / f"listener-{os.getpid():x}"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(socket_path))
    finally:
        listener.close()
        socket_path.unlink(missing_ok=True)
        probe_dir.rmdir()

    descriptor, work_probe_name = tempfile.mkstemp(
        prefix=".advantage-write-probe-", dir=work_tmpdir
    )
    os.close(descriptor)
    work_probe = Path(work_probe_name)
    try:
        work_probe.write_bytes(b"goal9-advantage-runtime-probe\n")
    finally:
        work_probe.unlink(missing_ok=True)

    import torch

    visible_cuda_devices = torch.cuda.device_count()
    _require(
        visible_cuda_devices >= nproc,
        f"nproc={nproc} exceeds visible CUDA devices={visible_cuda_devices}",
    )
    loader = torch.utils.data.DataLoader(
        _ProbeDataset(),
        batch_size=4,
        num_workers=num_workers,
        persistent_workers=False,
        shuffle=False,
    )
    observed = [int(value) for batch in loader for value in batch]
    _require(
        observed == list(range(16)), "multi-worker DataLoader probe was incomplete"
    )

    return {
        "schema": "task9_recap_advantage_runtime_probe_v1",
        "passed": True,
        **summary,
        "actual_socket_path_bytes": len(os.fsencode(socket_path)),
        "dataloader_workers": num_workers,
        "dataloader_samples": len(observed),
        "visible_cuda_devices": visible_cuda_devices,
        "nproc": nproc,
        "large_temporary_files_on_nas": True,
        "ipc_tmp_contains_small_sockets_only": True,
    }


def main() -> int:
    """Run the formal launcher's runtime probe and emit JSON provenance."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--num-workers", required=True, type=int)
    parser.add_argument("--nproc", required=True, type=int)
    args = parser.parse_args()
    _require(args.num_workers > 0, "num-workers must be positive")
    _require(args.nproc > 0, "nproc must be positive")
    print(
        json.dumps(
            probe_runtime(
                args.repo_root,
                args.run_dir,
                num_workers=args.num_workers,
                nproc=args.nproc,
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
