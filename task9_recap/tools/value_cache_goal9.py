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
"""Fixed NAS-cache and short IPC-temp contract for Goal-9 ValueNet."""

from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
from pathlib import Path
from typing import Any

CACHE_ENV_VAR = "TASK9_RECAP_VALUE_CACHE_DIR"
IPC_TMP_ENV_VAR = "TASK9_RECAP_VALUE_IPC_TMPDIR"
WORKER_CACHE_ENV_VARS = ("HF_HOME", "HF_DATASETS_CACHE", "TMPDIR")
IPC_TMPDIR = Path("/tmp/t9v")
UNIX_SOCKET_PATH_MAX_BYTES = 107
IPC_SOCKET_PROBE_SUFFIX = "pymp-12345678/listener-1234567890abcdef"


class CacheContractError(RuntimeError):
    """Raised when ValueNet cache or IPC variables violate the fixed contract."""


def expected_value_cache_paths(repo_root: Path) -> dict[str, Path]:
    """Return the fixed task9 cache paths without creating them."""
    cache_root = (repo_root / "task9_recap/cache").resolve()
    return {
        CACHE_ENV_VAR: cache_root,
        IPC_TMP_ENV_VAR: IPC_TMPDIR,
        "HF_HOME": cache_root / "huggingface",
        "HF_DATASETS_CACHE": cache_root / "huggingface/datasets",
        "TMPDIR": IPC_TMPDIR,
    }


def validate_cache_environment(repo_root: Path) -> dict[str, Any]:
    """Validate launcher cache variables read-only against the fixed paths."""
    expected = expected_value_cache_paths(repo_root)
    task_root = (repo_root / "task9_recap").resolve()
    cache_root = expected[CACHE_ENV_VAR]
    if task_root not in cache_root.parents:
        raise CacheContractError(f"fixed ValueNet cache escapes task9: {cache_root}")

    socket_probe_path = expected["TMPDIR"] / IPC_SOCKET_PROBE_SUFFIX
    socket_probe_bytes = len(os.fsencode(socket_probe_path))
    if socket_probe_bytes > UNIX_SOCKET_PATH_MAX_BYTES:
        raise CacheContractError(
            "fixed ValueNet IPC path exceeds the AF_UNIX byte limit: "
            f"{socket_probe_bytes} > {UNIX_SOCKET_PATH_MAX_BYTES}"
        )

    resolved: dict[str, str] = {}
    for name, expected_path in expected.items():
        configured = os.environ.get(name)
        if configured is None:
            raise CacheContractError(f"required cache variable is unset: {name}")
        configured_path = Path(configured)
        if not configured_path.is_absolute():
            raise CacheContractError(f"{name} must be an absolute path")
        actual_path = configured_path.resolve()
        if actual_path != expected_path:
            raise CacheContractError(
                f"{name} must resolve to {expected_path}, got {actual_path}"
            )
        resolved[name] = str(actual_path)

    return {
        "root": resolved[CACHE_ENV_VAR],
        "ipc_tmpdir": resolved[IPC_TMP_ENV_VAR],
        "ipc_socket_probe_bytes": socket_probe_bytes,
        "ipc_socket_path_limit_bytes": UNIX_SOCKET_PATH_MAX_BYTES,
        "worker_env": {name: resolved[name] for name in WORKER_CACHE_ENV_VARS},
        "task_local": True,
        "read_only_validation": True,
    }


def probe_ipc_tmpdir(repo_root: Path) -> dict[str, Any]:
    """Bind and remove a tiny AF_UNIX socket under the fixed short TMPDIR."""
    summary = validate_cache_environment(repo_root)
    tmpdir = Path(summary["ipc_tmpdir"])
    if not tmpdir.is_dir():
        raise CacheContractError(f"IPC TMPDIR does not exist: {tmpdir}")

    probe_dir = Path(tempfile.mkdtemp(prefix="pymp-", dir=tmpdir))
    socket_path = probe_dir / f"listener-{os.getpid():x}"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(socket_path))
    finally:
        listener.close()
        socket_path.unlink(missing_ok=True)
        probe_dir.rmdir()
    return {
        "passed": True,
        "tmpdir": str(tmpdir),
        "socket_path_bytes": len(os.fsencode(socket_path)),
        "socket_path_limit_bytes": UNIX_SOCKET_PATH_MAX_BYTES,
    }


def main() -> int:
    """Run the post-mkdir IPC probe used by the launchers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--probe-ipc", action="store_true", required=True)
    args = parser.parse_args()
    print(json.dumps(probe_ipc_tmpdir(args.repo_root.resolve()), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
