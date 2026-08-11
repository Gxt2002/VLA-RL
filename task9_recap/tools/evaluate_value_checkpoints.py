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
"""CLI for strict, value_val-only Goal-9 ValueNet checkpoint selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

try:
    from task9_recap.tools.value_checkpoint_evaluator import (
        REPORT_SCHEMA,
        EvaluationContext,
        EvaluationSpec,
        ValueEvaluationError,
        build_evaluation_context,
        build_evaluation_report,
        build_prediction_contract_template,
        default_evaluation_spec,
    )
except ModuleNotFoundError:
    from value_checkpoint_evaluator import (
        REPORT_SCHEMA,
        EvaluationContext,
        EvaluationSpec,
        ValueEvaluationError,
        build_evaluation_context,
        build_evaluation_report,
        build_prediction_contract_template,
        default_evaluation_spec,
    )

SAFE_REPORT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, data: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def publish_evaluation_report(
    report: dict[str, Any],
    *,
    spec: EvaluationSpec,
    report_id: str,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Publish one immutable report directory by a same-parent atomic rename."""
    if SAFE_REPORT_ID.fullmatch(report_id) is None:
        raise ValueEvaluationError(f"unsafe report id: {report_id!r}")
    if report.get("schema") != REPORT_SCHEMA:
        raise ValueEvaluationError("refusing to publish an unknown report schema")
    reports_root = spec.reports_root.resolve()
    reports_root.mkdir(parents=True, exist_ok=True)
    if reports_root.is_symlink():
        raise ValueEvaluationError("reports root must not be a symlink")
    destination = reports_root / report_id
    if destination.exists() or destination.is_symlink():
        raise ValueEvaluationError(f"refusing to overwrite report: {destination}")

    published_report = dict(report)
    evaluator_file = Path(__file__).resolve()
    protocol_file = Path(__file__).with_name("value_checkpoint_evaluator.py").resolve()
    adapter_file = Path(__file__).with_name("generate_value_predictions.py").resolve()
    published_report["publication"] = {
        "report_id": report_id,
        "created_at_utc": created_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "report_path": str((destination / "report.json").resolve()),
        "code_identity": {
            "cli_sha256": _sha256(evaluator_file),
            "adapter_sha256": _sha256(adapter_file),
            "protocol_sha256": _sha256(protocol_file),
        },
    }
    encoded = (
        json.dumps(
            published_report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    report_sha256 = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    staging = Path(tempfile.mkdtemp(prefix=f".{report_id}.staging-", dir=reports_root))
    try:
        _write_new(staging / "report.json", encoded)
        _write_new(staging / "report.sha256", f"{report_sha256}  report.json\n")
        _write_new(staging / "STATUS", "completed\n")
        staging.rename(destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return {
        "report_dir": str(destination),
        "report_path": str(destination / "report.json"),
        "report_sha256": report_sha256,
        "all_gates_passed": bool(report.get("all_gates_passed")),
        "selected_checkpoint": report.get("final_selection", {}).get("checkpoint"),
    }


def run_contract(checkpoint: Path, *, context: EvaluationContext) -> dict[str, Any]:
    """Return the exact manifest template required from an inference adapter."""
    return build_prediction_contract_template(checkpoint, context=context)


def run_evaluation(
    prediction_dirs: Sequence[Path],
    *,
    report_id: str,
    context: EvaluationContext,
) -> dict[str, Any]:
    """Evaluate prediction sidecars and atomically publish the selection report."""
    report = build_evaluation_report(prediction_dirs, context=context)
    return publish_evaluation_report(
        report,
        spec=context.spec,
        report_id=report_id,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the intentionally narrow CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    contract = subparsers.add_parser(
        "contract",
        help="print a non-runnable strict prediction-manifest template",
    )
    contract.add_argument("--checkpoint", required=True, type=Path)
    evaluate = subparsers.add_parser(
        "evaluate",
        help="evaluate completed value_val prediction bundles",
    )
    evaluate.add_argument(
        "--prediction-dir",
        action="append",
        required=True,
        type=Path,
    )
    evaluate.add_argument("--report-id", required=True)
    return parser


def main() -> int:
    """Run a read-only contract command or publish one final report."""
    args = build_parser().parse_args()
    try:
        context = build_evaluation_context(default_evaluation_spec())
        if args.command == "contract":
            output = run_contract(args.checkpoint, context=context)
        else:
            output = run_evaluation(
                args.prediction_dir,
                report_id=args.report_id,
                context=context,
            )
    except (OSError, ValueError, ValueEvaluationError) as exc:
        raise SystemExit(f"value checkpoint evaluation failed: {exc}") from exc
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
