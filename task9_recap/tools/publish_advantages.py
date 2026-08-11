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
"""Transactionally publish validated Goal-9 advantage staging sidecars."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from task9_recap.tools.preflight_advantages import sha256_file

SPLITS = ("value_train", "value_val", "holdout")
ALIASES = {
    "value": "value_current",
    "next_value": "value_next",
    "advantage_raw": "advantage_continuous",
}
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


class AdvantagePublishError(RuntimeError):
    """Raised when staging outputs cannot be safely committed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AdvantagePublishError(message)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdvantagePublishError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def publish_advantages(
    dataset_root: Path,
    *,
    stage_tag: str,
    final_tag: str,
    run_id: str,
    preflight_report_path: Path,
    stage_validation_path: Path,
    expected_lookahead_steps: int = 50,
    expected_positive_quantile: float = 0.3,
) -> Path:
    """Publish canonical sidecars and a commit-marker manifest with rollback."""
    for value, label in (
        (stage_tag, "stage tag"),
        (final_tag, "final tag"),
        (run_id, "run id"),
    ):
        _require(bool(SAFE_NAME.fullmatch(value)), f"unsafe {label}: {value!r}")
    _require(stage_tag != final_tag, "stage and final tags must differ")

    root = dataset_root.expanduser().resolve(strict=True)
    preflight = _load_json(preflight_report_path)
    validation = _load_json(stage_validation_path)
    _require(
        preflight.get("schema") == "task9_recap_advantage_preflight_v1"
        and preflight.get("overall_valid") is True,
        "invalid preflight report",
    )
    _require(
        validation.get("schema") == "task9_recap_advantages_validation_v1"
        and validation.get("overall_valid") is True,
        "staging validation did not pass",
    )
    _require(preflight.get("stage_tag") == stage_tag, "preflight stage tag mismatch")
    _require(preflight.get("final_tag") == final_tag, "preflight final tag mismatch")
    _require(validation.get("advantage_tag") == stage_tag, "validation tag mismatch")
    _require(
        Path(str(preflight.get("dataset_root"))).resolve() == root
        and Path(str(validation.get("dataset_root"))).resolve() == root,
        "dataset root mismatch in provenance",
    )
    _require(
        validation.get("preflight_report_sha256") == sha256_file(preflight_report_path),
        "staging validation used a different preflight report",
    )
    protocol = validation.get("protocol")
    _require(isinstance(protocol, dict), "staging validation protocol is missing")
    _require(
        protocol.get("lookahead_steps") == expected_lookahead_steps
        and protocol.get("positive_quantile") == expected_positive_quantile
        and protocol.get("threshold_scope") == "global_across_all_goal9_splits"
        and protocol.get("dataset_type") == "rollout",
        "staging validation protocol is not the frozen Goal-9 protocol",
    )

    threshold = validation.get("threshold")
    _require(isinstance(threshold, (int, float)), "validation threshold is invalid")
    manifest_path = root / f"advantages_{final_tag}_manifest.json"
    _require(
        not manifest_path.exists() and not manifest_path.is_symlink(),
        f"refusing to overwrite manifest: {manifest_path}",
    )

    temporary_paths: list[Path] = []
    promoted_paths: list[Path] = []
    stage_sidecars: list[Path] = []
    sidecar_temps: dict[str, Path] = {}
    sidecar_finals: dict[str, Path] = {}
    mixture_temps: dict[str, Path] = {}
    mixture_finals: dict[str, Path] = {}
    output_entries: dict[str, dict[str, Any]] = {}

    try:
        for split in SPLITS:
            meta_dir = root / split / "meta"
            stage_sidecar = meta_dir / f"advantages_{stage_tag}.parquet"
            final_sidecar = meta_dir / f"advantages_{final_tag}.parquet"
            _require(
                stage_sidecar.is_file(), f"missing staging sidecar: {stage_sidecar}"
            )
            _require(
                not final_sidecar.exists() and not final_sidecar.is_symlink(),
                f"refusing to overwrite final sidecar: {final_sidecar}",
            )
            expected_digest = validation["splits"][split]["sidecar_sha256"]
            _require(
                sha256_file(stage_sidecar) == expected_digest,
                f"staging sidecar changed after validation: {split}",
            )

            frame = pq.read_table(stage_sidecar).to_pandas()
            for alias, source in ALIASES.items():
                _require(source in frame, f"{split} staging sidecar missing {source}")
                frame[alias] = frame[source]
            frame["threshold"] = float(threshold)

            sidecar_temp = (
                meta_dir / f".advantages_{final_tag}.{run_id}.partial.parquet"
            )
            _require(
                not sidecar_temp.exists() and not sidecar_temp.is_symlink(),
                f"temporary path collision: {sidecar_temp}",
            )
            pq.write_table(
                pa.Table.from_pandas(frame, preserve_index=False),
                sidecar_temp,
                compression="zstd",
            )
            temporary_paths.append(sidecar_temp)
            sidecar_temps[split] = sidecar_temp
            sidecar_finals[split] = final_sidecar
            stage_sidecars.append(stage_sidecar)

            mixture_path = root / split / "mixture_config.yaml"
            try:
                mixture = yaml.safe_load(mixture_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                raise AdvantagePublishError(
                    f"cannot read staging mixture config {mixture_path}: {exc}"
                ) from exc
            _require(
                isinstance(mixture, dict), f"invalid mixture config: {mixture_path}"
            )
            tags = mixture.get("tags")
            _require(isinstance(tags, dict), f"mixture tags missing: {mixture_path}")
            stage_stats = tags.get(stage_tag)
            _require(
                isinstance(stage_stats, dict),
                f"staging threshold metadata missing: {mixture_path}",
            )
            mixture["tags"] = {final_tag: stage_stats}
            mixture_temp = root / split / f".mixture_config.{run_id}.partial.yaml"
            _require(
                not mixture_temp.exists() and not mixture_temp.is_symlink(),
                f"temporary path collision: {mixture_temp}",
            )
            mixture_temp.write_text(
                yaml.safe_dump(mixture, sort_keys=True),
                encoding="utf-8",
            )
            temporary_paths.append(mixture_temp)
            mixture_temps[split] = mixture_temp
            mixture_finals[split] = mixture_path

        for split in SPLITS:
            output_entries[split] = {
                "rows": validation["splits"][split]["rows"],
                "positive_count": validation["splits"][split]["positive_count"],
                "positive_rate": validation["splits"][split]["positive_rate"],
                "sidecar": str(sidecar_finals[split]),
                "sidecar_sha256": sha256_file(sidecar_temps[split]),
                "mixture_config": str(mixture_finals[split]),
                "mixture_config_sha256": sha256_file(mixture_temps[split]),
            }

        manifest = {
            "schema": "task9_recap_advantages_manifest_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_root": str(root),
            "tag": final_tag,
            "run_id": run_id,
            "protocol": validation["protocol"],
            "threshold": threshold,
            "totals": validation["totals"],
            "outputs": output_entries,
            "preflight_report": str(preflight_report_path.resolve()),
            "preflight_report_sha256": sha256_file(preflight_report_path),
            "stage_validation": str(stage_validation_path.resolve()),
            "stage_validation_sha256": sha256_file(stage_validation_path),
            "value_checkpoint": preflight["value_checkpoint"],
            "assets": preflight["assets"],
            "source_files": preflight["source_files"],
        }
        manifest_temp = root / f".advantages_{final_tag}_manifest.{run_id}.partial.json"
        _require(
            not manifest_temp.exists() and not manifest_temp.is_symlink(),
            f"temporary path collision: {manifest_temp}",
        )
        _write_json(manifest_temp, manifest)
        temporary_paths.append(manifest_temp)

        # The manifest is the commit marker and is therefore promoted last.
        for split in SPLITS:
            os.replace(sidecar_temps[split], sidecar_finals[split])
            promoted_paths.append(sidecar_finals[split])
        for split in SPLITS:
            os.replace(mixture_temps[split], mixture_finals[split])
            promoted_paths.append(mixture_finals[split])
        os.replace(manifest_temp, manifest_path)
        promoted_paths.append(manifest_path)
    except Exception:
        for path in reversed(promoted_paths):
            path.unlink(missing_ok=True)
        for path in temporary_paths:
            path.unlink(missing_ok=True)
        raise

    # Staging files are no longer needed after the commit marker exists.
    for path in stage_sidecars:
        path.unlink(missing_ok=True)
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--stage-tag", required=True)
    parser.add_argument("--final-tag", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--preflight-report", required=True, type=Path)
    parser.add_argument("--stage-validation", required=True, type=Path)
    return parser


def main() -> int:
    """Publish formal sidecars."""
    args = build_parser().parse_args()
    try:
        manifest = publish_advantages(
            args.dataset_root,
            stage_tag=args.stage_tag,
            final_tag=args.final_tag,
            run_id=args.run_id,
            preflight_report_path=args.preflight_report,
            stage_validation_path=args.stage_validation,
        )
    except AdvantagePublishError as exc:
        raise SystemExit(f"advantage publish failed: {exc}") from exc
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
