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
"""Fresh-process strict loader for Goal-9 ValueNet smoke full weights."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from task9_recap.tools.generate_value_predictions import (
    PredictionGenerationError,
    normalize_and_validate_state_dict,
)
from task9_recap.tools.preflight_value_goal9 import default_spec as formal_spec
from task9_recap.tools.value_overfit_smoke_goal9 import (
    SmokeGateError,
    default_paths,
    validate_checkpoint,
)


def strict_load_full_weights(checkpoint: Path) -> dict[str, Any]:
    """Build the exact ValueNet on CPU and strictly load smoke full weights."""
    try:
        checkpoint = checkpoint.resolve(strict=True)
    except OSError as exc:
        raise SmokeGateError(f"smoke checkpoint does not exist: {checkpoint}") from exc
    allowed_root = default_paths()["runs_root"].resolve()
    if allowed_root not in checkpoint.parents:
        raise SmokeGateError(f"smoke checkpoint must be below {allowed_root}")
    checkpoint_summary = validate_checkpoint(checkpoint)

    import torch
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.value_model import get_model

    assets = formal_spec()
    model_config = OmegaConf.create(
        {
            "model_path": None,
            "critic_expert_variant": "gemma_1m",
            "num_bins": 201,
            "v_min": -1.0,
            "v_max": 0.0,
            "value_dropout": 0.0,
            "precision": "bf16",
            "siglip_path": str(assets.siglip_dir),
            "gemma3_path": str(assets.gemma_dir),
            "freeze_vision_encoder": True,
            "freeze_vlm": False,
            "stop_gradient_to_vlm": False,
            "action_dim": 7,
            "action_horizon": 5,
            "max_token_len": 200,
        }
    )
    try:
        model = get_model(model_config)
    except Exception as exc:  # The upstream model loader has no common error type.
        raise SmokeGateError(f"cannot construct fresh ValueNet: {exc}") from exc

    weight_path = Path(checkpoint_summary["full_weights"])
    try:
        checkpoint_state = torch.load(
            weight_path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:  # torch.load exposes several format-specific errors.
        raise SmokeGateError(
            f"cannot safely load smoke full weights {weight_path}: {exc}"
        ) from exc
    if not isinstance(checkpoint_state, Mapping):
        raise SmokeGateError("smoke full_weights.pt payload is not a state dict")

    try:
        normalized_state, strict_summary = normalize_and_validate_state_dict(
            checkpoint_state,
            model.state_dict(),
        )
    except PredictionGenerationError as exc:
        raise SmokeGateError(f"smoke full-weights identity mismatch: {exc}") from exc
    try:
        incompatible = model.load_state_dict(normalized_state, strict=True)
    except RuntimeError as exc:
        raise SmokeGateError(f"strict=True ValueNet load failed: {exc}") from exc
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise SmokeGateError("strict=True ValueNet load returned incompatible keys")

    result = {
        "schema": "task9_recap_goal9_value_smoke_strict_load_v1",
        "overall_valid": True,
        "checkpoint": str(checkpoint),
        "full_weights": str(weight_path),
        "device": "cpu",
        "fresh_model": True,
        "weights_only": True,
        "load_state_dict_strict": True,
        **strict_summary,
    }
    del checkpoint_state, normalized_state, incompatible, model
    gc.collect()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = strict_load_full_weights(args.checkpoint)
    except SmokeGateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
