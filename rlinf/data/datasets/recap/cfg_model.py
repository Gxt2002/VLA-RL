# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CFG-model dataset and dataloader helpers for ReCap training."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Iterator

import torch

from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import (
    Observation as CFGObservation,
)

from .common import BaseDataLoaderImpl, ReCapMixtureDataset

logger = logging.getLogger(__name__)


class CompleteActionChunkDataset:
    """Keep only anchors whose full action chunk stays inside one episode.

    The wrapper keeps an explicit mapping from its local indices to the source
    dataset indices. It should therefore wrap ``AdvantagePreservingDataset``
    rather than one of its inputs: advantage labels are restored using the
    original LeRobot row index before this wrapper filters any anchors.

    Args:
        dataset: Dataset indexed in the same row space as
            ``episode_data_index``.
        episode_data_index: Mapping containing per-episode ``from`` and ``to``
            arrays. Each interval is interpreted as ``[from, to)``.
        action_horizon: Number of consecutive actions required by one sample.
    """

    def __init__(
        self,
        dataset: Any,
        episode_data_index: Any,
        action_horizon: int,
    ):
        if action_horizon <= 0:
            raise ValueError(f"action_horizon must be positive, got {action_horizon}")

        try:
            episode_starts = episode_data_index["from"]
            episode_stops = episode_data_index["to"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "episode_data_index must contain 'from' and 'to' arrays"
            ) from exc

        if len(episode_starts) != len(episode_stops):
            raise ValueError(
                "episode_data_index 'from' and 'to' arrays must have equal length"
            )

        dataset_length = len(dataset)
        source_indices = []
        previous_stop = 0
        for episode_index, (raw_start, raw_stop) in enumerate(
            zip(episode_starts, episode_stops, strict=True)
        ):
            start = int(raw_start)
            stop = int(raw_stop)

            # LeRobot uses negative sentinels for episodes omitted by an
            # ``episodes=...`` selection (see FSDPCfgWorker's index fix-up).
            if start < 0 and stop < 0:
                continue
            if start < 0 or stop < 0:
                raise ValueError(
                    "episode_data_index contains a partially invalid interval "
                    f"for episode {episode_index}: [{start}, {stop})"
                )
            if start > stop:
                raise ValueError(
                    f"episode {episode_index} has invalid interval [{start}, {stop})"
                )
            if start < previous_stop:
                raise ValueError(
                    "episode_data_index intervals must be sorted and non-overlapping"
                )
            if stop > dataset_length:
                raise ValueError(
                    f"episode {episode_index} ends at {stop}, but dataset length is "
                    f"{dataset_length}"
                )

            # range's exclusive upper bound encodes anchor + horizon <= stop.
            source_indices.extend(range(start, stop - action_horizon + 1))
            previous_stop = stop

        self._dataset = dataset
        self._source_indices = tuple(source_indices)

    @property
    def source_indices(self) -> tuple[int, ...]:
        """Return local-to-source index mapping used by this wrapper."""
        return self._source_indices

    def __len__(self) -> int:
        return len(self._source_indices)

    def __getitem__(self, idx: int) -> Any:
        return self._dataset[self._source_indices[idx]]


def maybe_filter_incomplete_action_chunks(
    dataset: Any,
    episode_data_index: Any,
    action_horizon: int,
    *,
    enabled: bool = False,
) -> Any:
    """Optionally remove anchors with episode-tail-padded action chunks.

    Args:
        dataset: Dataset to return or wrap.
        episode_data_index: Per-episode ``[from, to)`` boundaries.
        action_horizon: Number of actions required by a complete chunk.
        enabled: Whether to apply filtering. Defaults to ``False`` so existing
            CFG datasets remain unchanged unless explicitly opted in.

    Returns:
        The original dataset when disabled, otherwise a filtered wrapper.
    """
    if not enabled:
        return dataset
    return CompleteActionChunkDataset(
        dataset=dataset,
        episode_data_index=episode_data_index,
        action_horizon=action_horizon,
    )


class AdvantagePreservingDataset:
    """Wrapper to preserve advantage through the OpenPI transform pipeline."""

    def __init__(
        self,
        base_dataset: Any,
        transformed_dataset: Any,
        advantages_lookup: dict[tuple[int, int], bool] | None = None,
    ):
        self._transformed_dataset = transformed_dataset
        self._advantage_by_index = self._build_advantage_index(
            base_dataset, advantages_lookup
        )
        self._base_dataset = base_dataset if self._advantage_by_index is None else None

    @staticmethod
    def _get_hf_dataset(dataset: Any) -> Any:
        current = dataset
        while current is not None:
            if hasattr(current, "hf_dataset"):
                return current.hf_dataset
            if hasattr(current, "_dataset"):
                current = current._dataset
            else:
                return None
        return None

    def _build_advantage_index(
        self,
        base_dataset: Any,
        advantages_lookup: dict[tuple[int, int], bool] | None,
    ) -> dict[int, bool] | None:
        hf_dataset = self._get_hf_dataset(base_dataset)
        if hf_dataset is None:
            logger.warning(
                "Cannot access underlying HF dataset, "
                "falling back to per-sample advantage loading (slower)."
            )
            return None

        if advantages_lookup is not None:
            ep_indices = hf_dataset["episode_index"]
            frame_indices = hf_dataset["frame_index"]
            advantage_by_index = {}
            missing_keys = []
            for i in range(len(hf_dataset)):
                key = (int(ep_indices[i]), int(frame_indices[i]))
                if key in advantages_lookup:
                    advantage_by_index[i] = advantages_lookup[key]
                else:
                    missing_keys.append(key)
            if missing_keys:
                raise ValueError(
                    f"[AdvantagePreservingDataset] {len(missing_keys)} samples not found "
                    f"in advantages lookup (first 5: {missing_keys[:5]}). "
                    f"The advantages parquet does not match this dataset. "
                    f"Re-run compute_advantages.py."
                )
            return advantage_by_index

        if "advantage" in hf_dataset.column_names:
            advantages = hf_dataset["advantage"]
            return {i: bool(v) for i, v in enumerate(advantages)}

        raise ValueError(
            "[AdvantagePreservingDataset] No advantage data found: "
            "advantages_lookup is None, and 'advantage' column not in dataset. "
            "Run compute_advantages.py first."
        )

    def __len__(self) -> int:
        return len(self._transformed_dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self._transformed_dataset[idx]

        if self._advantage_by_index is not None:
            if idx not in self._advantage_by_index:
                raise KeyError(
                    f"[AdvantagePreservingDataset] Index {idx} not found in advantage index. "
                    f"Dataset size: {len(self._transformed_dataset)}, "
                    f"advantage index size: {len(self._advantage_by_index)}."
                )
            sample["advantage"] = self._advantage_by_index[idx]
        else:
            base_sample = self._base_dataset[idx]
            if "advantage" not in base_sample:
                raise KeyError(
                    f"[AdvantagePreservingDataset] 'advantage' key not found in base_sample "
                    f"at index {idx}. Run compute_advantages.py first."
                )
            advantage = base_sample["advantage"]
            if isinstance(advantage, torch.Tensor):
                advantage = bool(advantage.item())
            sample["advantage"] = advantage

        return sample


class CFGDataLoaderImpl(BaseDataLoaderImpl):
    """DataLoader wrapper that yields CFG training tuples."""

    def __iter__(self) -> Iterator[tuple[Any, Any, torch.Tensor]]:
        for batch in self._data_loader:
            observation = CFGObservation.from_dict(batch)
            actions = batch["actions"]

            advantage = batch["advantage"]
            if not isinstance(advantage, torch.Tensor):
                advantage = torch.tensor(advantage, dtype=torch.bool)

            yield observation, actions, advantage


@dataclasses.dataclass(frozen=True)
class TokenizePromptWithGuidance:
    """Tokenize both original prompt and guidance prompts for CFG models."""

    tokenizer: Any
    discrete_state_input: bool = False

    def __call__(self, data: dict) -> dict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        tokens, token_masks = self.tokenizer.tokenize(prompt, state)

        positive_prompt = f"{prompt}\nAdvantage: positive"
        negative_prompt = f"{prompt}\nAdvantage: negative"

        positive_tokens, positive_masks = self.tokenizer.tokenize(
            positive_prompt, state
        )
        negative_tokens, negative_masks = self.tokenizer.tokenize(
            negative_prompt, state
        )

        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_masks,
            "tokenized_positive_guidance_prompt": positive_tokens,
            "tokenized_positive_guidance_prompt_mask": positive_masks,
            "tokenized_negative_guidance_prompt": negative_tokens,
            "tokenized_negative_guidance_prompt_mask": negative_masks,
        }


class CfgMixtureDataset(ReCapMixtureDataset):
    """Mixture of multiple datasets with weighted sampling for CFG-RL training."""

    mixture_name = "CfgMixtureDataset"
