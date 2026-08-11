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

import unittest

from rlinf.data.datasets.recap.cfg_model import (
    AdvantagePreservingDataset,
    CompleteActionChunkDataset,
    maybe_filter_incomplete_action_chunks,
)


class _IndexDataset:
    def __init__(self, length: int):
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, int]:
        return {"source_index": index}


class _FakeHfDataset:
    column_names = ["episode_index", "frame_index"]

    def __init__(self, episode_indices: list[int], frame_indices: list[int]):
        self._columns = {
            "episode_index": episode_indices,
            "frame_index": frame_indices,
        }

    def __len__(self) -> int:
        return len(self._columns["episode_index"])

    def __getitem__(self, key: str) -> list[int]:
        return self._columns[key]


class _LeRobotLikeDataset(_IndexDataset):
    def __init__(self, episode_indices: list[int], frame_indices: list[int]):
        super().__init__(len(episode_indices))
        self.hf_dataset = _FakeHfDataset(episode_indices, frame_indices)


class CompleteActionChunkDatasetTest(unittest.TestCase):
    def test_filter_is_disabled_by_default(self):
        dataset = _IndexDataset(320)

        result = maybe_filter_incomplete_action_chunks(
            dataset,
            episode_data_index={"from": [0], "to": [320]},
            action_horizon=10,
        )

        self.assertIs(result, dataset)
        self.assertEqual(len(result), 320)

    def test_goal9_episode_has_311_complete_horizon_ten_anchors(self):
        dataset = CompleteActionChunkDataset(
            _IndexDataset(320),
            episode_data_index={"from": [0], "to": [320]},
            action_horizon=10,
        )

        self.assertEqual(len(dataset), 311)
        self.assertEqual(dataset.source_indices[0], 0)
        self.assertEqual(dataset.source_indices[-1], 310)
        self.assertEqual(dataset[-1]["source_index"], 310)
        self.assertNotIn(311, dataset.source_indices)

    def test_two_episodes_never_form_cross_boundary_chunks(self):
        dataset = CompleteActionChunkDataset(
            _IndexDataset(11),
            episode_data_index={"from": [0, 5], "to": [5, 11]},
            action_horizon=3,
        )

        self.assertEqual(dataset.source_indices, (0, 1, 2, 5, 6, 7, 8))
        self.assertNotIn(3, dataset.source_indices)
        self.assertNotIn(4, dataset.source_indices)
        self.assertNotIn(9, dataset.source_indices)

    def test_advantage_labels_stay_aligned_to_original_frames(self):
        episode_indices = [0] * 5 + [1] * 5
        frame_indices = list(range(5)) * 2
        base_dataset = _LeRobotLikeDataset(episode_indices, frame_indices)
        transformed_dataset = _IndexDataset(10)
        advantages_lookup = {
            (episode_index, frame_index): episode_index == 1 and frame_index == 0
            for episode_index, frame_index in zip(
                episode_indices, frame_indices, strict=True
            )
        }
        advantage_dataset = AdvantagePreservingDataset(
            base_dataset=base_dataset,
            transformed_dataset=transformed_dataset,
            advantages_lookup=advantages_lookup,
        )

        dataset = CompleteActionChunkDataset(
            advantage_dataset,
            episode_data_index={"from": [0, 5], "to": [5, 10]},
            action_horizon=3,
        )

        # Filtered local index 3 maps to original row 5 (episode 1, frame 0),
        # not original row 3 (episode 0, frame 3).
        self.assertEqual(dataset.source_indices, (0, 1, 2, 5, 6, 7))
        self.assertEqual(dataset[3]["source_index"], 5)
        self.assertTrue(dataset[3]["advantage"])
        self.assertFalse(dataset[2]["advantage"])


if __name__ == "__main__":
    unittest.main()
