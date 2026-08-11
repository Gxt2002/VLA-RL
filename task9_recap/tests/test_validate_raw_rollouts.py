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

import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from task9_recap.tools.validate_raw_rollouts import (
    validate_episode,
    validate_rollouts,
    write_reports,
)

try:
    import torch
except ImportError:  # pragma: no cover - RLinf environments include torch.
    torch = None


def _observation(marker: int) -> dict:
    return {
        "main_images": np.full((4, 4, 3), marker, dtype=np.uint8),
        "wrist_images": np.full((4, 4, 3), marker + 1, dtype=np.uint8),
        "states": np.full((8,), marker, dtype=np.float32),
        "task_descriptions": "put the wine bottle on the rack",
    }


def _episode(
    success_at_end: list[bool],
    *,
    marker: int = 1,
    action_dim: int = 7,
    episode_id: int = 0,
) -> dict:
    num_steps = len(success_at_end)
    success_once = []
    seen = False
    for success in success_at_end:
        seen = seen or success
        success_once.append(seen)

    infos = [{}]
    infos.extend(
        {
            "episode": {
                "success_at_end": np.array(success, dtype=bool),
                "success_once": np.array(once, dtype=bool),
            }
        }
        for success, once in zip(success_at_end, success_once)
    )
    return {
        "rank": 0,
        "env_idx": 0,
        "episode_id": episode_id,
        "step": num_steps,
        "success": any(success_at_end),
        "observations": [_observation(marker) for _ in range(num_steps + 1)],
        "actions": [
            np.zeros((action_dim,), dtype=np.float32) for _ in range(num_steps)
        ],
        "rewards": [np.array(0.0, dtype=np.float32) for _ in range(num_steps + 1)],
        "terminated": [False for _ in range(num_steps + 1)],
        "truncated": [False for _ in range(num_steps)] + [True],
        "infos": infos,
    }


def _dump(path: Path, episode: dict) -> None:
    with path.open("wb") as file:
        pickle.dump(episode, file)


class ValidateEpisodeTest(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch is unavailable")
    def test_accepts_collect_episode_torch_tensor_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            episode = _episode([False] * 2 + [True] * 25)
            for observation in episode["observations"]:
                for key in ("main_images", "wrist_images", "states"):
                    observation[key] = torch.from_numpy(observation[key])
            episode["actions"] = [torch.from_numpy(item) for item in episode["actions"]]
            episode["rewards"] = [torch.as_tensor(item) for item in episode["rewards"]]
            episode["terminated"] = [
                torch.tensor(item) for item in episode["terminated"]
            ]
            episode["truncated"] = [torch.tensor(item) for item in episode["truncated"]]
            for info in episode["infos"][1:]:
                info["episode"] = {
                    key: torch.as_tensor(value)
                    for key, value in info["episode"].items()
                }
            _dump(path, episode)

            result = validate_episode(path, expected_steps=27)

        self.assertTrue(result.valid, result.errors)
        self.assertTrue(result.stable_success)
        self.assertEqual(result.stable_success_step, 27)

    def test_recomputes_final_stable_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            _dump(path, _episode([False] * 10 + [True] * 30))

            result = validate_episode(path, expected_steps=40, stable_steps=25)

        self.assertTrue(result.valid, result.errors)
        self.assertTrue(result.success_once)
        self.assertEqual(result.first_success_step, 11)
        self.assertTrue(result.final_success)
        self.assertTrue(result.stable_success)
        self.assertEqual(result.trailing_success_steps, 30)
        # The final successful run starts at step 11; 25-step stability is
        # first attained at low-level step 35.
        self.assertEqual(result.stable_success_step, 35)
        self.assertFalse(result.lost_after_success)
        self.assertEqual(result.restricted_completion_steps, 35)

    def test_success_once_does_not_imply_final_or_stable_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            _dump(path, _episode([False] * 4 + [True] * 30 + [False] * 6))

            result = validate_episode(path, expected_steps=40)

        self.assertTrue(result.valid, result.errors)
        self.assertTrue(result.success_once)
        self.assertEqual(result.first_success_step, 5)
        self.assertFalse(result.final_success)
        self.assertFalse(result.stable_success)
        self.assertIsNone(result.stable_success_step)
        self.assertTrue(result.lost_after_success)
        self.assertEqual(result.restricted_completion_steps, 40)

    def test_rejects_bad_action_dim_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            episode = _episode([False] * 3, action_dim=6)
            episode["actions"][1][0] = np.nan
            episode["observations"][2]["states"][0] = np.inf
            _dump(path, episode)

            result = validate_episode(path)

        self.assertFalse(result.valid)
        errors = "\n".join(result.errors)
        self.assertIn("expected action_dim=7, found 6", errors)
        self.assertIn("NaN/Inf", errors)

    def test_rejects_misaligned_lengths_and_missing_success_signal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            episode = _episode([False] * 3)
            episode["observations"].pop()
            del episode["infos"][2]["episode"]["success_at_end"]
            _dump(path, episode)

            result = validate_episode(path)

        self.assertFalse(result.valid)
        errors = "\n".join(result.errors)
        self.assertIn("observations length must be actions + 1", errors)
        self.assertIn("missing scalar infos", errors)

    def test_rejects_unfinished_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.pkl"
            episode = _episode([False] * 3)
            episode["truncated"][-1] = False
            _dump(path, episode)

            result = validate_episode(path)

        self.assertFalse(result.valid)
        self.assertIn(
            "final transition is neither terminated nor truncated", result.errors
        )


class ValidateCollectionTest(unittest.TestCase):
    def test_collection_expectations_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for episode_id, marker in enumerate((1, 1, 2, 2)):
                _dump(
                    root / f"episode_{episode_id}.pkl",
                    _episode(
                        [False] * 5 + [True] * 25,
                        marker=marker,
                        episode_id=episode_id,
                    ),
                )

            summary = validate_rollouts(
                [root],
                expected_episodes=4,
                expected_state_repeats=2,
                expected_unique_states=2,
                expected_steps=30,
            )
            json_path = root / "reports" / "summary.json"
            csv_path = root / "reports" / "episodes.csv"
            write_reports(summary, json_path=json_path, csv_path=csv_path)

            with json_path.open(encoding="utf-8") as file:
                json_report = json.load(file)
            with csv_path.open(encoding="utf-8", newline="") as file:
                csv_rows = list(csv.DictReader(file))
            self.assertFalse(json_path.with_suffix(".json.tmp").exists())
            self.assertFalse(csv_path.with_suffix(".csv.tmp").exists())

        self.assertTrue(summary["overall_valid"], summary["global_errors"])
        self.assertEqual(summary["episode_count"], 4)
        self.assertEqual(summary["aggregate"]["stable_success_rate"], 1.0)
        self.assertEqual(summary["aggregate"]["lost_after_success_count"], 0)
        self.assertEqual(summary["aggregate"]["lost_after_success_rate"], 0.0)
        self.assertEqual(summary["aggregate"]["mean_restricted_completion_steps"], 30.0)
        self.assertEqual(sorted(summary["state_counts"].values()), [2, 2])
        self.assertTrue(json_report["overall_valid"])
        self.assertEqual(len(csv_rows), 4)

    def test_expected_counts_fail_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _dump(root / "episode.pkl", _episode([False] * 3))

            summary = validate_rollouts(
                [root],
                expected_episodes=2,
                expected_state_repeats=2,
            )

        self.assertFalse(summary["overall_valid"])
        errors = "\n".join(summary["global_errors"])
        self.assertIn("expected 2 episode file(s), found 1", errors)
        self.assertIn("expected every state to repeat 2 time(s)", errors)

    def test_corrupt_pickle_is_reported_without_aborting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.pkl"
            path.write_bytes(b"not a pickle")

            summary = validate_rollouts([path])

        self.assertFalse(summary["overall_valid"])
        self.assertEqual(summary["invalid_episode_count"], 1)
        self.assertIn("failed to load pickle", summary["episodes"][0]["errors"][0])


if __name__ == "__main__":
    unittest.main()
