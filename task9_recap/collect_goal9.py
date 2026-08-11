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

"""Run reproducible, evaluation-only Goal-9 rollout collection.

This entrypoint deliberately lives outside the RLinf runner implementation.  Its
only difference from ``evaluations/eval_embodied_agent.py`` is that it seeds the
rollout worker before model construction and action sampling.  Keeping that
behaviour local prevents the RECAP experiment from changing PPO or ordinary
evaluation semantics.
"""

from __future__ import annotations

import json

import hydra
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf

from rlinf.config import validate_cfg
from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import seed_everything
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

mp.set_start_method("spawn", force=True)


class SeededMultiStepRolloutWorker(MultiStepRolloutWorker):
    """Hugging Face rollout worker with an experiment-local sampling seed."""

    def init_worker(self) -> None:
        """Seed Python, NumPy, and PyTorch before constructing the policy."""
        seed = int(self.cfg.rollout.get("seed", 0)) + int(self._rank)
        seed_everything(seed)
        self.log_info(f"Goal-9 RECAP rollout seed: {seed}")
        super().init_worker()


class CollectingEnvWorker(EnvWorker):
    """Environment worker that explicitly flushes episode collectors."""

    def close_collectors(self) -> None:
        """Close every evaluation environment and wait for pending writes."""
        for env in getattr(self, "eval_env_list", []):
            env.close()


@hydra.main(
    version_base="1.1",
    config_path="configs/collect",
    config_name="goal9_sft_rollout",
)
def main(cfg: DictConfig) -> None:
    """Launch frozen-policy rollout and raw episode collection."""
    cfg.runner.task_type = "embodied_eval"
    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)

    rollout_placement = component_placement.get_strategy("rollout")
    rollout_group = SeededMultiStepRolloutWorker.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=rollout_placement,
    )

    env_placement = component_placement.get_strategy("env")
    env_group = CollectingEnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=env_placement,
    )

    runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout_group, env=env_group)
    try:
        runner.init_workers()
        runner.run()
    finally:
        env_group.close_collectors().wait()


if __name__ == "__main__":
    main()
