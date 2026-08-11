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

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from rlinf.models.embodiment import openpi_cfg

_ASSET_ID = "assets/libero"
_UNSET = object()


class _FakeOpenPi0Config:
    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)


class _FakeModel:
    def __init__(self, config) -> None:
        self.config = config
        self.freeze_vlm = Mock()
        self.load_state_dict = Mock()
        self.setup_wrappers = Mock()
        self.paligemma_with_expert = SimpleNamespace(
            to_bfloat16_for_selected_params=Mock()
        )


class _FakeGroup:
    def __init__(self) -> None:
        self.inputs = []
        self.outputs = []


class _FakeTransform:
    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs


def _module(name: str, **attributes) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _create_checkpoint(root: Path) -> tuple[Path, Path]:
    checkpoint_dir = root / "weights"
    full_weights_path = checkpoint_dir / "model_state_dict" / "full_weights.pt"
    full_weights_path.parent.mkdir(parents=True)
    full_weights_path.write_bytes(b"weight-checkpoint")
    return checkpoint_dir, full_weights_path


def _write_norm_stats(stats_dir: Path, marker: str) -> Path:
    norm_stats_file = stats_dir / _ASSET_ID / "norm_stats.json"
    norm_stats_file.parent.mkdir(parents=True)
    norm_stats_file.write_text(
        f'{{"source": "{marker}"}}\n',
        encoding="utf-8",
    )
    return norm_stats_file


def _config(
    checkpoint_dir: Path,
    norm_stats_path: object = _UNSET,
):
    openpi = {"config_name": "fake_cfg"}
    if norm_stats_path is not _UNSET:
        openpi["norm_stats_path"] = norm_stats_path
    return OmegaConf.create(
        {
            "model_path": str(checkpoint_dir),
            "openpi": openpi,
        }
    )


def _install_fake_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_dir: Path,
) -> SimpleNamespace:
    data_config = SimpleNamespace(
        asset_id=_ASSET_ID,
        use_quantile_norm=True,
        data_transforms=SimpleNamespace(inputs=[], outputs=[]),
        model_transforms=SimpleNamespace(inputs=[], outputs=[]),
    )
    create_data_config = Mock(return_value=data_config)
    train_config = SimpleNamespace(
        model=SimpleNamespace(train_expert_only=False),
        data=SimpleNamespace(create=create_data_config),
        assets_dirs="unused-assets",
    )
    get_openpi_config = Mock(return_value=train_config)
    download_checkpoint = Mock(return_value=str(checkpoint_dir.resolve()))
    norm_stats = {"state": {"mean": [0.0], "std": [1.0]}}
    load_norm_stats = Mock(return_value=norm_stats)
    loaded_state_dict = {"weight": object()}
    torch_load = Mock(return_value=loaded_state_dict)
    model_constructor = Mock(side_effect=_FakeModel)
    safetensors_load_model = Mock()

    download_module = _module(
        "openpi.shared.download",
        maybe_download=download_checkpoint,
    )
    shared_module = _module("openpi.shared", download=download_module)
    shared_module.__path__ = []
    transforms_module = _module(
        "openpi.transforms",
        Group=_FakeGroup,
        InjectDefaultPrompt=_FakeTransform,
        Normalize=_FakeTransform,
        Unnormalize=_FakeTransform,
    )
    checkpoints_module = _module(
        "openpi.training.checkpoints",
        load_norm_stats=load_norm_stats,
    )
    training_module = _module(
        "openpi.training",
        checkpoints=checkpoints_module,
    )
    training_module.__path__ = []
    openpi_module = _module(
        "openpi",
        shared=shared_module,
        transforms=transforms_module,
        training=training_module,
    )
    openpi_module.__path__ = []

    safetensors_torch_module = _module(
        "safetensors.torch",
        load_model=safetensors_load_model,
    )
    safetensors_module = _module(
        "safetensors",
        torch=safetensors_torch_module,
    )
    dataconfig_module = _module(
        "rlinf.models.embodiment.openpi.dataconfig",
        get_openpi_config=get_openpi_config,
    )
    rlinf_openpi_module = _module(
        "rlinf.models.embodiment.openpi",
        dataconfig=dataconfig_module,
    )
    rlinf_openpi_module.__path__ = []
    action_model_module = _module(
        "rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model",
        OpenPi0Config=_FakeOpenPi0Config,
        OpenPi0ForCFGActionPrediction=model_constructor,
    )

    modules = {
        "openpi": openpi_module,
        "openpi.shared": shared_module,
        "openpi.shared.download": download_module,
        "openpi.transforms": transforms_module,
        "openpi.training": training_module,
        "openpi.training.checkpoints": checkpoints_module,
        "safetensors": safetensors_module,
        "safetensors.torch": safetensors_torch_module,
        "rlinf.models.embodiment.openpi": rlinf_openpi_module,
        "rlinf.models.embodiment.openpi.dataconfig": dataconfig_module,
        (
            "rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model"
        ): action_model_module,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(openpi_cfg.torch, "load", torch_load)

    return SimpleNamespace(
        create_data_config=create_data_config,
        download_checkpoint=download_checkpoint,
        get_openpi_config=get_openpi_config,
        load_norm_stats=load_norm_stats,
        loaded_state_dict=loaded_state_dict,
        model_constructor=model_constructor,
        norm_stats=norm_stats,
        safetensors_load_model=safetensors_load_model,
        torch_load=torch_load,
    )


@pytest.mark.parametrize(
    "norm_stats_path",
    [
        pytest.param(_UNSET, id="field-absent"),
        pytest.param("", id="empty-string"),
        pytest.param(None, id="null"),
    ],
)
def test_empty_norm_stats_path_preserves_checkpoint_loading(
    monkeypatch,
    tmp_path,
    norm_stats_path,
):
    checkpoint_dir, full_weights_path = _create_checkpoint(tmp_path)
    _write_norm_stats(checkpoint_dir, marker="checkpoint")
    mocks = _install_fake_dependencies(monkeypatch, checkpoint_dir)

    model = openpi_cfg.get_model(
        _config(checkpoint_dir, norm_stats_path),
    )

    mocks.download_checkpoint.assert_called_once_with(str(checkpoint_dir))
    mocks.torch_load.assert_called_once_with(
        str(full_weights_path),
        map_location="cpu",
    )
    mocks.load_norm_stats.assert_called_once_with(
        str(checkpoint_dir.resolve()),
        _ASSET_ID,
    )
    model.load_state_dict.assert_called_once_with(
        mocks.loaded_state_dict,
        strict=False,
    )
    assert not hasattr(model.config, "norm_stats_path")


def test_explicit_norm_stats_path_is_independent_from_weights(
    monkeypatch,
    tmp_path,
):
    checkpoint_dir, full_weights_path = _create_checkpoint(tmp_path)
    _write_norm_stats(checkpoint_dir, marker="checkpoint")
    stats_dir = tmp_path / "base-stats"
    _write_norm_stats(stats_dir, marker="base")
    wrong_weights_path = stats_dir / "model_state_dict" / "full_weights.pt"
    wrong_weights_path.parent.mkdir(parents=True)
    wrong_weights_path.write_bytes(b"wrong-weights")
    mocks = _install_fake_dependencies(monkeypatch, checkpoint_dir)
    noncanonical_stats_path = f"{stats_dir}/../{stats_dir.name}"

    model = openpi_cfg.get_model(
        _config(checkpoint_dir, noncanonical_stats_path),
    )

    mocks.download_checkpoint.assert_called_once_with(str(checkpoint_dir))
    mocks.torch_load.assert_called_once_with(
        str(full_weights_path),
        map_location="cpu",
    )
    mocks.load_norm_stats.assert_called_once_with(
        str(stats_dir.resolve()),
        _ASSET_ID,
    )
    assert mocks.torch_load.call_args.args[0] != str(wrong_weights_path)
    assert not hasattr(model.config, "norm_stats_path")
    wrapper_kwargs = model.setup_wrappers.call_args.kwargs
    assert any(
        isinstance(transform, _FakeTransform)
        and transform.args
        and transform.args[0] is mocks.norm_stats
        for transform in wrapper_kwargs["transforms"]
    )


def test_missing_explicit_norm_stats_directory_fails_without_fallback(
    monkeypatch,
    tmp_path,
):
    checkpoint_dir, _ = _create_checkpoint(tmp_path)
    _write_norm_stats(checkpoint_dir, marker="checkpoint")
    mocks = _install_fake_dependencies(monkeypatch, checkpoint_dir)
    missing_dir = tmp_path / "missing-stats"

    with pytest.raises(
        FileNotFoundError,
        match=r"cfg\.openpi\.norm_stats_path directory does not exist",
    ):
        openpi_cfg.get_model(
            _config(checkpoint_dir, missing_dir),
        )

    mocks.model_constructor.assert_not_called()
    mocks.torch_load.assert_not_called()
    mocks.load_norm_stats.assert_not_called()


def test_missing_explicit_norm_stats_file_fails_without_fallback(
    monkeypatch,
    tmp_path,
):
    checkpoint_dir, _ = _create_checkpoint(tmp_path)
    _write_norm_stats(checkpoint_dir, marker="checkpoint")
    stats_dir = tmp_path / "base-stats"
    stats_dir.mkdir()
    mocks = _install_fake_dependencies(monkeypatch, checkpoint_dir)

    with pytest.raises(
        FileNotFoundError,
        match=rf"asset_id={_ASSET_ID!r}.*norm_stats\.json",
    ):
        openpi_cfg.get_model(
            _config(checkpoint_dir, stats_dir),
        )

    mocks.model_constructor.assert_not_called()
    mocks.torch_load.assert_not_called()
    mocks.load_norm_stats.assert_not_called()


def test_explicit_norm_stats_path_must_be_directory(
    monkeypatch,
    tmp_path,
):
    checkpoint_dir, _ = _create_checkpoint(tmp_path)
    configured_file = tmp_path / "not-a-directory"
    configured_file.write_text("{}\n", encoding="utf-8")
    mocks = _install_fake_dependencies(monkeypatch, checkpoint_dir)

    with pytest.raises(
        NotADirectoryError,
        match=r"cfg\.openpi\.norm_stats_path must be a directory",
    ):
        openpi_cfg.get_model(
            _config(checkpoint_dir, configured_file),
        )

    mocks.model_constructor.assert_not_called()
    mocks.torch_load.assert_not_called()
    mocks.load_norm_stats.assert_not_called()
