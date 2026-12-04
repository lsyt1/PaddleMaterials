# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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

"""Tests for the public pretrained-weight loader."""

from __future__ import annotations

import os

import paddle
import pytest

from ppmat.utils import save_load


def _make_model():
    return paddle.nn.Linear(4, 8)


@pytest.fixture(scope="function")
def model():
    return _make_model()


@pytest.fixture(scope="function")
def full_checkpoint(model, tmp_path):
    state = {name: v.numpy() for name, v in model.state_dict().items()}
    path = str(tmp_path / "model")
    paddle.save(state, f"{path}.pdparams")
    return path


def test_load_pretrain_default_keeps_legacy_warning_behavior(model, full_checkpoint):
    state = paddle.load(f"{full_checkpoint}.pdparams")
    reduced = {k: v for k, v in state.items() if k != "weight"}
    legacy_path = os.path.join(os.path.dirname(full_checkpoint), "legacy")
    paddle.save(reduced, f"{legacy_path}.pdparams")
    save_load.load_pretrain(model, legacy_path)
