# Copyright 2024 Bytedance Ltd. and/or its affiliates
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


"""Exercise native server argument construction without starting workers or an engine."""

import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from verl.workers.config import RolloutConfig
from verl.workers.rollout.vllm_rollout import vllm_async_server


@pytest.fixture
def lowered_args(monkeypatch):
    """Stop the actual launch coroutine after config lowering, before CLI/server startup."""
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU argument lowering must not initialize Ray or CUDA")

    monkeypatch.setattr("ray.init", forbidden)
    monkeypatch.setattr("torch.cuda._lazy_init", forbidden)

    class ArgsReady(Exception):
        def __init__(self, args):
            self.args_dict = args

    def capture(args):
        raise ArgsReady(args)

    monkeypatch.setattr(vllm_async_server, "build_cli_args_from_config", capture)

    def build(*, isoexec, eager=False, dcp=1, compilation=None):
        if isoexec:
            adapter = pytest.importorskip("isoexec.integrations.verl.rollout")
            # This test owns native lowering; IsoExec admission has its own tests.
            monkeypatch.setattr(adapter, "configure", lambda host, model, config, args: args)
        engine_kwargs = {"decode_context_parallel_size": dcp}
        if compilation is not None:
            engine_kwargs["compilation_config"] = compilation
        config = RolloutConfig(
            name="vllm", enforce_eager=eager, cudagraph_capture_sizes=[1, 7],
            engine_kwargs={"vllm": engine_kwargs},
        )
        server = SimpleNamespace(
            node_rank=0, nnodes=1, replica_rank=0, config=config,
            model_config=SimpleNamespace(enable_isoexec=isoexec, local_path="checkpoint", trust_remote_code=False,
                                         lora={}, lora_rank=0),
            _disaggregation_role="null",
            _get_engine_kwargs_key=lambda: "vllm",
            _preprocess_engine_kwargs=lambda kwargs: None,
            _get_override_generation_config=lambda: {},
            _apply_quantization=lambda: (None, {}),
            _get_worker_extension_cls=lambda: "native.WorkerExtension",
            _should_profile=lambda: False,
        )
        with pytest.raises(ArgsReady) as ready:
            asyncio.run(vllm_async_server.vLLMHttpServer.launch_server(server))
        return ready.value.args_dict

    return build


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("dcp", [1, 2])
def test_isoexec_defers_omitted_capture_mode_to_its_backend(lowered_args, eager, dcp):
    args = lowered_args(isoexec=True, eager=eager, dcp=dcp)
    assert json.loads(args["compilation_config"]) == {"cudagraph_capture_sizes": [1, 7]}
    assert args["enforce_eager"] is eager
    assert args["decode_context_parallel_size"] == dcp


@pytest.mark.parametrize("mode", ["NONE", "FULL", "FULL_DECODE_ONLY", "PIECEWISE", "FULL_AND_PIECEWISE"])
@pytest.mark.parametrize("json_input", [False, True])
def test_isoexec_preserves_explicit_mode_for_backend_admission(lowered_args, mode, json_input):
    compilation = {"mode": 0, "cudagraph_mode": mode}
    args = lowered_args(isoexec=True, dcp=2, compilation=json.dumps(compilation) if json_input else compilation)
    assert json.loads(args["compilation_config"]) == {**compilation, "cudagraph_capture_sizes": [1, 7]}


@pytest.mark.parametrize("dcp,expected", [(1, "FULL_AND_PIECEWISE"), (2, "PIECEWISE")])
def test_native_backend_keeps_its_existing_capture_defaults(lowered_args, dcp, expected):
    args = lowered_args(isoexec=False, dcp=dcp)
    assert json.loads(args["compilation_config"]) == {
        "cudagraph_mode": expected, "cudagraph_capture_sizes": [1, 7],
    }
