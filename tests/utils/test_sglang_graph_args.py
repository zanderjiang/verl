import inspect
from dataclasses import make_dataclass

import pytest
from omegaconf import OmegaConf

from verl.workers.rollout.sglang_rollout.utils import decode_graph_capture_kwargs


@pytest.mark.parametrize("field", ["cuda_graph_bs", "cuda_graph_bs_decode"])
def test_explicit_capture_sizes_follow_installed_server_abi(field):
    server_args = make_dataclass("ServerArgs", [(field, list)])
    sizes = OmegaConf.create([1, 2, 4, 8])
    kwargs = decode_graph_capture_kwargs(server_args, sizes)
    actual = server_args(**kwargs)
    assert getattr(actual, field) == [1, 2, 4, 8]
    assert isinstance(getattr(actual, field), list)
    getattr(actual, field).append(16)
    assert list(sizes) == [1, 2, 4, 8]


def test_unspecified_sizes_leave_native_defaults():
    assert decode_graph_capture_kwargs(make_dataclass("ServerArgs", []), None) == {}


def test_unknown_abi_does_not_silently_drop_requested_sizes():
    with pytest.raises(ValueError, match="no supported decode"):
        decode_graph_capture_kwargs(make_dataclass("ServerArgs", []), [1, 2])


def test_installed_sglang_accepts_context_and_decode_fields():
    server = pytest.importorskip("sglang.srt.server_args")
    kwargs = decode_graph_capture_kwargs(server.ServerArgs, [1, 2, 4])
    inspect.signature(server.ServerArgs).bind(model_path="fixture", context_length=1536, **kwargs)
