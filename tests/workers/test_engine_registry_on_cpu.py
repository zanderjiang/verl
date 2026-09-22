# Copyright 2026 verl contributors
# Licensed under the Apache License, Version 2.0.
"""Optional engine selection preserves native constructor argument forwarding."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from verl.workers.engine.base import EngineRegistry


@pytest.mark.parametrize("style", ["positional", "keyword", "mixed"])
@pytest.mark.parametrize("enabled", [None, False, True])
def test_factory_preserves_config_arguments(monkeypatch, style, enabled):
    model = SimpleNamespace() if enabled is None else SimpleNamespace(enable_isoexec=enabled)
    config = object()
    extra = object()
    native_engine, iso_engine = Mock(), Mock()
    native_selector = Mock(return_value=native_engine)
    iso_selector = Mock(return_value=iso_engine)
    monkeypatch.setattr(EngineRegistry, "get_engine_cls", native_selector)
    integration = ModuleType("isoexec.integrations.verl.config")
    integration.engine_class = iso_selector
    monkeypatch.setitem(sys.modules, integration.__name__, integration)
    if style == "positional":
        args, kwargs = (model, config, extra), {"custom": extra}
    elif style == "mixed":
        args, kwargs = (model,), {"engine_config": config, "custom": extra}
    else:
        args, kwargs = (), {"model_config": model, "engine_config": config, "custom": extra}
    result = EngineRegistry.new("language_model", "custom_backend", *args, **kwargs)
    if enabled:
        iso_selector.assert_called_once_with("language_model", "custom_backend", model, config)
        native_selector.assert_not_called()
        selected, unused = iso_engine, native_engine
    else:
        native_selector.assert_called_once_with("language_model", "custom_backend")
        iso_selector.assert_not_called()
        selected, unused = native_engine, iso_engine
    selected.assert_called_once_with(*args, **kwargs)
    unused.assert_not_called()
    assert result is selected.return_value


def test_native_factory_does_not_require_model_config(monkeypatch):
    engine = Mock()
    monkeypatch.setattr(EngineRegistry, "get_engine_cls", Mock(return_value=engine))
    value = object()
    assert EngineRegistry.new("custom_model", "custom_backend", custom=value) is engine.return_value
    engine.assert_called_once_with(custom=value)
