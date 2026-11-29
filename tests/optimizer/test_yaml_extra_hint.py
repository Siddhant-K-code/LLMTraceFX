"""A YAML file without PyYAML points at the 'yaml' extra, not ``uv add``."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from llmtracefx.optimizer.compare.policy import ComparePolicy, ComparePolicyError
from llmtracefx.optimizer.compare.pricing import PricingError, PricingManifest
from llmtracefx.optimizer.runner import RunnerConfig, RunnerConfigError
from llmtracefx.optimizer.tune.policy import TunePolicy, TunePolicyError


@pytest.mark.parametrize(
    ("load", "error"),
    [
        (RunnerConfig.from_file, RunnerConfigError),
        (TunePolicy.from_file, TunePolicyError),
        (ComparePolicy.from_file, ComparePolicyError),
        (PricingManifest.from_file, PricingError),
    ],
)
def test_missing_pyyaml_names_the_yaml_extra(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    load: Callable[[Path], Any],
    error: type[Exception],
) -> None:
    path = tmp_path / "input.yaml"
    path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "yaml", None)

    with pytest.raises(error) as excinfo:
        load(path)

    message = str(excinfo.value)
    assert "uv tool install 'llmtracefx[yaml]'" in message
    assert "pip install 'llmtracefx[yaml]'" in message
    assert "uv add pyyaml" not in message
