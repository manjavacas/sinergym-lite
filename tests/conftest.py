"""Shared fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _workdir(tmp_path, monkeypatch):
    """Write simulation outputs and results in a temporary folder instead of out/."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sinergym_lite.config.modeling.OUTPUT_DIR', str(tmp_path / 'out'))
    monkeypatch.setattr('sinergym_lite.utils.evaluation.RESULTS_DIR', str(tmp_path / 'out' / 'results'))
