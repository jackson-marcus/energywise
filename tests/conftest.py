"""Fixtures: small building portfolio with planted truth."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_meters import generate


@pytest.fixture(scope="session")
def portfolio():
    return generate(n_buildings=6, n_days=180, seed=6)
