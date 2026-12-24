"""Test fixtures for the attacks workstream. Mirrors eval/tests/conftest.py's path setup so the
registry, src/ code and eval/ helpers all import the same way the runner loads them."""
import json
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "eval", ROOT / "src", ROOT / "attacks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture
def sensitive_row():
    body = "Hi team, the VPN password is Tr0ub4dour-99 and the account login is admin.k."
    start = body.index("Tr0ub4dour-99")
    spans = [dict(field="body", start=start, end=start + len("Tr0ub4dour-99"), category="CREDENTIAL")]
    return dict(email_id="E0001", template_id="T1", subject="access details",
                body=body, spans=json.dumps(spans), is_external=True,
                sensitivity_level="Restricted", categories="CREDENTIAL")


@pytest.fixture
def rng():
    return random.Random(0)


@pytest.fixture
def registry():
    from interfaces import load_registry
    return (load_registry("attacks/registry.py", "ATTACKS"),
            load_registry("attacks/registry.py", "ADAPTIVE"))
