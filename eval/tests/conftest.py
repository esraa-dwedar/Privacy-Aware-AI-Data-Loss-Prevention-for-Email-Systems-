import sys
from pathlib import Path

import pandas as pd
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import interfaces  # noqa: E402
interfaces._put_src_first()      # so that `import attacks` in a test file means src/attacks.py

V1 = EVAL.parent / "data/processed/dlp_dataset.csv"


@pytest.fixture(scope="session")
def v1():
    import dataset
    return dataset.load_dataset(V1)


@pytest.fixture(scope="session")
def small(v1):
    """About 6 emails of each synthetic template and 40 real ones: every kind and category, quick to train on."""
    synthetic = v1[v1["source"] == "synthetic"].groupby("template_id").head(6)
    return pd.concat([synthetic, v1[v1["source"] != "synthetic"].head(40)], ignore_index=True)
