import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditrisk.data import generate_dataset  # noqa: E402


@pytest.fixture(scope="session")
def small_df():
    return generate_dataset(n_samples=3000, seed=7)
