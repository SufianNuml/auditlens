import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from seed_db import seed


@pytest.fixture(scope="session")
def seeded_db_path(tmp_path_factory) -> str:
    """A database seeded with the supplier history. Tests must open it read-only."""
    path = str(tmp_path_factory.mktemp("seeded") / "seed.db")
    seed(path)
    return path
