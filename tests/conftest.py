import json
from pathlib import Path

import pytest

from src import train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def df():
    return train.load_data(ROOT / "data" / "mushrooms.csv")


@pytest.fixture(scope="session")
def split(df):
    return train.split_data(df)


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory):
    """Run the CLI once (reports + figures into a temporary folder)."""
    out = tmp_path_factory.mktemp("run")
    code = train.main(
        ["--reports-dir", str(out / "reports"), "--figures-dir", str(out / "figures")]
    )
    assert code == 0
    metrics = json.loads((out / "reports" / "metrics.json").read_text(encoding="utf-8"))
    return out, metrics
