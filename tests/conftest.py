"""Testlerin ortak yardımcıları. Testler yalnızca repodaki örnek CSV ile çalışır."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = REPO_ROOT / "data" / "ornek_ciciot2023_v2.csv"


def load_module(name: str, path: Path):
    """Paket olmayan bir .py dosyasını (extractor/, experiments/) modül olarak yükler."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    """Örnek CSV (7.419 satır, 95 kolon; ayrıntı models/model_card.json `samples`). Testler kopyası üzerinde çalışmalı."""
    return pd.read_csv(SAMPLE_CSV, low_memory=False)
