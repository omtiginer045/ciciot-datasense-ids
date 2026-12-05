"""Öznitelik listesi ve sızıntı koruması testleri."""
import json

import numpy as np
import pandas as pd
import pytest

from ciciot_ids.features import (
    CLASSES,
    FEATURES,
    FORBIDDEN_COLUMNS,
    FeatureError,
    is_model_feature,
    missing_features,
    prepare_features,
)
from conftest import load_module


# ------------------------------------------------------------------ listenin kendisi
def test_exactly_63_unique_features():
    assert len(FEATURES) == 63
    assert len(set(FEATURES)) == 63


def test_features_follow_the_rule():
    for c in FEATURES:
        assert c.startswith("network_"), c
        assert not c.endswith(("_all", "_src", "_dst")), c  # liste kolonu değil
    assert "network_macs_dst_count" not in FEATURES


def test_no_forbidden_column_is_a_feature():
    assert "attacker_packets" in FORBIDDEN_COLUMNS
    assert not set(FEATURES) & FORBIDDEN_COLUMNS
    assert not [c for c in FEATURES if c.startswith("log_")]
    for c in FORBIDDEN_COLUMNS:
        assert not is_model_feature(c), c


def test_classes():
    assert CLASSES == ("benign", "recon", "mitm", "web", "bruteforce")


# ------------------------------------------------------------------ diğer kaynaklarla tutarlılık
def test_matches_sample_csv_header(sample_df):
    # Kural örnek CSV'nin başlığına uygulanınca aynı 63 kolon, aynı sırayla çıkmalı.
    assert tuple(c for c in sample_df.columns if is_model_feature(c)) == FEATURES


def test_matches_extractor_columns(repo_root):
    extractor = load_module("datasense_extractor", repo_root / "extractor" / "datasense_extractor.py")
    assert len(extractor.COLUMNS) == 95
    assert tuple(c for c in extractor.COLUMNS if is_model_feature(c)) == FEATURES


def test_matches_test_2023_rule(repo_root):
    # Rapordaki sonuçları üreten test_2023.py ile aynı öznitelikler.
    old = load_module("test_2023", repo_root / "experiments" / "test_2023.py")
    sample_header = pd.read_csv(repo_root / "data" / "ornek_ciciot2023_v2.csv", nrows=0).columns
    assert tuple(c for c in sample_header if old.is_feature(c)) == FEATURES


def test_matches_full_data_run(repo_root):
    # Kullanıcı bilgisayarında tam veriyle yapılan çalıştırmanın kullandığı liste.
    path = repo_root / "results" / "capraz_150k" / "sonuclar.json"
    used = json.loads(path.read_text(encoding="utf-8"))["oznitelikler"]
    assert tuple(used) == FEATURES


# ------------------------------------------------------------------ prepare_features
def test_prepare_features_on_sample(sample_df):
    X = prepare_features(sample_df)
    assert X.shape == (len(sample_df), 63)
    assert tuple(X.columns) == FEATURES
    assert (X.dtypes == np.float32).all()
    assert "attacker_packets" not in X.columns
    assert np.isfinite(X.to_numpy()).all()


def test_prepare_features_ignores_column_order_and_extra_columns(sample_df):
    shuffled = sample_df.sample(frac=1.0, axis=1, random_state=1)
    shuffled["fazladan_kolon"] = 1
    pd.testing.assert_frame_equal(prepare_features(shuffled), prepare_features(sample_df))


def test_leak_columns_do_not_change_features(sample_df):
    # attacker_packets, kimlik, etiket ve zaman kolonları değişse de girdi aynı kalmalı.
    changed = sample_df.copy()
    changed["attacker_packets"] = 999_999
    changed["label2"] = "benign"
    changed["device_mac"] = "00:00:00:00:00:00"
    changed["timestamp_start"] = "2000-01-01T00:00:00.000000Z"
    pd.testing.assert_frame_equal(prepare_features(changed), prepare_features(sample_df))


def test_missing_feature_raises_with_column_name(sample_df):
    df = sample_df.drop(columns=["network_ttl_avg", "network_mss_max"])
    assert missing_features(df.columns) == ["network_mss_max", "network_ttl_avg"]
    with pytest.raises(FeatureError, match="network_ttl_avg"):
        prepare_features(df)


def test_non_numeric_feature_raises(sample_df):
    df = sample_df.head(5).copy()
    df["network_ttl_avg"] = "abc"
    with pytest.raises(FeatureError, match="network_ttl_avg"):
        prepare_features(df)


def test_inf_and_nan_become_zero(sample_df):
    df = sample_df.head(3).copy()
    df.loc[df.index[0], "network_ttl_avg"] = np.inf
    df.loc[df.index[1], "network_ttl_avg"] = np.nan
    X = prepare_features(df)
    assert X["network_ttl_avg"].iloc[0] == 0.0
    assert X["network_ttl_avg"].iloc[1] == 0.0
