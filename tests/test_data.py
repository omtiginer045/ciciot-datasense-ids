"""Veri okuma, filtreleme, benign örneklemi ve gruplama testleri.

Eski davranışın kaynağı experiments/test_2023.py'dir; karşılaştırmalar onun
fonksiyonlarıyla (ve main() içindeki örneklem satırlarının aynısıyla) yapılır.
"""
import gzip
import io
import shutil
import tarfile

import numpy as np
import pandas as pd
import pytest

from ciciot_ids.data import (
    GROUP_COLUMN,
    add_groups,
    filter_classes,
    load_dataset,
    read_dataset,
    sample_benign,
)
from ciciot_ids.features import CLASSES, FEATURES, FeatureError
from conftest import SAMPLE_CSV, load_module


@pytest.fixture(scope="module")
def old(repo_root):
    return load_module("test_2023", repo_root / "experiments" / "test_2023.py")


def old_benign_sample(d23, n):
    """test_2023.py main() içindeki benign örneklemi satırlarının aynısı."""
    if n and (d23.label2 == "benign").sum() > n:
        b = d23[d23.label2 == "benign"].sort_values("timestamp_start")
        keep = b.iloc[np.linspace(0, len(b) - 1, n).astype(int)].index
        d23 = pd.concat([d23[d23.label2 != "benign"], d23.loc[keep]], ignore_index=True)
    return d23


def old_pipeline(old, path, n_benign=0):
    d23, feats = old.read_dataset(str(path), "CICIoT2023")
    d23 = d23[d23["label2"].isin(old.LABELS)]
    d23 = old_benign_sample(d23, n_benign)
    return old.add_groups(d23), feats


@pytest.fixture
def dirty_csv(tmp_path, sample_df):
    """Örnek CSV'nin boş pencere ve 5 sınıf dışı satır eklenmiş kopyası."""
    df = sample_df.copy()
    df.loc[df.index[:7], "network_packets_all_count"] = 0               # boş pencere
    df.loc[df.index[10:15], "label2"] = "ddos"                          # 5 sınıf dışı
    df.loc[df.index[20], "network_ttl_avg"] = np.inf
    path = tmp_path / "kirli.csv"
    df.to_csv(path, index=False)
    return path


# ------------------------------------------------------------------ okuyucu
def test_read_keeps_only_features_and_meta(sample_df):
    df = read_dataset(SAMPLE_CSV, "CICIoT2023")
    assert len(df) == len(sample_df)
    assert set(FEATURES) <= set(df.columns)
    assert "attacker_packets" not in df.columns
    assert not [c for c in df.columns if c.startswith("log_")]
    assert {"label_full", "label1", "label2", "timestamp_start", "device_mac", "dataset"} <= set(df.columns)
    assert (df[list(FEATURES)].dtypes == np.float32).all()


def test_read_matches_test_2023(old):
    new = read_dataset(SAMPLE_CSV, "CICIoT2023")
    ref, feats = old.read_dataset(str(SAMPLE_CSV), "CICIoT2023")
    assert tuple(feats) == FEATURES
    pd.testing.assert_frame_equal(new[ref.columns], ref)


def test_empty_windows_dropped(dirty_csv):
    df = read_dataset(dirty_csv)
    assert (df["network_packets_all_count"] > 0).all()
    assert len(df) == len(pd.read_csv(dirty_csv, usecols=["label2"])) - 7


def test_inf_becomes_zero(dirty_csv):
    df = read_dataset(dirty_csv)
    assert np.isfinite(df[list(FEATURES)].to_numpy()).all()


def test_non_5_class_rows_dropped(dirty_csv):
    df = filter_classes(read_dataset(dirty_csv))
    assert set(df["label2"]) <= set(CLASSES)
    assert "ddos" not in set(df["label2"])
    assert len(df) == len(read_dataset(dirty_csv)) - 5


def test_chunked_reading_gives_same_result(dirty_csv):
    pd.testing.assert_frame_equal(read_dataset(dirty_csv, chunksize=1000), read_dataset(dirty_csv))


def test_missing_feature_column_raises(tmp_path, sample_df):
    path = tmp_path / "eksik.csv"
    sample_df.drop(columns=["network_ttl_avg"]).head(20).to_csv(path, index=False)
    with pytest.raises(FeatureError, match="network_ttl_avg"):
        read_dataset(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_dataset(tmp_path / "yok.csv")


def test_read_gz_and_tar_xz(tmp_path, dirty_csv):
    small = tmp_path / "kucuk.csv"                         # xz sıkıştırması yavaş; küçük dosya yeter
    pd.read_csv(dirty_csv, nrows=1000, low_memory=False).to_csv(small, index=False)
    gz = tmp_path / "kucuk.csv.gz"
    with open(small, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    txz = tmp_path / "kucuk.csv.tar.xz"
    with tarfile.open(txz, "w:xz") as tf:
        info = tarfile.TarInfo("klasor/BENIOKU.txt")
        text = "csv degil".encode()
        info.size = len(text)
        tf.addfile(info, io.BytesIO(text))                  # CSV olmayan üye atlanmalı
        tf.add(small, arcname="klasor/kucuk.csv")
    plain = read_dataset(small)
    assert len(plain) == 1000 - 7                           # boş pencereler arşivden okurken de atılır
    pd.testing.assert_frame_equal(read_dataset(gz), plain)
    pd.testing.assert_frame_equal(read_dataset(txz), plain)


# ------------------------------------------------------------------ benign örneklemi
def test_benign_sample_size_and_spread():
    df = filter_classes(read_dataset(SAMPLE_CSV))
    n = 1000
    out = sample_benign(df, n)
    benign = out[out["label2"] == "benign"]
    assert len(benign) == n
    # Saldırı satırları aynen korunur ve önde gelir.
    n_attack = int((df["label2"] != "benign").sum())
    assert len(out) == n_attack + n
    assert (out["label2"].iloc[:n_attack] != "benign").all()
    # Zamana yayılmış: ilk ve son benign zaman damgası seçilir, seçim zaman sırasındadır.
    all_ts = df.loc[df["label2"] == "benign", "timestamp_start"]
    assert benign["timestamp_start"].iloc[0] == all_ts.min()
    assert benign["timestamp_start"].iloc[-1] == all_ts.max()
    assert benign["timestamp_start"].is_monotonic_increasing


def test_benign_sample_noop_when_small_or_zero():
    df = filter_classes(read_dataset(SAMPLE_CSV))
    assert sample_benign(df, 0) is df
    assert sample_benign(df, 10**6) is df


def test_benign_sample_ties_match_test_2023():
    # Eşit zaman damgalarında hangi satırın seçildiği sıralama türüne bağlıdır. pandas 3'ün
    # `str` tipinde varsayılan sıralama zaten kararlı olduğundan örnek CSV bu farkı
    # göstermez; `object` tipte (çok eşitlikle) varsayılan ve `kind='stable'` ayrışır.
    rng = np.random.default_rng(0)
    n = 20_000
    df = pd.DataFrame({
        "label2": rng.choice(["benign", "recon"], n, p=[0.8, 0.2]),
        "timestamp_start": pd.Series(rng.choice(["t1", "t2", "t3", "t4"], n), dtype=object),
        "row": np.arange(n),
    })
    df = df.set_index(rng.permutation(n))
    pd.testing.assert_frame_equal(sample_benign(df, 3000), old_benign_sample(df, 3000))


@pytest.mark.parametrize("n", [0, 1000, 1999])     # örnekte benign 2000: n < 2000 olmalı
def test_pipeline_matches_test_2023(old, n):
    # Okuma + 5 sınıf + benign örneklemi + gruplar, eşit zaman damgaları dahil birebir aynı.
    ref, _ = old_pipeline(old, SAMPLE_CSV, n)
    new = load_dataset(SAMPLE_CSV, "CICIoT2023", benign_sample=n)
    pd.testing.assert_frame_equal(new[ref.columns], ref)


# ------------------------------------------------------------------ gruplar
def test_add_groups_matches_test_2023(old, sample_df):
    # Sıralama da sınansın diye satırları karıştırarak ver.
    shuffled = sample_df.sample(frac=1.0, random_state=3)
    pd.testing.assert_frame_equal(add_groups(shuffled.copy()), old.add_groups(shuffled.copy()))


def test_groups_are_consecutive_blocks_of_300(sample_df):
    df = add_groups(sample_df.copy())
    for label_full, part in df.groupby("label_full", sort=False):
        assert part["timestamp_start"].is_monotonic_increasing
        sizes = part.groupby(GROUP_COLUMN, sort=False).size().tolist()
        assert all(s == 300 for s in sizes[:-1]) and 0 < sizes[-1] <= 300
        assert part[GROUP_COLUMN].str.startswith(f"{label_full}#").all()
