"""Veri okuma, 5 sınıfa filtreleme, benign örneklemi ve zaman bloklu gruplar.

Mantık experiments/test_2023.py'deki `open_csv`, `read_dataset`, `add_groups` ve
`main()` içindeki benign örneklemiyle birebir aynıdır (testlerde karşılaştırılır).
Öznitelik listesi features.py'den gelir; burada liste yazılmaz.
"""
import tarfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CLASSES, FEATURES, TARGET_COLUMN, FeatureError

# Okunan meta kolonlar: etiketler ve pencere başlangıç zamanı (gruplar için).
META_COLUMNS: tuple[str, ...] = ("label_full", "label1", "label2", "timestamp_start")
# Varsa okunan isteğe bağlı kolonlar (modele girmez; yalnızca bilgi amaçlı).
OPTIONAL_COLUMNS: tuple[str, ...] = ("device_mac",)
GROUP_COLUMN = "grp"
# İsteğe bağlı: satırın kaynak dosyadaki sırası (0 = ilk veri satırı, boş pencereler dahil
# sayılır) ve birden çok dosya okunduğunda dosyanın sırası. Ayrılan test katının satırlarını
# orijinal CSV'de geri bulmak için (scripts/make_sample.py). Modele girmez.
ROW_ID_COLUMN = "row_id"
SOURCE_COLUMN = "source"
CHUNKSIZE = 200_000
BLOCK_SIZE = 300


@contextmanager
def open_csv(path):
    """Düz .csv, .csv.gz/.xz ya da içinde tek CSV olan .tar.xz arşivini açar.

    pandas'a verilebilecek bir yol ya da dosya nesnesi verir; arşiv işi bitince kapatılır.
    """
    path = Path(path).expanduser()
    if ".tar" in path.name:
        with tarfile.open(path, "r:*") as tf:
            member = next((m for m in tf.getmembers() if m.isfile() and m.name.endswith(".csv")), None)
            if member is None:
                raise FileNotFoundError(f"Arşivde CSV dosyası yok: {path}")
            with tf.extractfile(member) as f:
                yield f
    else:
        yield path


def read_header(path) -> list[str]:
    """CSV'nin kolon adlarını döndürür."""
    with open_csv(path) as src:
        return pd.read_csv(src, nrows=0).columns.tolist()


def read_dataset(path, name: str | None = None, chunksize: int = CHUNKSIZE,
                 row_id: bool = False) -> pd.DataFrame:
    """CSV'yi parça parça okur; yalnızca öznitelikleri ve meta kolonları alır.

    * Öznitelikler float32 okunur.
    * Boş pencereler (`network_packets_all_count == 0`) atılır.
    * Sonsuz ve eksik öznitelik değerleri 0 yapılır.
    * `name` verilirse `dataset` kolonuna yazılır.
    * `row_id` True ise satırın dosyadaki sırası `row_id` kolonuna yazılır (boş pencereler
      atılmadan önceki numara; diğer kolonları ve satır sırasını değiştirmez).
    Sınıf filtresi burada yapılmaz (bkz. `filter_classes`).
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {path}")
    header = read_header(path)
    missing = [c for c in (*FEATURES, *META_COLUMNS) if c not in header]
    if missing:
        raise FeatureError(f"{path} içinde şu kolonlar yok: {', '.join(missing)}")
    usecols = [*FEATURES, *META_COLUMNS, *(c for c in OPTIONAL_COLUMNS if c in header)]
    dtypes = {c: "float32" for c in FEATURES}

    parts, offset = [], 0
    with open_csv(path) as src:
        for chunk in pd.read_csv(src, usecols=usecols, dtype=dtypes, chunksize=chunksize, low_memory=False):
            if row_id:
                chunk[ROW_ID_COLUMN] = np.arange(offset, offset + len(chunk), dtype=np.int64)
            offset += len(chunk)
            parts.append(chunk[chunk["network_packets_all_count"] > 0])  # boş pencereleri at
    df = pd.concat(parts, ignore_index=True)
    feats = list(FEATURES)
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    if name is not None:
        df["dataset"] = name
    return df


def filter_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Yalnızca 5 ortak sınıfın (CLASSES, `label2`) satırlarını bırakır. İndeks korunur."""
    return df[df[TARGET_COLUMN].isin(CLASSES)]


def sample_benign(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Benign satırlarından zamana eşit aralıkla yayılmış en fazla `n` satır seçer.

    test_2023.py ile aynı: benign satırlar `timestamp_start`'a göre sıralanır (varsayılan
    sıralama; eşit zaman damgalarında aynı satırların seçilmesi için `kind` verilmez),
    `np.linspace` ile eşit aralıklı konumlar alınır. Sonuç: önce saldırı satırları,
    sonra seçilen benign satırlar, indeks sıfırlanmış. `n` 0 ise ya da benign sayısı
    `n`'i geçmiyorsa tablo değiştirilmeden döner.
    """
    is_benign = df[TARGET_COLUMN] == "benign"
    if not n or is_benign.sum() <= n:
        return df
    b = df[is_benign].sort_values("timestamp_start")
    keep = b.iloc[np.linspace(0, len(b) - 1, n).astype(int)].index
    return pd.concat([df[~is_benign], df.loc[keep]], ignore_index=True)


def add_groups(df: pd.DataFrame, block: int = BLOCK_SIZE) -> pd.DataFrame:
    """Aynı dosyadaki (`label_full`) ardışık `block` pencere tek grup olur (`grp` kolonu).

    Komşu saniyeler hem eğitime hem teste düşmesin diye. Satırlar `label_full` +
    `timestamp_start`'a göre kararlı sıralanır ve indeks sıfırlanır.
    """
    df = df.sort_values(["label_full", "timestamp_start"], kind="stable").reset_index(drop=True)
    df[GROUP_COLUMN] = df["label_full"].astype(str) + "#" + (df.groupby("label_full").cumcount() // block).astype(str)
    return df


def load_dataset(path, name: str | None = None, benign_sample: int = 0,
                 chunksize: int = CHUNKSIZE, block: int = BLOCK_SIZE, row_id: bool = False) -> pd.DataFrame:
    """Okuma → 5 sınıf → (isteğe bağlı) benign örneklemi → gruplar; test_2023.py'deki sırayla.

    `path` tek dosya ya da dosya listesi olabilir (2025: saldırı + benign arşivleri). Birden
    çok dosya verilen sırayla okunup alt alta eklenir (test_2023.py'deki 2025 okuması gibi);
    `row_id` istenirse dosyanın sırası `source` kolonuna yazılır.
    """
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    if not paths:
        raise ValueError("En az bir veri dosyası verilmeli")
    parts = []
    for i, p in enumerate(paths):
        part = read_dataset(p, name, chunksize=chunksize, row_id=row_id)
        if row_id and len(paths) > 1:
            part[SOURCE_COLUMN] = i
        parts.append(part)
    df = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    df = filter_classes(df)
    df = sample_benign(df, benign_sample)
    return add_groups(df, block=block)
