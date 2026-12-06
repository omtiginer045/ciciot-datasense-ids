"""Modelin girdisi: 63 öznitelik, sınıflar ve sızıntı koruması.

Bu modül öznitelik listesinin TEK doğru kaynağıdır. Başka hiçbir yerde öznitelik
listesi elle yazılmaz; eğitim, test ve arayüz bu modülü kullanır.

Kural: `network_` ile başlayan sayısal kolonlar modele girer; şunlar hariç:
  * liste kolonları (`_all`, `_src`, `_dst` ile bitenler: IP/MAC/port/protokol listeleri),
  * `network_macs_dst_count` (resmî 2025 verisinde hatalı: her zaman len(macs_src)).
`attacker_packets` (etiketi doğrudan söyler), kimlik, etiket, zaman ve `log_*` kolonları
modele asla girmez.

Liste, dönüştürücünün (extractor/datasense_extractor.py) kolon sırasıyla ve
results/capraz_150k/sonuclar.json içindeki öznitelik listesiyle birebir aynıdır
(testlerde kontrol edilir).
"""
from collections.abc import Iterable

import numpy as np
import pandas as pd

# 5 ortak sınıf; sıra metriklerde ve karışıklık matrisinde kullanılır.
CLASSES: tuple[str, ...] = ("benign", "recon", "mitm", "web", "bruteforce")
# Doğru cevap kolonları: label2 = 5 sınıf, label1 = attack/benign.
TARGET_COLUMN = "label2"
BINARY_TARGET_COLUMN = "label1"

FEATURE_PREFIX = "network_"
LOG_PREFIX = "log_"        # sensör/log kolonları: 2023'te hep 0, modele girmez
LIST_SUFFIXES: tuple[str, ...] = ("_all", "_src", "_dst")
EXCLUDED_FEATURES: frozenset[str] = frozenset({"network_macs_dst_count"})

# Modele asla girmeyen kolonlar. attacker_packets etiketi doğrudan söyler (sızıntı).
LEAK_COLUMNS: frozenset[str] = frozenset({"attacker_packets"})
ID_COLUMNS: frozenset[str] = frozenset({"device_name", "device_mac"})
LABEL_COLUMNS: frozenset[str] = frozenset({"label_full", "label1", "label2", "label3", "label4"})
TIME_COLUMNS: frozenset[str] = frozenset({"timestamp", "timestamp_start", "timestamp_end"})
FORBIDDEN_COLUMNS: frozenset[str] = LEAK_COLUMNS | ID_COLUMNS | LABEL_COLUMNS | TIME_COLUMNS

# 63 öznitelik, CSV'deki sırayla. Model bu sırayla eğitilir ve bu sırayla tahmin yapar.
FEATURES: tuple[str, ...] = (
    "network_fragmentation-score",
    "network_fragmented-packets",
    "network_header-length_avg",
    "network_header-length_max",
    "network_header-length_min",
    "network_header-length_std_deviation",
    "network_interval-packets",
    "network_ip-flags_avg",
    "network_ip-flags_max",
    "network_ip-flags_min",
    "network_ip-flags_std_deviation",
    "network_ip-length_avg",
    "network_ip-length_max",
    "network_ip-length_min",
    "network_ip-length_std_deviation",
    "network_ips_all_count",
    "network_ips_dst_count",
    "network_ips_src_count",
    "network_macs_all_count",
    "network_macs_src_count",
    "network_mss_avg",
    "network_mss_max",
    "network_mss_min",
    "network_mss_std_deviation",
    "network_packet-size_avg",
    "network_packet-size_max",
    "network_packet-size_min",
    "network_packet-size_std_deviation",
    "network_packets_all_count",
    "network_packets_dst_count",
    "network_packets_src_count",
    "network_payload-length_avg",
    "network_payload-length_max",
    "network_payload-length_min",
    "network_payload-length_std_deviation",
    "network_ports_all_count",
    "network_ports_dst_count",
    "network_ports_src_count",
    "network_protocols_all_count",
    "network_protocols_dst_count",
    "network_protocols_src_count",
    "network_tcp-flags-ack_count",
    "network_tcp-flags-fin_count",
    "network_tcp-flags-psh_count",
    "network_tcp-flags-rst_count",
    "network_tcp-flags-syn_count",
    "network_tcp-flags-urg_count",
    "network_tcp-flags_avg",
    "network_tcp-flags_max",
    "network_tcp-flags_min",
    "network_tcp-flags_std_deviation",
    "network_time-delta_avg",
    "network_time-delta_max",
    "network_time-delta_min",
    "network_time-delta_std_deviation",
    "network_ttl_avg",
    "network_ttl_max",
    "network_ttl_min",
    "network_ttl_std_deviation",
    "network_window-size_avg",
    "network_window-size_max",
    "network_window-size_min",
    "network_window-size_std_deviation",
)


class FeatureError(ValueError):
    """Girdi tablosu modelin beklediği özniteliklere uymuyor."""


def is_model_feature(column: str) -> bool:
    """Kolon adı, öznitelik kuralına göre modele girebilir mi?"""
    return (
        column.startswith(FEATURE_PREFIX)
        and not column.endswith(LIST_SUFFIXES)
        and column not in EXCLUDED_FEATURES
        and column not in FORBIDDEN_COLUMNS
    )


def missing_features(columns: Iterable[str]) -> list[str]:
    """Verilen kolonlarda eksik olan öznitelikleri (FEATURES sırasıyla) döndürür."""
    present = set(columns)
    return [c for c in FEATURES if c not in present]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tablodan yalnızca 63 özniteliği, FEATURES sırasıyla ve float32 olarak alır.

    Diğer bütün kolonlar (attacker_packets, kimlik, etiket, zaman, liste ve log
    kolonları) atılır. Sonsuz ve eksik değerler 0 yapılır (test_2023.py ile aynı).
    Eksik ya da sayısal olmayan öznitelik varsa FeatureError verir.
    """
    missing = missing_features(df.columns)
    if missing:
        raise FeatureError(f"{len(missing)} öznitelik kolonu eksik: {', '.join(missing)}")
    non_numeric = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise FeatureError(f"Sayısal olmayan öznitelik kolonları: {', '.join(non_numeric)}")
    X = df.loc[:, list(FEATURES)].astype("float32")
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _check_definitions() -> None:
    """Modül yüklenirken listenin kurallara uyduğunu doğrular (yanlış düzenlemeye karşı)."""
    if len(FEATURES) != 63 or len(set(FEATURES)) != 63:
        raise RuntimeError("FEATURES tam 63 farklı kolon olmalı")
    bad = [c for c in FEATURES if not is_model_feature(c)]
    if bad:
        raise RuntimeError(f"FEATURES kurala uymayan kolon içeriyor: {bad}")


_check_definitions()
