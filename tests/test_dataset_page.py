"""Veri seti sayfası (app/views/dataset.py) ve yardımcıları (common.class_distribution vb.) testleri.

Beklenen sayılar sonuç JSON'undan ve örnek CSV'den okunur; öznitelik listesi features.py'den.
Hangi dağılımların gösterildiği testte de açıkça yazılır: 2023 `tum_veri` ve `benign_150k`
koşuları, 2025 `ciciot2025_hgb` modelinin eğitim verisi.
"""
import json
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ciciot_ids.features import (CLASSES, EXCLUDED_FEATURES, FEATURES, FORBIDDEN_COLUMNS, LEAK_COLUMNS,
                                 LIST_SUFFIXES, TARGET_COLUMN, is_model_feature)
from conftest import REPO_ROOT

APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import charts  # noqa: E402
import common  # noqa: E402

MAIN = APP_DIR / "main.py"
PAGE = "views/dataset.py"
APP_TIMEOUT = 60
# (anahtar, veri seti, tür, kaynak): sayfadaki dağılımların sırası
DISTRIBUTIONS = [
    ("2023_all", "CICIoT2023", "run", "tum_veri"),
    ("2023_sampled", "CICIoT2023", "run", "benign_150k"),
    ("2025_all", "CICIoT2025", "model", "ciciot2025_hgb"),
]


@pytest.fixture(scope="module")
def results():
    return common.read_results(common.RESULTS_JSON)


def expected_counts(results, kind, ref):
    """Testin kendi okuması (common'dan bağımsız): JSON'daki dağılım, CLASSES sırasıyla."""
    raw = (results["runs"][ref]["class_distribution_2023"] if kind == "run"
           else results["models"][ref]["training_data"]["class_distribution"])
    return {c: raw[c] for c in CLASSES}


def write_json(tmp_path, data):
    path = tmp_path / "sonuclar_arayuz.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


# --- Sınıf dağılımı yardımcıları ---
def test_distribution_selection_is_explicit():
    assert [(s.key, s.dataset, s.kind, s.ref) for s in common.DATASET_DISTRIBUTIONS] == DISTRIBUTIONS
    assert list(common.CLASS_DESCRIPTIONS) == list(CLASSES)


def test_class_distributions_match_json(results):
    dists = common.class_distributions(results)
    assert len(dists) == len(DISTRIBUTIONS)
    for dist, (_, _, kind, ref) in zip(dists, DISTRIBUTIONS):
        counts = expected_counts(results, kind, ref)
        assert dist["counts"] == counts
        assert list(dist["counts"]) == list(CLASSES)
        assert dist["total"] == sum(counts.values())
        assert ref in dist["source"]


def test_distribution_totals_match_json(results):
    """Toplamlar JSON'un kendi satır sayılarıyla aynı (rows_2023, training_data.rows)."""
    for (_, _, kind, ref), dist in zip(DISTRIBUTIONS, common.class_distributions(results)):
        rows = results["runs"][ref]["rows_2023"] if kind == "run" else results["models"][ref]["training_data"]["rows"]
        assert dist["total"] == rows


def test_2025_distribution_same_as_cross_support(results):
    """2025 dağılımı (model kartı) = çapraz testte 2025 test setinin dağılımı (support)."""
    counts = expected_counts(results, "model", "ciciot2025_hgb")
    supports = [r["support"] for r in results["cross"] if r["test"] == "CICIoT2025"]
    assert supports and all({c: s[c] for c in CLASSES} == counts for s in supports)
    assert results["models"]["ciciot2025_hgb"]["training_data"]["benign_sample_applied"] is False
    same = common.same_distribution(results, "CICIoT2025", counts)
    assert same["runs"] == [] and "ciciot2025_hgb" in same["models"]
    assert {r["id"] for r in same["cross"]} == {r["id"] for r in results["cross"] if r["test"] == "CICIoT2025"}


def test_2023_sampled_distribution_used_by_models_and_cross(results):
    counts = expected_counts(results, "run", "benign_150k")
    same = common.same_distribution(results, "CICIoT2023", counts)
    assert {"benign_150k", "capraz_150k"} <= set(same["runs"]) and "tum_veri" not in same["runs"]
    assert set(same["models"]) == set(common.models_for(results, "CICIoT2023"))
    assert same["cross"] and all(r["test"] == "CICIoT2023" for r in same["cross"])


def test_2025_note_from_json(results):
    dist = common.class_distribution(results, common.DATASET_DISTRIBUTIONS[2])
    data = results["models"]["ciciot2025_hgb"]["training_data"]
    assert common.fmt_int(data["class_distribution"]["benign"]) in dist["note"]
    assert common.fmt_int(data["benign_sample"]) in dist["note"]
    assert common.class_distribution(results, common.DATASET_DISTRIBUTIONS[1])["note"] is not None  # koşu açıklaması


def test_class_distribution_missing_and_bad(results):
    data = json.loads(json.dumps(results))
    del data["runs"]["tum_veri"]
    del data["models"]["ciciot2025_hgb"]
    dists = common.class_distributions(data)
    assert [d["counts"] is None for d in dists] == [True, False, True]
    del data["runs"]["benign_150k"]["class_distribution_2023"]["web"]
    with pytest.raises(common.AppDataError, match="eksik sınıf"):
        common.class_distribution(data, common.DATASET_DISTRIBUTIONS[1])


def expected_table_row(counts):
    total = sum(counts.values())
    return [f"{common.fmt_int(counts[c])} ({common.fmt_pct(counts[c] / total)})" for c in CLASSES] + [
        common.fmt_int(total)]


def test_distribution_table(results):
    dists = common.class_distributions(results)
    table = common.distribution_table(dists)
    assert list(table.columns) == ["Dağılım", *CLASSES, "Toplam"]
    assert list(table["Dağılım"]) == [d["spec"].title for d in dists]
    for (_, row), (_, _, kind, ref) in zip(table.iterrows(), DISTRIBUTIONS):
        assert list(row)[1:] == expected_table_row(expected_counts(results, kind, ref))


def test_imbalance_and_pct(results):
    counts = expected_counts(results, "run", "tum_veri")
    info = common.imbalance(counts)
    assert info["smallest_count"] == min(counts.values()) and info["largest_count"] == max(counts.values())
    assert info["ratio"] == pytest.approx(max(counts.values()) / min(counts.values()))
    assert common.fmt_pct(0.234) == "%23,4"
    assert common.fmt_pct(0.00231) == "%0,23"
    assert common.fmt_pct(1.0) == "%100,0"


def test_distribution_figure(results):
    dists = common.class_distributions(results)
    series = [(d["spec"].title, d["counts"]) for d in dists]
    fig = charts.class_distribution_figure(series, CLASSES, share=True)
    assert [t.name for t in fig.data] == [d["spec"].title for d in dists]
    for trace, dist in zip(fig.data, dists):
        assert list(trace.x) == list(CLASSES)
        assert sum(trace.y) == pytest.approx(100.0)
        assert list(trace.customdata[:, 0]) == [dist["counts"][c] for c in CLASSES]
        assert list(trace.text) == [common.fmt_pct(dist["counts"][c] / dist["total"]) for c in CLASSES]
    fig = charts.class_distribution_figure(series, CLASSES, share=False)
    assert fig.layout.yaxis.type == "log"
    assert list(fig.data[0].y) == [dists[0]["counts"][c] for c in CLASSES]


# --- Öznitelikler ve kolon grupları ---
def test_feature_table_is_features():
    table = common.feature_table()
    assert list(table["Öznitelik"]) == list(FEATURES)
    assert list(table["#"]) == list(range(1, len(FEATURES) + 1))
    assert not set(table["Öznitelik"]) & (FORBIDDEN_COLUMNS | EXCLUDED_FEATURES)
    assert not any(c.endswith(LIST_SUFFIXES) for c in table["Öznitelik"])
    assert "?" not in set(table["Grup"]) and "?" not in set(table["Açıklama"])   # her öznitelik tanımlı
    assert set(table["Grup"]) == set(common.FEATURE_GROUPS)


@pytest.mark.parametrize("name, measure, direction, stat", [
    ("network_packet-size_std_deviation", "packet-size", None, "std_deviation"),
    ("network_ips_dst_count", "ips", "dst", "count"),
    ("network_tcp-flags-syn_count", "tcp-flags-syn", None, "count"),
    ("network_tcp-flags_avg", "tcp-flags", None, "avg"),
    ("network_interval-packets", "interval-packets", None, None),
])
def test_describe_feature(name, measure, direction, stat):
    d = common.describe_feature(name)
    assert (d["measure"], d["direction"], d["stat"]) == (measure, direction, stat)
    assert d["group"] in common.FEATURE_GROUPS and d["description"]


def test_column_groups_rules():
    keys = [g.key for g in common.COLUMN_GROUPS]
    assert keys[0] == "feature" and common.COLUMN_GROUPS[0].in_model
    assert not any(g.in_model for g in common.COLUMN_GROUPS[1:])
    text = " ".join(g.columns for g in common.COLUMN_GROUPS)
    for column in FORBIDDEN_COLUMNS | EXCLUDED_FEATURES:        # her yasak kolon adıyla listelenir
        assert column in text
    assert common.column_group("network_ips_all") == "list"
    assert common.column_group("network_macs_dst_count") == "excluded"
    assert common.column_group("attacker_packets") == "leak"
    assert common.column_group("log_messages_count") == "log"
    assert common.column_group("bilinmeyen") == "other"


def test_column_groups_sample(sample_df):
    """Örnek CSV'nin bütün kolonları bir gruba düşer; modele girenler tam olarak FEATURES."""
    groups = common.column_groups(sample_df.columns)
    assert groups["feature"] == list(FEATURES)
    assert groups["other"] == []
    assert sum(len(v) for v in groups.values()) == len(sample_df.columns)
    assert groups["leak"] == sorted(LEAK_COLUMNS)
    for key, cols in groups.items():
        assert all(is_model_feature(c) == (key == "feature") for c in cols), key


# --- Sayfa (AppTest) ---
def open_page(monkeypatch=None, **paths):
    for name, value in paths.items():
        monkeypatch.setattr(common, name, value)
    at = AppTest.from_file(str(MAIN), default_timeout=APP_TIMEOUT).run()
    return at.switch_page(PAGE).run()


def frame_with(at, column) -> pd.DataFrame:
    found = [d.value for d in at.dataframe if column in d.value.columns]
    assert len(found) == 1, column
    return found[0]


def captions(at) -> str:
    return "\n".join(c.value for c in at.caption)


def plotly_spec(at) -> dict:
    charts_ = at.get("plotly_chart")
    assert len(charts_) == 1
    return json.loads(charts_[0].proto.spec)


def test_page_shows_json_distributions(results):
    at = open_page()
    assert not at.exception and not at.error and not at.warning and not at.info
    assert [t.value for t in at.title] == ["Veri seti"]

    table = frame_with(at, "Dağılım")
    assert list(table["Dağılım"]) == [s.title for s in common.DATASET_DISTRIBUTIONS]
    intro = [d.value for d in at.dataframe if list(d.value.columns) == ["Sınıf", "Açıklama"]]
    assert len(intro) == 1 and list(intro[0]["Sınıf"]) == list(CLASSES)   # sınıf tanıtım tablosu
    for (_, row), (_, _, kind, ref) in zip(table.iterrows(), DISTRIBUTIONS):
        assert list(row)[1:] == expected_table_row(expected_counts(results, kind, ref))

    spec = plotly_spec(at)
    assert [t["name"] for t in spec["data"]] == [s.title for s in common.DATASET_DISTRIBUTIONS]
    assert spec["layout"]["yaxis"]["type"] == "linear"
    text = captions(at)
    for _, _, kind, ref in DISTRIBUTIONS:
        source = results["runs"][ref]["source"] if kind == "run" else results["models"][ref]["source"]
        assert source in text and ref in text


def test_page_scale_switch():
    at = open_page()
    at.radio(key="dataset_dist_scale").set_value("Satır sayısı (log ölçek)").run()
    assert not at.exception
    assert plotly_spec(at)["layout"]["yaxis"]["type"] == "log"


def test_page_imbalance_text(results):
    at = open_page()
    md = "\n".join(m.value for m in at.markdown)
    assert "makro F1" in md
    for _, _, kind, ref in DISTRIBUTIONS:
        counts = expected_counts(results, kind, ref)
        info = common.imbalance(counts)
        assert common.fmt_pct(info["smallest_share"]) in md
        assert common.fmt_int(info["smallest_count"]) in md


def test_page_features_and_excluded():
    at = open_page()
    features = frame_with(at, "Öznitelik")
    assert list(features["Öznitelik"]) == list(FEATURES)
    assert len(at.table) == 1
    excluded = at.table[0].value
    assert list(excluded.columns) == ["Kolonlar", "Neden"]
    assert list(excluded.index) == [g.title for g in common.COLUMN_GROUPS if not g.in_model]
    assert "attacker_packets" in " ".join(excluded["Kolonlar"])
    md = "\n".join(m.value for m in at.markdown)
    assert f"{len(FEATURES)} sayısal ağ özniteliğini" in md


def test_page_sample_preview(results, sample_df):
    at = open_page()
    info = results["samples"][common.DEFAULT_SAMPLE]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Satır"] == common.fmt_int(len(sample_df)) == common.fmt_int(info["rows"])
    assert metrics["Kolon"] == common.fmt_int(len(sample_df.columns))
    assert metrics["Modele giren kolon"] == common.fmt_int(len(FEATURES))
    # JSON'daki örnek dağılımı dosyanın kendisiyle aynı ve sayfada yazılı
    file_counts = sample_df[TARGET_COLUMN].value_counts().to_dict()
    assert {c: file_counts.get(c, 0) for c in CLASSES} == {c: info["class_distribution"][c] for c in CLASSES}
    text = captions(at)
    assert all(m in text for m in info["from_holdout_of"]) and f"kat {info['holdout_fold']}" in text
    assert "modele girmez" in "\n".join(m.value for m in at.markdown)

    preview = frame_with(at, "device_name")
    assert list(preview.columns) == list(sample_df.columns)
    assert set(preview[TARGET_COLUMN]) == set(CLASSES)
    at.radio(key="dataset_sample_view").set_value("Yalnız modele giren öznitelikler").run()
    preview = frame_with(at, FEATURES[0])
    assert list(preview.columns) == list(FEATURES)
    at.radio(key="dataset_sample_view").set_value("Yalnız modele girmeyen kolonlar").run()
    preview = frame_with(at, "device_name")
    assert not set(preview.columns) & set(FEATURES) and "attacker_packets" in preview.columns


def test_page_without_results(monkeypatch, tmp_path):
    """JSON yoksa: tek hata (main.py), sayfada uyarı; öznitelikler ve örnek CSV yine görünür."""
    at = open_page(monkeypatch, RESULTS_JSON=tmp_path / "yok.json")
    assert not at.exception
    assert len(at.error) == 1
    assert len(at.warning) == 1 and "gösterilemiyor" in at.warning[0].value
    assert not at.get("plotly_chart")
    assert list(frame_with(at, "Öznitelik")["Öznitelik"]) == list(FEATURES)
    frame_with(at, "device_name")
    assert "ayrılan kat bilgisi gösterilemiyor" in captions(at)


def test_page_missing_sample(monkeypatch, tmp_path):
    """Örnek CSV yoksa Türkçe hata; sayfanın geri kalanı çalışır."""
    at = open_page(monkeypatch, DATA_DIR=tmp_path)
    assert not at.exception
    assert len(at.error) == 1 and "Örnek CSV bulunamadı" in at.error[0].value
    assert list(frame_with(at, "Öznitelik")["Öznitelik"]) == list(FEATURES)
    assert len(at.get("plotly_chart")) == 1


def test_page_missing_distribution(monkeypatch, tmp_path, results):
    """Bir dağılımın kaydı JSON'da yoksa tabloda 'Sonuç yok'; sayfa çökmez, sayı uydurulmaz."""
    data = json.loads(json.dumps(results))
    del data["runs"]["tum_veri"]
    at = open_page(monkeypatch, RESULTS_JSON=write_json(tmp_path, data))
    assert not at.exception and not at.error
    table = frame_with(at, "Dağılım")
    assert list(table.iloc[0])[1:] == [common.NO_RESULT] * (len(CLASSES) + 1)
    assert common.NO_RESULT in captions(at)
    assert [t["name"] for t in plotly_spec(at)["data"]] == [s.title for s in common.DATASET_DISTRIBUTIONS[1:]]
