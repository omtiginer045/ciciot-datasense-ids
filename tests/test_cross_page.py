"""Çapraz karşılaştırma sayfası (app/views/cross.py) ve yardımcıları (common.cross_summary_table vb.) testleri.

Beklenen sayılar sonuç JSON'undan okunur (kod ve testte sabit skor yazılmaz). Kayıtlar testte bağımsız
seçilir: set içi `benign_150k`, çapraz `capraz_150k`; sıra yön × algoritma (RandomForest, HistGB).
"""
import json
import sys

import pytest
from streamlit.testing.v1 import AppTest

from ciciot_ids.features import CLASSES
from conftest import REPO_ROOT

APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import charts  # noqa: E402
import common  # noqa: E402

MAIN = APP_DIR / "main.py"
PAGE = "views/cross.py"
APP_TIMEOUT = 60
WITHIN_RUN, CROSS_RUN = "benign_150k", "capraz_150k"
MODELS = ["RandomForest", "HistGB"]
DIRECTIONS = [
    ("set_ici", "CICIoT2023", "CICIoT2023"),
    ("capraz", "CICIoT2023", "CICIoT2025"),
    ("capraz", "CICIoT2025", "CICIoT2023"),
    ("set_ici", "CICIoT2025", "CICIoT2025"),
]
SUMMARY_COLUMNS = ["Yön", "Algoritma", "Makro F1", "İkili F1", "Doğruluk", "Test satırı", "Kaynak"]


@pytest.fixture(scope="module")
def results():
    return common.read_results(common.RESULTS_JSON)


def expected_record(results, scenario, train, test, model):
    """Testin kendi seçimi (find_record'dan bağımsız): JSON listelerinde doğrudan arar."""
    run = WITHIN_RUN if scenario == "set_ici" else CROSS_RUN
    found = [r for r in results["within_cv"] + results["cross"]
             if (r["scenario"], r["train"], r["test"], r["model"], r["run"]) == (scenario, train, test, model, run)]
    assert len(found) <= 1
    return found[0] if found else None


def expected_rows(results):
    """(yön, algoritma, kayıt) üçlüleri: yön sırası DIRECTIONS, her yönde MODELS sırası."""
    return [((s, tr, te), m, expected_record(results, s, tr, te, m)) for s, tr, te in DIRECTIONS for m in MODELS]


# --- Yardımcılar ---
def test_selection_is_explicit():
    assert list(common.MODEL_LABELS) == MODELS
    assert common.HEADLINE_RUNS == {"set_ici": WITHIN_RUN, "capraz": CROSS_RUN}
    assert list(common.HEADLINE_DIRECTIONS) == DIRECTIONS


def test_comparison_rows(results):
    rows = common.comparison_rows(results)
    expected = expected_rows(results)
    assert len(rows) == len(expected)
    for row, (direction, model, record) in zip(rows, expected):
        assert (row["scenario"], row["train"], row["test"]) == direction
        assert row["model"] == model
        assert row["record"] is record
    available = common.available_rows(results)
    assert [r["record"]["id"] for r in available] == [rec["id"] for _, _, rec in expected if rec is not None]
    assert all(r["model"] == "HistGB" for r in common.available_rows(results, "HistGB"))


def test_cross_summary_table(results):
    table = common.cross_summary_table(results)
    assert list(table.columns) == SUMMARY_COLUMNS
    expected = expected_rows(results)
    assert len(table) == len(expected)
    for (_, row), ((scenario, train, test), model, record) in zip(table.iterrows(), expected):
        assert row["Yön"] == common.direction_label(scenario, train, test)
        assert row["Algoritma"] == common.MODEL_LABELS[model]
        if record is None:
            assert (row["Makro F1"], row["İkili F1"], row["Doğruluk"]) == (common.NO_RESULT,) * 3
            assert row["Test satırı"] == "—"
        else:
            s = record["scores"]
            assert row["Makro F1"] == common.fmt_score(s["macro_f1"])
            assert row["İkili F1"] == common.fmt_score(s["binary_f1"])
            assert row["Doğruluk"] == common.fmt_score(s["accuracy"])
            assert row["Test satırı"] == common.fmt_int(s["n_test"])
            assert row["Kaynak"] == record["source"]
    # 2025 → 2025 set içi sonuç yok (JSON'da `missing`)
    assert common.find_missing(results, "set_ici", "CICIoT2025", "CICIoT2025") is not None
    missing = table[table["Yön"] == common.direction_label("set_ici", "CICIoT2025", "CICIoT2025")]
    assert len(missing) == len(MODELS) and set(missing["Makro F1"]) == {common.NO_RESULT}


def test_fmt_delta():
    assert common.fmt_delta(0.25) == "+" + common.fmt_score(0.25)
    assert common.fmt_delta(-0.25) == "−" + common.fmt_score(0.25)
    assert common.fmt_delta(0.0) == "+" + common.fmt_score(0.0)


@pytest.mark.parametrize("model", MODELS)
def test_cross_pairs_reference(results, model):
    pairs = {(p["row"]["train"], p["row"]["test"]): p for p in common.cross_pairs(results, model)}
    assert set(pairs) == {("CICIoT2023", "CICIoT2025"), ("CICIoT2025", "CICIoT2023")}
    within_2023 = expected_record(results, "set_ici", "CICIoT2023", "CICIoT2023", model)
    # 2025 → 2023: aynı test seti (2023 set içi); 2023 → 2025: 2025 set içi yok → aynı eğitim seti (2023 set içi)
    same_test = pairs[("CICIoT2025", "CICIoT2023")]
    assert same_test["ref"]["record"] is within_2023 and same_test["basis"] == common.BASIS_SAME_TEST
    same_train = pairs[("CICIoT2023", "CICIoT2025")]
    assert same_train["ref"]["record"] is within_2023 and same_train["basis"] == common.BASIS_SAME_TRAIN
    for p in pairs.values():
        assert p["row"]["record"] is expected_record(results, "capraz", p["row"]["train"], p["row"]["test"], model)


def expected_status(ratios):
    if all(r >= common.KEEP_RATIO for r in ratios):
        return common.TRANSFER_KEEP
    if all(r < common.LOSS_RATIO for r in ratios):
        return common.TRANSFER_LOSS
    return common.TRANSFER_MIXED


@pytest.mark.parametrize("model", MODELS)
def test_class_transfer_and_table(results, model):
    within = expected_record(results, "set_ici", "CICIoT2023", "CICIoT2023", model)["scores"]["per_class_f1"]
    crosses = [expected_record(results, "capraz", tr, te, model)["scores"]["per_class_f1"]
               for tr, te in (("CICIoT2023", "CICIoT2025"), ("CICIoT2025", "CICIoT2023"))]
    transfer = common.class_transfer(results, model)
    assert [t["class"] for t in transfer] == list(CLASSES)
    table = common.class_f1_table(results, model)
    assert list(table["Sınıf"]) == list(CLASSES)
    for t, (_, row) in zip(transfer, table.iterrows()):
        c = t["class"]
        ratios = [cross[c] / within[c] for cross in crosses]
        assert t["ratios"] == pytest.approx(ratios)
        assert t["status"] == expected_status(ratios)
        assert row["Durum"] == t["status"]
        assert row[f"F1 {common.arrow_label('CICIoT2023', 'CICIoT2023')}"] == common.fmt_score(within[c])
        assert row[f"F1 {common.arrow_label('CICIoT2025', 'CICIoT2023')}"] == common.fmt_score(crosses[1][c])
        assert row[f"Korunma {common.arrow_label('CICIoT2025', 'CICIoT2023')}"] == common.fmt_pct(ratios[1])
    # Sonucu olmayan yön (2025 → 2025) tabloda kolon olarak yer almaz
    assert not any("2025 → 2025" in col for col in table.columns)


def test_class_transfer_without_within(results):
    """Set içi sonuç yoksa oran hesaplanmaz: durum 'karşılaştırılamaz' (sayı uydurulmaz)."""
    data = dict(results, within_cv=[])
    transfer = common.class_transfer(data, "RandomForest")
    assert all(t["status"] == common.TRANSFER_UNKNOWN and set(t["ratios"]) == {None} for t in transfer)
    table = common.class_f1_table(data, "RandomForest")
    assert all(set(table[col]) == {"—"} for col in table.columns if col.startswith("Korunma"))


def test_attack_breakdown_synthetic():
    # satır = gerçek (benign, recon, mitm, web, bruteforce); sayılar elle seçilmiş örnek
    conf = [[8, 1, 1, 0, 0],
            [2, 6, 2, 0, 0],
            [0, 0, 10, 0, 0],
            [5, 0, 0, 5, 0],
            [0, 0, 0, 0, 0]]
    parts = common.attack_breakdown(conf)
    assert parts["false_alarm"] == pytest.approx(2 / 10)
    assert parts["detected"] == pytest.approx((8 + 10 + 5) / 30)
    assert parts["correct_type"] == pytest.approx((6 + 10 + 5) / 30)
    assert parts["wrong_type"] == pytest.approx(2 / 30)


def test_attack_breakdown_matches_binary_f1(results):
    """Karışıklık matrisinden kurulan ikili sayımlar, kayıttaki ikili F1'i verir (bağımsız denetim)."""
    for record in results["within_cv"] + results["cross"]:
        conf = record["scores"]["confusion"]
        b = CLASSES.index("benign")
        attack_rows = sum(sum(conf[i]) for i in range(len(CLASSES)) if i != b)
        parts = common.attack_breakdown(conf)
        tp = parts["detected"] * attack_rows
        fp = parts["false_alarm"] * sum(conf[b])
        fn = attack_rows - tp
        assert 2 * tp / (2 * tp + fp + fn) == pytest.approx(record["scores"]["binary_f1"], abs=1e-4), record["id"]


def test_binary_macro_table(results):
    table = common.binary_macro_table(results, "RandomForest")
    rows = [rec for (_, model, rec) in expected_rows(results) if model == "RandomForest" and rec is not None]
    assert len(table) == len(rows)
    for (_, row), record in zip(table.iterrows(), rows):
        s = record["scores"]
        parts = common.attack_breakdown(s["confusion"])
        assert row["Makro F1"] == common.fmt_score(s["macro_f1"])
        assert row["İkili F1"] == common.fmt_score(s["binary_f1"])
        assert row["İkili − makro"] == common.fmt_delta(s["binary_f1"] - s["macro_f1"])
        assert row["Yanlış alarm"] == common.fmt_pct(parts["false_alarm"])


def test_confusion_summary_synthetic():
    conf = [[8, 1, 1, 0, 0],
            [2, 6, 2, 0, 0],
            [0, 0, 10, 0, 0],
            [5, 0, 0, 5, 0],
            [0, 0, 0, 0, 0]]
    table = common.confusion_summary(conf)
    assert list(table["Gerçek sınıf"]) == list(CLASSES)
    assert list(table["Doğru tahmin"]) == [common.fmt_pct(0.8), common.fmt_pct(0.6), common.fmt_pct(1.0),
                                           common.fmt_pct(0.5), "—"]
    assert table["En sık yanlış tahmin"][3] == f"benign ({common.fmt_pct(0.5)})"
    assert table["En sık yanlış tahmin"][2] == "—"


def test_cross_test_distributions(results):
    dists = common.cross_test_distributions(results)
    assert [d["dataset"] for d in dists] == ["CICIoT2023", "CICIoT2025"]
    for d in dists:
        records = [rec for (_, _, test), _, rec in expected_rows(results) if test == d["dataset"] and rec]
        assert d["records"] == [r["id"] for r in records]
        for r in records:
            assert d["counts"] == {c: r["support"][c] for c in CLASSES}
        assert d["total"] == records[0]["scores"]["n_test"]
        assert d["attack_share"] == pytest.approx(1 - d["counts"]["benign"] / d["total"])


def test_cross_test_distributions_mismatch(results):
    data = json.loads(json.dumps(results))
    record = next(r for r in data["cross"] if r["test"] == "CICIoT2023")
    record["support"]["benign"] += 1
    with pytest.raises(common.AppDataError, match="sınıf dağılımı"):
        common.cross_test_distributions(data)


def test_cross_distribution_table(results):
    dists = common.cross_test_distributions(results)
    table = common.cross_distribution_table(dists)
    assert list(table["Sınıf"]) == [*CLASSES, "Toplam", "Saldırı payı"]
    for d in dists:
        col = list(table[common.dataset_label(d["dataset"])])
        assert col[:len(CLASSES)] == [common.count_share(d["counts"][c], d["total"]) for c in CLASSES]
        assert col[len(CLASSES):] == [common.fmt_int(d["total"]), common.fmt_pct(d["attack_share"])]


def test_score_bars_figure():
    fig = charts.score_bars_figure(["a", "b"], [("s1", [0.5, 0.25]), ("s2", [1.0, 0.0])], "X", title="T")
    assert [t.name for t in fig.data] == ["s1", "s2"]
    assert list(fig.data[0].text) == [common.fmt_score(0.5), common.fmt_score(0.25)]
    assert fig.layout.barmode == "group" and fig.layout.xaxis.title.text == "X"
    with pytest.raises(ValueError, match="değer"):
        charts.score_bars_figure(["a", "b"], [("s1", [0.5])], "X")


# --- Sayfa (AppTest) ---
def open_page():
    at = AppTest.from_file(str(MAIN), default_timeout=APP_TIMEOUT).run()
    return at.switch_page(PAGE).run()


def table_with(at, columns):
    """Kolon kümesiyle seçilen dataframe (sayfada aynı kolonu taşıyan birden çok tablo olabilir)."""
    found = [d.value for d in at.dataframe if set(columns) <= set(d.value.columns)]
    assert len(found) == 1, columns
    return found[0]


def chart_specs(at):
    return [json.loads(c.proto.spec) for c in at.get("plotly_chart")]


def chart_titled(at, prefix):
    found = [s for s in chart_specs(at) if (s["layout"].get("title") or {}).get("text", "").startswith(prefix)]
    assert len(found) == 1, prefix
    return found[0]


def test_page_opens(results):
    at = open_page()
    assert not at.exception and not at.error and not at.warning
    assert len(at.info) == 0
    assert [t.value for t in at.title] == ["Çapraz karşılaştırma"]
    summary = table_with(at, SUMMARY_COLUMNS)
    assert summary.equals(common.cross_summary_table(results))
    assert any(common.NO_RESULT in c.value and "2025 → 2025" in c.value for c in at.caption)
    # sınıf F1 grafiği: öntanımlı RandomForest; her yön bir seri, metinler fmt_score
    spec = chart_titled(at, "Sınıf bazında F1")
    rows = [rec for (_, model, rec) in expected_rows(results) if model == "RandomForest" and rec]
    assert [t["name"] for t in spec["data"]] == [common.direction_label(r["scenario"], r["train"], r["test"]) for r in rows]
    for trace, record in zip(spec["data"], rows):
        assert trace["text"] == [common.fmt_score(record["scores"]["per_class_f1"][c]) for c in CLASSES]
    # notlar JSON'dan
    for key in ("cross_models", "cross_report_difference"):
        assert any(results["notes"][key] in m.value for m in at.markdown)


def test_page_algorithm_switch(results):
    at = open_page()
    before = chart_titled(at, "Sınıf bazında F1")
    at.radio(key="cross_model").set_value("HistGB").run()
    assert not at.exception and not at.error
    after = chart_titled(at, "Sınıf bazında F1")
    assert after != before
    assert common.MODEL_LABELS["HistGB"] in after["layout"]["title"]["text"]
    record = expected_record(results, "capraz", "CICIoT2025", "CICIoT2023", "HistGB")
    trace = next(t for t in after["data"] if t["name"] == common.direction_label("capraz", "CICIoT2025", "CICIoT2023"))
    assert trace["text"] == [common.fmt_score(record["scores"]["per_class_f1"][c]) for c in CLASSES]
    table = table_with(at, ["Durum"])
    assert table.equals(common.class_f1_table(results, "HistGB"))


def test_page_confusion_selection(results):
    at = open_page()
    left, right = at.selectbox(key="cross_cm_left"), at.selectbox(key="cross_cm_right")
    assert left.value == expected_record(results, "set_ici", "CICIoT2023", "CICIoT2023", "RandomForest")["id"]
    assert right.value == expected_record(results, "capraz", "CICIoT2025", "CICIoT2023", "RandomForest")["id"]
    heat_titles = [s["layout"]["title"]["text"] for s in chart_specs(at) if s["data"][0]["type"] == "heatmap"]
    assert len(heat_titles) == 2
    new = expected_record(results, "capraz", "CICIoT2023", "CICIoT2025", "HistGB")
    at.selectbox(key="cross_cm_right").set_value(new["id"]).run()
    assert not at.exception and not at.error
    heats = [s for s in chart_specs(at) if s["data"][0]["type"] == "heatmap"]
    assert heats[0]["layout"]["title"]["text"] == heat_titles[0]
    assert heats[1]["layout"]["title"]["text"] != heat_titles[1]
    assert "2023 → 2025" in heats[1]["layout"]["title"]["text"]
    # sayı gösterimi: z değerleri kayıttaki karışıklık matrisi
    at.radio(key="cross_cm_scale").set_value("Satır sayısı").run()
    heats = [s for s in chart_specs(at) if s["data"][0]["type"] == "heatmap"]
    assert heats[1]["data"][0]["text"][0] == [str(v) for v in new["scores"]["confusion"][0]]


def test_page_missing_results(monkeypatch, tmp_path):
    """Sonuç JSON'u yoksa: main.py'nin tek hatası + sayfada uyarı (ikinci st.error yok)."""
    monkeypatch.setattr(common, "RESULTS_JSON", tmp_path / "sonuclar_arayuz.json")
    at = open_page()
    assert not at.exception
    assert len(at.error) == 1
    assert len(at.warning) == 1 and "sonuç dosyası okunamadı" in at.warning[0].value
    assert not at.dataframe and not at.get("plotly_chart")


def test_page_distribution_error(monkeypatch, tmp_path, results):
    """Aynı test setinin dağılımı kayıtlar arasında farklıysa yalnız o bölümde Türkçe hata; sayfa çökmez."""
    data = json.loads(json.dumps(results))
    next(r for r in data["cross"] if r["test"] == "CICIoT2023")["support"]["benign"] += 1
    path = tmp_path / "sonuclar_arayuz.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(common, "RESULTS_JSON", path)
    at = open_page()
    assert not at.exception
    assert len(at.main.error) == 1 and "sınıf dağılımı" in at.main.error[0].value
    assert table_with(at, SUMMARY_COLUMNS).equals(common.cross_summary_table(data))
