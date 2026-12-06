"""Ana sayfa (app/views/home.py) ve sonuç kaydı yardımcıları (common.find_record vb.) testleri.

Beklenen sayılar sonuç JSON'undan okunur (kod ve testte sabit skor yazılmaz). Hangi kayıtların
gösterildiği testte de açıkça yazılır: set içi `benign_150k`, çapraz `capraz_150k`, RandomForest.
"""
import json
import sys

import pytest
from streamlit.testing.v1 import AppTest

from conftest import REPO_ROOT

APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

MAIN = APP_DIR / "main.py"
APP_TIMEOUT = 60
WITHIN_RUN, CROSS_RUN, MODEL = "benign_150k", "capraz_150k", "RandomForest"
# (senaryo, eğitim, test): kartların sırası
DIRECTIONS = [
    ("set_ici", "CICIoT2023", "CICIoT2023"),
    ("capraz", "CICIoT2023", "CICIoT2025"),
    ("capraz", "CICIoT2025", "CICIoT2023"),
    ("set_ici", "CICIoT2025", "CICIoT2025"),
]


@pytest.fixture(scope="module")
def results():
    return common.read_results(common.RESULTS_JSON)


def expected_record(results, scenario, train, test, model=MODEL):
    """Testin kendi seçimi (find_record'dan bağımsız): JSON listelerinde doğrudan arar."""
    run = WITHIN_RUN if scenario == "set_ici" else CROSS_RUN
    found = [r for r in results["within_cv"] + results["cross"]
             if (r["scenario"], r["train"], r["test"], r["model"], r["run"]) == (scenario, train, test, model, run)]
    assert len(found) <= 1
    return found[0] if found else None


# --- Yardımcılar ---
def test_headline_selection_is_explicit():
    assert common.HEADLINE_MODEL == MODEL
    assert common.HEADLINE_RUNS == {"set_ici": WITHIN_RUN, "capraz": CROSS_RUN}
    assert list(common.HEADLINE_DIRECTIONS) == DIRECTIONS


def test_find_record_every_record(results):
    for record in results["within_cv"] + results["cross"]:
        got = common.find_record(results, record["scenario"], record["train"], record["test"],
                                 record["model"], record["run"])
        assert got is record


def test_find_record_needs_run_when_ambiguous(results):
    # 2023 set içi RandomForest iki koşuda var (benign_150k, tum_veri): koşu verilmeli
    runs = {r["run"] for r in results["within_cv"]
            if (r["train"], r["test"], r["model"]) == ("CICIoT2023", "CICIoT2023", MODEL)}
    assert len(runs) > 1
    with pytest.raises(common.AppDataError, match="koşu"):
        common.find_record(results, "set_ici", "CICIoT2023", "CICIoT2023", MODEL)


def test_find_record_and_missing_2025_within(results):
    assert common.find_record(results, "set_ici", "CICIoT2025", "CICIoT2025", MODEL) is None
    item = common.find_missing(results, "set_ici", "CICIoT2025", "CICIoT2025")
    assert item is not None and item["note"]
    assert common.find_missing(results, "set_ici", "CICIoT2023", "CICIoT2023") is None


@pytest.mark.parametrize("model", ["RandomForest", "HistGB"])
def test_headline_rows(results, model):
    rows = common.headline_rows(results, model)
    assert [(r["scenario"], r["train"], r["test"]) for r in rows] == DIRECTIONS
    for row in rows:
        assert row["record"] is expected_record(results, row["scenario"], row["train"], row["test"], model)
    assert rows[-1]["record"] is None and rows[-1]["missing"] is not None
    assert [r["label"] for r in rows] == ["Set içi · 2023 → 2023", "Çapraz · 2023 → 2025",
                                          "Çapraz · 2025 → 2023", "Set içi · 2025 → 2025"]


def test_formatting():
    assert common.fmt_score(0.7) == "0,700"
    assert common.fmt_score(0.44526) == "0,445"
    assert common.fmt_score(None) == common.NO_RESULT == "Sonuç yok"
    assert common.fmt_int(150000) == "150.000"
    assert common.fmt_int(1617) == "1.617"


# --- Ana sayfa (AppTest) ---
def run_home(monkeypatch=None, results_path=None):
    if results_path is not None:
        monkeypatch.setattr(common, "RESULTS_JSON", results_path)
    return AppTest.from_file(str(MAIN), default_timeout=APP_TIMEOUT).run()


def captions(at) -> str:
    return "\n".join(c.value for c in at.caption)


def page_links(at) -> list:
    return at.get("page_link")


def test_home_shows_json_numbers(results):
    at = run_home()
    assert not at.exception and not at.error
    assert [t.value for t in at.title] == [common.PROJECT_TITLE]
    assert not at.info                                       # iskelet notu kalktı

    metrics = {m.label: m.value for m in at.metric}
    text = captions(at)
    for scenario, train, test in DIRECTIONS:
        label = common.direction_label(scenario, train, test)
        record = expected_record(results, scenario, train, test)
        if record is None:
            assert metrics[label] == "Sonuç yok"
            assert common.find_missing(results, scenario, train, test)["note"] in text
        else:
            assert metrics[label] == common.fmt_score(record["scores"]["macro_f1"])
            assert f"İkili F1: {common.fmt_score(record['scores']['binary_f1'])}" in text
    assert len(metrics) == len(DIRECTIONS)

    # Seçimin etiketi: koşular ve benign örneklemi (JSON'dan)
    benign = results["runs"][WITHIN_RUN]["class_distribution_2023"]["benign"]
    assert WITHIN_RUN in text and CROSS_RUN in text and common.fmt_int(benign) in text
    assert "RandomForest" in text
    assert results["notes"]["cross_models"] in text


def test_home_table_both_models(results):
    at = run_home()
    df = at.dataframe[0].value
    assert list(df.columns) == ["Yön", "Algoritma", "Makro F1", "İkili F1", "Kaynak"]
    assert len(df) == 2 * len(DIRECTIONS)
    for _, row in df.iterrows():
        model = {v: k for k, v in common.MODEL_LABELS.items()}[row["Algoritma"]]
        direction = DIRECTIONS[[common.direction_label(*d) for d in DIRECTIONS].index(row["Yön"])]
        record = expected_record(results, *direction, model=model)
        if record is None:
            assert (row["Makro F1"], row["İkili F1"], row["Kaynak"]) == ("Sonuç yok", "Sonuç yok", "—")
        else:
            assert row["Makro F1"] == common.fmt_score(record["scores"]["macro_f1"])
            assert row["İkili F1"] == common.fmt_score(record["scores"]["binary_f1"])
            assert row["Kaynak"] == record["source"]


def test_home_comment_matches_numbers(results):
    """Kısa yorum yalnızca iki çapraz yön de set içinin altındaysa yazılır; sayılar JSON'dan."""
    at = run_home()
    md = "\n".join(m.value for m in at.markdown)
    within = expected_record(results, *DIRECTIONS[0])["scores"]["macro_f1"]
    crosses = [expected_record(results, *d)["scores"]["macro_f1"] for d in DIRECTIONS[1:3]]
    if all(c < within for c in crosses):
        assert "zayıf genelleşiyor" in md
        for value in [within, *crosses]:
            assert common.fmt_score(value) in md
    else:
        assert "zayıf genelleşiyor" not in md


def test_home_page_links():
    at = run_home()
    links = page_links(at)
    assert len(links) == len(common.PAGES) - 1
    labels = [link.proto.label for link in links]
    assert labels == [spec.title for spec in common.PAGES[1:]]


def test_home_missing_record(monkeypatch, tmp_path, results):
    """Bir çapraz kayıt JSON'da yoksa kart 'Sonuç yok' der, yorum yazılmaz, sayfa çökmez."""
    data = json.loads(json.dumps(results))
    target = expected_record(results, *DIRECTIONS[1])
    data["cross"] = [r for r in data["cross"] if r["id"] != target["id"]]
    path = tmp_path / "sonuclar_arayuz.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    at = run_home(monkeypatch, path)
    assert not at.exception and not at.error
    metrics = {m.label: m.value for m in at.metric}
    assert metrics[common.direction_label(*DIRECTIONS[1])] == "Sonuç yok"
    assert "Bu deney için sonuç kaydı bulunamadı." in captions(at)
    assert "zayıf genelleşiyor" not in "\n".join(m.value for m in at.markdown)


def test_home_without_results(monkeypatch, tmp_path):
    """Sonuç JSON'u yoksa: tek hata (main.py), ana sayfada uyarı; tanıtım ve bağlantılar yine görünür."""
    at = run_home(monkeypatch, tmp_path / "yok.json")
    assert not at.exception
    assert len(at.error) == 1
    assert len(at.warning) == 1 and "gösterilemiyor" in at.warning[0].value
    assert not at.metric and not at.dataframe
    assert "Araştırma sorusu" in "\n".join(m.value for m in at.markdown)
    assert len(page_links(at)) == len(common.PAGES) - 1
