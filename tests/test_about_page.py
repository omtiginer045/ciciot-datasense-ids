"""Hakkında sayfası (app/views/about.py) ve common.py'deki yardımcıları.

Beklenen sayılar koddan (`len(FEATURES)`, `BLOCK_SIZE`, `N_SPLITS`, `make_models`), model kartından ve
`requirements.txt`'ten okunur; testte sabit sayı yazılmaz.
"""
import json
import shutil
import sys

import pytest
from streamlit.testing.v1 import AppTest

from ciciot_ids import evaluate, model_io
from ciciot_ids.data import BLOCK_SIZE
from ciciot_ids.evaluate import N_SPLITS, SPLIT_SEED
from ciciot_ids.features import CLASSES, FEATURES, LEAK_COLUMNS
from conftest import REPO_ROOT

APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

MAIN = APP_DIR / "main.py"
PAGE = "views/about.py"
APP_TIMEOUT = 60
SOFTWARE_COLUMNS = ["Yazılım", "İstenen", "Model eğitiminde", "Bu ortamda", "Durum"]
DEMO_COLUMNS = ["Model", "Eğitim satırı", "Ayrılan kat", "Dosya (MB)"]


@pytest.fixture(scope="module")
def results():
    return common.read_results(common.RESULTS_JSON)


@pytest.fixture(scope="module")
def cards():
    return common.read_model_cards(common.MODELS_DIR)


# --- Künye, atıf, beyan ---
def test_dataset_sources_cover_datasets():
    assert [s.dataset for s in common.DATASET_SOURCES] == list(common.DATASET_LABELS)
    for src in common.DATASET_SOURCES:
        assert src.page_url.startswith("https://www.unb.ca/cic/datasets/")
        assert common.doi_url(src.doi) == f"https://doi.org/{src.doi}"
        assert src.citation and src.role


def test_identity_and_ai_statement():
    assert common.STUDENT == "Ömer Coşkun" and common.ADVISOR == "Ayhan İstanbullu"
    assert "Claude Code" in common.AI_STATEMENT and "Anthropic" in common.AI_STATEMENT
    for path in common.REPORT_FILES:
        assert (REPO_ROOT / path).is_file(), path


def test_step_placeholder_removed():
    assert not hasattr(common, "step_placeholder")


# --- Sürümler ---
def test_read_requirements_repo():
    pins = common.read_requirements()
    text = common.REQUIREMENTS_FILE.read_text(encoding="utf-8")
    for name, version in pins.items():
        assert f"{name}=={version}" in text.lower()
    assert {"scikit-learn", "numpy", "pandas", "streamlit", "plotly"} <= set(pins)


def test_read_requirements_parsing(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_text("# yorum\nNumPy==1.0  # satır sonu yorumu\n\n-e .\nfoo>=2\nbar == 3.1\n", encoding="utf-8")
    assert common.read_requirements(path) == {"numpy": "1.0", "bar": "3.1"}
    with pytest.raises(common.AppDataError, match="bulunamadı"):
        common.read_requirements(tmp_path / "yok.txt")


def test_read_python_requirement(tmp_path):
    assert common.read_python_requirement() is not None
    assert common.read_python_requirement(tmp_path / "yok.toml") is None


def test_card_versions(cards):
    versions = common.card_versions(cards)
    for card in cards["models"].values():
        for name, version in card["versions"].items():
            assert str(version) in versions[name.lower()].split(" / ")
    two = {"models": {"a": {"versions": {"numpy": "1"}}, "b": {"versions": {"numpy": "2"}}}}
    assert common.card_versions(two) == {"numpy": "1 / 2"}


def test_software_table(cards):
    pins = common.read_requirements()
    trained = common.card_versions(cards)
    table = common.software_table(pins, trained, ">=3.12")
    assert list(table.columns) == SOFTWARE_COLUMNS
    assert list(table["Yazılım"]) == ["Python", *pins]
    by_name = table.set_index("Yazılım")
    for name, version in pins.items():
        assert by_name.loc[name, "İstenen"] == version
        assert by_name.loc[name, "Model eğitiminde"] == trained.get(name, "—")
    assert by_name.loc["Python", "Model eğitiminde"] == trained[common.PYTHON_PACKAGE]
    assert by_name.loc["Python", "İstenen"].startswith(">=3.12")


def test_software_table_status():
    def fake(name):
        return {"python": "3.12.6", "numpy": "2.0", "pandas": None}.get(name)
    table = common.software_table({"numpy": "2.0", "pandas": "3.0"}, {"python": "3.12.6", "numpy": "1.9"},
                                  None, installed=fake).set_index("Yazılım")
    assert table.loc["Python", "Durum"] == common.VERSION_SAME
    assert table.loc["numpy", "Durum"] == common.VERSION_DIFFERENT          # kart farklı
    assert table.loc["pandas", "Bu ortamda"] == "kurulu değil"
    assert table.loc["pandas", "Durum"] == common.VERSION_DIFFERENT


# --- Hiperparametreler ve demo modelleri ---
def test_tuned_params():
    models = evaluate.make_models()
    for model in models.values():
        tuned = common.tuned_params(model)
        default = type(model)().get_params()
        assert tuned and all(default[k] != v for k, v in tuned.items())


def test_hyperparameter_table_matches_code_and_card(cards):
    table = common.hyperparameter_table()
    models = evaluate.make_models()
    assert list(table["Algoritma"]) == [common.MODEL_LABELS[n] for n in models]
    for (name, model), (_, row) in zip(models.items(), table.iterrows()):
        params, tuned = model.get_params(), common.tuned_params(model)
        for key in set(common.KEY_PARAMS[name]) | set(tuned):
            column = common.PARAMS_TUNED if key in tuned else common.PARAMS_DEFAULT
            assert f"`{key}={params[key]}`" in row[column].split(", ")
        # demo modellerinin kartı aynı hiperparametrelerle (rapordaki ayarlar; --set yok)
        for card in cards["models"].values():
            if common.card_algorithm(card) == name:
                card_params = card["model"]["params"]
                assert all(card_params[k] == v for k, v in tuned.items())


def test_demo_model_table(cards):
    table = common.demo_model_table(cards)
    assert list(table["Model"]) == list(cards["models"])
    for (_, row), card in zip(table.iterrows(), cards["models"].values()):
        split, data = card["split"], card["training_data"]
        assert row["Eğitim satırı"] == common.fmt_int(data["train_rows"])
        assert row["Ayrılan kat satırı"] == common.fmt_int(data["holdout_rows"])
        assert row["Ayrılan kat"] == f"{split['holdout_fold']}. kat ({split['n_splits']} kattan)"
        assert split["n_splits"] == N_SPLITS and split["block_size"] == BLOCK_SIZE
        assert row["Dosya (MB)"] == common.fmt_decimal(card["file_size_mb"])
        assert row["Eğitim seti"] == common.dataset_label(card["dataset"])


def test_read_model_cards_errors(tmp_path):
    with pytest.raises(common.AppDataError, match="Model kartı bulunamadı"):
        common.read_model_cards(tmp_path)
    model_io.card_path(tmp_path).write_text("{bozuk", encoding="utf-8")
    with pytest.raises(common.AppDataError, match="okunamadı"):
        common.read_model_cards(tmp_path)
    model_io.card_path(tmp_path).write_text('{"models": {}}', encoding="utf-8")
    with pytest.raises(common.AppDataError, match="kayıtlı model yok"):
        common.read_model_cards(tmp_path)


def test_excluded_column_groups():
    groups = common.excluded_column_groups()
    assert groups and all(not g.in_model for g in groups)
    assert any(c in g.columns for g in groups for c in LEAK_COLUMNS)


# --- Sayfa (AppTest) ---
def open_page():
    at = AppTest.from_file(str(MAIN), default_timeout=APP_TIMEOUT).run()
    return at.switch_page(PAGE).run()


def page_text(at) -> str:
    """Sayfanın ana bölümündeki Markdown ve açıklama metinleri, birleştirilmiş."""
    return "\n".join([m.value for m in at.main.markdown] + [c.value for c in at.main.caption])


def table_with(at, columns):
    found = [d.value for d in at.dataframe if set(columns) <= set(d.value.columns)]
    assert len(found) == 1, columns
    return found[0]


def test_page_opens(results, cards):
    at = open_page()
    assert not at.exception and not at.error and not at.warning
    assert len(at.info) == 0
    assert [t.value for t in at.title] == ["Hakkında"]
    text = page_text(at)
    # künye
    for value in (common.STUDENT, common.ADVISOR, common.UNIVERSITY, common.DEPARTMENT):
        assert value in text
    # koddan gelen sayılar
    assert f"**{len(FEATURES)} sayısal özniteliği**" in text
    assert f"**{BLOCK_SIZE} pencere bir grup**" in text
    assert f"**{N_SPLITS} kata**" in text and f"`random_state={SPLIT_SEED}`" in text
    assert f"**{len(CLASSES)} sınıflı makro F1**" in text
    assert common.EMPTY_WINDOW_COLUMN in text
    # JSON'dan: benign örneklemi
    benign = results["runs"][common.HEADLINE_RUNS[common.SCENARIO_WITHIN]]["class_distribution_2023"]["benign"]
    assert f"{common.fmt_int(benign)} satıra örneklendi" in text
    # atıflar
    for src in common.DATASET_SOURCES:
        assert src.page_url in text and common.doi_url(src.doi) in text
    # sınırlar: JSON'daki notlar ve sonucu olmayan deney
    for key in ("cross_models", "cross_report_difference"):
        assert results["notes"][key] in text
    for item in results["missing"]:
        assert item["note"] in text
    # yapay zekâ beyanı
    assert common.AI_STATEMENT.split("\n\n")[0] in text
    # tablolar
    assert at.table[0].value.equals(common.hyperparameter_table())
    assert table_with(at, DEMO_COLUMNS).equals(common.demo_model_table(cards))
    software = table_with(at, SOFTWARE_COLUMNS)
    expected = common.software_table(common.read_requirements(), common.card_versions(cards),
                                     common.read_python_requirement())
    assert software.equals(expected)
    trained = common.card_versions(cards)
    assert software.set_index("Yazılım").loc["scikit-learn", "Model eğitiminde"] == trained["scikit-learn"]
    # diğer sayfalara bağlantılar (kendisi hariç)
    links = at.get("page_link")
    assert len(links) == len(common.PAGES) - 1


def test_page_missing_results(monkeypatch, tmp_path):
    """Sonuç JSON'u yoksa: main.py'nin tek hatası + sayfada tek uyarı; JSON'a bağlı olmayan bölümler görünür."""
    monkeypatch.setattr(common, "RESULTS_JSON", tmp_path / "sonuclar_arayuz.json")
    at = open_page()
    assert not at.exception
    assert len(at.error) == 1
    assert len(at.warning) == 1 and "sonuç dosyası okunamadı" in at.warning[0].value
    text = page_text(at)
    assert f"**{len(FEATURES)} sayısal özniteliği**" in text and f"**{BLOCK_SIZE} pencere bir grup**" in text
    assert "satıra örneklendi" not in text
    for src in common.DATASET_SOURCES:
        assert common.doi_url(src.doi) in text
    assert common.AI_STATEMENT.split("\n\n")[0] in text
    assert table_with(at, SOFTWARE_COLUMNS) is not None
    assert table_with(at, DEMO_COLUMNS) is not None


def test_page_missing_model_card(monkeypatch, tmp_path):
    """Model kartı yoksa: demo modelleri ve sürüm bölümlerinde Türkçe hata; sayfanın geri kalanı görünür."""
    monkeypatch.setattr(common, "MODELS_DIR", tmp_path)
    at = open_page()
    assert not at.exception
    assert len(at.main.error) == 2
    assert all("Model kartı bulunamadı" in e.value for e in at.main.error)
    text = page_text(at)
    assert f"**{len(FEATURES)} sayısal özniteliği**" in text
    assert common.AI_STATEMENT.split("\n\n")[0] in text
    assert not at.dataframe


def test_page_broken_card_copy(monkeypatch, tmp_path, cards):
    """Kartta bir modelin sürümü farklıysa sürüm tablosu bunu 'a / b' ve 'farklı' olarak gösterir."""
    shutil.copy(model_io.card_path(common.MODELS_DIR), tmp_path / model_io.CARD_FILE)
    data = json.loads((tmp_path / model_io.CARD_FILE).read_text(encoding="utf-8"))
    first = next(iter(data["models"]))
    data["models"][first]["versions"]["numpy"] = "0.0.0"
    (tmp_path / model_io.CARD_FILE).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(common, "MODELS_DIR", tmp_path)
    at = open_page()
    assert not at.exception
    row = table_with(at, SOFTWARE_COLUMNS).set_index("Yazılım").loc["numpy"]
    assert "0.0.0" in row["Model eğitiminde"].split(" / ")
    assert row["Durum"] == common.VERSION_DIFFERENT
