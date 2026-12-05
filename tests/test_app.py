"""Arayüz (app/) testleri: ortak modül, grafik yardımcısı ve AppTest ile sayfa duman testleri.

Yalnızca repodaki dosyalar kullanılır (sonuç JSON'u, model kartı, modeller, örnek CSV).
Beklenen sayılar dosyalardan okunur. Büyük RF dosyası testlerde bir kez yüklenir.
"""
import json
import shutil
import sys

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from ciciot_ids import model_io
from ciciot_ids.features import CLASSES
from conftest import REPO_ROOT

APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import charts  # noqa: E402
import common  # noqa: E402

MAIN = APP_DIR / "main.py"
# (sayfa dosyası, beklenen başlık): common.PAGES sırasıyla. Ana sayfanın başlığı proje adıdır.
PAGES = [(common.page_path(spec), common.PROJECT_TITLE if i == 0 else spec.title)
         for i, spec in enumerate(common.PAGES)]
EXPECTED_PAGE_TITLES = ["Ana sayfa", "Veri seti", "Model testi", "Çapraz karşılaştırma", "Hakkında"]
FILLED_PAGES = {"home.py", "dataset.py", "model_test.py", "cross.py"}   # içeriği yazılmış (iskelet notu kalkmış) sayfalar
APP_TIMEOUT = 60  # ilk çalıştırmada scikit-learn/plotly içe aktarımı birkaç saniye sürebilir


@pytest.fixture(scope="module")
def results():
    return common.read_results(common.RESULTS_JSON)


# --- Yollar ---
def test_paths_point_to_repo_files():
    assert common.REPO_ROOT == REPO_ROOT
    assert common.RESULTS_JSON.is_file()
    assert model_io.card_path(common.MODELS_DIR).is_file()
    assert (common.DATA_DIR / common.DEFAULT_SAMPLE).is_file()


# --- Sonuç JSON'u ---
def test_read_results_repo_json(results):
    raw = json.loads(common.RESULTS_JSON.read_text(encoding="utf-8"))
    assert results == raw
    assert tuple(results["classes"]) == CLASSES
    for dataset, model_id in results["default_models"].items():
        assert model_id in common.models_for(results, dataset)


def test_read_results_missing_file(tmp_path):
    with pytest.raises(common.AppDataError, match="bulunamadı") as info:
        common.read_results(tmp_path / "yok.json")
    assert "export_results.py" in str(info.value)


@pytest.mark.parametrize("content, match", [
    ("{bozuk", "okunamadı"),
    ("[]", "yapısı"),
    ('{"classes": []}', "eksik alan"),
])
def test_read_results_bad_file(tmp_path, content, match):
    path = tmp_path / "sonuc.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(common.AppDataError, match=match):
        common.read_results(path)


def test_read_results_wrong_class_order(tmp_path, results):
    data = dict(results, classes=sorted(results["classes"]))
    path = tmp_path / "sonuc.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(common.AppDataError, match="sınıf sırası"):
        common.read_results(path)


# --- Model ---
def test_check_model_files_all_models(results):
    cards = model_io.read_cards(common.MODELS_DIR)
    assert set(results["models"]) == set(cards["models"])
    for model_id in cards["models"]:
        assert common.check_model_files(common.MODELS_DIR, model_id) == cards["models"][model_id]


def test_load_default_models(results, sample_df):
    """Her veri setinin öntanımlı modeli yüklenir ve örnek CSV'den birkaç satırı tahmin eder (RF bir kez)."""
    rows = sample_df.head(20).copy()
    for model_id in results["default_models"].values():
        model, card = common.load_app_model(common.MODELS_DIR, model_id)
        assert card["model_id"] == model_id
        out = model_io.predict(model, rows)
        assert set(out[model_io.PREDICTION_COLUMN]) <= set(CLASSES)


@pytest.fixture
def model_copy(tmp_path):
    """models/model_card.json'un geçici kopyası (model dosyaları kopyalanmaz)."""
    shutil.copy(model_io.card_path(common.MODELS_DIR), tmp_path / model_io.CARD_FILE)
    return tmp_path


def test_model_version_mismatch(model_copy, results):
    model_id = results["default_models"]["CICIoT2023"]
    cards = model_io.read_cards(model_copy)
    cards["models"][model_id]["versions"]["scikit-learn"] = "0.0.0"
    model_io.write_cards(model_copy, cards)
    for func in (common.check_model_files, common.load_app_model):
        with pytest.raises(common.AppDataError, match="scikit-learn") as info:
            func(model_copy, model_id)
        assert model_id in str(info.value)


def test_model_file_missing(model_copy, results):
    model_id = results["default_models"]["CICIoT2023"]
    with pytest.raises(common.AppDataError, match="Model dosyası bulunamadı"):
        common.load_app_model(model_copy, model_id)


def test_model_unknown_id():
    with pytest.raises(common.AppDataError, match="model kartında yok"):
        common.check_model_files(common.MODELS_DIR, "olmayan_model")


# --- Örnek CSV ---
def test_read_sample(results):
    df = common.read_sample(common.DATA_DIR / common.DEFAULT_SAMPLE)
    assert len(df) == results["samples"][common.DEFAULT_SAMPLE]["rows"]


def test_read_sample_missing(tmp_path):
    with pytest.raises(common.AppDataError, match="Örnek CSV bulunamadı"):
        common.read_sample(tmp_path / "yok.csv")


# --- Grafik ---
def test_confusion_figure_counts(results):
    record = results["within_cv"][0]
    fig = charts.confusion_figure(record["scores"]["confusion"], results["classes"], title=record["id"])
    heat = fig.data[0]
    assert list(heat.x) == results["classes"] and list(heat.y) == results["classes"]
    assert np.array_equal(np.asarray(heat.z), np.asarray(record["scores"]["confusion"]))
    assert fig.layout.yaxis.autorange == "reversed"          # ilk sınıf üstte
    assert fig.layout.xaxis.title.text == charts.AXIS_PRED
    assert fig.layout.yaxis.title.text == charts.AXIS_TRUE


def test_confusion_figure_normalized(results):
    record = results["cross"][0]
    z = np.asarray(charts.confusion_figure(record["scores"]["confusion"], results["classes"],
                                           normalize=True).data[0].z)
    assert np.allclose(z.sum(axis=1), 1.0)
    conf = np.asarray(record["scores"]["confusion"], dtype=float)
    assert np.allclose(np.diag(z), np.diag(conf) / conf.sum(axis=1))


def test_confusion_figure_empty_row_and_bad_shape(results):
    n = len(results["classes"])
    conf = np.ones((n, n))
    conf[0] = 0
    z = np.asarray(charts.confusion_figure(conf, results["classes"], normalize=True).data[0].z)
    assert np.all(z[0] == 0) and np.allclose(z[1:].sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="Karışıklık matrisi"):
        charts.confusion_figure(np.ones((n - 1, n - 1)), results["classes"])


# --- Arayüz duman testleri (AppTest) ---
@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(MAIN), default_timeout=APP_TIMEOUT).run()


def test_page_specs():
    assert [spec.title for spec in common.PAGES] == EXPECTED_PAGE_TITLES
    for spec in common.PAGES:
        assert (APP_DIR / common.page_path(spec)).is_file()


def test_app_pages_open(app):
    assert not app.exception
    assert not app.error
    assert [t.value for t in app.title] == [PAGES[0][1]]
    for i, (path, title) in enumerate(PAGES):
        app.switch_page(path).run()
        assert not app.exception, path
        assert not app.error, path
        assert [t.value for t in app.title] == [title]
        # İskelet notu: doldurulmuş sayfalarda yok, henüz doldurulmamış sayfalarda bir tane
        assert len(app.info) == (0 if common.PAGES[i].file in FILLED_PAGES else 1), path


def test_app_sidebar_defaults(app, results):
    defaults = results["default_models"]
    dataset_box, model_box = app.sidebar.selectbox
    assert dataset_box.options == [common.dataset_label(d) for d in defaults]
    first = next(iter(defaults))
    assert (dataset_box.value, model_box.value) == (first, defaults[first])
    for dataset, model_id in defaults.items():
        app.sidebar.selectbox[0].set_value(dataset).run()
        assert not app.exception
        assert app.sidebar.selectbox[1].value == model_id
        assert not app.sidebar.error
    app.sidebar.selectbox[0].set_value(first).run()


def test_app_missing_results(monkeypatch, tmp_path):
    """Sonuç JSON'u yoksa uygulama çökmez; Türkçe hata gösterir, sayfalar yine açılır."""
    monkeypatch.setattr(common, "RESULTS_JSON", tmp_path / "sonuclar_arayuz.json")
    at = AppTest.from_file(str(MAIN), default_timeout=APP_TIMEOUT).run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Sonuç dosyası bulunamadı" in at.error[0].value
    assert "export_results.py" in at.error[0].value
    assert not at.sidebar.selectbox
    at.switch_page(PAGES[-1][0]).run()
    assert not at.exception and [t.value for t in at.title] == [PAGES[-1][1]]


def test_app_model_version_mismatch(monkeypatch, model_copy, results):
    """Kartın scikit-learn sürümü kuruluyla farklıysa kenar çubuğunda Türkçe hata; uygulama çökmez."""
    model_id = results["default_models"]["CICIoT2023"]
    cards = model_io.read_cards(model_copy)
    cards["models"][model_id]["versions"]["scikit-learn"] = "0.0.0"
    model_io.write_cards(model_copy, cards)
    monkeypatch.setattr(common, "MODELS_DIR", model_copy)
    at = AppTest.from_file(str(MAIN), default_timeout=APP_TIMEOUT).run()
    assert not at.exception
    assert len(at.sidebar.error) == 1
    assert "scikit-learn" in at.sidebar.error[0].value and model_id in at.sidebar.error[0].value
