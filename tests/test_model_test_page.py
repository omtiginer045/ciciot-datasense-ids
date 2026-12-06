"""Model testi sayfası (app/views/model_test.py) ve yardımcıları (common.prepare_test_input vb.) testleri.

Beklenen skorlar testte aynı fonksiyonlarla (`evaluate.score`, modelin kendi tahmini) hesaplanır ya da
model kartından / sonuç JSON'undan okunur; sabit skor yazılmaz. Modeller modül başına bir kez yüklenir.
"""
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ciciot_ids import evaluate, model_io
from ciciot_ids.features import (CLASSES, FEATURES, FORBIDDEN_COLUMNS, ID_COLUMNS, LEAK_COLUMNS,
                                 TARGET_COLUMN, TIME_COLUMNS, prepare_features)
from conftest import REPO_ROOT

APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

MAIN = APP_DIR / "main.py"
PAGE = "views/model_test.py"
APP_TIMEOUT = 60
SOURCE_KEY = "model_test_source"


@pytest.fixture(scope="module")
def results():
    return common.read_results(common.RESULTS_JSON)


@pytest.fixture(scope="module")
def cards():
    return model_io.read_cards(common.MODELS_DIR)


@pytest.fixture(scope="module")
def sample(cards):
    return cards["samples"][common.DEFAULT_SAMPLE]


@pytest.fixture(scope="module")
def models(cards):
    """Karttaki bütün modeller, bir kez yüklenmiş: {model_id: (model, kart)} (RF ~28 MB)."""
    return {mid: common.load_app_model(common.MODELS_DIR, mid) for mid in cards["models"]}


@pytest.fixture
def df(sample_df):
    return sample_df.copy()


def expected_metrics(model, df):
    """Sayfadan bağımsız beklenen skor: modelin 63 öznitelikle tahmini + evaluate.score."""
    return evaluate.score(df[TARGET_COLUMN], model.predict(prepare_features(df)))


# --- Girdi hazırlama ---
def test_prepare_test_input_sample(df):
    test = common.prepare_test_input(df)
    assert test.n_input == len(df)
    empty = int((~(df[common.EMPTY_WINDOW_COLUMN] > 0)).sum())
    assert test.n_empty == empty and len(test.data) == len(df) - empty
    expected = {k: v for k, v in common.column_groups(df.columns).items() if k != "feature" and v}
    assert test.dropped == expected
    dropped = {c for cols in test.dropped.values() for c in cols}
    assert not dropped & set(FEATURES)
    assert set(FORBIDDEN_COLUMNS) & set(df.columns) <= dropped
    assert test.has_labels and test.n_labeled == int(df[TARGET_COLUMN].isin(CLASSES).sum())
    assert test.other_labels == {}


def test_prepare_test_input_missing_features(df):
    gone = list(FEATURES[:3])
    with pytest.raises(common.AppDataError, match="eksik") as info:
        common.prepare_test_input(df.drop(columns=gone))
    assert all(name in str(info.value) for name in gone)
    with pytest.raises(common.AppDataError, match="kolon daha"):       # uzun liste kısaltılır
        common.prepare_test_input(df.drop(columns=list(FEATURES)))


def test_prepare_test_input_non_numeric(df):
    df[FEATURES[0]] = "yazı"
    with pytest.raises(common.AppDataError, match="sayı olmayan") as info:
        common.prepare_test_input(df)
    assert FEATURES[0] in str(info.value)


def test_prepare_test_input_empty_windows(df):
    df.loc[df.index[:5], common.EMPTY_WINDOW_COLUMN] = 0
    test = common.prepare_test_input(df)
    assert test.n_empty == 5 and len(test.data) == len(df) - 5
    assert not test.data.index.isin(df.index[:5]).any()
    df[common.EMPTY_WINDOW_COLUMN] = 0
    with pytest.raises(common.AppDataError, match="boş pencere"):
        common.prepare_test_input(df)


def test_prepare_test_input_other_labels(df):
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(object)
    df.loc[df.index[:3], TARGET_COLUMN] = "ddos"
    df.loc[df.index[3:5], TARGET_COLUMN] = np.nan
    test = common.prepare_test_input(df)
    assert test.other_labels == {"ddos": 3, common.NO_LABEL: 2}
    assert test.n_labeled == len(df) - 5


def test_prepare_test_input_without_labels(df):
    test = common.prepare_test_input(df.drop(columns=[TARGET_COLUMN]))
    assert not test.has_labels and test.n_labeled == 0


# --- Tahmin ve metrikler ---
class SpyModel:
    """Tahminde kendisine verilen kolonları kaydeden sahte model."""
    classes_ = np.array(sorted(CLASSES))

    def __init__(self):
        self.seen = []

    def predict(self, X):
        self.seen.append(list(X.columns))
        return np.full(len(X), "benign", dtype=object)

    def predict_proba(self, X):
        self.seen.append(list(X.columns))
        P = np.zeros((len(X), len(self.classes_)))
        P[:, list(self.classes_).index("benign")] = 1.0
        return P


def test_forbidden_columns_never_reach_model(df):
    spy = SpyModel()
    common.run_model_test(spy, common.prepare_test_input(df).data)
    assert spy.seen and all(cols == list(FEATURES) for cols in spy.seen)


def test_forbidden_columns_do_not_change_predictions(df, models):
    model, _ = models["ciciot2023_hgb"]
    before = common.run_model_test(model, df)["predictions"]
    rng = np.random.default_rng(0)
    for col in LEAK_COLUMNS & set(df.columns):
        df[col] = rng.integers(0, 1000, len(df))
    for col in (ID_COLUMNS | TIME_COLUMNS) & set(df.columns):
        df[col] = rng.permutation(df[col].to_numpy())
    df["label_full"] = "degistirildi"
    after = common.run_model_test(model, df)["predictions"]
    pd.testing.assert_frame_equal(before, after)


@pytest.mark.parametrize("model_id", ["ciciot2023_rf", "ciciot2023_hgb", "ciciot2025_hgb"])
def test_metrics_match_evaluate(df, models, model_id):
    model, _ = models[model_id]
    run = common.run_model_test(model, common.prepare_test_input(df).data)
    assert run["metrics"] == expected_metrics(model, df)
    assert list(run["predictions"][model_io.PREDICTION_COLUMN]) == list(model.predict(prepare_features(df)))


def test_metrics_only_on_labeled_rows(df, models):
    model, _ = models["ciciot2023_hgb"]
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(object)
    df.loc[df.index[:10], TARGET_COLUMN] = "ddos"
    run = common.run_model_test(model, df)
    assert len(run["predictions"]) == len(df)
    assert run["metrics"] == expected_metrics(model, df.iloc[10:])
    assert common.run_model_test(model, df.drop(columns=[TARGET_COLUMN]))["metrics"] is None


def test_sample_rows_match_card_holdout(df, models, sample):
    """Örnek CSV, 2023 modellerinin ayrılan katından: ayrılan kattaki satırlarının tamamı örnekte olan
    sınıfların karışıklık matrisi satırı, kartın ayrılan kat matrisiyle birebir aynı olmalı."""
    for model_id in sample["from_holdout_of"]:
        model, card = models[model_id]
        metrics = common.run_model_test(model, df)["metrics"]
        complete = common.complete_class_rows(metrics, card["holdout_scores"])
        holdout_support = np.asarray(card["holdout_scores"]["confusion"]).sum(axis=1)
        sample_counts = [sample["class_distribution"][c] for c in CLASSES]
        assert [c["class"] for c in complete] == [c for c, a, b in zip(CLASSES, sample_counts, holdout_support)
                                                  if a == b]
        assert complete and all(c["match"] for c in complete), model_id


# --- Değerlendirme türü ve karşılaştırma ---
def test_evaluation_context(cards, sample):
    for model_id, card in cards["models"].items():
        context = common.evaluation_context(card, sample)
        if card["dataset"] != sample["dataset"]:
            assert context == common.CONTEXT_CROSS
        else:
            assert model_id in sample["from_holdout_of"] and context == common.CONTEXT_HOLDOUT
        assert common.evaluation_context(card, None) == common.CONTEXT_UNKNOWN
    card = cards["models"][sample["from_holdout_of"][0]]
    assert common.evaluation_context(dict(card, model_id="baska_model"), sample) == common.CONTEXT_SEEN
    other_split = dict(card["split"], holdout_fingerprint="farkli")
    assert common.evaluation_context(dict(card, split=other_split), sample) == common.CONTEXT_SEEN


def test_cross_label_for_2025_model(cards, sample, results):
    model_id = results["default_models"]["CICIoT2025"]
    assert common.evaluation_context(cards["models"][model_id], sample) == common.CONTEXT_CROSS


def test_reference_scores_holdout(results, cards, sample):
    for model_id in sample["from_holdout_of"]:
        card = cards["models"][model_id]
        refs = common.reference_scores(results, card, common.CONTEXT_HOLDOUT, sample)
        assert [r["kind"] for r in refs] == ["holdout", "within_cv"]
        assert refs[0]["scores"] == card["holdout_scores"]
        cv_id = results["models"][model_id]["holdout"]["comparable_cv"]
        assert refs[1]["scores"] == next(r for r in results["within_cv"] if r["id"] == cv_id)["scores"]
        # JSON yoksa yalnızca karttaki ayrılan kat skoru
        assert [r["kind"] for r in common.reference_scores(None, card, common.CONTEXT_HOLDOUT, sample)] == ["holdout"]


def test_reference_scores_cross(results, cards, sample):
    model_id = results["default_models"]["CICIoT2025"]
    card = cards["models"][model_id]
    refs = common.reference_scores(results, card, common.CONTEXT_CROSS, sample)
    expected = [r for r in results["cross"] if (r["run"], r["train"], r["test"], r["model"]) ==
                ("capraz_150k", card["dataset"], sample["dataset"], card["model"]["name"])]
    assert len(expected) == 1
    assert [r["kind"] for r in refs] == ["cross"] and refs[0]["scores"] == expected[0]["scores"]
    for context in (common.CONTEXT_UNKNOWN, common.CONTEXT_SEEN):
        assert common.reference_scores(results, card, context, sample) == []


def test_score_tables(df, models, results, cards, sample):
    model, card = models["ciciot2023_rf"]
    metrics = common.run_model_test(model, df)["metrics"]
    refs = common.reference_scores(results, card, common.CONTEXT_HOLDOUT, sample)
    table = common.score_table(metrics, refs, "örnek")
    assert list(table["Kayıt"]) == [common.THIS_TEST, *(r["label"] for r in refs)]
    for row, scores in zip(table.to_dict("records"), [metrics, *(r["scores"] for r in refs)]):
        assert row["Makro F1"] == common.fmt_score(scores["macro_f1"])
        assert row["İkili F1"] == common.fmt_score(scores["binary_f1"])
        assert row["Test satırı"] == common.fmt_int(scores["n_test"])
    by_class = common.class_score_table(metrics, refs)
    assert list(by_class["Sınıf"]) == list(CLASSES)
    assert list(by_class["Test satırı"]) == [common.fmt_int(sample["class_distribution"][c]) for c in CLASSES]
    assert list(by_class.iloc[:, 2]) == [common.fmt_score(metrics["per_class_f1"][c]) for c in CLASSES]


def test_prediction_table(df, models):
    model, _ = models["ciciot2023_hgb"]
    df.loc[df.index[0], common.EMPTY_WINDOW_COLUMN] = 0       # boş pencere atılır, satır numarası korunur
    test = common.prepare_test_input(df)
    preds = common.run_model_test(model, test.data)["predictions"]
    table = common.prediction_table(test.data, preds)
    assert len(table) == len(test.data)
    assert list(table[common.PRED_ROW]) == list(test.data.index + 1)
    assert list(table[common.PRED_PRED]) == list(preds[model_io.PREDICTION_COLUMN])
    assert list(table[common.PRED_OK]) == list(test.data[TARGET_COLUMN].to_numpy() ==
                                               preds[model_io.PREDICTION_COLUMN].to_numpy())
    proba = [f"Olasılık: {c}" for c in CLASSES]
    assert np.allclose(table[proba].sum(axis=1), 1.0, atol=1e-3)
    counts = common.prediction_counts(test.data, preds)
    assert list(counts["Sınıf"]) == list(CLASSES)
    pred_counts = preds[model_io.PREDICTION_COLUMN].value_counts()
    assert list(counts["Tahmin edilen satır"]) == [common.fmt_int(pred_counts.get(c, 0)) for c in CLASSES]
    no_label = common.prediction_table(test.data.drop(columns=[TARGET_COLUMN]), preds)
    assert common.PRED_TRUE not in no_label and common.PRED_OK not in no_label


def test_read_uploaded_csv(df):
    data = df.head(5).to_csv(index=False).encode("utf-8")
    pd.testing.assert_frame_equal(common.read_uploaded_csv(data, "a.csv"),
                                  pd.read_csv(common.io.BytesIO(data), low_memory=False))
    with pytest.raises(common.AppDataError, match="okunamadı"):
        common.read_uploaded_csv(b"", "bos.csv")
    with pytest.raises(common.AppDataError, match="veri satırı yok"):
        common.read_uploaded_csv(b"a,b\n", "baslik.csv")


# --- Sayfa (AppTest) ---
def open_page():
    at = AppTest.from_file(str(MAIN), default_timeout=APP_TIMEOUT).run()
    return at.switch_page(PAGE).run()


def metric_values(at) -> dict:
    return {m.label: m.value for m in at.main.metric}


def test_page_default_model_holdout(models, results, sample_df):
    at = open_page()
    assert not at.exception and not at.error and not at.warning
    assert [t.value for t in at.title] == ["Model testi"]
    model_id = results["default_models"]["CICIoT2023"]
    model, card = models[model_id]
    assert at.sidebar.selectbox[1].value == model_id
    expected = expected_metrics(model, sample_df)
    values = metric_values(at)
    assert values["Makro F1 (5 sınıf)"] == common.fmt_score(expected["macro_f1"])
    assert values["İkili F1 (saldırı / normal)"] == common.fmt_score(expected["binary_f1"])
    assert values["Değerlendirilen satır"] == common.fmt_int(len(sample_df))
    assert values["Algoritma"] == common.MODEL_LABELS[card["model"]["name"]]
    assert any("Eğitimde görülmemiş veri" in m.value for m in at.markdown)
    assert any("Denetim:" in c.value for c in at.caption)
    # Karışıklık matrisi: satır oranı (öntanımlı), CLASSES sırası
    spec = at.get("plotly_chart")[0].proto.spec
    assert all(f'"{c}"' in spec for c in CLASSES)
    # Karşılaştırma tablosu: bu test + ayrılan kat + 4 katlı set içi
    table = next(d.value for d in at.dataframe if "Makro F1" in d.value.columns)
    assert list(table["Kayıt"])[0] == common.THIS_TEST and len(table) == 3


def test_page_2025_model_is_cross(models, results, sample_df):
    at = open_page()
    at.sidebar.selectbox[0].set_value("CICIoT2025").run()
    assert not at.exception and not at.error
    model_id = results["default_models"]["CICIoT2025"]
    assert at.sidebar.selectbox[1].value == model_id
    arrow = common.arrow_label("CICIoT2025", "CICIoT2023")
    assert len(at.warning) == 1 and "Çapraz test" in at.warning[0].value and arrow in at.warning[0].value
    assert not any("Eğitimde görülmemiş veri" in m.value for m in at.markdown)
    expected = expected_metrics(models[model_id][0], sample_df)
    assert metric_values(at)["Makro F1 (5 sınıf)"] == common.fmt_score(expected["macro_f1"])
    table = next(d.value for d in at.dataframe if "Makro F1" in d.value.columns)
    assert list(table["Kayıt"]) == [common.THIS_TEST, f"Çapraz {arrow}"]


def upload(at, df, name="yuklenen.csv"):
    at.radio(key=SOURCE_KEY).set_value("Kendi CSV dosyam").run()
    at.file_uploader[0].upload(name, df.to_csv(index=False).encode("utf-8"), "text/csv").run()
    return at


def test_page_upload_missing_features(df):
    gone = list(FEATURES[:2])
    at = upload(open_page(), df.head(50).drop(columns=gone))
    assert not at.exception
    assert len(at.error) == 1 and "eksik" in at.error[0].value
    assert all(name in at.error[0].value for name in gone)
    assert "Makro F1 (5 sınıf)" not in metric_values(at)


def test_page_upload_without_labels(df):
    at = upload(open_page(), df.head(50).drop(columns=[TARGET_COLUMN]))
    assert not at.exception and not at.error
    assert any("Kaynağı bilinmeyen" in w.value for w in at.warning)
    assert "Makro F1 (5 sınıf)" not in metric_values(at)
    preds = next(d.value for d in at.dataframe if common.PRED_PRED in d.value.columns)
    assert len(preds) == 50 and common.PRED_TRUE not in preds.columns


def test_page_upload_with_labels(df, models, results):
    rows = df.groupby(TARGET_COLUMN).head(20)
    at = upload(open_page(), rows)
    assert not at.exception and not at.error
    model, _ = models[results["default_models"]["CICIoT2023"]]
    expected = expected_metrics(model, rows)
    assert metric_values(at)["Makro F1 (5 sınıf)"] == common.fmt_score(expected["macro_f1"])
    assert any("Kaynağı bilinmeyen" in w.value for w in at.warning)


@pytest.fixture
def card_only(tmp_path):
    """models/model_card.json'un geçici kopyası (model dosyaları kopyalanmaz)."""
    shutil.copy(model_io.card_path(common.MODELS_DIR), tmp_path / model_io.CARD_FILE)
    return tmp_path


def test_page_model_file_missing(monkeypatch, card_only):
    monkeypatch.setattr(common, "MODELS_DIR", card_only)
    at = open_page()
    assert not at.exception
    assert any("Model dosyası bulunamadı" in e.value for e in at.main.error)
    assert "Makro F1 (5 sınıf)" not in metric_values(at)


def test_page_model_version_mismatch(monkeypatch, card_only, results):
    model_id = results["default_models"]["CICIoT2023"]
    cards = model_io.read_cards(card_only)
    cards["models"][model_id]["versions"]["scikit-learn"] = "0.0.0"
    model_io.write_cards(card_only, cards)
    monkeypatch.setattr(common, "MODELS_DIR", card_only)
    at = open_page()
    assert not at.exception
    assert any("scikit-learn" in e.value and model_id in e.value for e in at.main.error)


def test_page_missing_results(monkeypatch, tmp_path):
    """Sonuç JSON'u yoksa: main.py'nin tek hatası + sayfada uyarı (ikinci st.error yok)."""
    monkeypatch.setattr(common, "RESULTS_JSON", tmp_path / "sonuclar_arayuz.json")
    at = open_page()
    assert not at.exception
    assert len(at.error) == 1
    assert any("Model seçilemiyor" in w.value for w in at.warning)
