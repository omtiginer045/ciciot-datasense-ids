"""Model kaydet/yükle, model kartı, sürüm/öznitelik denetimi ve tahmin testleri.

Hız için az ağaçlı RF kullanılır; dosyalar yalnızca tmp_path'e yazılır (models/ korunur).
"""
import json

import numpy as np
import pandas as pd
import pytest
import sklearn

from ciciot_ids.data import load_dataset
from ciciot_ids.evaluate import make_models
from ciciot_ids.features import CLASSES, FEATURES, FORBIDDEN_COLUMNS, FeatureError, prepare_features
from ciciot_ids.model_io import (
    CARD_FILE,
    FeatureOrderError,
    ModelVersionError,
    load_model,
    predict,
    read_cards,
    save_model,
    size_status,
    write_cards,
)
from conftest import SAMPLE_CSV

CARD = {"dataset": "CICIoT2023", "training_data": {"dataset": "CICIoT2023", "rows": 1},
        "holdout_scores": {"macro_f1": 0.5}}


@pytest.fixture(scope="module")
def trained():
    df = load_dataset(SAMPLE_CSV, "CICIoT2023")
    model = make_models(["rf"])["RandomForest"].set_params(n_estimators=5)
    model.fit(prepare_features(df), np.asarray(df["label2"]))
    return model


@pytest.fixture
def saved(tmp_path, trained):
    save_model(trained, CARD, tmp_path, "m1")
    return tmp_path


def edit_card(model_dir, model_id, **changes):
    cards = read_cards(model_dir)
    cards["models"][model_id].update(changes)
    write_cards(model_dir, cards)


# ------------------------------------------------------------------ kaydet / yükle
def test_save_load_same_predictions(saved, trained, sample_df):
    model, card = load_model(saved, "m1")
    X = prepare_features(sample_df)
    np.testing.assert_array_equal(model.predict(X), trained.predict(X))
    # RF (n_jobs=-1) ağaç olasılıklarını paralel ve sırasız toplar: aynı modelin iki çağrısı
    # bile ~1e-16 farklı olabilir; bu yüzden olasılıklar sıkı bir toleransla karşılaştırılır.
    np.testing.assert_allclose(model.predict_proba(X), trained.predict_proba(X), rtol=0, atol=1e-12)


def test_card_fields(saved, trained):
    card = json.loads((saved / CARD_FILE).read_text(encoding="utf-8"))["models"]["m1"]
    assert card["file"] == "m1.joblib" and (saved / "m1.joblib").exists()
    assert card["features"] == list(FEATURES)
    assert card["classes"] == sorted(CLASSES)
    assert card["versions"]["scikit-learn"] == sklearn.__version__
    assert {"python", "numpy", "pandas", "joblib"} <= set(card["versions"])
    assert card["file_size_bytes"] == (saved / "m1.joblib").stat().st_size > 0
    assert card["size_status"] == "ok"
    assert card["holdout_scores"] == {"macro_f1": 0.5}       # verilen eğitim bilgisi korunur


def test_classes_are_plain_str_numpy_array(saved):
    # pandas 3'te label2 ArrowStringArray; np.asarray ile verilince classes_ numpy dizisi olur.
    model, _ = load_model(saved, "m1")
    assert isinstance(model.classes_, np.ndarray)
    assert all(type(c) is str for c in model.classes_)


def test_second_model_keeps_first(saved, trained):
    save_model(trained, {**CARD, "dataset": "x"}, saved, "m2")
    cards = read_cards(saved)
    assert set(cards["models"]) == {"m1", "m2"}
    assert cards["models"]["m1"]["dataset"] == "CICIoT2023"


def test_unknown_model_id(saved):
    with pytest.raises(KeyError, match="m1"):
        load_model(saved, "yok")


def test_size_status():
    mb = 2**20
    assert size_status(10 * mb) == "ok"
    assert size_status(60 * mb) == "uyari"
    assert size_status(101 * mb) == "hata"


# ------------------------------------------------------------------ sürüm ve öznitelik denetimi
def test_version_mismatch_raises_or_warns(saved):
    cards = read_cards(saved)
    versions = {**cards["models"]["m1"]["versions"], "scikit-learn": "0.0.1"}
    edit_card(saved, "m1", versions=versions)
    with pytest.raises(ModelVersionError, match="0.0.1"):
        load_model(saved, "m1")
    with pytest.warns(UserWarning, match="scikit-learn 0.0.1"):
        model, _ = load_model(saved, "m1", allow_version_mismatch=True)
    assert hasattr(model, "classes_")


def test_card_feature_order_mismatch_raises(saved):
    edit_card(saved, "m1", features=list(reversed(FEATURES)))
    with pytest.raises(FeatureOrderError):
        load_model(saved, "m1")


def test_model_trained_with_other_order_cannot_be_saved(tmp_path, sample_df):
    X = prepare_features(sample_df)
    model = make_models(["rf"])["RandomForest"].set_params(n_estimators=2)
    model.fit(X[list(reversed(FEATURES))], np.asarray(sample_df["label2"]))
    with pytest.raises(FeatureOrderError):
        save_model(model, CARD, tmp_path, "ters")
    model.fit(X.to_numpy(), np.asarray(sample_df["label2"]))    # adsız (numpy) eğitim de reddedilir
    with pytest.raises(FeatureOrderError):
        save_model(model, CARD, tmp_path, "adsiz")


# ------------------------------------------------------------------ tahmin
def test_predict_output(trained, sample_df):
    out = predict(trained, sample_df)
    assert out.index.equals(sample_df.index)
    assert list(out.columns) == ["prediction", *(f"proba_{c}" for c in trained.classes_)]
    assert set(out["prediction"]) <= set(CLASSES)
    np.testing.assert_allclose(out.filter(like="proba_").sum(axis=1), 1.0, rtol=1e-6)
    assert "prediction" in predict(trained, sample_df, proba=False).columns


def test_forbidden_columns_do_not_change_prediction(trained, sample_df):
    ref = predict(trained, sample_df)
    rng = np.random.default_rng(0)
    noisy = sample_df.copy()
    for col in noisy.columns:
        if col not in FEATURES:      # yasak (FORBIDDEN_COLUMNS), log_*, liste kolonları...
            noisy[col] = rng.permutation(noisy[col].to_numpy())
    assert FORBIDDEN_COLUMNS <= set(sample_df.columns)
    noisy["attacker_packets"] = rng.integers(0, 1000, len(noisy))
    assert (noisy["attacker_packets"] != sample_df["attacker_packets"]).any()
    pd.testing.assert_frame_equal(predict(trained, noisy), ref)
    dropped = sample_df[list(FEATURES)]                            # yalnızca öznitelikler
    pd.testing.assert_frame_equal(predict(trained, dropped), ref)
    shuffled_cols = sample_df[list(reversed(sample_df.columns))]   # kolon sırası da önemsiz
    pd.testing.assert_frame_equal(predict(trained, shuffled_cols), ref)


def test_missing_feature_gives_clear_error(trained, sample_df):
    with pytest.raises(FeatureError, match="network_ttl_avg"):
        predict(trained, sample_df.drop(columns=["network_ttl_avg"]))
