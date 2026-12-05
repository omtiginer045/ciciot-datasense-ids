"""scripts/train_model.py ve scripts/make_sample.py testleri (örnek CSV, az ağaç, tmp_path).

Gerçek models/ ve data/ dosyalarına yazılmaz; bütün çıktılar geçici klasöre gider.
"""
import numpy as np
import pandas as pd
import pytest

from ciciot_ids.data import GROUP_COLUMN, ROW_ID_COLUMN, load_dataset
from ciciot_ids.evaluate import cross_validate, load_holdout_split, make_models, rows_fingerprint
from ciciot_ids.features import CLASSES, FEATURES
from ciciot_ids.model_io import load_model, predict, read_cards, write_cards
from conftest import REPO_ROOT, SAMPLE_CSV, load_module

FAST_RF = ["--set", "n_estimators=10"]
FAST_HGB = ["--set", "max_iter=10", "--set", "class_weight=None"]   # bkz. test_evaluate.py FAST
# Varsayılan olmayan ayrılan kat. Örnek CSV'de bruteforce yalnızca 2 gruptur; 4. kat beş sınıfı da içerir
# (2. katta bruteforce yok).
HOLDOUT = 4


@pytest.fixture(scope="module")
def train_model():
    return load_module("train_model", REPO_ROOT / "scripts" / "train_model.py")


@pytest.fixture(scope="module")
def make_sample():
    return load_module("make_sample", REPO_ROOT / "scripts" / "make_sample.py")


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory, train_model):
    """Örnek CSV ile 2023 RF ve HGB (aynı bölme, ayrılan kat HOLDOUT) eğitilmiş model klasörü."""
    out = tmp_path_factory.mktemp("models")
    common = ["--csv", str(SAMPLE_CSV), "--out", str(out), "--holdout-fold", str(HOLDOUT)]
    assert train_model.main([*common, "--model", "rf", *FAST_RF]) == 0
    assert train_model.main([*common, "--model", "hgb", *FAST_HGB]) == 0
    return out


@pytest.fixture
def models_copy(tmp_path, trained_dir):
    """Kartı değiştirecek testler için model klasörünün kopyası."""
    import shutil
    dst = tmp_path / "models"
    shutil.copytree(trained_dir, dst)
    return dst


def csv_lines(path) -> list[bytes]:
    data = open(path, "rb").read()
    term = b"\r\n" if data.split(b"\n", 1)[0].endswith(b"\r") else b"\n"
    return data.split(term)[:-1]          # dosya satır sonuyla biter


# ------------------------------------------------------------------ train_model
def test_train_creates_model_and_card(trained_dir):
    cards = read_cards(trained_dir)["models"]
    assert set(cards) == {"ciciot2023_rf", "ciciot2023_hgb"}
    card = cards["ciciot2023_rf"]
    assert (trained_dir / "ciciot2023_rf.joblib").exists()
    td, sp = card["training_data"], card["split"]
    assert td["dataset"] == "CICIoT2023" and td["files"] == [SAMPLE_CSV.name]
    assert td["rows"] == td["train_rows"] + td["holdout_rows"]
    assert sum(td["class_distribution"].values()) == td["rows"]
    assert sum(td["holdout_class_distribution"].values()) == td["holdout_rows"]
    assert sp["holdout_fold"] == HOLDOUT and sp["train_folds"] == [1, 2, 3]
    assert card["notes"] == []                      # eğitimde ve ayrılan katta beş sınıf da var
    assert sp["method"] == "StratifiedGroupKFold" and sp["n_splits"] == 4 and sp["random_state"] == 0
    assert card["model"]["params"]["n_estimators"] == 10
    assert card["model"]["param_overrides"] == {"n_estimators": 10}
    assert card["holdout_scores"]["n_test"] == td["holdout_rows"]
    assert {"macro_f1", "binary_f1", "per_class_f1", "confusion", "accuracy"} <= set(card["holdout_scores"])
    assert "report" not in card["holdout_scores"]
    assert card["file_size_mb"] < 50 and card["size_status"] == "ok"
    assert cards["ciciot2023_hgb"]["model"]["params"]["class_weight"] is None


def test_holdout_and_train_rows_do_not_overlap(trained_dir):
    card = read_cards(trained_dir)["models"]["ciciot2023_rf"]
    df, tr, te = load_holdout_split([SAMPLE_CSV], "CICIoT2023", 0, HOLDOUT, row_id=True)
    assert len(tr) == card["training_data"]["train_rows"] and len(te) == card["training_data"]["holdout_rows"]
    assert rows_fingerprint(df.iloc[te]) == card["split"]["holdout_fingerprint"]
    assert not set(df[ROW_ID_COLUMN].iloc[tr]) & set(df[ROW_ID_COLUMN].iloc[te])     # satır düzeyi
    assert not set(df[GROUP_COLUMN].iloc[tr]) & set(df[GROUP_COLUMN].iloc[te])       # grup düzeyi
    assert len(set(tr) | set(te)) == len(df)


def test_holdout_score_matches_evaluate_pipeline(trained_dir):
    # Kaydedilen modelin ayrılan kat skoru = cross_validate'in aynı kattaki skoru (numpy ile eğitim).
    card = read_cards(trained_dir)["models"]["ciciot2023_rf"]
    model, _ = load_model(trained_dir, "ciciot2023_rf")
    df, tr, te = load_holdout_split([SAMPLE_CSV], "CICIoT2023", 0, HOLDOUT)
    X, y = df[list(FEATURES)].values, df["label2"].values
    res = cross_validate(make_models(["rf"])["RandomForest"].set_params(n_estimators=10), X, y, splits=[(tr, te)])
    assert {k: v for k, v in res.metrics.items() if k != "report"} == card["holdout_scores"]
    np.testing.assert_array_equal(predict(model, df.iloc[te], proba=False)["prediction"].to_numpy(), res.y_pred)


def test_row_id_does_not_change_pipeline():
    # row_id eklemek diğer kolonları ve satır sırasını değiştirmez (3. adımın eşitlik testleri geçerli kalır).
    plain = load_dataset(SAMPLE_CSV, "CICIoT2023", benign_sample=1000)
    with_id = load_dataset(SAMPLE_CSV, "CICIoT2023", benign_sample=1000, row_id=True)
    pd.testing.assert_frame_equal(with_id.drop(columns=[ROW_ID_COLUMN]), plain)
    raw = pd.read_csv(SAMPLE_CSV, usecols=["label_full", "timestamp_start"])
    pd.testing.assert_frame_equal(raw.loc[with_id[ROW_ID_COLUMN], ["label_full", "timestamp_start"]]
                                  .reset_index(drop=True), with_id[["label_full", "timestamp_start"]])


def test_train_2025_reads_two_files(tmp_path, train_model, sample_df):
    # 2025 düzeni: saldırı ve benign iki ayrı dosya birlikte okunur (burada örnek CSV ikiye bölünür).
    attack, benign = tmp_path / "attack.csv", tmp_path / "benign.csv"
    sample_df[sample_df["label2"] != "benign"].to_csv(attack, index=False)
    sample_df[sample_df["label2"] == "benign"].to_csv(benign, index=False)
    out = tmp_path / "models"
    rc = train_model.main(["--dataset", "CICIoT2025", "--csv", str(attack), str(benign),
                           "--out", str(out), "--benign-sample", "1000", *FAST_RF])
    assert rc == 0
    card = read_cards(out)["models"]["ciciot2025_rf"]
    assert card["training_data"]["files"] == ["attack.csv", "benign.csv"]
    assert card["training_data"]["class_distribution"]["benign"] == 1000
    assert card["training_data"]["rows"] == int((sample_df["label2"] != "benign").sum()) + 1000


def test_train_argument_errors(tmp_path, train_model):
    with pytest.raises(SystemExit):
        train_model.parse_args(["--holdout-fold", "5"])
    with pytest.raises(SystemExit):
        train_model.parse_args(["--set", "n_estimators"])
    assert train_model.main(["--csv", str(tmp_path / "yok.csv"), "--out", str(tmp_path)]) == 2
    a = train_model.parse_args(["--set", "max_depth=None", "--set", "n_estimators=50", "--dataset", "CICIoT2025"])
    assert dict(a.params) == {"max_depth": None, "n_estimators": 50}
    assert a.model_id == "ciciot2025_rf" and len(a.csv) == 2
    assert a.out == (REPO_ROOT / "models").resolve()


def test_size_report(train_model):
    assert train_model.report_size({"file_size_mb": 10, "size_status": "ok"}) == 0
    assert train_model.report_size({"file_size_mb": 60, "size_status": "uyari"}) == 0
    assert train_model.report_size({"file_size_mb": 120, "size_status": "hata"}) == 1


# ------------------------------------------------------------------ make_sample
def test_make_sample_from_holdout(tmp_path, models_copy, make_sample):
    out = tmp_path / "ornek.csv"
    cap = 200
    assert make_sample.main(["--csv", str(SAMPLE_CSV), "--models", str(models_copy),
                             "--out", str(out), "--per-class", str(cap)]) == 0

    src_lines, out_lines = csv_lines(SAMPLE_CSV), csv_lines(out)
    assert out_lines[0] == src_lines[0]                                  # 95 kolon, aynı sıra
    assert len(pd.read_csv(out, nrows=0).columns) == 95

    df, _, te = load_holdout_split([SAMPLE_CSV], "CICIoT2023", 0, HOLDOUT, row_id=True)
    holdout = df.iloc[te]
    row_ids = make_sample.select_rows(holdout, cap)
    # Satırlar orijinal CSV'deki metnin birebir aynısı (liste kolonları, sayı yazımı, CRLF dahil).
    assert out_lines[1:] == [src_lines[1 + r] for r in row_ids]
    # Hepsi ayrılan kattan; hiçbiri eğitimde kullanılmadı.
    holdout_lines = {src_lines[1 + r] for r in holdout[ROW_ID_COLUMN]}
    assert set(out_lines[1:]) <= holdout_lines

    written = pd.read_csv(out, low_memory=False)
    counts = written["label2"].value_counts()
    hold_counts = holdout["label2"].value_counts()
    for c in CLASSES:
        assert counts.get(c, 0) == min(cap, hold_counts.get(c, 0))
    assert counts.max() <= cap

    info = read_cards(models_copy)["samples"]["ornek.csv"]
    assert info["rows"] == len(written) and info["columns"] == 95
    assert set(info["from_holdout_of"]) == {"ciciot2023_rf", "ciciot2023_hgb"}
    assert info["holdout_fold"] == HOLDOUT


def test_make_sample_refuses_different_data(tmp_path, models_copy, make_sample):
    cards = read_cards(models_copy)
    for card in cards["models"].values():
        card["split"]["holdout_fingerprint"] = "0" * 64
    write_cards(models_copy, cards)
    out = tmp_path / "ornek.csv"
    assert make_sample.main(["--csv", str(SAMPLE_CSV), "--models", str(models_copy), "--out", str(out)]) == 1
    assert not out.exists()


def test_make_sample_needs_consistent_split(tmp_path, models_copy, make_sample):
    cards = read_cards(models_copy)
    cards["models"]["ciciot2023_hgb"]["split"]["holdout_fold"] = 1
    write_cards(models_copy, cards)
    out = tmp_path / "ornek.csv"
    args = ["--csv", str(SAMPLE_CSV), "--models", str(models_copy), "--out", str(out), "--per-class", "50"]
    assert make_sample.main(args) == 1 and not out.exists()
    assert make_sample.main([*args, "--model-id", "ciciot2023_rf"]) == 0 and out.exists()


def test_make_sample_refuses_2025(tmp_path, models_copy, make_sample):
    cards = read_cards(models_copy)
    cards["models"]["ciciot2023_rf"]["training_data"]["dataset"] = "CICIoT2025"
    write_cards(models_copy, cards)
    out = tmp_path / "ornek.csv"
    args = ["--csv", str(SAMPLE_CSV), "--models", str(models_copy), "--out", str(out),
            "--model-id", "ciciot2023_rf"]
    assert make_sample.main(args) == 1 and not out.exists()


def test_make_sample_refuses_empty_card_and_same_output(tmp_path, make_sample):
    assert make_sample.main(["--csv", str(SAMPLE_CSV), "--models", str(tmp_path),
                             "--out", str(tmp_path / "o.csv")]) == 1
    assert make_sample.main(["--csv", str(SAMPLE_CSV), "--models", str(tmp_path),
                             "--out", str(SAMPLE_CSV)]) == 1
