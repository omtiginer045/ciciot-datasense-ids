"""Model, bölme, metrik ve çapraz doğrulama testleri (test_2023.py ile karşılaştırmalı)."""
import ast

import numpy as np
import pytest

from ciciot_ids.data import GROUP_COLUMN, load_dataset
from ciciot_ids.evaluate import cross_validate, make_models, make_splits, score
from ciciot_ids.features import CLASSES, FEATURES
from conftest import REPO_ROOT, SAMPLE_CSV, load_module

# Hız için az ağaç / az iterasyon; iki tarafta da aynı ayar kullanılır.
# HGB'de class_weight kapatılır: scikit-learn 1.9'da sample_weight'li HGB eğitimi her
# seferinde ~3-4 sn sabit süre ekliyor (8 eğitim → ~30 sn). class_weight yolunu RF
# karşılaştırması sınar; hiperparametrelerin test_2023.py ile aynılığı ayrı testte kontrol edilir.
FAST = {"RandomForest": {"n_estimators": 20}, "HistGB": {"max_iter": 10, "class_weight": None}}


@pytest.fixture(scope="module")
def old():
    return load_module("test_2023", REPO_ROOT / "experiments" / "test_2023.py")


@pytest.fixture(scope="module")
def data():
    df = load_dataset(SAMPLE_CSV, "CICIoT2023")
    return df[list(FEATURES)].values, df["label2"].values, df[GROUP_COLUMN].values


# ------------------------------------------------------------------ modeller
def test_models_have_same_hyperparameters(old):
    new, ref = make_models(["rf", "hgb"]), old.make_models(["rf", "hgb"])
    assert list(new) == list(ref) == ["RandomForest", "HistGB"]
    for name in ref:
        assert type(new[name]) is type(ref[name])
        assert new[name].get_params() == ref[name].get_params()
    assert make_models(["rf"], seed=7)["RandomForest"].random_state == 7


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        make_models(["svm"])


# ------------------------------------------------------------------ bölme
def test_splits_match_test_2023(data):
    X, y, g = data
    from sklearn.model_selection import StratifiedGroupKFold
    ref = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0).split(X, y, g))
    new = make_splits(y, g)
    assert len(new) == 4
    for (tr, te), (rtr, rte) in zip(new, ref):
        np.testing.assert_array_equal(tr, rtr)
        np.testing.assert_array_equal(te, rte)


def test_no_group_in_both_train_and_test_and_each_row_tested_once(data):
    X, y, g = data
    splits = make_splits(y, g)
    tested = np.concatenate([te for _, te in splits])
    assert len(tested) == len(y)
    assert len(np.unique(tested)) == len(y)
    for tr, te in splits:
        assert not set(g[tr]) & set(g[te])
        assert len(tr) + len(te) == len(y)


# ------------------------------------------------------------------ metrikler
def test_score_matches_test_2023(old, data):
    _, y, _ = data
    rng = np.random.default_rng(0)
    y_pred = y.copy()
    flip = rng.random(len(y)) < 0.2
    y_pred[flip] = rng.choice(list(CLASSES), flip.sum())
    assert score(y, y_pred) == old.score(y, y_pred)


def test_score_with_missing_class_in_predictions(old):
    y_true = np.array(["benign", "recon", "web", "mitm", "bruteforce", "benign"])
    y_pred = np.array(["benign", "benign", "benign", "benign", "benign", "benign"])
    s = score(y_true, y_pred)
    assert s == old.score(y_true, y_pred)
    assert s["per_class_f1"]["recon"] == 0.0
    assert list(s["per_class_f1"]) == list(CLASSES)
    assert len(s["confusion"]) == 5


# ------------------------------------------------------------------ çapraz doğrulama
@pytest.mark.parametrize("name", ["RandomForest", "HistGB"])
def test_cross_validate_matches_test_2023_loop(old, data, name):
    X, y, g = data
    # test_2023.py main() içindeki kat döngüsü, kendi fonksiyonlarıyla.
    from sklearn.model_selection import StratifiedGroupKFold
    splits = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0).split(X, y, g))
    yt_all, yp_all = [], []
    for tr, te in splits:
        clf = old.make_models(["rf", "hgb"])[name].set_params(**FAST[name]).fit(X[tr], y[tr])
        yp_all.append(clf.predict(X[te]))
        yt_all.append(y[te])
    ref = old.score(np.concatenate(yt_all), np.concatenate(yp_all))

    model = make_models(["rf", "hgb"])[name].set_params(**FAST[name])
    res = cross_validate(model, X, y, g)
    np.testing.assert_array_equal(res.y_pred, np.concatenate(yp_all))
    np.testing.assert_array_equal(res.y_true, np.concatenate(yt_all))
    assert res.metrics == ref
    assert res.metrics["n_test"] == len(y)
    np.testing.assert_array_equal(y[res.test_index], res.y_true)
    assert not hasattr(model, "classes_")  # verilen model eğitilmez, her katta kopyası eğitilir


def test_cross_validate_needs_groups_or_splits(data):
    X, y, _ = data
    with pytest.raises(ValueError):
        cross_validate(make_models(["rf"])["RandomForest"], X, y)


# ------------------------------------------------------------------ rastgele bölme yasağı
def test_no_random_split_in_src():
    banned = {"train_test_split", "KFold", "StratifiedKFold", "ShuffleSplit", "StratifiedShuffleSplit"}
    paths = [*(REPO_ROOT / "src").rglob("*.py"), *(REPO_ROOT / "scripts").rglob("*.py")]
    assert any(p.parent.name == "scripts" for p in paths)
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.alias):
                used.add(node.name.split(".")[-1])
        assert not used & banned, f"{path.name}: {used & banned}"
