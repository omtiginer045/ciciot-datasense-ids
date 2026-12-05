"""Modeller, zaman bloklu grup çapraz doğrulama ve metrikler.

Mantık experiments/test_2023.py'deki `make_models`, `score` ve `main()` içindeki kat
döngüsüyle birebir aynıdır (testlerde karşılaştırılır). Bölme yalnızca
StratifiedGroupKFold ile yapılır: aynı gruptaki (ardışık 300 pencere) satırlar hep
aynı katta kalır.
"""
import hashlib
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from .data import GROUP_COLUMN, load_dataset
from .features import CLASSES, TARGET_COLUMN

# Kısa ad → raporlarda kullanılan model adı (test_2023.py ile aynı).
MODEL_NAMES: dict[str, str] = {"rf": "RandomForest", "hgb": "HistGB"}
N_SPLITS = 4
SPLIT_SEED = 0


def make_models(names=("rf", "hgb"), seed: int = 0) -> dict:
    """İstenen modelleri test_2023.py'deki hiperparametrelerle, eğitilmemiş olarak kurar."""
    unknown = [n for n in names if n not in MODEL_NAMES]
    if unknown:
        raise ValueError(f"Bilinmeyen model: {unknown}; seçenekler: {list(MODEL_NAMES)}")
    models = {}
    if "rf" in names:
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=100, max_depth=24, min_samples_leaf=2, n_jobs=-1,
            class_weight="balanced_subsample", random_state=seed)
    if "hgb" in names:
        models["HistGB"] = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
            class_weight="balanced", random_state=seed)
    return models


def make_splits(y, groups, n_splits: int = N_SPLITS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Zaman bloklu grup bölmesi: StratifiedGroupKFold(shuffle=True, random_state=0).

    Bölme yalnızca etiketlere ve gruplara bağlıdır; (eğitim, test) indeks çiftleri döner.
    """
    y = np.asarray(y)
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SPLIT_SEED)
    return list(sgk.split(np.zeros((len(y), 1)), y, np.asarray(groups)))


def holdout_split(y, groups, holdout_fold: int, n_splits: int = N_SPLITS) -> tuple[np.ndarray, np.ndarray]:
    """Demo modeli için tek bölme: `make_splits` katlarından biri test olarak ayrılır.

    `holdout_fold` 1'den başlar (1..n_splits); diğer katlar eğitimdir. Bölme
    `make_splits` ile aynıdır, yani aynı veri + aynı gruplar her zaman aynı satırları ayırır.
    (eğitim, ayrılan test) indeksleri döner.
    """
    if not 1 <= holdout_fold <= n_splits:
        raise ValueError(f"Ayrılan kat 1 ile {n_splits} arasında olmalı (verilen: {holdout_fold})")
    return make_splits(y, groups, n_splits)[holdout_fold - 1]


def load_holdout_split(paths, name: str, benign_sample: int, holdout_fold: int,
                       n_splits: int = N_SPLITS, row_id: bool = False):
    """Okuma + 5 sınıf + benign örneklemi + gruplar + bölme; (tablo, eğitim, ayrılan test).

    scripts/train_model.py ve scripts/make_sample.py bu tek fonksiyonu kullanır; böylece
    örnek CSV, modelin eğitimde görmediği aynı satırlardan üretilir.
    """
    df = load_dataset(paths, name, benign_sample=benign_sample, row_id=row_id)
    tr, te = holdout_split(np.asarray(df[TARGET_COLUMN]), np.asarray(df[GROUP_COLUMN]),
                           holdout_fold, n_splits)
    return df, tr, te


def rows_fingerprint(df) -> str:
    """Satır kümesinin SHA-256 özeti (grup + `timestamp_start`, sırasız, tekrarlar dahil).

    Model kartına ayrılan katın özeti olarak yazılır; scripts/make_sample.py aynı okuma ve
    bölmeyle aynı satırları bulduğunu bununla doğrular.
    """
    keys = sorted((df[GROUP_COLUMN].astype(str) + "|" + df["timestamp_start"].astype(str)).tolist())
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


def score(y_true, y_pred) -> dict:
    """5 sınıflı makro F1 (ana metrik), ikili F1 (saldırı/normal), sınıf F1'leri, karışıklık matrisi.

    test_2023.py'deki `score` ile aynı: 4 basamağa yuvarlama, zero_division=0,
    karışıklık matrisi CLASSES sırasıyla (satır = gerçek, sütun = tahmin).
    """
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    labels = list(CLASSES)
    return {
        "n_test": int(len(yt)),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", labels=labels, zero_division=0)), 4),
        "binary_f1": round(float(f1_score(yt != "benign", yp != "benign", zero_division=0)), 4),
        "per_class_f1": dict(zip(labels, f1_score(yt, yp, average=None, labels=labels,
                                                  zero_division=0).round(4).tolist())),
        "confusion": confusion_matrix(yt, yp, labels=labels).tolist(),
        "report": classification_report(yt, yp, labels=labels, digits=4, zero_division=0),
    }


@dataclass
class CVResult:
    """Çapraz doğrulama çıktısı. Diziler katların sırasıyla birleştirilmiştir."""
    y_true: np.ndarray
    y_pred: np.ndarray
    test_index: np.ndarray  # her tahminin X'teki satır numarası
    metrics: dict
    fold_sizes: list[tuple[int, int]] = field(default_factory=list)  # (eğitim, test) satır sayıları


def cross_validate(model, X, y, groups=None, n_splits: int = N_SPLITS, splits=None, log=None) -> CVResult:
    """Her katta modelin taze bir kopyasını eğitir, test katını tahmin eder, hepsini birlikte skorlar.

    `splits` verilirse (ör. aynı bölmeyi birden çok modelde kullanmak için) `groups`
    gerekmez. `log` verilirse her kat için bir satır yazılır.
    """
    X, y = np.asarray(X), np.asarray(y)
    if splits is None:
        if groups is None:
            raise ValueError("groups ya da splits verilmeli")
        splits = make_splits(y, groups, n_splits)
    y_true, y_pred, test_index, sizes = [], [], [], []
    for k, (tr, te) in enumerate(splits, 1):
        if log:
            log(f"kat {k}/{len(splits)}: eğitim {len(tr):,}, test {len(te):,}")
        clf = clone(model).fit(X[tr], y[tr])
        y_pred.append(clf.predict(X[te]))
        y_true.append(y[te])
        test_index.append(te)
        sizes.append((len(tr), len(te)))
    yt, yp = np.concatenate(y_true), np.concatenate(y_pred)
    return CVResult(yt, yp, np.concatenate(test_index), score(yt, yp), sizes)
