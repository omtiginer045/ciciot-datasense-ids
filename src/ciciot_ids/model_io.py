"""Model kaydetme/yükleme, model kartı ve tahmin.

Bir klasörde (varsayılan `models/`) birden çok model durabilir (ör. 2023 RF, 2023 HGB,
2025 modeli). Her model `<model_id>.joblib` dosyasıdır; bilgileri tek bir
`model_card.json` içinde `models[<model_id>]` altında tutulur. Örnek CSV'lerin hangi
modelin ayrılan katından üretildiği de aynı dosyada `samples` altında tutulur.

Uyarı: joblib dosyası pickle'dır; yalnızca bu projede üretilmiş modelleri yükleyin.
"""
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from .features import FEATURES, FeatureError, prepare_features

CARD_FILE = "model_card.json"
CARD_FORMAT = 1
MODEL_SUFFIX = ".joblib"
COMPRESS = 3                # joblib zlib sıkıştırma düzeyi (RF dosyasını belirgin küçültür)
SIZE_TARGET_MB = 50         # CLAUDE.md: hedef < 50 MB
SIZE_LIMIT_MB = 100         # GitHub dosya sınırı
PREDICTION_COLUMN = "prediction"
PROBA_PREFIX = "proba_"


class ModelVersionError(RuntimeError):
    """Model, kurulu scikit-learn sürümünden farklı bir sürümle kaydedilmiş."""


class FeatureOrderError(FeatureError):
    """Modelin öznitelik listesi/sırası FEATURES ile aynı değil."""


def library_versions() -> dict:
    """Kayıt anındaki Python ve kütüphane sürümleri (karta yazılır)."""
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def model_path(model_dir, model_id: str) -> Path:
    return Path(model_dir).expanduser() / f"{model_id}{MODEL_SUFFIX}"


def card_path(model_dir) -> Path:
    return Path(model_dir).expanduser() / CARD_FILE


def to_jsonable(obj):
    """numpy sayıları/dizileri ve Path gibi değerleri JSON'a yazılabilir hale getirir."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def read_cards(model_dir) -> dict:
    """`model_card.json`'u okur; dosya yoksa boş yapı döner."""
    path = card_path(model_dir)
    if not path.exists():
        return {"format": CARD_FORMAT, "models": {}, "samples": {}}
    cards = json.loads(path.read_text(encoding="utf-8"))
    cards.setdefault("models", {})
    cards.setdefault("samples", {})
    return cards


def write_cards(model_dir, cards: dict) -> Path:
    path = card_path(model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(cards), indent=2, ensure_ascii=False)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)                                   # yarım yazılmış kart kalmasın
    return path


def size_status(size_bytes: int) -> str:
    """'ok' (< 50 MB), 'uyari' (50-100 MB: hedef aşıldı) ya da 'hata' (> 100 MB: GitHub kabul etmez)."""
    mb = size_bytes / 2**20
    if mb > SIZE_LIMIT_MB:
        return "hata"
    if mb > SIZE_TARGET_MB:
        return "uyari"
    return "ok"


def check_model_features(model) -> None:
    """Model FEATURES sırasıyla, öznitelik adlarıyla (DataFrame ile) eğitilmiş olmalı."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        raise FeatureOrderError("Modelde öznitelik adları yok; model prepare_features çıktısıyla "
                                "(DataFrame) eğitilmeli.")
    if tuple(map(str, names)) != FEATURES:
        raise FeatureOrderError("Modelin öznitelik listesi/sırası features.FEATURES ile aynı değil.")


def check_card(card: dict, allow_version_mismatch: bool = False) -> None:
    """Kartı kurulu ortamla ve FEATURES ile karşılaştırır.

    scikit-learn sürümü farklıysa ModelVersionError (allow_version_mismatch=True ise
    yalnızca uyarı); öznitelik listesi/sırası farklıysa FeatureOrderError.
    """
    saved = card.get("versions", {}).get("scikit-learn")
    installed = sklearn.__version__
    if saved != installed:
        msg = (f"Model scikit-learn {saved} ile kaydedilmiş, kurulu sürüm {installed}. Model dosyası "
               f"başka sürümde hatalı çalışabilir; requirements.txt'deki sürümü kurun "
               f"(pip install -r requirements.txt) ya da modeli bu sürümle yeniden eğitin.")
        if not allow_version_mismatch:
            raise ModelVersionError(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
    if tuple(card.get("features", ())) != FEATURES:
        raise FeatureOrderError("Model kartındaki öznitelik listesi/sırası features.FEATURES ile aynı değil.")


def save_model(model, card: dict, model_dir, model_id: str) -> dict:
    """Modeli `<model_id>.joblib` olarak kaydeder, kartını `model_card.json`'a yazar.

    `card` eğitim bilgilerini içerir (model, eğitim verisi, bölme, skorlar); öznitelikler,
    sınıflar, sürümler, dosya adı ve boyutu burada eklenir. Aynı kimlikli eski kayıt
    değiştirilir, diğer modellerin kayıtları korunur. Tam kart döner.
    """
    check_model_features(model)
    path = model_path(model_dir, model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=COMPRESS)
    size = path.stat().st_size
    full = {
        "model_id": model_id,
        "file": path.name,
        **card,
        "features": list(FEATURES),
        "classes": [str(c) for c in model.classes_],
        "versions": library_versions(),
        "file_size_bytes": int(size),
        "file_size_mb": round(size / 2**20, 2),
        "size_status": size_status(size),
        "joblib_compress": COMPRESS,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    cards = read_cards(model_dir)
    cards["models"][model_id] = to_jsonable(full)
    write_cards(model_dir, cards)
    return cards["models"][model_id]


def load_model(model_dir, model_id: str, allow_version_mismatch: bool = False):
    """Modeli ve kartını yükler: (model, kart).

    Önce kart denetlenir (scikit-learn sürümü, öznitelik sırası), sonra model dosyası
    açılır ve modelin öznitelik adları ile sınıfları kartla karşılaştırılır.
    """
    cards = read_cards(model_dir)
    if model_id not in cards["models"]:
        known = ", ".join(cards["models"]) or "yok"
        raise KeyError(f"'{model_id}' modeli {card_path(model_dir)} içinde yok (kayıtlı modeller: {known})")
    card = cards["models"][model_id]
    check_card(card, allow_version_mismatch)
    path = model_path(model_dir, model_id)
    if not path.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {path}")
    with warnings.catch_warnings():
        if allow_version_mismatch:              # sürüm farkı zaten yukarıda Türkçe uyarıldı
            warnings.simplefilter("ignore", category=InconsistentVersionWarning)
        model = joblib.load(path)
    check_model_features(model)
    if [str(c) for c in model.classes_] != card.get("classes"):
        raise ValueError("Modelin sınıfları kartla uyuşmuyor; model dosyası ile kart farklı eğitimlerden.")
    return model, card


def predict(model, df: pd.DataFrame, proba: bool = True) -> pd.DataFrame:
    """Kullanıcı tablosu → `prepare_features` → tahmin (+ sınıf olasılıkları).

    Yalnızca 63 öznitelik kullanılır; `attacker_packets`, kimlik, etiket, zaman, liste ve
    log kolonları tahminden önce atılır, sonucu etkilemez. Eksik öznitelikte FeatureError.
    Girdi tablosunun indeksiyle bir tablo döner: `prediction` ve `proba_<sınıf>` kolonları.
    """
    X = prepare_features(df)
    out = pd.DataFrame(index=df.index)
    out[PREDICTION_COLUMN] = model.predict(X)
    if proba:
        P = model.predict_proba(X)
        for i, c in enumerate(model.classes_):
            out[f"{PROBA_PREFIX}{c}"] = P[:, i]
    return out
