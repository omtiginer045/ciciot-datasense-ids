"""Arayüzün ortak yardımcıları: yollar, sonuç JSON'u, model ve örnek CSV yükleme, kenar çubuğu.

Bütün yollar bu dosyanın konumuna (repo köküne) göre kurulur; Streamlit hangi klasörden
başlatılırsa başlatılsın aynı dosyalar okunur. Sayfalar veriyi yalnızca buradaki
fonksiyonlarla okur; sonuç sayıları `app/data/sonuclar_arayuz.json`'dan gelir, elle yazılmaz.

Hatalar (`AppDataError`) Türkçe ve ne yapılacağını söyleyen mesajlar taşır; sayfalar bunları
`show_error` ile gösterir, uygulama çökmez.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ciciot_ids import model_io
from ciciot_ids.features import CLASSES

# --- Yollar (tek yerde) ---
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
RESULTS_JSON = APP_DIR / "data" / "sonuclar_arayuz.json"
MODELS_DIR = REPO_ROOT / "models"
DATA_DIR = REPO_ROOT / "data"
DEFAULT_SAMPLE = "ornek_ciciot2023_v2.csv"

PROJECT_TITLE = "IoT Saldırı Tespiti: Ağlar Arası Genelleme"
PROJECT_SUBTITLE = "CICIoT2023 ↔ CIC IIoT 2025 (DataSense) · 5 ortak sınıf"
# Veri seti kimliği (JSON'daki ad) → arayüzde gösterilen ad
DATASET_LABELS = {
    "CICIoT2023": "CICIoT2023",
    "CICIoT2025": "CIC IIoT 2025 (DataSense)",
}
REQUIRED_KEYS = ("classes", "runs", "within_cv", "cross", "missing", "models",
                 "default_models", "samples", "notes")
REGENERATE_HINT = "JSON'u yeniden üretmek için repo klasöründe: python scripts/export_results.py"

# Kenar çubuğu seçimlerinin session_state anahtarları
DATASET_KEY = "selected_dataset"
MODEL_KEY = "selected_model_id"


class AppDataError(RuntimeError):
    """Arayüzün ihtiyaç duyduğu bir dosya yok, bozuk ya da kurulu ortamla uyumsuz."""


def rel(path: Path) -> str:
    """Mesajlarda gösterilecek, repo köküne göre yol (repo dışındaysa tam yol)."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


# --- Sonuç JSON'u ---
def read_results(path: Path) -> dict:
    """Sonuç JSON'unu okur ve temel yapısını denetler; sorun varsa AppDataError."""
    path = Path(path)
    if not path.exists():
        raise AppDataError(f"Sonuç dosyası bulunamadı: {rel(path)}. {REGENERATE_HINT}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise AppDataError(f"Sonuç dosyası okunamadı ({rel(path)}): {exc}. {REGENERATE_HINT}") from exc
    if not isinstance(data, dict):
        raise AppDataError(f"Sonuç dosyasının yapısı beklenenden farklı: {rel(path)}. {REGENERATE_HINT}")
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise AppDataError(f"Sonuç dosyasında eksik alan var ({', '.join(missing)}): {rel(path)}. "
                           f"{REGENERATE_HINT}")
    if tuple(data["classes"]) != CLASSES:
        raise AppDataError(f"Sonuç dosyasındaki sınıf sırası ({', '.join(data['classes'])}) projedeki "
                           f"sırayla ({', '.join(CLASSES)}) aynı değil. {REGENERATE_HINT}")
    return data


@st.cache_data(show_spinner=False)
def _read_results_cached(path: str) -> dict:
    return read_results(Path(path))


def get_results() -> dict:
    """Arayüzün tek sonuç kaynağı (önbellekli). Hata durumunda AppDataError."""
    return _read_results_cached(str(RESULTS_JSON))


# --- Model ---
def check_model_files(model_dir: Path, model_id: str) -> dict:
    """Modeli açmadan denetler: kartta kayıt, scikit-learn sürümü, öznitelik sırası, dosya.

    Sorun yoksa modelin kartını döner; varsa AppDataError. (Büyük RF dosyasını her sayfada
    açmamak için kenar çubuğu bunu kullanır; model gerçekten gerektiğinde `get_model`.)
    """
    model_dir = Path(model_dir)
    cards = model_io.read_cards(model_dir)
    card = cards["models"].get(model_id)
    if card is None:
        known = ", ".join(cards["models"]) or "yok"
        raise AppDataError(f"'{model_id}' modeli model kartında yok ({rel(model_io.card_path(model_dir))}; "
                           f"kayıtlı modeller: {known}).")
    try:
        model_io.check_card(card)
    except model_io.ModelVersionError as exc:
        raise AppDataError(f"'{model_id}' modeli açılamaz: {exc}") from exc
    except model_io.FeatureError as exc:
        raise AppDataError(f"'{model_id}' modeli bu kodla uyumsuz: {exc}") from exc
    path = model_io.model_path(model_dir, model_id)
    if not path.exists():
        raise AppDataError(f"Model dosyası bulunamadı: {rel(path)}. Modeller repoda models/ klasöründe "
                           f"olmalı (git pull ile güncelleyin).")
    return card


def load_app_model(model_dir: Path, model_id: str):
    """`model_io.load_model` sarmalayıcısı: (model, kart); hatalar Türkçe AppDataError olur."""
    check_model_files(model_dir, model_id)
    try:
        return model_io.load_model(model_dir, model_id)
    except (model_io.ModelVersionError, model_io.FeatureError, KeyError,
            FileNotFoundError, ValueError) as exc:
        raise AppDataError(f"'{model_id}' modeli yüklenemedi: {exc}") from exc


@st.cache_resource(show_spinner="Model yükleniyor…")
def _load_model_cached(model_dir: str, model_id: str):
    return load_app_model(Path(model_dir), model_id)


def get_model(model_id: str):
    """Modeli bir kez yükler, sonraki çağrılarda aynı nesneyi verir: (model, kart)."""
    return _load_model_cached(str(MODELS_DIR), model_id)


# --- Örnek CSV ---
def read_sample(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise AppDataError(f"Örnek CSV bulunamadı: {rel(path)}. Dosya repoda data/ klasöründe olmalı.")
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner="Örnek CSV okunuyor…")
def _read_sample_cached(path: str) -> pd.DataFrame:
    return read_sample(Path(path))


def get_sample(name: str = DEFAULT_SAMPLE) -> pd.DataFrame:
    """Repodaki örnek CSV (önbellekli; her çağrı ayrı bir kopya döner)."""
    return _read_sample_cached(str(DATA_DIR / name))


# --- Gösterim ---
def show_error(exc: Exception) -> None:
    st.error(str(exc), icon=":material/error:")


def models_for(results: dict, dataset: str) -> list[str]:
    """Bir veri setiyle eğitilmiş modellerin kimlikleri (JSON'daki sırayla)."""
    return [mid for mid, m in results["models"].items() if m.get("dataset") == dataset]


def dataset_label(dataset: str) -> str:
    return DATASET_LABELS.get(dataset, dataset)


def render_sidebar(results: dict | None) -> None:
    """Kenar çubuğu: proje adı, veri seti ve model seçimi.

    Öntanımlı model `default_models`'tan gelir. Seçimler session_state'te tutulur;
    sayfalar `selected_dataset()` / `selected_model_id()` ile okur.
    """
    sb = st.sidebar
    sb.markdown(f"### {PROJECT_TITLE}")
    sb.caption(PROJECT_SUBTITLE)
    if results is None:
        return

    defaults = results["default_models"]
    datasets = list(defaults)
    if st.session_state.get(DATASET_KEY) not in datasets:
        st.session_state[DATASET_KEY] = datasets[0]
    dataset = sb.selectbox("Eğitim veri seti", datasets, key=DATASET_KEY, format_func=dataset_label)

    options = models_for(results, dataset)
    if not options:
        sb.warning("Bu veri seti için kayıtlı model yok.")
        return
    if st.session_state.get(MODEL_KEY) not in options:
        st.session_state[MODEL_KEY] = defaults.get(dataset, options[0])

    def model_label(mid: str) -> str:
        return f"{mid} (öntanımlı)" if mid == defaults.get(dataset) else mid

    model_id = sb.selectbox("Model", options, key=MODEL_KEY, format_func=model_label)
    sb.caption(f"Algoritma: {results['models'][model_id].get('model', '?')}")
    try:
        check_model_files(MODELS_DIR, model_id)
    except AppDataError as exc:
        sb.error(str(exc), icon=":material/error:")


def selected_dataset() -> str | None:
    return st.session_state.get(DATASET_KEY)


def selected_model_id() -> str | None:
    return st.session_state.get(MODEL_KEY)


def step_placeholder(step: str, contents: str) -> None:
    """İskelet sayfalarda: bu sayfanın hangi adımda, neyle doldurulacağı."""
    st.info(f"Bu sayfa {step} doldurulacak. Planlanan içerik: {contents}", icon=":material/construction:")
