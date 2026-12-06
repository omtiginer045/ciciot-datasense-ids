"""Arayüzün ortak yardımcıları: yollar, sonuç JSON'u, model ve örnek CSV yükleme, kenar çubuğu.

Bütün yollar bu dosyanın konumuna (repo köküne) göre kurulur; Streamlit hangi klasörden
başlatılırsa başlatılsın aynı dosyalar okunur. Sayfalar veriyi yalnızca buradaki
fonksiyonlarla okur; sonuç sayıları `app/data/sonuclar_arayuz.json`'dan gelir, elle yazılmaz.

Hatalar (`AppDataError`) Türkçe ve ne yapılacağını söyleyen mesajlar taşır; sayfalar bunları
`show_error` ile gösterir, uygulama çökmez.
"""
import importlib.metadata
import io
import json
import platform
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import streamlit as st

from ciciot_ids import evaluate, model_io
from ciciot_ids.features import (CLASSES, EXCLUDED_FEATURES, FEATURE_PREFIX, FEATURES, ID_COLUMNS,
                                 LABEL_COLUMNS, LEAK_COLUMNS, LIST_SUFFIXES, LOG_PREFIX, TARGET_COLUMN,
                                 TIME_COLUMNS, missing_features)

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


class PageSpec(NamedTuple):
    """Bir arayüz sayfası: `app/views/` altındaki dosya, gösterilen ad, simge, kısa tanıtım."""
    file: str
    title: str
    icon: str
    summary: str


# Sayfaların adı ve sırası TEK yerde: main.py bunlardan st.Page kurar, ana sayfa bağlantıları
# buradan çizer. İlk sayfa öntanımlıdır.
PAGES: tuple[PageSpec, ...] = (
    PageSpec("home.py", "Ana sayfa", ":material/home:",
             "Projenin özeti ve öne çıkan sonuçlar."),
    PageSpec("dataset.py", "Veri seti", ":material/table_chart:",
             "İki veri setinin sınıf dağılımı ve modele giren öznitelikler."),
    PageSpec("model_test.py", "Model testi", ":material/science:",
             "Eğitilmiş modelle örnek CSV üzerinde tahmin; metrikler ve karışıklık matrisi."),
    PageSpec("cross.py", "Çapraz karşılaştırma", ":material/compare_arrows:",
             "Set içi ve çapraz sonuçların sınıf bazında, ayrıntılı karşılaştırması."),
    PageSpec("about.py", "Hakkında", ":material/info:",
             "Yöntem, veri kaynakları, atıf ve yapay zekâ kullanımı."),
)


def page_path(spec: PageSpec) -> str:
    """`st.page_link` için sayfa yolu (main.py'nin klasörüne göre)."""
    return f"views/{spec.file}"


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


# --- Sonuç kayıtlarını bulma ---
SCENARIO_WITHIN = "set_ici"   # 4 katlı set içi (within_cv)
SCENARIO_CROSS = "capraz"     # bir setle eğitim, diğerinde test (cross)

# Ana sayfada gösterilen kayıtlar (seçim burada, açıkça):
# - Algoritma RandomForest (2023 ana modelinin algoritması); tabloda HistGB de gösterilir.
# - Set içi kayıt `benign_150k` koşusundan: çapraz koşu (`capraz_150k`) ile aynı benign
#   örneklemini kullanır, bu yüzden çapraz sonuçlarla yan yana konabilir (`tum_veri` konmaz).
HEADLINE_MODEL = "RandomForest"
HEADLINE_RUNS = {SCENARIO_WITHIN: "benign_150k", SCENARIO_CROSS: "capraz_150k"}
HEADLINE_DIRECTIONS: tuple[tuple[str, str, str], ...] = (   # (senaryo, eğitim, test)
    (SCENARIO_WITHIN, "CICIoT2023", "CICIoT2023"),
    (SCENARIO_CROSS, "CICIoT2023", "CICIoT2025"),
    (SCENARIO_CROSS, "CICIoT2025", "CICIoT2023"),
    (SCENARIO_WITHIN, "CICIoT2025", "CICIoT2025"),
)
SCENARIO_LABELS = {SCENARIO_WITHIN: "Set içi", SCENARIO_CROSS: "Çapraz"}
DATASET_SHORT = {"CICIoT2023": "2023", "CICIoT2025": "2025"}
MODEL_LABELS = {"RandomForest": "RandomForest", "HistGB": "HistGradientBoosting"}
NO_RESULT = "Sonuç yok"


def find_record(results: dict, scenario: str, train: str, test: str, model: str,
                run: str | None = None) -> dict | None:
    """`within_cv` ve `cross` içinde senaryo/eğitim/test/algoritma (ve koşu) ile kayıt arar.

    Eşleşme yoksa None. Koşu verilmeden birden fazla kayıt eşleşirse AppDataError: hangi
    kaydın gösterileceği çağıran tarafta açıkça seçilmeli.
    """
    found = [r for r in results["within_cv"] + results["cross"]
             if r["scenario"] == scenario and r["train"] == train and r["test"] == test
             and r["model"] == model and (run is None or r["run"] == run)]
    if len(found) > 1:
        ids = ", ".join(r["id"] for r in found)
        raise AppDataError(f"Birden fazla sonuç kaydı eşleşti ({ids}); koşu (run) belirtilmeli.")
    return found[0] if found else None


def find_missing(results: dict, scenario: str, train: str, test: str) -> dict | None:
    """`missing` listesindeki (sonucu olmayan) deney kaydı; yoksa None."""
    for item in results["missing"]:
        if (item["scenario"], item["train"], item["test"]) == (scenario, train, test):
            return item
    return None


def arrow_label(train: str, test: str) -> str:
    """Ör. '2023 → 2025' (eğitim → test)."""
    return f"{DATASET_SHORT.get(train, train)} → {DATASET_SHORT.get(test, test)}"


def direction_label(scenario: str, train: str, test: str) -> str:
    """Ör. 'Çapraz · 2023 → 2025'."""
    return f"{SCENARIO_LABELS.get(scenario, scenario)} · {arrow_label(train, test)}"


def headline_rows(results: dict, model: str = HEADLINE_MODEL) -> list[dict]:
    """Ana sayfadaki dört yön için (HEADLINE_DIRECTIONS sırasıyla) kayıtlar.

    Her satır: scenario, train, test, model, run, label, record (yoksa None), missing
    (`missing` listesindeki not; yoksa None).
    """
    rows = []
    for scenario, train, test in HEADLINE_DIRECTIONS:
        run = HEADLINE_RUNS[scenario]
        rows.append({
            "scenario": scenario, "train": train, "test": test, "model": model, "run": run,
            "label": direction_label(scenario, train, test),
            "record": find_record(results, scenario, train, test, model, run),
            "missing": find_missing(results, scenario, train, test),
        })
    return rows


def generalization_comment(rows: list[dict]) -> str | None:
    """Kısa yorum (Markdown; Ana sayfa ve README aynı metni kullanır).

    Yalnızca sayılar bunu destekliyorsa yazılır: `headline_rows` satırlarında set içi kayıt ve iki
    çapraz kayıt var ve iki çapraz yönün makro F1'i de set içinin altında. Aksi hâlde None.
    """
    within = next((r["record"] for r in rows
                   if r["scenario"] == SCENARIO_WITHIN and r["record"] is not None), None)
    crosses = [r for r in rows if r["scenario"] == SCENARIO_CROSS]
    if within is None or not crosses or any(r["record"] is None for r in crosses):
        return None
    w = within["scores"]["macro_f1"]
    if not all(r["record"]["scores"]["macro_f1"] < w for r in crosses):
        return None
    cross_text = " ve ".join(f"{arrow_label(r['train'], r['test'])}: "
                             f"{fmt_score(r['record']['scores']['macro_f1'])}" for r in crosses)
    return (f"**Kısa yorum.** Çapraz testte makro F1 ({cross_text}), 2023 set içi sonucunun "
            f"({fmt_score(w)}) belirgin biçimde altına düşüyor. Bu sonuçlara göre model, "
            f"eğitildiği ağın dışına **zayıf genelleşiyor**. Hangi sınıfların taşındığı, hangilerinin "
            f"kaybolduğu *Çapraz karşılaştırma* sayfasında.")


def fmt_score(value: float | None) -> str:
    """Skor, Türkçe ondalık virgülüyle 3 basamak (ör. 0,700); değer yoksa 'Sonuç yok'."""
    return NO_RESULT if value is None else f"{value:.3f}".replace(".", ",")


def fmt_int(value: int) -> str:
    """Tam sayı, Türkçe binlik ayırıcıyla (ör. 150.000)."""
    return f"{int(value):,}".replace(",", ".")


def fmt_pct(share: float) -> str:
    """Oran (0–1) Türkçe yüzde olarak: %23,4; %1'in altında iki basamak (%0,23)."""
    digits = 2 if share < 0.01 else 1
    return "%" + f"{100 * share:.{digits}f}".replace(".", ",")


def fmt_decimal(value: float, digits: int = 1) -> str:
    """Ondalık sayı, Türkçe virgülle (ör. 28,3)."""
    return f"{value:.{digits}f}".replace(".", ",")


# --- Veri seti sayfası: sınıf dağılımları ---
# Sınıfların kısa Türkçe açıklaması (sıra CLASSES ile aynı olmalı; testte denetlenir).
CLASS_DESCRIPTIONS = {
    "benign": "Normal trafik (saldırı yok)",
    "recon": "Keşif: ağ, port ve işletim sistemi taraması",
    "mitm": "Ortadaki adam (ör. ARP/DNS sahteciliği)",
    "web": "Web uygulamalarına saldırı (ör. SQL enjeksiyonu, XSS)",
    "bruteforce": "Kaba kuvvetle parola deneme",
}

DIST_FROM_RUN = "run"       # runs[<koşu>]["class_distribution_2023"]
DIST_FROM_MODEL = "model"   # models[<model>]["training_data"]["class_distribution"]


class DistSpec(NamedTuple):
    """Veri seti sayfasında gösterilen bir sınıf dağılımı: hangi set, JSON'un neresinden."""
    key: str
    dataset: str
    title: str
    kind: str   # DIST_FROM_RUN ya da DIST_FROM_MODEL
    ref: str    # koşu adı ya da model kimliği


# Veri seti sayfasında gösterilen dağılımlar (seçim burada, açıkça):
# - CICIoT2023 iki biçimde: `tum_veri` koşusu (bütün satırlar) ve `benign_150k` koşusu (benign
#   örneklemli; modeller, set içi ve çapraz deneyler bu veriyle eğitildi/test edildi).
# - CIC IIoT 2025: `ciciot2025_hgb` modelinin eğitim verisi (bütün satırlar; benign örneklemi
#   uygulanmadı). 2025 için `runs` kaydı yok; aynı dağılım çapraz testin `support`'unda da var.
DATASET_DISTRIBUTIONS: tuple[DistSpec, ...] = (
    DistSpec("2023_all", "CICIoT2023", "CICIoT2023 · bütün satırlar", DIST_FROM_RUN, "tum_veri"),
    DistSpec("2023_sampled", "CICIoT2023", "CICIoT2023 · benign örneklemli", DIST_FROM_RUN, "benign_150k"),
    DistSpec("2025_all", "CICIoT2025", f"{DATASET_LABELS['CICIoT2025']} · bütün satırlar",
             DIST_FROM_MODEL, "ciciot2025_hgb"),
)


def ordered_counts(counts: dict, where: str) -> dict[str, int]:
    """Sınıf sayılarını CLASSES sırasıyla verir; bir sınıf eksikse AppDataError."""
    missing = [c for c in CLASSES if c not in counts]
    if missing:
        raise AppDataError(f"{where}: sınıf dağılımında eksik sınıf var ({', '.join(missing)}). {REGENERATE_HINT}")
    return {c: int(counts[c]) for c in CLASSES}


def class_distribution(results: dict, spec: DistSpec) -> dict | None:
    """Bir dağılımın JSON'daki kaydı: counts (CLASSES sırasıyla), total, source, note.

    Kayıt JSON'da yoksa None (sayfa "Sonuç yok" der, sayı uydurmaz).
    """
    if spec.kind == DIST_FROM_RUN:
        run = results["runs"].get(spec.ref)
        if run is None or "class_distribution_2023" not in run:
            return None
        counts = ordered_counts(run["class_distribution_2023"], f"runs.{spec.ref}")
        source, note = f"{run.get('source', '?')} (`{spec.ref}` koşusu)", run.get("description")
    elif spec.kind == DIST_FROM_MODEL:
        model = results["models"].get(spec.ref)
        if model is None or "class_distribution" not in model.get("training_data", {}):
            return None
        data = model["training_data"]
        counts = ordered_counts(data["class_distribution"], f"models.{spec.ref}")
        source = f"{model.get('source', 'models/model_card.json')} (`{spec.ref}` eğitim verisi)"
        note = None
        if not data.get("benign_sample_applied", True) and data.get("benign_sample"):
            note = (f"Benign satır sayısı ({fmt_int(counts['benign'])}) örneklem sınırından "
                    f"({fmt_int(data['benign_sample'])}) az olduğu için benign örneklemi uygulanmadı; "
                    f"bütün satırlar kullanıldı.")
    else:
        raise ValueError(f"Bilinmeyen dağılım türü: {spec.kind}")
    return {"spec": spec, "counts": counts, "total": sum(counts.values()), "source": source, "note": note}


def class_distributions(results: dict) -> list[dict]:
    """DATASET_DISTRIBUTIONS sırasıyla dağılımlar; kaydı olmayanın yerinde `counts` None."""
    out = []
    for spec in DATASET_DISTRIBUTIONS:
        dist = class_distribution(results, spec)
        out.append(dist or {"spec": spec, "counts": None, "total": None, "source": None, "note": None})
    return out


def same_distribution(results: dict, dataset: str, counts: dict) -> dict[str, list]:
    """Aynı sınıf dağılımını kullanan JSON kayıtları (veri setinin nerede kullanıldığını göstermek için).

    runs: 2023 dağılımı `counts` olan koşu adları (yalnız CICIoT2023); models: bu setle eğitilmiş ve
    eğitim verisinin (ayrılmadan önceki) dağılımı `counts` olan model kimlikleri; cross: test seti
    `dataset` olan ve `support`'u `counts` olan çapraz kayıtlar.
    """
    runs = [name for name, run in results["runs"].items()
            if dataset == "CICIoT2023" and "class_distribution_2023" in run
            and ordered_counts(run["class_distribution_2023"], f"runs.{name}") == counts]
    models = [mid for mid, m in results["models"].items()
              if m.get("dataset") == dataset and "class_distribution" in m.get("training_data", {})
              and ordered_counts(m["training_data"]["class_distribution"], f"models.{mid}") == counts]
    cross = [r for r in results["cross"]
             if r["test"] == dataset and r.get("support") and ordered_counts(r["support"], r["id"]) == counts]
    return {"runs": runs, "models": models, "cross": cross}


def imbalance(counts: dict) -> dict:
    """Sınıf dengesizliği özeti: en az/en çok örnekli sınıf, oranları ve aralarındaki kat farkı."""
    total = sum(counts.values())
    small = min(counts, key=counts.get)
    large = max(counts, key=counts.get)
    return {
        "smallest": small, "smallest_count": counts[small], "smallest_share": counts[small] / total,
        "largest": large, "largest_count": counts[large], "largest_share": counts[large] / total,
        "ratio": counts[large] / counts[small] if counts[small] else None,
    }


DIST_COLUMN = "Dağılım"
TOTAL_COLUMN = "Toplam"


def count_share(count: int, total: int) -> str:
    """Tablo hücresi: sayı ve setteki payı, ör. '1.617 (%0,23)'."""
    return f"{fmt_int(count)} ({fmt_pct(count / total)})"


def distribution_table(dists: list[dict]) -> pd.DataFrame:
    """Dağılım tablosu: satır = dağılım, sütun = sınıf (CLASSES sırası) + Toplam; hücre 'sayı (pay)'."""
    rows = []
    for dist in dists:
        row = {DIST_COLUMN: dist["spec"].title}
        if dist["counts"] is None:
            row.update({c: NO_RESULT for c in (*CLASSES, TOTAL_COLUMN)})
        else:
            row.update({c: count_share(dist["counts"][c], dist["total"]) for c in CLASSES})
            row[TOTAL_COLUMN] = fmt_int(dist["total"])
        rows.append(row)
    return pd.DataFrame(rows, columns=[DIST_COLUMN, *CLASSES, TOTAL_COLUMN])


# --- Veri seti sayfası: öznitelikler ve modele girmeyen kolonlar ---
STAT_LABELS = {"avg": "ortalama", "max": "en büyük", "min": "en küçük",
               "std_deviation": "standart sapma", "count": "sayı"}
DIRECTION_LABELS = {"all": "tümü", "src": "kaynak (src)", "dst": "hedef (dst)"}

GROUP_PACKET_FIELDS = "Paket alanlarının istatistikleri"
GROUP_TIMING = "Zamanlama"
GROUP_COUNTS = "Paket ve bayrak sayıları"
GROUP_DISTINCT = "Farklı adres, port ve protokol sayıları"
FEATURE_GROUPS = (GROUP_PACKET_FIELDS, GROUP_TIMING, GROUP_COUNTS, GROUP_DISTINCT)

# Öznitelik adının ölçtüğü büyüklük → (grup, açıklama). Tanımlar extractor/datasense_extractor.py'den.
FEATURE_MEASURES = {
    "packet-size": (GROUP_PACKET_FIELDS, "Paketin (çerçevenin) boyu, bayt"),
    "ip-length": (GROUP_PACKET_FIELDS, "IP paket uzunluğu, bayt"),
    "header-length": (GROUP_PACKET_FIELDS, "IP başlık uzunluğu, bayt"),
    "payload-length": (GROUP_PACKET_FIELDS, "Yük uzunluğu (TCP'de tcp.len, UDP'de udp.length)"),
    "ttl": (GROUP_PACKET_FIELDS, "IP TTL değeri"),
    "ip-flags": (GROUP_PACKET_FIELDS, "IP bayrak alanının sayısal değeri"),
    "tcp-flags": (GROUP_PACKET_FIELDS, "TCP bayrak alanının sayısal değeri"),
    "window-size": (GROUP_PACKET_FIELDS, "TCP pencere boyu"),
    "mss": (GROUP_PACKET_FIELDS, "TCP MSS (en büyük segment boyu) seçeneği"),
    "time-delta": (GROUP_TIMING, "Ardışık paketler arasındaki süre"),
    "interval-packets": (GROUP_TIMING, "Paketler arası ortalama süre: (son − ilk paket zamanı) / (paket sayısı − 1)"),
    "packets": (GROUP_COUNTS, "Paket sayısı (src: cihazın gönderdiği, dst: cihazın aldığı)"),
    "tcp-flags-ack": (GROUP_COUNTS, "ACK bayraklı TCP paketi sayısı"),
    "tcp-flags-fin": (GROUP_COUNTS, "FIN bayraklı TCP paketi sayısı"),
    "tcp-flags-psh": (GROUP_COUNTS, "PSH bayraklı TCP paketi sayısı"),
    "tcp-flags-rst": (GROUP_COUNTS, "RST bayraklı TCP paketi sayısı"),
    "tcp-flags-syn": (GROUP_COUNTS, "SYN bayraklı TCP paketi sayısı"),
    "tcp-flags-urg": (GROUP_COUNTS, "URG bayraklı TCP paketi sayısı"),
    "fragmented-packets": (GROUP_COUNTS, "Parçalanmış IP paketi sayısı"),
    "fragmentation-score": (GROUP_COUNTS, "Parçalanmış IP paketlerinin penceredeki oranı"),
    "ips": (GROUP_DISTINCT, "Paketlerdeki farklı IP adresi sayısı"),
    "macs": (GROUP_DISTINCT, "Paketlerdeki farklı MAC adresi sayısı"),
    "ports": (GROUP_DISTINCT, "Paketlerdeki farklı port sayısı"),
    "protocols": (GROUP_DISTINCT, "Farklı protokol sayısı (paketin en üst katmanı; src: cihazın gönderdiği, "
                                  "dst: aldığı paketler)"),
}


def describe_feature(name: str) -> dict:
    """Öznitelik adını parçalara ayırır: ölçülen büyüklük, yön (all/src/dst), istatistik, grup, açıklama.

    Ör. `network_packet-size_std_deviation` → packet-size, standart sapma;
    `network_ips_dst_count` → ips, hedef (dst), sayı. Tanınmayan ad için grup ve açıklama None.
    """
    rest = name[len(FEATURE_PREFIX):] if name.startswith(FEATURE_PREFIX) else name
    stat = None
    for key in STAT_LABELS:
        if rest.endswith("_" + key):
            rest, stat = rest[:-len(key) - 1], key
            break
    measure, _, direction = rest.partition("_")
    group, description = FEATURE_MEASURES.get(measure, (None, None))
    return {"name": name, "measure": measure, "direction": direction or None, "stat": stat,
            "group": group, "description": description}


def feature_table() -> pd.DataFrame:
    """Modele giren öznitelikler (FEATURES sırasıyla) ve açıklamaları."""
    rows = []
    for i, name in enumerate(FEATURES, start=1):
        d = describe_feature(name)
        rows.append({
            "#": i,
            "Öznitelik": name,
            "Grup": d["group"] or "?",
            "Açıklama": d["description"] or "?",
            "Yön": DIRECTION_LABELS.get(d["direction"], "—"),
            "İstatistik": STAT_LABELS.get(d["stat"], "—"),
        })
    return pd.DataFrame(rows)


class ColumnGroup(NamedTuple):
    """CSV kolonlarının bir grubu: modele girip girmediği ve nedeni."""
    key: str
    title: str
    in_model: bool
    columns: str   # gösterim için kolon adları ya da kalıp (Markdown: kod biçiminde)
    reason: str


def _names(columns) -> str:
    """Kolon adları kod biçiminde (alfabetik); tablo Markdown olarak çizilir (`st.table`)."""
    return ", ".join(f"`{c}`" for c in sorted(columns))


# Kolon grupları (sıra: tabloda gösterim sırası). Kolon adları features.py sabitlerinden gelir.
COLUMN_GROUPS: tuple[ColumnGroup, ...] = (
    ColumnGroup("feature", "Modele giren öznitelikler", True,
                f"`{FEATURE_PREFIX}…` ile başlayan {len(FEATURES)} sayısal kolon",
                "Pencerenin ağ trafiği istatistikleri; iki veri setinde de aynı yöntemle hesaplanır."),
    ColumnGroup("leak", "Sızıntı kolonu", False, _names(LEAK_COLUMNS),
                "Penceredeki saldırgan paket sayısı: saldırı satırlarının hepsinde 0'dan büyüktür, yani "
                "etiketi doğrudan söyler. Yalnızca 2023 etiketlemesinde ve denetimde kullanılır."),
    ColumnGroup("id", "Kimlik", False, _names(ID_COLUMNS),
                "Cihazı tanıtır; model belirli cihazları ezberler, başka bir ağa taşınamaz."),
    ColumnGroup("label", "Etiket", False, _names(LABEL_COLUMNS),
                f"Doğru cevap (`{TARGET_COLUMN}` = {len(CLASSES)} sınıflı hedef); girdi olamaz."),
    ColumnGroup("time", "Zaman", False, _names(TIME_COLUMNS),
                "Kayıt zamanı; her saldırı ayrı zamanda kaydedildiği için sınıfı ele verir."),
    ColumnGroup("excluded", "Hatalı kolon", False, _names(EXCLUDED_FEATURES),
                "Resmî 2025 verisinde yanlış hesaplanmış (her zaman `network_macs_src_count` ile aynı)."),
    ColumnGroup("list", "Liste kolonları", False,
                " / ".join(f"`{FEATURE_PREFIX}…{s}`" for s in LIST_SUFFIXES),
                "IP, MAC, port ve protokol listeleri; sayısal değil. Listelerin eleman sayıları `_count` ile biten "
                "öznitelikleriyle modele girer."),
    ColumnGroup("log", "Log (sensör) kolonları", False, f"`{LOG_PREFIX}…`",
                "Sensör kayıtlarından gelir; 2023'te bu veri yok (hep 0), iki set arasında karşılaştırılamaz."),
)
OTHER_GROUP = ColumnGroup("other", "Tanınmayan kolonlar", False, "—", "Kurallarda tanımlı değil; modele girmez.")


def column_group(column: str) -> str:
    """Bir CSV kolonunun grubu (COLUMN_GROUPS anahtarı); hiçbirine uymuyorsa 'other'."""
    if column in FEATURES:
        return "feature"
    for key, names in (("leak", LEAK_COLUMNS), ("id", ID_COLUMNS), ("label", LABEL_COLUMNS),
                       ("time", TIME_COLUMNS), ("excluded", EXCLUDED_FEATURES)):
        if column in names:
            return key
    if column.startswith(FEATURE_PREFIX) and column.endswith(LIST_SUFFIXES):
        return "list"
    if column.startswith(LOG_PREFIX):
        return "log"
    return "other"


def column_groups(columns) -> dict[str, list[str]]:
    """Kolonları gruplara ayırır (COLUMN_GROUPS sırasıyla, sonda 'other'); her grupta CSV sırası korunur."""
    out = {g.key: [] for g in (*COLUMN_GROUPS, OTHER_GROUP)}
    for column in columns:
        out[column_group(column)].append(column)
    return out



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


def sample_info(model_dir: Path, name: str = DEFAULT_SAMPLE) -> dict | None:
    """Örnek CSV'nin model kartındaki kaydı (`samples[<ad>]`: veri seti, hangi modellerin ayrılan
    katından üretildiği, kat, özet); kayıt yoksa None. Kart, örneğin kaynağının tek doğru yeridir."""
    return model_io.read_cards(model_dir)["samples"].get(name)


# --- Model testi ---
# Test verisinin seçili modele göre türü (CLAUDE.md 6. kural: gösterilen model test edildiği
# satırlarla eğitilmiş olamaz).
CONTEXT_HOLDOUT = "holdout"   # örnek CSV bu modelin ayrılan katından: eğitimde görülmemiş, set içi
CONTEXT_CROSS = "cross"       # örnek CSV başka veri setinden: çapraz test (ör. 2025 modeli → 2023 örneği)
CONTEXT_SEEN = "seen"         # örnek aynı setten ama bu modelin ayrılan katından değil: skor gösterilmez
CONTEXT_UNKNOWN = "unknown"   # kullanıcının yüklediği CSV: satırların kaynağı bilinmiyor

EMPTY_WINDOW_COLUMN = "network_packets_all_count"   # 0 ise boş pencere (eğitim ve testten çıkarılır)
MAX_LISTED = 8                # hata mesajlarında adı yazılan en fazla kolon
NO_LABEL = "(boş)"            # etiket hücresi boş olan satırlar


def _listed(columns: list[str]) -> str:
    shown = ", ".join(f"`{c}`" for c in columns[:MAX_LISTED])
    return shown + (f" ve {len(columns) - MAX_LISTED} kolon daha" if len(columns) > MAX_LISTED else "")


def read_uploaded_csv(data: bytes, name: str) -> pd.DataFrame:
    """Kullanıcının yüklediği CSV'yi okur; okunamazsa ya da satırı yoksa Türkçe AppDataError."""
    try:
        df = pd.read_csv(io.BytesIO(data), low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise AppDataError(f"'{name}' CSV olarak okunamadı: {exc}. Virgülle ayrılmış, başlık satırlı ve "
                           f"UTF-8 kodlu bir CSV yükleyin.") from exc
    if df.empty:
        raise AppDataError(f"'{name}' dosyasında veri satırı yok.")
    return df


@st.cache_data(show_spinner="CSV okunuyor…", max_entries=4)
def get_uploaded_csv(data: bytes, name: str) -> pd.DataFrame:
    """`read_uploaded_csv` (önbellekli: sayfadaki her etkileşimde dosya yeniden ayrıştırılmaz)."""
    return read_uploaded_csv(data, name)


@dataclass
class PreparedInput:
    """Tahmine hazırlanmış test tablosu ve girdi denetiminin özeti."""
    data: pd.DataFrame                 # boş pencereleri atılmış satırlar (indeks: girdideki satır sırası)
    n_input: int                       # girdideki satır sayısı
    n_empty: int                       # atılan boş pencere sayısı
    dropped: dict[str, list[str]]      # modele girmeyen kolonlar: grup anahtarı → kolonlar (COLUMN_GROUPS sırası)
    has_labels: bool                   # `label2` kolonu var mı
    n_labeled: int                     # etiketi 5 sınıftan biri olan satır sayısı (metrikler bunlarla)
    other_labels: dict[str, int]       # 5 sınıfın dışındaki etiketler → satır sayısı


def prepare_test_input(df: pd.DataFrame) -> PreparedInput:
    """Girdi tablosunu denetler: 63 öznitelik var ve sayısal mı, hangi kolonlar atılacak, etiket var mı.

    Eksik ya da sayısal olmayan öznitelikte Türkçe AppDataError. Boş pencereler
    (`network_packets_all_count == 0`) eğitimde olduğu gibi testten de çıkarılır. Modele girmeyen
    kolonlar (etiket, kimlik, zaman, `attacker_packets`, liste, `log_*`, tanınmayan) burada yalnızca
    raporlanır; tahminde `prepare_features` onları atar.
    """
    missing = missing_features(df.columns)
    if missing:
        raise AppDataError(
            f"CSV'de modelin beklediği {len(FEATURES)} öznitelikten {len(missing)} tanesi eksik: {_listed(missing)}. "
            f"Dosya bu projenin dönüştürücüsüyle (extractor/) ya da CIC IIoT 2025 (DataSense) yöntemiyle üretilmiş "
            f"olmalı; kolon adları değiştirilmemeli.")
    non_numeric = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise AppDataError(f"Şu öznitelik kolonlarında sayı olmayan değerler var: {_listed(non_numeric)}. "
                           f"Öznitelikler yalnızca sayı içermeli.")
    empty = ~(df[EMPTY_WINDOW_COLUMN] > 0)
    data = df[~empty]
    if data.empty:
        raise AppDataError(f"Bütün satırlar boş pencere (`{EMPTY_WINDOW_COLUMN}` = 0); tahmin edilecek satır yok.")
    dropped = {k: cols for k, cols in column_groups(df.columns).items() if k != "feature" and cols}
    has_labels = TARGET_COLUMN in data.columns
    n_labeled, other = 0, {}
    if has_labels:
        labels = data[TARGET_COLUMN].astype("string").fillna(NO_LABEL)
        n_labeled = int(labels.isin(CLASSES).sum())
        other = {str(k): int(v) for k, v in labels[~labels.isin(CLASSES)].value_counts().items()}
    return PreparedInput(data, len(df), int(empty.sum()), dropped, has_labels, n_labeled, other)


def labeled_mask(data: pd.DataFrame) -> pd.Series:
    """Etiketi 5 sınıftan biri olan satırlar (etiket kolonu yoksa hepsi False)."""
    if TARGET_COLUMN not in data.columns:
        return pd.Series(False, index=data.index)
    return data[TARGET_COLUMN].isin(CLASSES)


def run_model_test(model, data: pd.DataFrame) -> dict:
    """Tahmin ve (etiket varsa) metrikler.

    Model yalnızca 63 özniteliği görür (`model_io.predict` → `prepare_features`; diğer kolonlar atılır).
    Metrikler `evaluate.score` ile, etiketi 5 sınıftan biri olan satırlarda hesaplanır: makro F1,
    ikili F1, sınıf F1'leri, karışıklık matrisi (CLASSES sırası). Etiket yoksa `metrics` None.
    """
    out = model_io.predict(model, data)
    mask = labeled_mask(data)
    metrics = None
    if mask.any():
        metrics = evaluate.score(data.loc[mask, TARGET_COLUMN], out.loc[mask, model_io.PREDICTION_COLUMN])
    return {"predictions": out, "metrics": metrics}


@st.cache_data(show_spinner="Tahmin yapılıyor…", max_entries=8)
def _run_model_test_cached(model_dir: str, model_id: str, data: pd.DataFrame) -> dict:
    model, _ = _load_model_cached(model_dir, model_id)
    return run_model_test(model, data)


def get_model_test(model_id: str, data: pd.DataFrame) -> dict:
    """`run_model_test` (önbellekli; aynı model + aynı tabloyla sayfadaki etkileşimlerde yeniden tahmin yapılmaz)."""
    return _run_model_test_cached(str(MODELS_DIR), model_id, data)


def evaluation_context(card: dict, sample: dict | None) -> str:
    """Test verisinin seçili modele göre türü (CONTEXT_*).

    `sample` örnek CSV'nin kart kaydıdır (`sample_info`); yüklenen CSV için None. Örnek, modelin
    ayrılan katından sayılması için modelin kimliği `from_holdout_of`'ta olmalı ve kat özetleri
    (`holdout_fingerprint`) aynı olmalı.
    """
    if sample is None:
        return CONTEXT_UNKNOWN
    if card.get("dataset") != sample.get("dataset"):
        return CONTEXT_CROSS
    split = card.get("split", {})
    same_rows = split.get("holdout_fingerprint") == sample.get("holdout_fingerprint")
    if card.get("model_id") in sample.get("from_holdout_of", []) and same_rows:
        return CONTEXT_HOLDOUT
    return CONTEXT_SEEN


def card_algorithm(card: dict) -> str:
    """Kartta algoritmanın adı (sonuç JSON'undaki `model` adıyla aynı: RandomForest, HistGB)."""
    model = card.get("model")
    return model.get("name", "?") if isinstance(model, dict) else str(model)


def reference_scores(results: dict | None, card: dict, context: str, sample: dict | None) -> list[dict]:
    """Bu testin yan yana konacağı kayıtlı skorlar: kind, label (kısa ad), detail, scores, source.

    Ayrılan kat testinde: modelin ayrılan kat skoru (kart; katın bütünü) ve aynı veri/algoritmanın
    4 katlı set içi skoru (JSON `models[<id>].holdout.comparable_cv`). Çapraz testte: aynı yön ve
    algoritmanın çapraz kaydı (`capraz_150k`). JSON yoksa yalnızca karttaki kayıt döner.
    """
    refs = []
    if context == CONTEXT_HOLDOUT and card.get("holdout_scores"):
        split = card.get("split", {})
        refs.append({"kind": "holdout",
                     "label": f"Ayrılan kat {split.get('holdout_fold', '?')}",
                     "detail": "Demo modelinin ayrılan katının bütünü (tek kat)",
                     "scores": card["holdout_scores"], "source": "models/model_card.json"})
    if results is None:
        return refs
    if context == CONTEXT_HOLDOUT:
        cv_id = results["models"].get(card.get("model_id"), {}).get("holdout", {}).get("comparable_cv")
        record = next((r for r in results["within_cv"] if r["id"] == cv_id), None)
        if record is not None:
            refs.append({"kind": "within_cv", "label": "4 katlı set içi",
                         "detail": f"{record['run']} koşusu; 4 katın birlikte skoru (aynı veri ve algoritma)",
                         "scores": record["scores"], "source": record["source"]})
    elif context == CONTEXT_CROSS and sample is not None:
        run = HEADLINE_RUNS[SCENARIO_CROSS]
        record = find_record(results, SCENARIO_CROSS, card.get("dataset"), sample.get("dataset"),
                             card_algorithm(card), run)
        if record is not None:
            refs.append({"kind": "cross",
                         "label": f"Çapraz {arrow_label(record['train'], record['test'])}",
                         "detail": f"{run} koşusu; bir setin tamamıyla eğitim, diğer setin tamamında test",
                         "scores": record["scores"], "source": record["source"]})
    return refs


THIS_TEST = "Bu test"


def score_table(metrics: dict, refs: list[dict], this_detail: str) -> pd.DataFrame:
    """Bu testin ve kayıtlı skorların özeti: satır = kayıt; makro F1, ikili F1, doğruluk, test satırı."""
    rows = [{"label": THIS_TEST, "detail": this_detail, "scores": metrics, "source": "bu sayfada hesaplandı"}, *refs]
    return pd.DataFrame([{
        "Kayıt": r["label"],
        "Açıklama": r["detail"],
        "Test satırı": fmt_int(r["scores"]["n_test"]),
        "Makro F1": fmt_score(r["scores"].get("macro_f1")),
        "İkili F1": fmt_score(r["scores"].get("binary_f1")),
        "Doğruluk": fmt_score(r["scores"].get("accuracy")),
        "Kaynak": r["source"],
    } for r in rows])


def confusion_support(confusion) -> dict[str, int]:
    """Karışıklık matrisinin satır toplamları = sınıf başına test satırı (CLASSES sırası)."""
    return {c: int(sum(row)) for c, row in zip(CLASSES, confusion)}


def class_score_table(metrics: dict, refs: list[dict]) -> pd.DataFrame:
    """Sınıf bazında F1: satır = sınıf; bu testin destek ve F1'i, yanında kayıtlı skorların F1'i."""
    support = confusion_support(metrics["confusion"])
    rows = []
    for c in CLASSES:
        row = {"Sınıf": c, "Test satırı": fmt_int(support[c]), f"F1 ({THIS_TEST.lower()})": fmt_score(metrics["per_class_f1"][c])}
        for r in refs:
            row[f"F1 ({r['label']})"] = fmt_score(r["scores"]["per_class_f1"].get(c))
        rows.append(row)
    return pd.DataFrame(rows)


def complete_class_rows(metrics: dict, holdout_scores: dict) -> list[dict]:
    """Ayrılan kattaki satırlarının TAMAMI bu testte olan sınıflar ve karışıklık matrisi satırlarının
    kartla aynı olup olmadığı.

    Aynı satırlar + aynı model → aynı tahminler; bu sınıfların matris satırı kartın ayrılan kat
    matrisindeki satırla birebir aynı olmalıdır (örnek CSV'nin gerçekten ayrılan kattan geldiğinin
    bağımsız bir denetimi). Liste: class, rows, match.
    """
    ours, theirs = confusion_support(metrics["confusion"]), confusion_support(holdout_scores["confusion"])
    out = []
    for i, c in enumerate(CLASSES):
        if ours[c] and ours[c] == theirs[c]:
            out.append({"class": c, "rows": ours[c],
                        "match": list(metrics["confusion"][i]) == list(holdout_scores["confusion"][i])})
    return out


PRED_ROW, PRED_TRUE, PRED_PRED, PRED_PROB, PRED_OK = "Satır", "Gerçek sınıf", "Tahmin", "Tahmin olasılığı", "Doğru mu"


def prediction_table(data: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Satır bazında tahmin tablosu (indirme ve önizleme için).

    Satır: girdideki veri satırının sırası (1'den; başlık hariç). Etiket varsa gerçek sınıf ve
    doğru/yanlış; sınıf olasılıkları CLASSES sırasıyla.
    """
    pred = predictions[model_io.PREDICTION_COLUMN]
    table = pd.DataFrame({PRED_ROW: data.index + 1}, index=data.index)
    if TARGET_COLUMN in data.columns:
        table[PRED_TRUE] = data[TARGET_COLUMN]
    table[PRED_PRED] = pred
    proba = [f"{model_io.PROBA_PREFIX}{c}" for c in CLASSES]
    if all(p in predictions.columns for p in proba):
        table[PRED_PROB] = predictions[proba].max(axis=1).round(4)
    if TARGET_COLUMN in data.columns:
        table[PRED_OK] = (data[TARGET_COLUMN] == pred).where(labeled_mask(data))
    for c, p in zip(CLASSES, proba):
        if p in predictions.columns:
            table[f"Olasılık: {c}"] = predictions[p].round(4)
    return table.reset_index(drop=True)


def prediction_counts(data: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Sınıf başına tahmin edilen satır sayısı ve payı; etiket varsa gerçek satır sayısı (CLASSES sırası)."""
    pred = predictions[model_io.PREDICTION_COLUMN].value_counts()
    total = int(pred.sum())
    rows = []
    for c in CLASSES:
        row = {"Sınıf": c, "Tahmin edilen satır": fmt_int(pred.get(c, 0)), "Tahminlerdeki payı": fmt_pct(pred.get(c, 0) / total)}
        if TARGET_COLUMN in data.columns:
            row["Gerçek satır"] = fmt_int((data[TARGET_COLUMN] == c).sum())
        rows.append(row)
    return pd.DataFrame(rows)


# --- Çapraz karşılaştırma sayfası ---
# Gösterilen kayıtlar ana sayfayla aynı, açık seçimdir: yönler HEADLINE_DIRECTIONS, koşular
# HEADLINE_RUNS (set içi `benign_150k`, çapraz `capraz_150k`: aynı benign örneklemi), iki algoritma
# (MODEL_LABELS) birlikte. `tum_veri` koşusu çapraz sonuçlarla yan yana konmaz.
NORMAL_CLASS = "benign"       # ikili F1'de negatif sınıf (evaluate.score ile aynı); diğerleri saldırı

# Sınıf "taşınıyor mu?" kuralı: çapraz F1 / karşılaştırılan set içi F1 oranı (korunma oranı).
KEEP_RATIO = 0.8              # iki çapraz yönde de en az bu oran → taşınıyor
LOSS_RATIO = 0.25             # iki çapraz yönde de bu oranın altı → taşınmıyor
TRANSFER_KEEP = "taşınıyor"
TRANSFER_LOSS = "taşınmıyor"
TRANSFER_MIXED = "yöne bağlı"
TRANSFER_UNKNOWN = "karşılaştırılamaz"

BASIS_SAME_TEST = "same_test"     # set içi kayıt aynı test setinde (fark yalnızca eğitim verisinden)
BASIS_SAME_TRAIN = "same_train"   # set içi kayıt aynı eğitim setiyle (test seti farklı)
BASIS_LABELS = {BASIS_SAME_TEST: "aynı test seti", BASIS_SAME_TRAIN: "aynı eğitim seti, farklı test seti"}


def fmt_delta(value: float) -> str:
    """İşaretli skor farkı, Türkçe virgülle: +0,277 / −0,200."""
    return ("+" if value >= 0 else "−") + fmt_score(abs(value))


def comparison_rows(results: dict) -> list[dict]:
    """Yön × algoritma satırları (`headline_rows` biçimi): yön sırası HEADLINE_DIRECTIONS, her yönde
    algoritmalar MODEL_LABELS sırasıyla. Sonucu olmayan yönde `record` None."""
    by_model = {model: headline_rows(results, model) for model in MODEL_LABELS}
    return [by_model[model][i] for i in range(len(HEADLINE_DIRECTIONS)) for model in MODEL_LABELS]


def available_rows(results: dict, model: str | None = None) -> list[dict]:
    """Sonucu olan yön × algoritma satırları (`comparison_rows` sırası); `model` verilirse yalnız o."""
    return [r for r in comparison_rows(results)
            if r["record"] is not None and (model is None or r["model"] == model)]


def row_option_label(row: dict) -> str:
    """Seçim kutusu etiketi, ör. 'Çapraz · 2025 → 2023 · RandomForest'."""
    return f"{row['label']} · {MODEL_LABELS.get(row['model'], row['model'])}"


def cross_summary_table(results: dict) -> pd.DataFrame:
    """Yön × algoritma özet tablosu: makro F1, ikili F1, doğruluk, test satırı, kayıt ve kaynak.

    Sonucu olmayan yön (`missing`) için skor hücreleri 'Sonuç yok'.
    """
    rows = []
    for row in comparison_rows(results):
        record = row["record"]
        scores = record["scores"] if record else {}
        rows.append({
            "Yön": row["label"],
            "Algoritma": MODEL_LABELS.get(row["model"], row["model"]),
            "Makro F1": fmt_score(scores.get("macro_f1")),
            "İkili F1": fmt_score(scores.get("binary_f1")),
            "Doğruluk": fmt_score(scores.get("accuracy")),
            "Test satırı": fmt_int(scores["n_test"]) if record else "—",
            "Kaynak": record["source"] if record else "—",
        })
    return pd.DataFrame(rows)


def reference_row(rows: list[dict], row: dict) -> tuple[dict | None, str | None]:
    """Çapraz bir satırın karşılaştırılacağı set içi satırı (aynı algoritma) ve dayanağı (BASIS_*).

    Önce test seti aynı olan set içi sonuç aranır (aynı test verisi: fark yalnızca eğitim verisinden);
    yoksa eğitim seti aynı olan (aynı eğitim verisi, farklı test seti). İkisi de yoksa (None, None).
    """
    within = {r["test"]: r for r in rows if r["scenario"] == SCENARIO_WITHIN and r["record"] is not None
              and r["train"] == r["test"] and r["model"] == row["model"]}
    if row["test"] in within:
        return within[row["test"]], BASIS_SAME_TEST
    if row["train"] in within:
        return within[row["train"]], BASIS_SAME_TRAIN
    return None, None


def cross_pairs(results: dict, model: str) -> list[dict]:
    """Bir algoritmanın sonucu olan her çapraz yönü ve karşılaştırıldığı set içi satırı: row, ref, basis."""
    rows = headline_rows(results, model)
    out = []
    for row in rows:
        if row["scenario"] == SCENARIO_CROSS and row["record"] is not None:
            ref, basis = reference_row(rows, row)
            out.append({"row": row, "ref": ref, "basis": basis})
    return out


def class_transfer(results: dict, model: str) -> list[dict]:
    """Sınıf bazında taşınma: her sınıf için çapraz yönlerdeki korunma oranları ve durum (TRANSFER_*).

    Korunma oranı = çapraz F1 / karşılaştırılan set içi F1 (`cross_pairs` sırasıyla). Durum: bütün
    çapraz yönlerde oran ≥ KEEP_RATIO → taşınıyor; hepsinde < LOSS_RATIO → taşınmıyor; arada → yöne
    bağlı. Set içi kayıt yoksa ya da set içi F1 0 ise oran None, durum 'karşılaştırılamaz'.
    """
    pairs = cross_pairs(results, model)
    out = []
    for c in CLASSES:
        ratios = []
        for pair in pairs:
            if pair["ref"] is None:
                ratios.append(None)
                continue
            within = pair["ref"]["record"]["scores"]["per_class_f1"][c]
            cross = pair["row"]["record"]["scores"]["per_class_f1"][c]
            ratios.append(cross / within if within else None)
        if not ratios or any(r is None for r in ratios):
            status = TRANSFER_UNKNOWN
        elif all(r >= KEEP_RATIO for r in ratios):
            status = TRANSFER_KEEP
        elif all(r < LOSS_RATIO for r in ratios):
            status = TRANSFER_LOSS
        else:
            status = TRANSFER_MIXED
        out.append({"class": c, "ratios": ratios, "status": status})
    return out


def class_f1_table(results: dict, model: str) -> pd.DataFrame:
    """Sınıf bazında F1: satır = sınıf; sonucu olan her yönün F1'i, çapraz yönlerin korunma oranı, durum."""
    rows = available_rows(results, model)
    pairs = cross_pairs(results, model)
    transfer = {t["class"]: t for t in class_transfer(results, model)}
    out = []
    for c in CLASSES:
        item = {"Sınıf": c}
        for row in rows:   # eğitim = test ise set içi, değilse çapraz (kolon adı kısa tutulur)
            item[f"F1 {arrow_label(row['train'], row['test'])}"] = fmt_score(
                row["record"]["scores"]["per_class_f1"].get(c))
        for pair, ratio in zip(pairs, transfer[c]["ratios"]):
            arrow = arrow_label(pair["row"]["train"], pair["row"]["test"])
            item[f"Korunma {arrow}"] = "—" if ratio is None else fmt_pct(ratio)
        item["Durum"] = transfer[c]["status"]
        out.append(item)
    return pd.DataFrame(out)


def attack_breakdown(confusion) -> dict:
    """Karışıklık matrisinden (CLASSES sırası, satır = gerçek) saldırı/normal ayrımının özeti.

    detected: saldırı satırlarından saldırı (herhangi bir saldırı sınıfı) olarak tahmin edilenlerin payı;
    correct_type: doğru saldırı sınıfına atananların payı; wrong_type: saldırı denilen ama türü yanlış
    olanların payı; false_alarm: benign satırlardan saldırı olarak tahmin edilenlerin payı.
    """
    b = CLASSES.index(NORMAL_CLASS)
    attack = [i for i in range(len(CLASSES)) if i != b]
    attack_rows = sum(sum(confusion[i]) for i in attack)
    flagged = sum(confusion[i][j] for i in attack for j in attack)
    correct = sum(confusion[i][i] for i in attack)
    benign_rows = sum(confusion[b])
    alarms = benign_rows - confusion[b][b]
    return {
        "detected": flagged / attack_rows if attack_rows else None,
        "correct_type": correct / attack_rows if attack_rows else None,
        "wrong_type": (flagged - correct) / attack_rows if attack_rows else None,
        "false_alarm": alarms / benign_rows if benign_rows else None,
    }


def _pct_or_dash(share: float | None) -> str:
    return "—" if share is None else fmt_pct(share)


def binary_macro_table(results: dict, model: str) -> pd.DataFrame:
    """Bir algoritmanın sonucu olan yönleri için makro F1, ikili F1, aradaki fark ve saldırı özeti."""
    out = []
    for row in available_rows(results, model):
        scores = row["record"]["scores"]
        parts = attack_breakdown(scores["confusion"])
        out.append({
            "Yön": row["label"],
            "Makro F1": fmt_score(scores["macro_f1"]),
            "İkili F1": fmt_score(scores["binary_f1"]),
            "İkili − makro": fmt_delta(scores["binary_f1"] - scores["macro_f1"]),
            "Yakalanan saldırı": _pct_or_dash(parts["detected"]),
            "Doğru tür": _pct_or_dash(parts["correct_type"]),
            "Yanlış alarm": _pct_or_dash(parts["false_alarm"]),
        })
    return pd.DataFrame(out)


def confusion_summary(confusion) -> pd.DataFrame:
    """Her gerçek sınıf için: satır sayısı, doğru tahmin payı (duyarlılık), en sık yanlış tahmin ve payı."""
    out = []
    for i, c in enumerate(CLASSES):
        row = confusion[i]
        total = sum(row)
        wrong = [(row[j], CLASSES[j]) for j in range(len(CLASSES)) if j != i and row[j] > 0]
        top = max(wrong) if wrong else None
        out.append({
            "Gerçek sınıf": c,
            "Satır": fmt_int(total),
            "Doğru tahmin": _pct_or_dash(row[i] / total if total else None),
            "En sık yanlış tahmin": f"{top[1]} ({fmt_pct(top[0] / total)})" if top else "—",
        })
    return pd.DataFrame(out)


def cross_test_distributions(results: dict) -> list[dict]:
    """Gösterilen yönlerin test setleri ve sınıf dağılımı (kayıtların `support`'u; ilk görülme sırası).

    Her öğe: dataset, counts (CLASSES sırası), total, attack_share, records (bu test setini kullanan
    kayıtların id'leri). Aynı test setinin dağılımı kayıtlar arasında farklıysa AppDataError.
    """
    out: dict[str, dict] = {}
    for row in comparison_rows(results):
        record = row["record"]
        if record is None or not record.get("support"):
            continue
        counts = ordered_counts(record["support"], record["id"])
        item = out.get(row["test"])
        if item is None:
            total = sum(counts.values())
            out[row["test"]] = {"dataset": row["test"], "counts": counts, "total": total,
                                "attack_share": 1 - counts[NORMAL_CLASS] / total if total else None,
                                "records": [record["id"]]}
        elif item["counts"] != counts:
            raise AppDataError(f"{dataset_label(row['test'])} test setinin sınıf dağılımı kayıtlar arasında farklı "
                               f"({item['records'][0]}, {record['id']}). {REGENERATE_HINT}")
        else:
            item["records"].append(record["id"])
    return list(out.values())


def cross_distribution_table(dists: list[dict]) -> pd.DataFrame:
    """Test setlerinin dağılım tablosu (dar): satır = sınıf (CLASSES sırası) + Toplam + Saldırı payı,
    sütun = test seti; sınıf hücresi 'sayı (pay)'."""
    rows = []
    for c in CLASSES:
        rows.append({"Sınıf": c, **{dataset_label(d["dataset"]): count_share(d["counts"][c], d["total"])
                                    for d in dists}})
    rows.append({"Sınıf": TOTAL_COLUMN, **{dataset_label(d["dataset"]): fmt_int(d["total"]) for d in dists}})
    rows.append({"Sınıf": "Saldırı payı",
                 **{dataset_label(d["dataset"]): fmt_pct(d["attack_share"]) for d in dists}})
    return pd.DataFrame(rows)


# --- Hakkında sayfası ---
# Proje künyesi (teknik raporun kapağıyla aynı).
STUDENT = "Ömer Coşkun"
ADVISOR = "Ayhan İstanbullu"
UNIVERSITY = "Balıkesir Üniversitesi"
FACULTY = "Mühendislik Fakültesi"
DEPARTMENT = "Bilgisayar Mühendisliği Bölümü"
PROJECT_KIND = "Bitirme projesi"
REPORT_FILES = ("docs/Teknik_Rapor_Omer_Coskun.pdf", "docs/Proje_Gunlugu_Omer_Coskun.pdf")


class DatasetSource(NamedTuple):
    """Bir veri setinin resmî sayfası ve atfı (kaynak: teknik raporun kaynakçası + CIC'in resmî sayfası)."""
    dataset: str      # veri seti kimliği (DATASET_LABELS anahtarı)
    page_url: str     # CIC'in resmî veri seti sayfası (indirme bağlantısı orada)
    citation: str     # makale atfı (Markdown)
    doi: str
    role: str         # bu projedeki rolü


DATASET_PUBLISHER = "Kanada Siber Güvenlik Enstitüsü (Canadian Institute for Cybersecurity, CIC), University of New Brunswick"
DATASET_SOURCES: tuple[DatasetSource, ...] = (
    DatasetSource(
        "CICIoT2023", "https://www.unb.ca/cic/datasets/iotdataset-2023.html",
        "Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., Ghorbani, A. A. (2023). "
        "CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment. "
        "*Sensors*, 23(13), 5941.",
        "10.3390/s23135941",
        "Ham trafik (pcap) bu projenin dönüştürücüsüyle (`extractor/`) 2025 setinin öznitelik yöntemiyle "
        "CSV'ye dönüştürüldü; etiketler saldırgandan paket alan pencerelere göre düzeltildi."),
    DatasetSource(
        "CICIoT2025", "https://www.unb.ca/cic/datasets/iiot-dataset-2025.html",
        "Firouzi, A., Dadkhah, S., Maret, S. A., Ghorbani, A. A. (2025). DataSense: A Real-Time "
        "Sensor-Based Benchmark Dataset for Attack Analysis in IIoT with Multi-Objective Feature Selection. "
        "*Electronics*, 14(20), 4095.",
        "10.3390/electronics14204095",
        "Resmî 1 saniyelik cihaz bazlı CSV'ler olduğu gibi kullanıldı; öznitelik yöntemi bu setten "
        "tersine çıkarıldı ve kolon düzeyinde doğrulandı (`extractor/verify_by_column.csv`)."),
)
# Yazılım atıfları (teknik raporun kaynakçasından).
SOFTWARE_REFERENCES: tuple[str, ...] = (
    "Pedregosa, F. ve ark. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning "
    "Research*, 12, 2825–2830.",
    "Wireshark Foundation. TShark – Terminal-based Wireshark. "
    "<https://www.wireshark.org/docs/man-pages/tshark.html>",
)

# Yapay zekâ kullanım beyanı (metin öğrencinin onayıyla; değiştirilecekse burada).
AI_STATEMENT = (
    "Bu projede danışmanın izniyle Anthropic'in yapay zekâ asistanı Claude kullanılmıştır. Bu repodaki kod "
    "(pcap → CSV dönüştürücüsü, deney ve test programları, ortak kütüphane, arayüz ve testleri) "
    "**Claude Code** yardımıyla yazılmıştır.\n\n"
    "Asistan, projenin kurallarına uyan kod, test ve açıklama metni önerdi. Araştırma sorusu, yöntem, kapsam "
    "ve hangi önerinin kabul edileceği kararları öğrenciye aittir. Dönüşüm, model eğitimi ve deneyler "
    "öğrencinin kendi bilgisayarında çalıştırılmış; sonuçlar ve arayüz öğrenci tarafından kontrol edilmiştir.\n\n"
    "Arayüzdeki sayılar elle yazılmaz; sonuç dosyalarından ve model kartından okunur."
)

REQUIREMENTS_FILE = REPO_ROOT / "requirements.txt"
PYPROJECT_FILE = REPO_ROOT / "pyproject.toml"
PYTHON_PACKAGE = "python"     # model kartındaki `versions` anahtarı


def doi_url(doi: str) -> str:
    return f"https://doi.org/{doi}"


def read_requirements(path: Path = REQUIREMENTS_FILE) -> dict[str, str]:
    """`requirements.txt`'teki sabit sürümler (`ad==sürüm`), dosyadaki sırayla; yoksa AppDataError."""
    path = Path(path)
    if not path.exists():
        raise AppDataError(f"Sürüm dosyası bulunamadı: {rel(path)}.")
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line and not line.startswith("-"):
            name, _, version = line.partition("==")
            pins[name.strip().lower()] = version.strip()
    return pins


def read_python_requirement(path: Path = PYPROJECT_FILE) -> str | None:
    """`pyproject.toml`'daki `requires-python` (ör. '>=3.12'); dosya ya da alan yoksa None."""
    path = Path(path)
    if not path.exists():
        return None
    return tomllib.loads(path.read_text(encoding="utf-8")).get("project", {}).get("requires-python")


def read_model_cards(model_dir: Path) -> dict:
    """Model kartı (`models/model_card.json`); yoksa, bozuksa ya da model kaydı yoksa AppDataError."""
    path = model_io.card_path(model_dir)
    if not path.exists():
        raise AppDataError(f"Model kartı bulunamadı: {rel(path)}. Modeller ve kart repoda models/ klasöründe "
                           f"olmalı (git pull ile güncelleyin).")
    try:
        cards = model_io.read_cards(model_dir)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise AppDataError(f"Model kartı okunamadı ({rel(path)}): {exc}.") from exc
    if not cards["models"]:
        raise AppDataError(f"Model kartında kayıtlı model yok: {rel(path)}.")
    return cards


def card_versions(cards: dict) -> dict[str, str]:
    """Modellerin eğitildiği ortamın sürümleri (kart `versions`); modeller arasında farklıysa 'a / b'."""
    found: dict[str, list[str]] = {}
    for card in cards["models"].values():
        for name, version in card.get("versions", {}).items():
            found.setdefault(name.lower(), [])
            if str(version) not in found[name.lower()]:
                found[name.lower()].append(str(version))
    return {name: " / ".join(versions) for name, versions in found.items()}


def installed_version(package: str) -> str | None:
    """Bu ortamda kurulu sürüm (Python için yorumlayıcının sürümü); kurulu değilse None."""
    if package == PYTHON_PACKAGE:
        return platform.python_version()
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


VERSION_SAME, VERSION_DIFFERENT = "aynı", "farklı"


def software_table(pins: dict[str, str], trained: dict[str, str], python_requirement: str | None,
                   installed=installed_version) -> pd.DataFrame:
    """Yazılım sürümleri: satır = Python + requirements.txt'teki paketler (dosya sırasıyla) + kartta olup
    requirements'ta olmayanlar. Sütunlar: istenen (requirements.txt / pyproject), eğitimdeki (kart),
    bu ortamdaki. Durum: sabit sürüm, kart ve kurulu sürüm (hangileri varsa) aynıysa 'aynı'."""
    names = [PYTHON_PACKAGE, *pins, *(n for n in trained if n != PYTHON_PACKAGE and n not in pins)]
    rows = []
    for name in names:
        wanted = (f"{python_requirement} (pyproject.toml)" if python_requirement else "—") \
            if name == PYTHON_PACKAGE else pins.get(name, "—")
        here = installed(name)
        compared = [v for v in (pins.get(name), trained.get(name), here) if v is not None]
        same = here is not None and len(set(compared)) == 1
        rows.append({
            "Yazılım": "Python" if name == PYTHON_PACKAGE else name,
            "İstenen": wanted,
            "Model eğitiminde": trained.get(name, "—"),
            "Bu ortamda": here or "kurulu değil",
            "Durum": VERSION_SAME if same else VERSION_DIFFERENT,
        })
    return pd.DataFrame(rows)


def tuned_params(model) -> dict:
    """Bir scikit-learn modelinin öntanımlıdan farklı ayarlanmış hiperparametreleri (`get_params` ile)."""
    default = type(model)().get_params()
    return {k: v for k, v in model.get_params().items() if default.get(k) != v}


# Hakkında sayfasında öntanımlı değerinde olsa da gösterilen temel hiperparametreler (yalnız adlar;
# değerler `make_models`'ın kurduğu modelden okunur).
KEY_PARAMS = {
    "RandomForest": ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight"),
    "HistGB": ("max_iter", "learning_rate", "max_leaf_nodes", "min_samples_leaf", "early_stopping", "class_weight"),
}
PARAMS_TUNED = "Ayarlanan hiperparametreler"
PARAMS_DEFAULT = "Öntanımlı değerindekiler"


def hyperparameter_table() -> pd.DataFrame:
    """Algoritmalar ve hiperparametreleri (`evaluate.make_models`; Markdown, `st.table` için).

    İki kolon: öntanımlıdan farklı ayarlananlar ve KEY_PARAMS'taki temel hiperparametrelerden öntanımlı
    değerinde kalanlar.
    """
    rows = []
    for name, model in evaluate.make_models().items():
        params, tuned = model.get_params(), tuned_params(model)
        kept = [k for k in sorted(KEY_PARAMS.get(name, ())) if k not in tuned]
        rows.append({"Algoritma": MODEL_LABELS.get(name, name),
                     "scikit-learn sınıfı": f"`{type(model).__name__}`",
                     PARAMS_TUNED: ", ".join(f"`{k}={params[k]}`" for k in sorted(tuned)) or "—",
                     PARAMS_DEFAULT: ", ".join(f"`{k}={params[k]}`" for k in kept) or "—"})
    return pd.DataFrame(rows)


def demo_model_table(cards: dict) -> pd.DataFrame:
    """Arayüzdeki demo modelleri (kart): eğitim seti, eğitim satırı, ayrılan kat ve satırı, dosya boyutu."""
    rows = []
    for model_id, card in cards["models"].items():
        data, split = card.get("training_data", {}), card.get("split", {})
        fold, n = split.get("holdout_fold"), split.get("n_splits")
        rows.append({
            "Model": model_id,
            "Algoritma": MODEL_LABELS.get(card_algorithm(card), card_algorithm(card)),
            "Eğitim seti": dataset_label(card.get("dataset", "?")),
            "Eğitim satırı": fmt_int(data["train_rows"]) if "train_rows" in data else "—",
            "Ayrılan kat": f"{fold}. kat ({n} kattan)" if fold and n else "—",
            "Ayrılan kat satırı": fmt_int(data["holdout_rows"]) if "holdout_rows" in data else "—",
            "Dosya (MB)": fmt_decimal(card["file_size_mb"]) if "file_size_mb" in card else "—",
        })
    return pd.DataFrame(rows)


def excluded_column_groups() -> list[ColumnGroup]:
    """Modele girmeyen kolon grupları (COLUMN_GROUPS sırasıyla)."""
    return [g for g in COLUMN_GROUPS if not g.in_model]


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
