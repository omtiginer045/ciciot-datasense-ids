"""Arayüzün ortak yardımcıları: yollar, sonuç JSON'u, model ve örnek CSV yükleme, kenar çubuğu.

Bütün yollar bu dosyanın konumuna (repo köküne) göre kurulur; Streamlit hangi klasörden
başlatılırsa başlatılsın aynı dosyalar okunur. Sayfalar veriyi yalnızca buradaki
fonksiyonlarla okur; sonuç sayıları `app/data/sonuclar_arayuz.json`'dan gelir, elle yazılmaz.

Hatalar (`AppDataError`) Türkçe ve ne yapılacağını söyleyen mesajlar taşır; sayfalar bunları
`show_error` ile gösterir, uygulama çökmez.
"""
import json
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import streamlit as st

from ciciot_ids import model_io
from ciciot_ids.features import (CLASSES, EXCLUDED_FEATURES, FEATURE_PREFIX, FEATURES, ID_COLUMNS,
                                 LABEL_COLUMNS, LEAK_COLUMNS, LIST_SUFFIXES, LOG_PREFIX, TARGET_COLUMN,
                                 TIME_COLUMNS)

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
