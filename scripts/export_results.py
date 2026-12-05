#!/usr/bin/env python3
"""Arayüzün sonuç dosyasını (`app/data/sonuclar_arayuz.json`) üretir.

Girdi (yalnızca okunur, değiştirilmez):
  - `results/<koşu>/sonuclar.json` (+ varsa `ozet.csv`, çapraz kontrol için): experiments/test_2023.py
    çıktıları. Set içi sonuçlar 4 katlı zaman bloklu grup çapraz doğrulamadır; çapraz sonuçlar bir
    setin tamamıyla eğitilip diğer setin tamamında test edilmiştir.
  - `models/model_card.json`: demo modellerinin ayrılan kat (TEK kat) skorları.

Çıktıdaki her sayı bu dosyalardan aynen kopyalanır; tek türetilmiş değer `support`
(karışıklık matrisinin satır toplamları = test satırlarının gerçek sınıf dağılımı). Sonuç sayısı
elle yazılmaz. Çıktı belirlenimcidir (tarih yok): aynı girdiler aynı dosyayı verir; repodaki
dosyanın güncel olduğu testte denetlenir.

Ayrılan kat skoru (tek kat, `models[<id>].holdout`) ile 4 katlı set içi sonuç (`within_cv`) ayrı
alanlardadır; birbirinin yerine kullanılmaz.

  .venv\\Scripts\\python.exe scripts\\export_results.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path, PureWindowsPath

from ciciot_ids.evaluate import N_SPLITS
from ciciot_ids.features import CLASSES, FEATURES

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAT = 1
RESULTS_FILE = "sonuclar.json"
SUMMARY_FILE = "ozet.csv"
CARD_FILE = "model_card.json"

# Dışa aktarılan sonuç klasörleri (sıra arayüzdeki sıradır) ve arayüzde gösterilecek açıklamaları.
RUNS: dict[str, str] = {
    "benign_150k": "CICIoT2023 set içi; benign sınıfı örneklemli",
    "tum_veri": "CICIoT2023 set içi; bütün satırlar (benign örneklemi yok)",
    "capraz_150k": ("Çapraz: bir setin tamamıyla eğitim, diğer setin tamamında test "
                    "(test_2023.py --capraz --benign-orneklem 150000)"),
}
SCENARIO_WITHIN = "set_ici"
SCENARIO_CROSS = "capraz"
# Veri seti başına arayüzde öntanımlı seçilecek model (CLAUDE.md "Durum notları": 2023 ana modeli RF).
DEFAULT_MODELS: dict[str, str] = {"CICIoT2023": "ciciot2023_rf", "CICIoT2025": "ciciot2025_hgb"}
SCORE_KEYS = ("n_test", "accuracy", "macro_f1", "binary_f1", "per_class_f1", "confusion")

NOTES: dict[str, str] = {
    "holdout_vs_cv": (
        "Ayrılan kat skoru TEK bir katın (4 kattan 1'i) skorudur; demo modeli diğer 3 katla eğitilmiştir. "
        "within_cv'deki set içi sonuçlar 4 katın hepsinin birlikte skorudur. İkisi yan yana konabilir "
        "ama birebir aynı olmaları beklenmez."),
    "cross_models": (
        "Çapraz sonuçlar models/ içindeki demo modelleriyle değil, test_2023.py'nin bir setin tamamıyla "
        "eğittiği modellerle üretilmiştir."),
    "cross_report_difference": (
        "Çapraz sonuçlar tekrarlanabilir yeni koşudan (results/capraz_150k) alınmıştır. Teknik rapordaki "
        "2023→2025 sayıları, exp.py'nin farklı bir benign örneklemiyle elde edildiği için biraz farklıdır "
        "(en belirgin fark web sınıfında); 2025→2023 sayıları raporla aynıdır. Arayüz yeni sayıları kullanır."),
    "missing_within": (
        "Bu veri seti için 4 katlı set içi sonuç dosyası yok; yalnızca demo modelinin ayrılan kat (tek kat) "
        "skoru vardır."),
    "benign_sample_not_applied": (
        "Bu modelin eğitim verisinde benign satır sayısı örneklem sınırından az olduğu için örneklem "
        "uygulanmadı; gerçek dağılım class_distribution'dadır."),
}


class ExportError(RuntimeError):
    """Sonuç dosyası eksik, okunamıyor ya da kaynaklar birbiriyle tutarsız."""


def rel(path: Path, root: Path) -> str:
    """Kaynak yolu: kök klasöre göreli, '/' ayraçlı (arayüzde gösterilir)."""
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise ExportError(f"{what} bulunamadı: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ExportError(f"{what} okunamadı (geçersiz JSON): {path}: {e}") from e


def row_sums(confusion) -> dict:
    """Karışıklık matrisinin satır toplamları (gerçek sınıf dağılımı), CLASSES sırasıyla."""
    if len(confusion) != len(CLASSES) or any(len(r) != len(CLASSES) for r in confusion):
        raise ExportError(f"Karışıklık matrisi {len(CLASSES)}x{len(CLASSES)} değil")
    return {c: int(sum(r)) for c, r in zip(CLASSES, confusion)}


def pick_scores(record: dict, where: str) -> dict:
    missing = [k for k in SCORE_KEYS if k not in record]
    if missing:
        raise ExportError(f"{where}: eksik alan(lar) {missing}")
    scores = {k: record[k] for k in SCORE_KEYS}
    if list(scores["per_class_f1"]) != list(CLASSES):
        raise ExportError(f"{where}: sınıf F1'leri {list(CLASSES)} sırasında değil")
    if sum(row_sums(scores["confusion"]).values()) != scores["n_test"]:
        raise ExportError(f"{where}: karışıklık matrisinin toplamı n_test ile aynı değil")
    return scores


def check_summary_csv(path: Path, records: list[dict], where: str) -> None:
    """`ozet.csv` varsa her satırı sonuclar.json'daki kayıtla aynı olmalı."""
    if not path.is_file():
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(records):
        raise ExportError(f"{where}: ozet.csv {len(rows)} satır, sonuclar.json {len(records)} kayıt içeriyor")
    for row, r in zip(rows, records):
        try:
            same = ((row["senaryo"], row["model"], row["egitim"], row["test"])
                    == (r["senaryo"], r["model"], r["egitim"], r["test"])
                    and int(row["n_test"]) == r["n_test"]
                    and all(float(row[k]) == r[k] for k in ("accuracy", "macro_f1", "binary_f1"))
                    and all(float(row[f"F1_{c}"]) == r["per_class_f1"][c] for c in CLASSES))
        except (KeyError, ValueError) as e:
            raise ExportError(f"{where}: ozet.csv okunamadı ({e})") from e
        if not same:
            raise ExportError(f"{where}: ozet.csv ile sonuclar.json farklı "
                              f"({r['senaryo']} {r['model']} {r['egitim']}→{r['test']})")


def load_run(run_id: str, results_dir: Path, root: Path) -> tuple[dict, list[dict]]:
    """Bir sonuç klasörünü okur ve denetler: (koşu bilgisi, kayıtlar)."""
    path = results_dir / run_id / RESULTS_FILE
    data = read_json(path, f"Sonuç dosyası ({run_id})")
    src = rel(path, root)
    for key in ("satir", "oznitelikler", "siniflar", "sonuclar"):
        if key not in data:
            raise ExportError(f"{src}: '{key}' alanı yok")
    if list(data["siniflar"]) != list(CLASSES):
        raise ExportError(f"{src}: sınıf sırası {data['siniflar']}, beklenen {list(CLASSES)}")
    if tuple(data["oznitelikler"]) != FEATURES:
        raise ExportError(f"{src}: öznitelik listesi features.FEATURES ile aynı değil")
    check_summary_csv(results_dir / run_id / SUMMARY_FILE, data["sonuclar"], src)
    dist = data.get("sinif_dagilimi_2023")
    run = {
        "description": RUNS[run_id],
        "source": src,
        "data_file": PureWindowsPath(data["veri"]).name if data.get("veri") else None,
        "rows_2023": data["satir"],
        "class_distribution_2023": {c: dist[c] for c in CLASSES} if dist else None,
        "duration_seconds": data.get("sure_sn"),
    }
    records = []
    for i, r in enumerate(data["sonuclar"]):
        where = f"{src} sonuclar[{i}]"
        for key in ("senaryo", "model", "egitim", "test"):
            if key not in r:
                raise ExportError(f"{where}: '{key}' alanı yok")
        scores = pick_scores(r, where)
        support = row_sums(scores["confusion"])
        if r["test"] == "CICIoT2023" and dist and support != {c: dist[c] for c in CLASSES}:
            raise ExportError(f"{where}: karışıklık matrisinin satır toplamları sinif_dagilimi_2023 ile "
                              f"aynı değil (sınıf sırası farklı olabilir)")
        records.append({
            "id": f"{run_id}:{r['senaryo']}:{r['model']}:{r['egitim']}->{r['test']}",
            "run": run_id,
            "scenario": r["senaryo"],
            "model": r["model"],
            "train": r["egitim"],
            "test": r["test"],
            "scores": scores,
            "support": support,
            "source": src,
            "also_in": [],
        })
    return run, records


def same_experiment(a: dict, b: dict, runs: dict) -> bool:
    """Aynı senaryo/model/setler ve aynı 2023 verisi (satır sayısı + dağılım) → aynı deney."""
    ra, rb = runs[a["run"]], runs[b["run"]]
    return ((a["scenario"], a["model"], a["train"], a["test"]) == (b["scenario"], b["model"], b["train"], b["test"])
            and (ra["rows_2023"], ra["class_distribution_2023"]) == (rb["rows_2023"], rb["class_distribution_2023"]))


def collect_results(results_dir: Path, root: Path) -> tuple[dict, list[dict], list[dict]]:
    """Bütün koşuları okur; aynı deney iki dosyada varsa tek kayıt kalır (`also_in`)."""
    runs, within, cross = {}, [], []
    for run_id in RUNS:
        run, records = load_run(run_id, results_dir, root)
        runs[run_id] = run
        for rec in records:
            if rec["scenario"] == SCENARIO_WITHIN:
                target = within
            elif rec["scenario"] == SCENARIO_CROSS:
                target = cross
            else:
                raise ExportError(f"{rec['source']}: bilinmeyen senaryo '{rec['scenario']}'")
            dup = next((x for x in target if same_experiment(x, rec, runs)), None)
            if dup is None:
                target.append(rec)
            elif dup["scores"] != rec["scores"]:
                raise ExportError(f"Aynı deney iki dosyada farklı sonuç veriyor: {dup['id']} ({dup['source']}) "
                                  f"ve {rec['id']} ({rec['source']})")
            else:
                dup["also_in"].append(rec["source"])
    return runs, within, cross


def find_comparable_cv(card: dict, within: list[dict], runs: dict) -> str | None:
    """Demo modeliyle aynı veri setinde, aynı modelle ve aynı sınıf dağılımıyla yapılmış 4 katlı sonuç."""
    td = card["training_data"]
    for rec in within:
        run = runs[rec["run"]]
        if (rec["train"] == rec["test"] == card["dataset"] and rec["model"] == card["model"]["name"]
                and run["rows_2023"] == td["rows"]
                and run["class_distribution_2023"] == {c: td["class_distribution"].get(c) for c in CLASSES}):
            return rec["id"]
    return None


def collect_models(cards: dict, within: list[dict], runs: dict, src: str) -> dict:
    """Model kartından demo modellerinin bilgisi ve ayrılan kat (TEK kat) skorları."""
    out = {}
    for model_id, card in cards.get("models", {}).items():
        where = f"{src} models[{model_id}]"
        try:
            td, split = card["training_data"], card["split"]
            scores = pick_scores(card["holdout_scores"], f"{where}.holdout_scores")
        except KeyError as e:
            raise ExportError(f"{where}: {e} alanı yok") from e
        support = row_sums(scores["confusion"])
        if support != {c: td["holdout_class_distribution"][c] for c in CLASSES}:
            raise ExportError(f"{where}: karışıklık matrisinin satır toplamları holdout_class_distribution ile "
                              f"aynı değil")
        dist = {c: td["class_distribution"][c] for c in CLASSES}
        sample = td.get("benign_sample")
        out[model_id] = {
            "model_id": model_id,
            "file": card["file"],
            "dataset": card["dataset"],
            "model": card["model"]["name"],
            "params": card["model"]["params"],
            "training_data": {
                "files": td["files"],
                "rows": td["rows"],
                "class_distribution": dist,
                "benign_sample": sample,
                # Örneklem yalnızca benign satır sayısı sınırı aşıyorsa uygulanır (data.load_dataset).
                "benign_sample_applied": bool(sample) and dist["benign"] == sample,
                "train_rows": td["train_rows"],
                "train_class_distribution": {c: td["train_class_distribution"][c] for c in CLASSES},
            },
            "holdout": {
                "label": "Ayrılan kat (tek kat)",
                "fold": split["holdout_fold"],
                "n_splits": split["n_splits"],
                "train_folds": split["train_folds"],
                "scores": scores,
                "support": support,
                "comparable_cv": find_comparable_cv(card, within, runs),
            },
            "file_size_mb": card.get("file_size_mb"),
            "versions": card.get("versions"),
            "source": src,
        }
    return out


def find_missing(within: list[dict], cross: list[dict], models: dict) -> list[dict]:
    """Sonuçlarda ya da kartta adı geçen ama 4 katlı set içi sonucu olmayan veri setleri."""
    datasets = {r["train"] for r in within + cross} | {r["test"] for r in within + cross}
    datasets |= {m["dataset"] for m in models.values()}
    have = {r["train"] for r in within if r["train"] == r["test"]}
    return [{"scenario": SCENARIO_WITHIN, "train": d, "test": d, "note": NOTES["missing_within"]}
            for d in sorted(datasets - have)]


def build_export(results_dir: Path, models_dir: Path, root: Path = REPO_ROOT) -> dict:
    """Arayüz sonuç JSON'unun içeriğini kurar (dosyaya yazmaz)."""
    results_dir, models_dir = Path(results_dir), Path(models_dir)
    card_file = models_dir / CARD_FILE
    cards = read_json(card_file, "Model kartı")
    runs, within, cross = collect_results(results_dir, root)
    models = collect_models(cards, within, runs, rel(card_file, root))
    if not models:
        raise ExportError(f"{rel(card_file, root)}: kayıtlı model yok")
    defaults = {d: m for d, m in DEFAULT_MODELS.items() if m in models}
    samples = {name: {k: s[k] for k in ("file", "dataset", "rows", "class_distribution", "from_holdout_of",
                                        "holdout_fold") if k in s}
               for name, s in cards.get("samples", {}).items()}
    notes = {k: NOTES[k] for k in ("holdout_vs_cv", "cross_models", "cross_report_difference")}
    if any(not m["training_data"]["benign_sample_applied"] and m["training_data"]["benign_sample"]
           for m in models.values()):
        notes["benign_sample_not_applied"] = NOTES["benign_sample_not_applied"]
    return {
        "format": FORMAT,
        "generated_by": "scripts/export_results.py",
        "classes": list(CLASSES),
        "confusion_layout": "satır = gerçek sınıf, sütun = tahmin; sıra = classes",
        "cv_n_splits": N_SPLITS,
        "runs": runs,
        "within_cv": within,
        "cross": cross,
        "missing": find_missing(within, cross, models),
        "models": models,
        "default_models": defaults,
        "samples": samples,
        "notes": notes,
    }


def write_export(data: dict, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(out)                                    # yarım yazılmış dosya kalmasın
    return out


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="results/ ve model kartından arayüz sonuç JSON'unu üretir.")
    ap.add_argument("--results", default=str(REPO_ROOT / "results"), help="sonuç klasörü (varsayılan: results/)")
    ap.add_argument("--models", default=str(REPO_ROOT / "models"),
                    help="model_card.json'un bulunduğu klasör (varsayılan: models/)")
    ap.add_argument("--out", default=str(REPO_ROOT / "app" / "data" / "sonuclar_arayuz.json"))
    a = ap.parse_args(argv)
    a.results = Path(a.results).expanduser().resolve()
    a.models = Path(a.models).expanduser().resolve()
    a.out = Path(a.out).expanduser().resolve()
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        if a.out.is_relative_to(a.results):
            raise ExportError("Çıktı results/ altına yazılamaz (results/ elle/betikle değiştirilmez)")
        data = build_export(a.results, a.models)
    except ExportError as e:
        print(f"HATA: {e}", file=sys.stderr)
        return 1
    path = write_export(data, a.out)
    print(f"Yazıldı: {path} (set içi {len(data['within_cv'])}, çapraz {len(data['cross'])}, "
          f"model {len(data['models'])}, eksik {len(data['missing'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
