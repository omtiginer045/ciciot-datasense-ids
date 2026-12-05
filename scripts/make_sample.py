#!/usr/bin/env python3
"""Arayüzün örnek CSV'sini (`data/ornek_ciciot2023_v2.csv`) ayrılan test katından üretir.

CLAUDE.md 6. kural: arayüzde gösterilen model, test edildiği satırlarla eğitilmiş olamaz.
Bu yüzden ayrılan kat, modelin eğitimiyle AYNI okuma + benign örneklemi + gruplama + bölmeyle
bulunur (`load_holdout_split`); ayarlar `models/model_card.json`'dan okunur ve bulunan katın
özeti karttakiyle karşılaştırılır (farklıysa dosya yazılmaz).

Çıktı 95 kolonun tamamını, satırları orijinal CSV'deki metin biçimiyle (liste kolonları,
sayı yazımı, satır sonu dahil) içerir. Sınıf başına en fazla `--per-class` satır, sınıf
içinde zamana eşit aralıkla yayılarak seçilir. Yalnızca CICIoT2023: 2025 (DataSense)
verisinden örnek repoya konmaz.

  .venv\\Scripts\\python.exe scripts\\make_sample.py --csv C:\\...\\CICIoT2023_v2_birlesik.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ciciot_ids.data import CHUNKSIZE, ROW_ID_COLUMN, read_dataset, read_header
from ciciot_ids.evaluate import load_holdout_split, rows_fingerprint
from ciciot_ids.features import CLASSES, TARGET_COLUMN
from ciciot_ids.model_io import read_cards, write_cards

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = "CICIoT2023"
DEFAULT_CSV = Path("~") / "Downloads" / "CICIoT2023_v2_Birlesik" / "CICIoT2023_v2_birlesik.csv"
DEFAULT_PER_CLASS = 2000


class SampleError(RuntimeError):
    """Örnek üretilemiyor (kart yok, ayarlar tutarsız, veri farklı...)."""


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Örnek CSV'yi modelin ayrılan test katından üretir.")
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="2023 birleşik CSV (tam veri)")
    ap.add_argument("--models", default=str(REPO_ROOT / "models"),
                    help="model_card.json'un bulunduğu klasör (varsayılan: models/)")
    ap.add_argument("--model-id", default=None,
                    help="yalnızca bu modelin ayarını kullan (varsayılan: karttaki bütün 2023 modelleri; "
                         "hepsi aynı bölmeyle eğitilmiş olmalı)")
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "ornek_ciciot2023_v2.csv"))
    ap.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS, help="sınıf başına en fazla satır")
    a = ap.parse_args(argv)
    if a.per_class < 1:
        ap.error("--per-class pozitif olmalı")
    a.csv = Path(a.csv).expanduser().resolve()
    a.models = Path(a.models).expanduser().resolve()
    a.out = Path(a.out).expanduser().resolve()
    return a


def holdout_settings(cards: dict, model_id: str | None = None) -> tuple[list[str], dict]:
    """Karttan 2023 modellerinin bölme ayarlarını alır; hepsi aynı olmalı. (model kimlikleri, ayar)."""
    models = cards.get("models", {})
    if model_id is not None:
        if model_id not in models:
            raise SampleError(f"'{model_id}' model kartında yok (kayıtlı: {', '.join(models) or 'yok'})")
        chosen = {model_id: models[model_id]}
    else:
        chosen = {k: v for k, v in models.items() if v["training_data"]["dataset"] == DATASET}
    if not chosen:
        raise SampleError("Model kartında CICIoT2023 modeli yok; önce scripts/train_model.py çalıştırılmalı.")
    other = [k for k, v in chosen.items() if v["training_data"]["dataset"] != DATASET]
    if other:
        raise SampleError(f"Örnek yalnızca CICIoT2023'ten üretilir (2025 örneği repoya konmaz): {other}")
    settings = {}
    for k, v in chosen.items():
        settings[k] = {
            "benign_sample": v["training_data"]["benign_sample"],
            "holdout_fold": v["split"]["holdout_fold"],
            "n_splits": v["split"]["n_splits"],
            "holdout_rows": v["training_data"]["holdout_rows"],
            "holdout_fingerprint": v["split"]["holdout_fingerprint"],
        }
    distinct = {tuple(sorted(s.items())) for s in settings.values()}
    if len(distinct) > 1:
        raise SampleError("2023 modelleri farklı bölmelerle eğitilmiş; --model-id ile birini seçin: "
                          + "; ".join(f"{k}: {s}" for k, s in settings.items()))
    return list(chosen), next(iter(settings.values()))


def select_rows(holdout: pd.DataFrame, per_class: int) -> np.ndarray:
    """Her sınıftan en fazla `per_class` satır; sınıf içinde eşit aralıkla (tablo zaman sıralı).

    Seçilen satırların orijinal CSV'deki numaraları (`row_id`) artan sırayla döner.
    """
    picked = []
    for c in CLASSES:
        part = holdout[holdout[TARGET_COLUMN] == c]
        if len(part) > per_class:
            part = part.iloc[np.linspace(0, len(part) - 1, per_class).astype(int)]
        picked.append(part[ROW_ID_COLUMN].to_numpy())
    return np.sort(np.concatenate(picked))


def line_terminator(path: Path) -> str:
    """Orijinal dosyanın satır sonu (CRLF ya da LF); çıktı da aynısıyla yazılır."""
    with open(path, "rb") as f:
        return "\r\n" if f.readline().endswith(b"\r\n") else "\n"


def copy_rows(src: Path, row_ids: np.ndarray, out: Path, chunksize: int = CHUNKSIZE) -> int:
    """`src`'deki `row_ids` satırlarını bütün kolonlarıyla, metin olarak değiştirmeden `out`'a yazar."""
    wanted = np.asarray(row_ids, dtype=np.int64)
    parts, offset = [], 0
    for chunk in pd.read_csv(src, dtype=str, keep_default_na=False, na_filter=False,
                             chunksize=chunksize, low_memory=False):
        pos = np.arange(offset, offset + len(chunk), dtype=np.int64)
        parts.append(chunk[np.isin(pos, wanted)])
        offset += len(chunk)
    rows = pd.concat(parts, ignore_index=True)
    if len(rows) != len(wanted):
        raise SampleError(f"{len(wanted)} satır bekleniyordu, {len(rows)} bulundu")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False, lineterminator=line_terminator(src), encoding="utf-8")
    return len(rows)


def make_sample(a: argparse.Namespace) -> dict:
    """Ayrılan katı bulur, doğrular, örneği yazar ve kartın `samples` bölümüne kaydeder."""
    if not a.csv.exists():
        raise SampleError(f"Dosya bulunamadı: {a.csv}")
    if a.out == a.csv:
        raise SampleError("Çıktı dosyası girdi CSV'si ile aynı olamaz")
    if ".tar" in a.csv.name or a.csv.suffix != ".csv":
        raise SampleError("Girdi düz bir .csv olmalı (2023 birleşik CSV)")
    cards = read_cards(a.models)
    model_ids, st = holdout_settings(cards, a.model_id)
    log(f"ayar ({', '.join(model_ids)}): benign örneklemi {st['benign_sample']}, "
        f"ayrılan kat {st['holdout_fold']}/{st['n_splits']}")
    log(f"okunuyor -> {a.csv}")
    df, _, te = load_holdout_split([a.csv], DATASET, st["benign_sample"], st["holdout_fold"],
                                   st["n_splits"], row_id=True)
    holdout = df.iloc[te]
    if len(holdout) != st["holdout_rows"] or rows_fingerprint(holdout) != st["holdout_fingerprint"]:
        raise SampleError("Bulunan ayrılan kat model kartındakiyle aynı değil: CSV ya da ayarlar modelin "
                          "eğitildiği veriden farklı. Örnek yazılmadı.")
    row_ids = select_rows(holdout, a.per_class)
    log(f"ayrılan kat {len(holdout):,} satır; örneğe {len(row_ids):,} satır seçildi")
    copy_rows(a.csv, row_ids, a.out)

    # Doğrulama: yazılan dosya 95 kolonla aynı başlığa sahip ve okunabilir olmalı.
    if read_header(a.out) != read_header(a.csv):
        raise SampleError("Çıktının kolonları girdiyle aynı değil")
    written = read_dataset(a.out)
    counts = written[TARGET_COLUMN].value_counts()
    info = {
        "file": a.out.name,
        "dataset": DATASET,
        "source_file": a.csv.name,
        "rows": int(len(written)),
        "columns": len(read_header(a.out)),
        "class_distribution": {c: int(counts.get(c, 0)) for c in CLASSES},
        "per_class_cap": a.per_class,
        "from_holdout_of": model_ids,
        "benign_sample": st["benign_sample"],
        "holdout_fold": st["holdout_fold"],
        "holdout_fingerprint": st["holdout_fingerprint"],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    cards["samples"][a.out.name] = info
    write_cards(a.models, cards)
    log(f"yazıldı: {a.out} ({info['rows']:,} satır, {info['columns']} kolon); "
        f"sınıflar: {info['class_distribution']}")
    return info


def main(argv=None) -> int:
    try:
        make_sample(parse_args(argv))
    except SampleError as e:
        log(f"HATA: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
