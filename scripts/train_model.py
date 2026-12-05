#!/usr/bin/env python3
"""Demo modelini eğitir ve `models/` klasörüne kartıyla birlikte kaydeder.

CLAUDE.md 6. kural: veri zaman bloklu grup bölmesiyle 4 kata ayrılır (`make_splits`,
test_2023.py ile aynı bölme); model 3 katla eğitilir, ayrılan kat yalnızca test edilir ve
skoru karta yazılır. Arayüzdeki örnek CSV (scripts/make_sample.py) aynı ayrılan kattan
üretilir; böylece arayüzde gösterilen model, test edildiği satırları eğitimde görmemiş olur.

Tam veriyle kullanıcının bilgisayarında çalışır (PowerShell, repo klasöründe):

  .venv\\Scripts\\python.exe scripts\\train_model.py --dataset CICIoT2023 --model rf `
      --csv C:\\...\\CICIoT2023_v2_birlesik.csv --benign-sample 150000
  .venv\\Scripts\\python.exe scripts\\train_model.py --dataset CICIoT2025 --model hgb `
      --csv C:\\...\\attack_samples_1sec.csv.tar.xz C:\\...\\benign_samples_1sec.csv.tar.xz

`--csv` verilmezse ~/Downloads altındaki varsayılan yollar kullanılır. RF'yi küçültmek için
hiperparametre değiştirilebilir: `--set n_estimators=50 --set max_depth=16 --model-id ciciot2023_rf_kucuk`.
"""
import argparse
import ast
import sys
import time
from pathlib import Path

import numpy as np

from ciciot_ids.data import BLOCK_SIZE, GROUP_COLUMN
from ciciot_ids.evaluate import (
    MODEL_NAMES,
    N_SPLITS,
    SPLIT_SEED,
    load_holdout_split,
    make_models,
    rows_fingerprint,
    score,
)
from ciciot_ids.features import CLASSES, TARGET_COLUMN, prepare_features
from ciciot_ids.model_io import SIZE_LIMIT_MB, SIZE_TARGET_MB, save_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("CICIoT2023", "CICIoT2025")
_DOWNLOADS = Path("~") / "Downloads"
DEFAULT_CSV = {
    "CICIoT2023": [_DOWNLOADS / "CICIoT2023_v2_Birlesik" / "CICIoT2023_v2_birlesik.csv"],
    "CICIoT2025": [_DOWNLOADS / "DataSense" / "attack_samples_1sec.csv.tar.xz",
                   _DOWNLOADS / "DataSense" / "benign_samples_1sec.csv.tar.xz"],
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def parse_param(text: str) -> tuple[str, object]:
    """`anahtar=değer` → (anahtar, değer). Değer Python sabiti olarak okunur (50, 0.1, None, 'x')."""
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--set anahtar=değer biçiminde olmalı: {text!r}")
    key, raw = text.split("=", 1)
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw
    return key.strip(), value


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Demo modelini 4 kattan 3'üyle eğitir, ayrılan katla test eder.")
    ap.add_argument("--csv", nargs="+", default=None,
                    help="2023 birleşik CSV ya da 2025 için iki .tar.xz arşivi (saldırı + benign)")
    ap.add_argument("--dataset", choices=DATASETS, default="CICIoT2023")
    ap.add_argument("--model", choices=sorted(MODEL_NAMES), default="rf")
    ap.add_argument("--benign-sample", type=int, default=0,
                    help="benign satırlarından en fazla bu kadarı (0 = hepsi; 150000 = rapordaki düzen)")
    ap.add_argument("--holdout-fold", type=int, default=1,
                    help=f"test için ayrılan kat (1-{N_SPLITS}); diğer katlarla eğitilir")
    ap.add_argument("--out", default=str(REPO_ROOT / "models"), help="model klasörü (varsayılan: models/)")
    ap.add_argument("--model-id", default=None, help="model kimliği / dosya adı (varsayılan: <veri seti>_<model>)")
    ap.add_argument("--set", dest="params", type=parse_param, action="append", default=[],
                    metavar="ANAHTAR=DEĞER", help="model hiperparametresini değiştir (tekrarlanabilir)")
    a = ap.parse_args(argv)
    if a.benign_sample < 0:
        ap.error("--benign-sample 0 ya da pozitif olmalı")
    if not 1 <= a.holdout_fold <= N_SPLITS:
        ap.error(f"--holdout-fold 1 ile {N_SPLITS} arasında olmalı")
    # PowerShell '~' işaretini açmadan iletir; yollar burada açılır.
    a.csv = [Path(p).expanduser().resolve() for p in (a.csv or DEFAULT_CSV[a.dataset])]
    a.out = Path(a.out).expanduser().resolve()
    a.model_id = a.model_id or f"{a.dataset.lower()}_{a.model}"
    return a


def class_counts(labels) -> dict:
    """CLASSES sırasıyla sınıf sayıları (olmayan sınıf 0)."""
    values, counts = np.unique(np.asarray(labels), return_counts=True)
    found = dict(zip(map(str, values), map(int, counts)))
    return {c: found.get(c, 0) for c in CLASSES}


def train(a: argparse.Namespace) -> dict:
    """Okur, böler, 3 katla eğitir, ayrılan katı test eder, kaydeder. Tam kartı döndürür."""
    t0 = time.time()
    for p in a.csv:
        log(f"{a.dataset}: okunuyor -> {p}")
    df, tr, te = load_holdout_split(a.csv, a.dataset, a.benign_sample, a.holdout_fold)
    y = np.asarray(df[TARGET_COLUMN])
    log(f"satır: {len(df):,} (eğitim {len(tr):,}, ayrılan kat {len(te):,}); sınıflar: {class_counts(y)}")

    notes = []
    for part, idx in (("eğitim", tr), ("ayrılan kat", te)):
        missing = [c for c, n in class_counts(y[idx]).items() if n == 0]
        if missing:
            notes.append(f"{part} verisinde şu sınıflar yok: {', '.join(missing)}")
            log("UYARI: " + notes[-1])

    name = MODEL_NAMES[a.model]
    model = make_models([a.model])[name]
    overrides = dict(a.params)
    if overrides:
        model.set_params(**overrides)
    X = prepare_features(df)          # DataFrame: model öznitelik adlarını (sırasıyla) saklar
    log(f"{name} eğitiliyor ({len(tr):,} satır)...")
    t_fit = time.time()
    model.fit(X.iloc[tr], y[tr])
    fit_seconds = time.time() - t_fit
    log("ayrılan kat test ediliyor...")
    s = score(y[te], model.predict(X.iloc[te]))

    card = {
        "dataset": a.dataset,
        "model": {
            "short": a.model,
            "name": name,
            "class": f"{type(model).__module__}.{type(model).__name__}",
            "params": model.get_params(),
            "param_overrides": overrides,
        },
        "training_data": {
            "dataset": a.dataset,
            "files": [p.name for p in a.csv],
            "rows": int(len(df)),
            "class_distribution": class_counts(y),
            "benign_sample": a.benign_sample,
            "train_rows": int(len(tr)),
            "train_class_distribution": class_counts(y[tr]),
            "holdout_rows": int(len(te)),
            "holdout_class_distribution": class_counts(y[te]),
            "groups": int(df[GROUP_COLUMN].nunique()),
        },
        "split": {
            "method": "StratifiedGroupKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": SPLIT_SEED,
            "group": f"label_full içinde, label_full + timestamp_start sırasıyla ardışık {BLOCK_SIZE} pencere",
            "block_size": BLOCK_SIZE,
            "train_folds": [k for k in range(1, N_SPLITS + 1) if k != a.holdout_fold],
            "holdout_fold": a.holdout_fold,
            "holdout_fingerprint": rows_fingerprint(df.iloc[te]),
        },
        "holdout_scores": {k: v for k, v in s.items() if k != "report"},
        "fit_seconds": round(fit_seconds, 1),
        "total_seconds": round(time.time() - t0, 1),
        "notes": notes,
    }
    full = save_model(model, card, a.out, a.model_id)
    print(f"\n=== {a.model_id} | ayrılan kat {a.holdout_fold}/{N_SPLITS} ({len(te):,} satır) ===")
    print(s["report"])
    print(f"makro F1={s['macro_f1']}  ikili F1={s['binary_f1']}  doğruluk={s['accuracy']}")
    log(f"kaydedildi: {a.out / full['file']} ({full['file_size_mb']} MB); kart: {a.out / 'model_card.json'}")
    return full


def report_size(card: dict) -> int:
    """Model boyutunu CLAUDE.md kuralına göre değerlendirir; çıkış kodu döndürür (hata = 1)."""
    mb, status = card["file_size_mb"], card["size_status"]
    if status == "hata":
        log(f"HATA: model {mb} MB; GitHub {SIZE_LIMIT_MB} MB'ı kabul etmez. Repoya eklemeyin; "
            f"daha küçük ayarla yeniden eğitin (ör. --set n_estimators=50 --set max_depth=16).")
        return 1
    if status == "uyari":
        log(f"UYARI: model {mb} MB, hedef {SIZE_TARGET_MB} MB'ın üstünde. CLAUDE.md: RF {SIZE_TARGET_MB} MB'ı "
            f"geçerse ana model HGB olur; RF küçültülür (--set ... --model-id <ad>_kucuk) ve iki karttaki "
            f"makro F1 karşılaştırılarak küçültmenin etkisi raporlanır.")
    return 0


def main(argv=None) -> int:
    a = parse_args(argv)
    missing = [p for p in a.csv if not p.exists()]
    if missing:
        log("HATA: dosya bulunamadı: " + ", ".join(map(str, missing)))
        return 2
    return report_size(train(a))


if __name__ == "__main__":
    sys.exit(main())
