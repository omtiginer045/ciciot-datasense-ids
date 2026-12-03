#!/usr/bin/env python3
"""
CICIoT2023 (DataSense / CIC IIoT 2025 oznitelikleriyle) birlesik CSV uzerinde saldiri tespit testi.

Ne yapar?
  1. Birlesik 2023 CSV'sini okur (yalnizca 63 sayisal oznitelik + etiket kolonlari).
  2. Random Forest ve HistGradientBoosting modellerini 4 katli, zaman bloklu
     grup capraz dogrulamayla (StratifiedGroupKFold) egitip test eder.
  3. Ekrana ve sonuc klasorune su sonuclari yazar:
       - 5 sinifli (benign, recon, mitm, web, bruteforce) makro F1, dogruluk
       - saldiri/normal ikili F1
       - sinif bazinda precision / recall / F1 (classification report)
       - karisiklik matrisi (txt + png)
  4. --capraz verilirse CIC IIoT 2025 CSV'lerini de okur ve
       2025 ile egit -> 2023'te test, 2023 ile egit -> 2025'te test sonuclarini ekler.

Kurulum (bir kez):
  pip install pandas scikit-learn matplotlib

Kullanim (Windows, komut istemi):
  python test_2023.py
  python test_2023.py --csv "%USERPROFILE%\\Downloads\\CICIoT2023_v2_Birlesik\\CICIoT2023_v2_birlesik.csv"
  python test_2023.py --capraz            (2025 arsivleri Downloads\\DataSense altindaysa otomatik bulunur)
  python test_2023.py --benign-orneklem 150000   (daha hizli; rapordaki deneyle ayni duzen)
"""
import argparse, json, os, sys, tarfile, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (f1_score, accuracy_score, classification_report, confusion_matrix)

LABELS = ['benign', 'recon', 'mitm', 'web', 'bruteforce']
LIST_SUFFIX = ('_all', '_src', '_dst')          # IP/MAC/port/protokol listeleri (metin) -> modele girmez
EXCLUDE = {'network_macs_dst_count'}             # resmi 2025 verisinde hatali hesaplanmis kolon
META = ['label_full', 'label1', 'label2', 'timestamp_start']
DL = os.path.join(os.path.expanduser('~'), 'Downloads')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def is_feature(c):
    return c.startswith('network_') and not c.endswith(LIST_SUFFIX) and c not in EXCLUDE


def open_csv(path):
    """Duz .csv, .csv.gz/.xz ya da icinde tek CSV olan .tar.xz arsivini acar."""
    if '.tar' in os.path.basename(path):
        tf = tarfile.open(path, 'r:*')
        member = next(m for m in tf.getmembers() if m.isfile() and m.name.endswith('.csv'))
        return tf.extractfile(member)
    return path


def read_dataset(path, name):
    if not os.path.exists(path):
        sys.exit(f'HATA: dosya bulunamadi: {path}')
    header = pd.read_csv(open_csv(path), nrows=0).columns.tolist()
    feats = [c for c in header if is_feature(c)]
    missing = [c for c in META if c not in header]
    if missing:
        sys.exit(f'HATA: {path} icinde su kolonlar yok: {missing}')
    dtypes = {c: 'float32' for c in feats}
    parts, n = [], 0
    log(f'{name}: okunuyor -> {path}')
    for ch in pd.read_csv(open_csv(path), usecols=feats + META, dtype=dtypes, chunksize=200_000,
                          low_memory=False):
        ch = ch[ch['network_packets_all_count'] > 0]           # bos pencereleri at
        parts.append(ch); n += len(ch)
        log(f'  {n:,} satir')
    d = pd.concat(parts, ignore_index=True)
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    d['dataset'] = name
    return d, feats


def add_groups(d, block=300):
    """Ayni dosyadaki ardisik ~300 pencere tek grup: komsu saniyeler hem egitime hem teste dusmesin."""
    d = d.sort_values(['label_full', 'timestamp_start'], kind='stable').reset_index(drop=True)
    d['grp'] = d['label_full'].astype(str) + '#' + (d.groupby('label_full').cumcount() // block).astype(str)
    return d


def make_models(names, seed=0):
    m = {}
    if 'rf' in names:
        m['RandomForest'] = RandomForestClassifier(n_estimators=100, max_depth=24, min_samples_leaf=2, n_jobs=-1,
                                                   class_weight='balanced_subsample', random_state=seed)
    if 'hgb' in names:
        m['HistGB'] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                                     class_weight='balanced', random_state=seed)
    return m


def score(yt, yp):
    return {
        'n_test': int(len(yt)),
        'accuracy': round(float(accuracy_score(yt, yp)), 4),
        'macro_f1': round(float(f1_score(yt, yp, average='macro', labels=LABELS, zero_division=0)), 4),
        'binary_f1': round(float(f1_score(yt != 'benign', yp != 'benign', zero_division=0)), 4),
        'per_class_f1': dict(zip(LABELS, f1_score(yt, yp, average=None, labels=LABELS,
                                                  zero_division=0).round(4).tolist())),
        'confusion': confusion_matrix(yt, yp, labels=LABELS).tolist(),
        'report': classification_report(yt, yp, labels=LABELS, digits=4, zero_division=0),
    }


def save_confusion_png(cm, title, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    cm = np.array(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=30)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel('Tahmin'); ax.set_ylabel('Gercek'); ax.set_title(title, fontsize=10)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f'{int(cm[i, j]):,}\n{norm[i, j]:.0%}', ha='center', va='center', fontsize=7,
                    color='white' if norm[i, j] > 0.5 else 'black')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Birlesik CICIoT2023 CSV uzerinde saldiri tespit testi')
    ap.add_argument('--csv', default=os.path.join(DL, 'CICIoT2023_v2_Birlesik', 'CICIoT2023_v2_birlesik.csv'),
                    help='birlesik 2023 CSV dosyasi')
    ap.add_argument('--out', default=None, help='sonuc klasoru (varsayilan: CSV ile ayni yerde test_sonuclari)')
    ap.add_argument('--models', nargs='+', default=['rf', 'hgb'], choices=['rf', 'hgb'])
    ap.add_argument('--folds', type=int, default=4)
    ap.add_argument('--benign-orneklem', type=int, default=0,
                    help='benign satirlarindan en fazla bu kadarini kullan (0 = hepsi). 150000 = rapordaki duzen')
    ap.add_argument('--capraz', action='store_true', help='CIC IIoT 2025 ile capraz testleri de calistir')
    ap.add_argument('--csv2025', nargs='+',
                    default=[os.path.join(DL, 'DataSense', 'attack_samples_1sec.csv.tar.xz'),
                             os.path.join(DL, 'DataSense', 'benign_samples_1sec.csv.tar.xz')],
                    help='2025 CSV veya .tar.xz dosyalari (--capraz ile)')
    a = ap.parse_args()
    # PowerShell '~' isaretini Python'a acmadan iletir; yollari burada aciyoruz
    a.csv = os.path.abspath(os.path.expanduser(a.csv))
    a.csv2025 = [os.path.abspath(os.path.expanduser(p)) for p in a.csv2025]
    if a.out:
        a.out = os.path.abspath(os.path.expanduser(a.out))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.csv)), 'test_sonuclari')
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    # ------------------------------------------------------------------ 2023 verisi
    d23, feats = read_dataset(a.csv, 'CICIoT2023')
    d23 = d23[d23['label2'].isin(LABELS)]
    if a.benign_orneklem and (d23.label2 == 'benign').sum() > a.benign_orneklem:
        b = d23[d23.label2 == 'benign'].sort_values('timestamp_start')
        keep = b.iloc[np.linspace(0, len(b) - 1, a.benign_orneklem).astype(int)].index  # zamana yayilmis orneklem
        d23 = pd.concat([d23[d23.label2 != 'benign'], d23.loc[keep]], ignore_index=True)
    d23 = add_groups(d23)
    log(f'2023 sinif dagilimi:\n{d23.label2.value_counts().to_string()}')
    log(f'oznitelik sayisi: {len(feats)}')

    X = d23[feats].values; y = d23['label2'].values; g = d23['grp'].values
    results = []

    def record(scn, model, train, test, s):
        results.append({'senaryo': scn, 'model': model, 'egitim': train, 'test': test,
                        **{k: v for k, v in s.items() if k != 'report'}})
        tag = f'{scn}_{model}_{train}_to_{test}'.replace(' ', '_')
        with open(os.path.join(out, 'rapor.txt'), 'a', encoding='utf-8') as f:
            f.write(f'\n=== {scn} | {model} | egitim: {train} -> test: {test} ===\n')
            f.write(f"dogruluk={s['accuracy']}  makro F1={s['macro_f1']}  ikili F1={s['binary_f1']}  "
                    f"test satiri={s['n_test']:,}\n")
            f.write(s['report'])
            f.write('karisiklik matrisi (satir=gercek, sutun=tahmin, sira=' + ','.join(LABELS) + ')\n')
            f.write('\n'.join(' '.join(f'{v:>8d}' for v in row) for row in s['confusion']) + '\n')
        save_confusion_png(s['confusion'], f'{scn} - {model}\n{train} -> {test}  makro F1={s["macro_f1"]}',
                           os.path.join(out, f'karisiklik_{tag}.png'))
        print(f"\n>>> {scn} | {model} | {train} -> {test}: makro F1={s['macro_f1']:.3f}  "
              f"ikili F1={s['binary_f1']:.3f}  dogruluk={s['accuracy']:.3f}")
        print('    sinif F1:', s['per_class_f1'], flush=True)

    open(os.path.join(out, 'rapor.txt'), 'w', encoding='utf-8').write(
        f'CICIoT2023 test raporu - {time.strftime("%Y-%m-%d %H:%M")}\nveri: {a.csv}\n'
        f'satir: {len(d23):,}  oznitelik: {len(feats)}\n')

    # ------------------------------------------------------------------ 1) 2023 set ici test
    sgk = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=0)
    splits = list(sgk.split(X, y, g))
    for mn, proto in make_models(a.models).items():
        yt_all, yp_all = [], []
        for k, (tr, te) in enumerate(splits, 1):
            log(f'2023 set ici | {mn} | kat {k}/{a.folds}: egitim {len(tr):,}, test {len(te):,}')
            clf = make_models(a.models)[mn].fit(X[tr], y[tr])
            yp_all.append(clf.predict(X[te])); yt_all.append(y[te])
        record('set_ici', mn, 'CICIoT2023', 'CICIoT2023', score(np.concatenate(yt_all), np.concatenate(yp_all)))

    # ------------------------------------------------------------------ 2) capraz test (istege bagli)
    if a.capraz:
        parts = [read_dataset(p, 'CICIoT2025') for p in a.csv2025]
        d25 = pd.concat([p[0] for p in parts], ignore_index=True)
        f25 = set.intersection(*[set(p[1]) for p in parts])
        common = [c for c in feats if c in f25]
        d25 = d25[d25['label2'].isin(LABELS)]          # 2023'te olmayan ddos/dos/malware siniflari cikarilir
        log(f'2025 sinif dagilimi (5 sinif):\n{d25.label2.value_counts().to_string()}')
        X23, X25 = d23[common].values, d25[common].values
        y25 = d25['label2'].values
        for mn in make_models(a.models):
            log(f'capraz | {mn} | 2025 ile egit -> 2023 test')
            clf = make_models(a.models)[mn].fit(X25, y25)
            record('capraz', mn, 'CICIoT2025', 'CICIoT2023', score(y, clf.predict(X23)))
            log(f'capraz | {mn} | 2023 ile egit -> 2025 test')
            clf = make_models(a.models)[mn].fit(X23, y)
            record('capraz', mn, 'CICIoT2023', 'CICIoT2025', score(y25, clf.predict(X25)))

    # ------------------------------------------------------------------ ozet
    json.dump({'veri': a.csv, 'satir': int(len(d23)), 'oznitelikler': feats, 'siniflar': LABELS,
               'sinif_dagilimi_2023': d23.label2.value_counts().to_dict(), 'sonuclar': results,
               'sure_sn': round(time.time() - t0)}, open(os.path.join(out, 'sonuclar.json'), 'w', encoding='utf-8'),
              indent=1, ensure_ascii=False)
    pd.DataFrame([{k: r[k] for k in ['senaryo', 'model', 'egitim', 'test', 'n_test', 'accuracy', 'macro_f1',
                                     'binary_f1']} | {f'F1_{c}': r['per_class_f1'][c] for c in LABELS}
                  for r in results]).to_csv(os.path.join(out, 'ozet.csv'), index=False)
    print('\n================ OZET ================')
    for r in results:
        print(f"{r['senaryo']:8s} {r['model']:12s} {r['egitim']:>10s} -> {r['test']:10s} "
              f"makro F1={r['macro_f1']:.3f}  ikili F1={r['binary_f1']:.3f}")
    log(f'bitti ({round(time.time() - t0)} sn). Sonuclar: {out}')


if __name__ == '__main__':
    main()
