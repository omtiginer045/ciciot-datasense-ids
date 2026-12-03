#!/usr/bin/env python3
"""CICIoT2023 (DataSense oznitelikleriyle) + CIC IIoT 2025 birlesik veri: set ici, capraz set ve birlesik deneyler.
Kullanim: python3 exp.py egitim_orneklem.csv.gz sonuc_klasoru
"""
import sys, os, json, time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix, recall_score, precision_score
from scipy.stats import ks_2samp

SRC = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else 'sonuc'
os.makedirs(OUT, exist_ok=True)
d = pd.read_pickle(SRC) if SRC.endswith('.pkl') else pd.read_csv(SRC, low_memory=False)
FE = [c for c in d.columns if c.startswith('network_')]
LABELS = ['benign', 'recon', 'mitm', 'web', 'bruteforce']
# ince zaman bloklari: ayni dosyada ardisik ~300 orneklem satiri -> grup (sizintiyi azaltir)
d['grp'] = d['label_full'] + '#' + (d.groupby('label_full').cumcount() // 300).astype(str)
X = d[FE].values.astype('float32'); y = d['label'].values; ds = d['dataset'].values; g = d['grp'].values


def models():
    return {
        'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=24, min_samples_leaf=2, n_jobs=-1,
                                               class_weight='balanced_subsample', random_state=0),
        'HistGB': HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                                 class_weight='balanced', random_state=0),
    }


def scores(yt, yp):
    return {'macro_f1': f1_score(yt, yp, average='macro', labels=LABELS, zero_division=0),
            'binary_f1': f1_score(yt != 'benign', yp != 'benign', zero_division=0),
            'per_class_f1': dict(zip(LABELS, f1_score(yt, yp, average=None, labels=LABELS, zero_division=0).round(4).tolist())),
            'per_class_recall': dict(zip(LABELS, recall_score(yt, yp, average=None, labels=LABELS, zero_division=0).round(4).tolist())),
            'confusion': confusion_matrix(yt, yp, labels=LABELS).tolist(), 'n_test': int(len(yt))}


R = []
def log(scn, model, train, test, s, extra=None):
    r = {'scenario': scn, 'model': model, 'train': train, 'test': test, **s, **(extra or {})}
    R.append(r)
    print(f"{scn:28s} {model:12s} {train:>10s} -> {test:10s} macroF1={s['macro_f1']:.3f} binF1={s['binary_f1']:.3f} "
          f"{s['per_class_f1']}", flush=True)


t0 = time.time()
# ---------------------------------------------------------------- 1) set ici (4 katli grup capraz dogrulama)
for name in ['CICIoT2023', 'CICIoT2025']:
    m = ds == name
    Xs, ys, gs = X[m], y[m], g[m]
    sgk = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0)
    for mn in ['RandomForest', 'HistGB']:
        yt_all, yp_all = [], []
        for tr, te in sgk.split(Xs, ys, gs):
            clf = models()[mn].fit(Xs[tr], ys[tr]); yp_all.append(clf.predict(Xs[te])); yt_all.append(ys[te])
        log('1-set_ici', mn, name, name, scores(np.concatenate(yt_all), np.concatenate(yp_all)))

# ---------------------------------------------------------------- 2) capraz set (tum veriyle egit, diger sette test)
fi = {}
for a, b in [('CICIoT2023', 'CICIoT2025'), ('CICIoT2025', 'CICIoT2023')]:
    for mn in ['RandomForest', 'HistGB']:
        clf = models()[mn].fit(X[ds == a], y[ds == a])
        log('2-capraz', mn, a, b, scores(y[ds == b], clf.predict(X[ds == b])))
        if mn == 'RandomForest':
            fi[a] = dict(zip(FE, clf.feature_importances_.round(5).tolist()))

# ---------------------------------------------------------------- 3) dagilim kaymasi (KS) -> kayan oznitelikleri cikar, capraz tekrar
ks = {}
for f_i, f in enumerate(FE):
    vals = []
    for lab in LABELS:
        a_ = X[(ds == 'CICIoT2023') & (y == lab), f_i]; b_ = X[(ds == 'CICIoT2025') & (y == lab), f_i]
        if len(a_) > 50 and len(b_) > 50:
            vals.append(ks_2samp(a_[:20000], b_[:20000]).statistic)
    ks[f] = float(np.mean(vals))
ks_sorted = sorted(ks.items(), key=lambda kv: -kv[1])
for thr in [0.6, 0.5]:
    keep = [i for i, f in enumerate(FE) if ks[f] < thr]
    for a, b in [('CICIoT2023', 'CICIoT2025'), ('CICIoT2025', 'CICIoT2023')]:
        clf = models()['RandomForest'].fit(X[ds == a][:, keep], y[ds == a])
        log(f'3-capraz_KS<{thr}', 'RandomForest', a, b, scores(y[ds == b], clf.predict(X[ds == b][:, keep])),
            {'n_features': len(keep)})

# ---------------------------------------------------------------- 4) birlesik egitim (grup bazli 4 kat, her sette ayri rapor)
sgk = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0)
strat = np.char.add(ds.astype(str), y.astype(str))
w = np.where(ds == 'CICIoT2025', (ds == 'CICIoT2023').sum() / (ds == 'CICIoT2025').sum(), 1.0)  # set dengeleme
for mn in ['RandomForest', 'HistGB']:
    res = {k: ([], []) for k in ['CICIoT2023', 'CICIoT2025']}
    for tr, te in sgk.split(X, strat, g):
        clf = models()[mn]; clf.fit(X[tr], y[tr], sample_weight=w[tr]); p = clf.predict(X[te])
        for k in res:
            mm = ds[te] == k; res[k][0].append(y[te][mm]); res[k][1].append(p[mm])
    for k, (a_, b_) in res.items():
        log('4-birlesik', mn, '2023+2025', k, scores(np.concatenate(a_), np.concatenate(b_)))

json.dump({'results': R, 'feature_importance_rf': fi, 'ks_shift': ks_sorted, 'labels': LABELS,
           'n_rows': {k: int((ds == k).sum()) for k in ['CICIoT2023', 'CICIoT2025']},
           'class_counts': d.groupby(['dataset', 'label']).size().reset_index().values.tolist(),
           'runtime_s': round(time.time() - t0)}, open(os.path.join(OUT, 'sonuclar.json'), 'w'), indent=1)
print('bitti', round(time.time() - t0), 's')
