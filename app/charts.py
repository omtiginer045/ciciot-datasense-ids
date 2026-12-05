"""Arayüzün ortak Plotly grafikleri.

Karışıklık matrisi: satır = gerçek sınıf, sütun = tahmin; sınıf sırası sonuç JSON'undaki
`classes` (benign, recon, mitm, web, bruteforce). Modelin `classes_` sırası alfabetik olduğu
için matrisler her zaman `classes` sırasıyla verilmelidir.
"""
import numpy as np
import plotly.graph_objects as go

AXIS_TRUE = "Gerçek sınıf"
AXIS_PRED = "Tahmin edilen sınıf"


def confusion_figure(confusion, classes, title: str | None = None,
                     normalize: bool = False) -> go.Figure:
    """Karışıklık matrisinden Plotly ısı haritası.

    `normalize=True` ise her satır kendi toplamına bölünür (satır = gerçek sınıf; köşegen o
    sınıfın duyarlılığıdır); hücre metninde oran ve sayı birlikte yazılır. Hiç örneği olmayan
    satır 0 kalır.
    """
    counts = np.asarray(confusion, dtype=float)
    classes = [str(c) for c in classes]
    n = len(classes)
    if counts.shape != (n, n):
        raise ValueError(f"Karışıklık matrisi {n}x{n} olmalı (sınıf sayısı {n}); gelen boyut {counts.shape}.")
    if normalize:
        sums = counts.sum(axis=1, keepdims=True)
        z = np.divide(counts, sums, out=np.zeros_like(counts), where=sums > 0)
        text = [[f"{z[i, j]:.2f}<br>({int(counts[i, j])})" for j in range(n)] for i in range(n)]
        colorbar = "Satır oranı"
        hover = "Gerçek: %{y}<br>Tahmin: %{x}<br>Oran: %{z:.3f}<extra></extra>"
    else:
        z = counts
        text = [[f"{int(counts[i, j])}" for j in range(n)] for i in range(n)]
        colorbar = "Satır sayısı"
        hover = "Gerçek: %{y}<br>Tahmin: %{x}<br>Sayı: %{z:,.0f}<extra></extra>"

    fig = go.Figure(go.Heatmap(
        z=z, x=classes, y=classes, text=text, texttemplate="%{text}",
        colorscale="Blues", colorbar={"title": {"text": colorbar}}, hovertemplate=hover,
        zmin=0, zmax=1 if normalize else None,
    ))
    fig.update_layout(
        title={"text": title} if title else None,
        xaxis={"title": {"text": AXIS_PRED}, "side": "bottom", "type": "category"},
        yaxis={"title": {"text": AXIS_TRUE}, "autorange": "reversed", "type": "category"},
        margin={"l": 10, "r": 10, "t": 50 if title else 10, "b": 10},
    )
    return fig


AXIS_SCORE = "Skor (0–1)"


def _score_text(value: float) -> str:
    """Skor metni, common.fmt_score ile aynı kural: 0,700."""
    return f"{value:.3f}".replace(".", ",")


def score_bars_figure(categories, series, x_title: str, title: str | None = None) -> go.Figure:
    """Skorlar (0–1) için gruplu çubuk grafik.

    `categories`: x eksenindeki kategoriler (ör. sınıflar ya da yönler); `series`: (ad, değerler)
    çiftleri, değerler `categories` sırasıyla. Çubukların üstünde skor 3 basamakla yazılır.
    """
    categories = [str(c) for c in categories]
    fig = go.Figure()
    for name, values in series:
        values = [float(v) for v in values]
        if len(values) != len(categories):
            raise ValueError(f"'{name}' serisinde {len(values)} değer var; {len(categories)} olmalı.")
        fig.add_trace(go.Bar(
            name=name, x=categories, y=values, text=[_score_text(v) for v in values],
            textposition="outside", cliponaxis=False,
            hovertemplate=f"{name}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(
        title={"text": title} if title else None,
        barmode="group",
        xaxis={"title": {"text": x_title}, "type": "category"},
        yaxis={"title": {"text": AXIS_SCORE}, "range": [0, 1.1]},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 10, "r": 10, "t": 70 if title else 40, "b": 10},
    )
    return fig


AXIS_CLASS = "Sınıf"
AXIS_SHARE = "Setteki payı (%)"
AXIS_COUNT = "Satır sayısı (log ölçek)"


def _pct_text(percent: float) -> str:
    """Yüzde metni, common.fmt_pct ile aynı kural: %23,4; %1'in altında iki basamak (%0,23)."""
    digits = 2 if percent < 1 else 1
    return "%" + f"{percent:.{digits}f}".replace(".", ",")


def class_distribution_figure(series, classes, share: bool = True) -> go.Figure:
    """Sınıf dağılımları için gruplu çubuk grafik (her seri bir veri seti/dağılım).

    `series`: (başlık, {sınıf: sayı}) çiftleri. `share=True` ise çubuk o serinin toplamındaki
    pay (%) olur; setlerin boyutu çok farklı olduğu için karşılaştırma bu ölçekle yapılır.
    `share=False` ise satır sayısı, logaritmik eksende (az örnekli sınıflar da görünsün diye).
    Üzerine gelince her iki değer de görünür.
    """
    classes = [str(c) for c in classes]
    fig = go.Figure()
    for title, counts in series:
        values = np.array([counts[c] for c in classes], dtype=float)
        total = values.sum()
        pct = 100 * values / total if total else np.zeros_like(values)
        fig.add_trace(go.Bar(
            name=title, x=classes, y=pct if share else values,
            text=[_pct_text(p) if share else f"{int(v):,}".replace(",", ".") for p, v in zip(pct, values)],
            textposition="outside", cliponaxis=False,
            customdata=np.column_stack([values, pct]),
            hovertemplate=(f"{title}<br>Sınıf: %{{x}}<br>Satır: %{{customdata[0]:,.0f}}"
                           f"<br>Pay: %{{customdata[1]:.2f}}%<extra></extra>"),
        ))
    fig.update_layout(
        barmode="group",
        xaxis={"title": {"text": AXIS_CLASS}, "type": "category"},
        yaxis={"title": {"text": AXIS_SHARE if share else AXIS_COUNT},
               "type": "linear" if share else "log"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
    )
    return fig
