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
