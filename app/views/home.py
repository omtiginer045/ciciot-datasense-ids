"""Ana sayfa: araştırma sorusu, projenin kısa özeti, öne çıkan sonuçlar ve sayfa bağlantıları.

Hedef kullanıcı danışman ve jüri: projenin ne yaptığını kısa sürede anlamalı. Bütün sonuç
sayıları sonuç JSON'undan (`common.get_results`) okunur; hangi kayıtların gösterildiği
`common.HEADLINE_*` sabitlerinde açıkça seçilir ve etiketlerde yazılır. Sonucu olmayan deney
(`missing`) için "Sonuç yok" yazılır, sayı uydurulmaz.
"""
import pandas as pd
import streamlit as st

import common
from ciciot_ids.data import BLOCK_SIZE
from ciciot_ids.evaluate import N_SPLITS
from ciciot_ids.features import CLASSES, FEATURES

RESULTS_HELP = "Sonuç sayıları gösterilemiyor: sonuç dosyası okunamadı (ayrıntı sayfanın üstündeki hata mesajında)."


def render_intro(n_splits: int) -> None:
    st.markdown("#### Araştırma sorusu")
    st.markdown("> **Bir IoT ağında eğitilen saldırı tespit modeli, hiç görmediği başka bir ağda çalışır mı?**")
    st.markdown("#### Proje özeti")
    st.markdown(
        f"İki ayrı IoT ağından toplanmış iki veri seti aynı biçime getirildi ve karşılaştırıldı. "
        f"**{common.dataset_label('CICIoT2023')}** veri setinin ham trafik kayıtları (pcap), "
        f"**{common.dataset_label('CICIoT2025')}** veri setinin öznitelik yöntemiyle CSV'ye dönüştürüldü: "
        f"her satır, bir cihazın **1 saniyelik** trafik penceresidir. İki set **{len(CLASSES)} ortak "
        f"sınıfta** ({', '.join(CLASSES)}) karşılaştırılır.\n\n"
        f"Model yalnızca **{len(FEATURES)} sayısal ağ özniteliğini** (`network_` ile başlayanlar) görür. "
        f"Etiketi doğrudan ele veren `attacker_packets` kolonu, cihaz kimliği, etiket ve zaman "
        f"kolonları modele girmez. Algoritmalar: RandomForest ve HistGradientBoosting."
    )
    st.markdown(
        f"**Değerlendirme.** *Set içi* sonuçlarda her dosyadaki ardışık {BLOCK_SIZE} pencere bir grup "
        f"olur ve gruplar {n_splits} kata ayrılır (zaman bloklu grup bölme, `StratifiedGroupKFold`); "
        f"zamanca komşu, birbirine çok benzeyen pencereler aynı grupta kalır ve bir grup hem eğitimde hem "
        f"testte bulunmaz. "
        f"*Çapraz* testte model bir setin tamamıyla eğitilir, öteki setin tamamında test edilir. "
        f"Ana metrik **{len(CLASSES)} sınıflı makro F1**'dir (her sınıfa eşit ağırlık; az örnekli "
        f"saldırı sınıfları da sonucu etkiler); yanında saldırı/normal **ikili F1** verilir."
    )


def selection_caption(results: dict) -> str:
    """Kartlarda hangi kayıtların gösterildiğini söyleyen açıklama (sayılar JSON'dan)."""
    runs = results["runs"]
    parts = [f"Algoritma: {common.MODEL_LABELS.get(common.HEADLINE_MODEL, common.HEADLINE_MODEL)}. "
             f"Büyük sayı 5 sınıflı makro F1, altındaki ikili F1."]
    within_run = common.HEADLINE_RUNS[common.SCENARIO_WITHIN]
    cross_run = common.HEADLINE_RUNS[common.SCENARIO_CROSS]
    if within_run in runs:
        benign = runs[within_run]["class_distribution_2023"]["benign"]
        parts.append(f"Set içi: {results.get('cv_n_splits', N_SPLITS)} katlı zaman bloklu grup bölme; "
                     f"CICIoT2023'te benign sınıfı {common.fmt_int(benign)} satıra örneklendi "
                     f"(`{within_run}` koşusu).")
    if cross_run in runs:
        benign = runs[cross_run]["class_distribution_2023"]["benign"]
        parts.append(f"Çapraz: bir setin tamamıyla eğitim, ötekinin tamamında test; CICIoT2023 tarafında "
                     f"aynı benign örneklemi ({common.fmt_int(benign)} satır, `{cross_run}` koşusu).")
    return " ".join(parts)


def render_headlines(results: dict) -> list[dict]:
    rows = common.headline_rows(results)
    for col, row in zip(st.columns(len(rows)), rows):
        record = row["record"]
        with col:
            if record is not None:
                scores = record["scores"]
                st.metric(row["label"], common.fmt_score(scores["macro_f1"]), border=True,
                          help=(f"Eğitim: {common.dataset_label(row['train'])} · "
                                f"Test: {common.dataset_label(row['test'])} · kayıt: {record['id']} "
                                f"({record['source']})"))
                st.caption(f"İkili F1: {common.fmt_score(scores['binary_f1'])}")
            else:
                note = row["missing"]["note"] if row["missing"] else "Bu deney için sonuç kaydı bulunamadı."
                st.metric(row["label"], common.NO_RESULT, border=True, help=note)
                st.caption(note)
    st.caption(selection_caption(results))
    return rows


def render_comment(rows: list[dict]) -> None:
    """Kısa yorum: yalnızca sayılar bunu destekliyorsa (iki çapraz yön de set içinin altında)."""
    within = next((r["record"] for r in rows
                   if r["scenario"] == common.SCENARIO_WITHIN and r["record"] is not None), None)
    crosses = [r for r in rows if r["scenario"] == common.SCENARIO_CROSS]
    if within is None or not crosses or any(r["record"] is None for r in crosses):
        return
    w = within["scores"]["macro_f1"]
    if all(r["record"]["scores"]["macro_f1"] < w for r in crosses):
        cross_text = " ve ".join(f"{common.arrow_label(r['train'], r['test'])}: "
                                 f"{common.fmt_score(r['record']['scores']['macro_f1'])}" for r in crosses)
        st.markdown(
            f"**Kısa yorum.** Çapraz testte makro F1 ({cross_text}), 2023 set içi sonucunun "
            f"({common.fmt_score(w)}) belirgin biçimde altına düşüyor. Bu sonuçlara göre model, "
            f"eğitildiği ağın dışına **zayıf genelleşiyor**. Hangi sınıfların taşındığı, hangilerinin "
            f"kaybolduğu *Çapraz karşılaştırma* sayfasında."
        )


def render_table(results: dict) -> None:
    """İki algoritma birlikte: dört yön × (RandomForest, HistGB)."""
    table = []
    for model in common.MODEL_LABELS:
        for row in common.headline_rows(results, model):
            record = row["record"]
            scores = record["scores"] if record else {}
            table.append({
                "Yön": row["label"],
                "Algoritma": common.MODEL_LABELS[model],
                "Makro F1": common.fmt_score(scores.get("macro_f1")),
                "İkili F1": common.fmt_score(scores.get("binary_f1")),
                "Kaynak": record["source"] if record else "—",
            })
    st.dataframe(pd.DataFrame(table), hide_index=True)


def render_links() -> None:
    st.markdown("#### Sayfalar")
    others = common.PAGES[1:]
    for col, spec in zip(st.columns(len(others)), others):
        with col:
            st.page_link(common.page_path(spec), label=spec.title, icon=spec.icon)
            st.caption(spec.summary)


st.title(common.PROJECT_TITLE)
st.caption(common.PROJECT_SUBTITLE)

try:
    results = common.get_results()
except common.AppDataError:
    results = None   # hata mesajı main.py'de bir kez gösterilir

render_intro(results.get("cv_n_splits", N_SPLITS) if results else N_SPLITS)

st.markdown("#### Öne çıkan sonuçlar")
if results is None:
    st.warning(RESULTS_HELP, icon=":material/warning:")
else:
    headline = render_headlines(results)
    render_comment(headline)
    st.markdown("##### İki algoritma birlikte")
    render_table(results)
    cross_note = results["notes"].get("cross_models")
    if cross_note:
        st.caption(f"Not: {cross_note}")

render_links()
