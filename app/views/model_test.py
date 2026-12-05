"""Model testi sayfası: kenar çubuğunda seçilen modelle örnek CSV ya da yüklenen CSV üzerinde tahmin.

Akış: model bilgisi (kart) → test verisi (örnek CSV / yüklenen CSV) → girdi denetimi (yalnız 63
öznitelik modele girer; diğer kolonlar raporlanıp atılır) → değerlendirme türü (ayrılan kat / çapraz /
bilinmeyen kaynak) → metrikler ve karışıklık matrisi (etiket varsa) → tahminler.

6. kural: arayüzde gösterilen model test edildiği satırlarla eğitilmiş olamaz. Örnek CSV yalnızca
kartta `from_holdout_of` içinde olan modeller için "eğitimde görülmemiş veri" sayılır; başka setle
eğitilmiş model için çapraz testtir. Aynı setle eğitilmiş ama ayrılan katı farklı bir modelde skor
gösterilmez. Hesaplar `common.py`'de; burada yalnızca gösterim var. Skorlar `evaluate.score` ile
hesaplanır; karşılaştırılan kayıtlı skorlar model kartından ve sonuç JSON'undan okunur.
"""
import pandas as pd
import streamlit as st

import charts
import common
from ciciot_ids.data import BLOCK_SIZE
from ciciot_ids.features import CLASSES, FEATURES, TARGET_COLUMN

SOURCE_SAMPLE, SOURCE_UPLOAD = "Repodaki örnek CSV", "Kendi CSV dosyam"
SCALE_RATIO, SCALE_COUNT = "Satır oranı", "Satır sayısı"
VIEW_PER_CLASS, VIEW_WRONG, VIEW_FIRST = "Her sınıftan ilk satırlar", "Yalnız yanlış tahminler", "İlk satırlar"
PER_CLASS_ROWS = 10           # "her sınıftan" görünümünde sınıf başına satır
PREVIEW_ROWS = 200            # tahmin önizlemesinde en fazla satır


def render_model(model_id: str, card: dict) -> None:
    algorithm = common.card_algorithm(card)
    data = card.get("training_data", {})
    split = card.get("split", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Algoritma", common.MODEL_LABELS.get(algorithm, algorithm))
    c2.metric("Eğitim veri seti", common.DATASET_SHORT.get(card.get("dataset"), card.get("dataset", "?")),
              help=common.dataset_label(card.get("dataset", "?")))
    c3.metric("Eğitim satırı", common.fmt_int(data.get("train_rows", 0)),
              help="Modelin eğitildiği satırlar (ayrılan kat hariç).")
    c4.metric("Model dosyası", f"{common.fmt_decimal(card.get('file_size_mb', 0))} MB")

    folds = ", ".join(str(f) for f in split.get("train_folds", []))
    st.caption(
        f"`{model_id}` · {common.dataset_label(card.get('dataset', '?'))} verisi "
        f"({common.fmt_int(data.get('rows', 0))} satır) {split.get('n_splits', '?')} kata bölündü "
        f"(zaman bloklu gruplar: her dosyada ardışık {split.get('block_size', BLOCK_SIZE)} pencere bir grup). "
        f"Model {folds}. katlarla eğitildi; **{split.get('holdout_fold', '?')}. kat ayrıldı**, model bu katın "
        f"satırlarını görmedi. scikit-learn {card.get('versions', {}).get('scikit-learn', '?')} (kurulu sürümle "
        f"aynı). Kaynak: `models/model_card.json`."
    )
    if data.get("benign_sample") and not data.get("benign_sample_applied", True):
        st.caption(f"Eğitim verisinde benign satır sayısı ({common.fmt_int(data['class_distribution']['benign'])}) "
                   f"örneklem sınırından ({common.fmt_int(data['benign_sample'])}) az olduğu için benign "
                   f"örneklemi uygulanmadı.")
    with st.expander("Eğitim verisinin sınıf dağılımı ve hiperparametreler", icon=":material/tune:"):
        full = data.get("class_distribution", {})
        train = data.get("train_class_distribution", {})
        st.dataframe(pd.DataFrame([{"Sınıf": c, "Bütün veri": common.fmt_int(full.get(c, 0)),
                                    "Eğitim (ayrılan kat hariç)": common.fmt_int(train.get(c, 0))}
                                   for c in CLASSES]), hide_index=True)
        params = card.get("model", {}).get("params", {}) if isinstance(card.get("model"), dict) else {}
        st.dataframe(pd.DataFrame([{"Parametre": k, "Değer": str(v)} for k, v in params.items()]),
                     hide_index=True)


def sample_caption(sample: dict | None) -> str:
    if sample is None:
        return f"`data/{common.DEFAULT_SAMPLE}` (model kartında bu örneğin kaydı yok)."
    dist = ", ".join(f"{c} {common.fmt_int(n)}" for c, n in common.ordered_counts(
        sample["class_distribution"], f"samples.{common.DEFAULT_SAMPLE}").items())
    return (f"`data/{common.DEFAULT_SAMPLE}` · {common.dataset_label(sample['dataset'])} · "
            f"{common.fmt_int(sample['rows'])} satır ({dist}). "
            f"{', '.join(f'`{m}`' for m in sample['from_holdout_of'])} modellerinin ayrılan katından "
            f"(kat {sample['holdout_fold']}) üretildi; sınıf başına en fazla "
            f"{common.fmt_int(sample.get('per_class_cap', 0))} satır.")


def load_test_data() -> tuple[pd.DataFrame | None, dict | None, str | None]:
    """(tablo, örneğin kart kaydı ya da None, kaynak adı). Veri yoksa ya da okunamazsa tablo None."""
    source = st.radio("Test verisi", [SOURCE_SAMPLE, SOURCE_UPLOAD], horizontal=True, key="model_test_source")
    if source == SOURCE_SAMPLE:
        try:
            df = common.get_sample()
        except common.AppDataError as exc:
            common.show_error(exc)
            return None, None, None
        sample = common.sample_info(common.MODELS_DIR)
        st.caption(sample_caption(sample))
        return df, sample, common.DEFAULT_SAMPLE

    st.markdown(
        f"CSV'de modelin beklediği **{len(FEATURES)} öznitelik kolonu** (adları Veri seti sayfasında) bulunmalı; "
        f"başka kolonlar varsa tahminden önce atılır. `{TARGET_COLUMN}` kolonu (5 sınıflı etiket) varsa "
        f"metrikler de hesaplanır. Dosya yalnızca bu oturumda kullanılır, kaydedilmez."
    )
    upload = st.file_uploader("CSV dosyası", type=["csv"], key="model_test_upload")
    if upload is None:
        return None, None, None
    try:
        return common.get_uploaded_csv(upload.getvalue(), upload.name), None, upload.name
    except common.AppDataError as exc:
        common.show_error(exc)
        return None, None, None


def render_input_check(test: common.PreparedInput) -> None:
    n_dropped = sum(len(cols) for cols in test.dropped.values())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Girdideki satır", common.fmt_int(test.n_input))
    c2.metric("Atılan boş pencere", common.fmt_int(test.n_empty),
              help="Paket olmayan pencereler (network_packets_all_count = 0) eğitimde olduğu gibi testte de kullanılmaz.")
    c3.metric("Modele giren öznitelik", common.fmt_int(len(FEATURES)))
    c4.metric("Atılan kolon", common.fmt_int(n_dropped))
    if test.dropped:
        titles = {g.key: g.title for g in (*common.COLUMN_GROUPS, common.OTHER_GROUP)}
        st.dataframe(pd.DataFrame([{"Grup": titles[k], "Kolon sayısı": len(cols),
                                    "Kolonlar": ", ".join(cols)} for k, cols in test.dropped.items()]),
                     hide_index=True)
        st.caption("Bu kolonlar tahminden önce atıldı: model yalnızca 63 özniteliği, eğitimdeki sırayla görür. "
                   "Etiket kolonu yalnızca tahminden sonra, skor hesabında kullanılır.")
    if test.has_labels and test.other_labels:
        others = ", ".join(f"{k} ({common.fmt_int(v)})" for k, v in test.other_labels.items())
        st.warning(f"`{TARGET_COLUMN}` değeri 5 ortak sınıftan biri olmayan satırlar metriklere girmez "
                   f"(tahminleri yine gösterilir): {others}.", icon=":material/warning:")


def render_context(context: str, card: dict, sample: dict | None, model_id: str) -> None:
    """Test verisinin model için ne anlama geldiği (6. kural)."""
    split = card.get("split", {})
    if context == common.CONTEXT_HOLDOUT:
        with st.container(border=True):
            st.markdown(
                f":green[:material/verified: **Eğitimde görülmemiş veri (ayrılan kat · set içi test)**]  \n"
                f"Örnek CSV, `{model_id}` modelinin ayrılan katından (kat {split.get('holdout_fold', '?')}) "
                f"üretildi: model bu satırları eğitimde görmedi. Test verisi eğitim verisiyle aynı ağdan "
                f"({common.dataset_label(card['dataset'])})."
            )
    elif context == common.CONTEXT_CROSS:
        arrow = common.arrow_label(card["dataset"], sample["dataset"])
        st.warning(
            f"**Çapraz test ({arrow}).** `{model_id}` modeli {common.dataset_label(card['dataset'])} verisiyle "
            f"eğitildi; örnek CSV {common.dataset_label(sample['dataset'])} verisinden. Model bu ağı hiç görmedi. "
            f"Bu bir ayrılan kat (set içi) testi değildir; skor modelin kendi ayrılan kat skoruyla değil, "
            f"aynı yöndeki çapraz sonuçla karşılaştırılmalıdır.",
            icon=":material/compare_arrows:")
    elif context == common.CONTEXT_SEEN:
        st.error(
            f"Örnek CSV `{model_id}` modelinin ayrılan katından üretilmedi; model bu satırları eğitimde görmüş "
            f"olabilir. Bu yüzden skor gösterilmez (yalnızca tahminler). Örneğin üretildiği modeller: "
            f"{', '.join(f'`{m}`' for m in (sample or {}).get('from_holdout_of', []))}.",
            icon=":material/block:")
    else:
        st.warning(
            f"**Kaynağı bilinmeyen veri.** Yüklenen dosyanın satırlarının modelin eğitim verisinde olup olmadığı "
            f"bilinemez. Dosya {common.dataset_label(card['dataset'])} verisinden, modelin eğitimde gördüğü "
            f"satırları içeriyorsa skor gerçeğinden iyi çıkar. Yalnızca eğitimde kullanılmamış veriyle "
            f"değerlendirin (ör. repodaki örnek CSV, modelin ayrılan katıdır).",
            icon=":material/help:")


def comparison_caption(context: str, results: dict | None, card: dict, sample: dict | None,
                       complete: list[dict]) -> str:
    notes = (results or {}).get("notes", {})
    if context == common.CONTEXT_HOLDOUT:
        full = ", ".join(c["class"] for c in complete)
        parts = [f"Örnek CSV ayrılan katın bir alt kümesidir: sınıf başına en fazla "
                 f"{common.fmt_int((sample or {}).get('per_class_cap', 0))} satır"
                 + (f" ({full} sınıflarının ayrılan kattaki satırlarının tamamı)" if full else "") + ". "
                 "Sınıf oranları ayrılan kattan farklı olduğu için skorlar birebir aynı beklenmez: doğruluk ve "
                 "ikili F1 sınıf oranlarına bağlıdır; sınıf F1'leri de diğer sınıflardan gelen yanlış tahminlerin "
                 "sayısı değiştiği için (kesinlik) farklı çıkar."]
        if notes.get("holdout_vs_cv"):
            parts.append(notes["holdout_vs_cv"])
        return " ".join(parts)
    if context == common.CONTEXT_CROSS:
        split = card.get("split", {})
        parts = [f"Burada {common.dataset_label(card['dataset'])} verisinin {len(split.get('train_folds', []))}/"
                 f"{split.get('n_splits', '?')}'üyle eğitilmiş demo modeli, "
                 f"{common.dataset_label(sample['dataset'])} verisinin küçük bir örneğinde denenir; kayıtlı çapraz "
                 f"sonuç ise bir setin tamamıyla eğitilip diğer setin tamamında test edilmiştir. Bu yüzden skorlar "
                 f"birebir aynı beklenmez."]
        if notes.get("cross_models"):
            parts.append(notes["cross_models"])
        return " ".join(parts)
    return ""


def render_metrics(metrics: dict, context: str, results: dict | None, card: dict, sample: dict | None,
                   source_name: str) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Makro F1 (5 sınıf)", common.fmt_score(metrics["macro_f1"]),
              help="Ana metrik: her sınıfın F1'i eşit ağırlıkla ortalanır.")
    c2.metric("İkili F1 (saldırı / normal)", common.fmt_score(metrics["binary_f1"]))
    c3.metric("Doğruluk", common.fmt_score(metrics["accuracy"]))
    c4.metric("Değerlendirilen satır", common.fmt_int(metrics["n_test"]))

    refs = common.reference_scores(results, card, context, sample)
    holdout = next((r for r in refs if r["kind"] == "holdout"), None)
    complete = common.complete_class_rows(metrics, holdout["scores"]) if holdout else []
    if refs:
        st.markdown("##### Kayıtlı sonuçlarla karşılaştırma")
        st.dataframe(common.score_table(metrics, refs, f"{source_name} üzerinde, seçili modelle"), hide_index=True)
        st.caption(comparison_caption(context, results, card, sample, complete))
    elif results is None and context != common.CONTEXT_UNKNOWN:
        st.warning("Kayıtlı sonuçlarla karşılaştırma gösterilemiyor: sonuç dosyası okunamadı.", icon=":material/warning:")

    st.markdown("##### Sınıf bazında F1")
    st.dataframe(common.class_score_table(metrics, refs), hide_index=True)
    if complete:
        same = [c["class"] for c in complete if c["match"]]
        differ = [c["class"] for c in complete if not c["match"]]
        if same:
            st.caption(f"Denetim: {', '.join(same)} sınıflarının ayrılan kattaki satırlarının tamamı örnekte. "
                       f"Bu sınıfların karışıklık matrisi satırı, model kartındaki ayrılan kat matrisiyle birebir "
                       f"aynı (aynı satırlar, aynı model → aynı tahminler).")
        if differ:
            st.warning(f"{', '.join(differ)} sınıflarının satırları ayrılan kattakiyle aynı sayıda ama karışıklık "
                       f"matrisi satırı kartla farklı: örnek CSV ya da model dosyası kartla uyuşmuyor olabilir.",
                       icon=":material/warning:")

    st.markdown("##### Karışıklık matrisi")
    scale = st.radio("Gösterim", [SCALE_RATIO, SCALE_COUNT], horizontal=True, key="model_test_cm_scale",
                     help="Satır oranı: her gerçek sınıfın satırlarının hangi sınıflara tahmin edildiği "
                          "(köşegen = o sınıfın duyarlılığı).")
    fig = charts.confusion_figure(metrics["confusion"], CLASSES, normalize=(scale == SCALE_RATIO))
    st.plotly_chart(fig, width="stretch")
    st.caption("Satır = gerçek sınıf, sütun = tahmin edilen sınıf.")
    with st.expander("Sınıflandırma raporu (scikit-learn)", icon=":material/description:"):
        st.code(metrics["report"], language=None)


def render_predictions(test: common.PreparedInput, run: dict, model_id: str, source_name: str) -> None:
    preds = run["predictions"]
    st.dataframe(common.prediction_counts(test.data, preds), hide_index=True)
    table = common.prediction_table(test.data, preds)

    views = [VIEW_PER_CLASS, VIEW_WRONG, VIEW_FIRST] if test.n_labeled else [VIEW_FIRST]
    view = st.radio("Gösterilecek satırlar", views, horizontal=True, key="model_test_pred_view")
    if view == VIEW_PER_CLASS:
        order = {c: i for i, c in enumerate(CLASSES)}
        shown = (table[table[common.PRED_TRUE].isin(CLASSES)].groupby(common.PRED_TRUE, sort=False)
                 .head(PER_CLASS_ROWS).sort_values(common.PRED_TRUE, key=lambda s: s.map(order), kind="stable"))
    elif view == VIEW_WRONG:
        shown = table[table[common.PRED_OK] == False].head(PREVIEW_ROWS)  # noqa: E712 (NaN satırlar hariç)
    else:
        shown = table.head(PREVIEW_ROWS)
    st.dataframe(shown, hide_index=True)
    st.caption(f"{common.fmt_int(len(shown))} satır gösteriliyor (toplam {common.fmt_int(len(table))}). "
               f"\"Satır\": girdi dosyasındaki veri satırının sırası (başlık hariç, 1'den).")
    stem = source_name.rsplit(".", 1)[0]
    st.download_button("Bütün tahminleri CSV olarak indir", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"tahminler_{model_id}_{stem}.csv", mime="text/csv",
                       icon=":material/download:", on_click="ignore")


def main() -> None:
    st.title("Model testi")
    st.caption("Kenar çubuğunda seçilen model, eğitimde kullanılmamış veriyle denenir: tahminler, ve etiket "
               "varsa makro F1, ikili F1, sınıf bazında F1 ve karışıklık matrisi.")
    try:
        results = common.get_results()
    except common.AppDataError:
        results = None   # hata mesajı main.py'de bir kez gösterilir

    model_id = common.selected_model_id()
    if model_id is None:
        st.warning("Model seçilemiyor: sonuç dosyası okunamadığı için kenar çubuğunda model listesi yok "
                   "(ayrıntı sayfanın üstündeki hata mesajında).", icon=":material/warning:")
        return

    st.markdown("#### Model")
    try:
        _, card = common.get_model(model_id)
    except common.AppDataError as exc:
        common.show_error(exc)
        return
    render_model(model_id, card)

    st.markdown("#### Test verisi")
    df, sample, source_name = load_test_data()
    if df is None:
        return
    try:
        test = common.prepare_test_input(df)
    except common.AppDataError as exc:
        common.show_error(exc)
        return
    render_input_check(test)

    st.markdown("#### Değerlendirme türü")
    context = common.evaluation_context(card, sample)
    render_context(context, card, sample, model_id)

    try:
        run = common.get_model_test(model_id, test.data)
    except common.AppDataError as exc:
        common.show_error(exc)
        return

    st.markdown("#### Sonuçlar")
    if run["metrics"] is None:
        st.markdown(f"Dosyada `{TARGET_COLUMN}` etiketi olmadığı için (ya da hiçbir satırın etiketi 5 sınıftan "
                    f"biri olmadığı için) yalnızca tahminler gösterilir; skor hesaplanmaz.")
    elif context == common.CONTEXT_SEEN:
        st.markdown("Skor gösterilmiyor (yukarıdaki açıklamaya bakın).")
    else:
        render_metrics(run["metrics"], context, results, card, sample, source_name)

    st.markdown("#### Tahminler")
    render_predictions(test, run, model_id, source_name)


main()
