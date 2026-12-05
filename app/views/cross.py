"""Çapraz karşılaştırma sayfası: araştırma sorusunun (bir ağda eğitilen model başka ağda çalışır mı?)
ayrıntılı cevabı.

Bölümler: yön × algoritma özet tablosu, sınıf bazında F1 (hangi sınıflar taşınıyor), makro F1 ile
ikili F1 farkı (saldırı/normal ayrımı mı, sınıf ayrımı mı bozuluyor), yan yana karışıklık matrisleri,
test setlerinin sınıf dağılımı ve notlar. Bütün sayılar sonuç JSON'undan (`common.get_results`) okunur;
hangi kayıtların gösterildiği `common.HEADLINE_*` sabitlerinde açıkça seçilir (set içi `benign_150k`,
çapraz `capraz_150k`). Yorum cümleleri yalnızca bu sayılardan hesaplanan karşılaştırmalara dayanır.
"""
import streamlit as st

import charts
import common
from ciciot_ids.evaluate import N_SPLITS
from ciciot_ids.features import CLASSES

RESULTS_HELP = ("Karşılaştırma gösterilemiyor: sonuç dosyası okunamadı (ayrıntı sayfanın üstündeki hata "
                "mesajında).")
MODEL_KEY = "cross_model"
CM_LEFT_KEY, CM_RIGHT_KEY, CM_SCALE_KEY = "cross_cm_left", "cross_cm_right", "cross_cm_scale"
SCALE_RATIO, SCALE_COUNT = "Satır oranı", "Satır sayısı"
CM_HEIGHT = 480   # yan yana iki matriste hücre metni okunabilsin diye (piksel)
# Karışıklık matrislerinde öntanımlı olarak yan yana konanlar: aynı test seti (CICIoT2023) üzerinde
# set içi ve 2025 → 2023 çapraz sonuç; aradaki fark yalnızca eğitim verisinden gelir.
CM_DEFAULTS = ((common.SCENARIO_WITHIN, "CICIoT2023", "CICIoT2023"),
               (common.SCENARIO_CROSS, "CICIoT2025", "CICIoT2023"))
# Sayfanın sonundaki notlar (sonuç JSON'undaki `notes`; metinler scripts/export_results.py'de)
NOTE_KEYS = ("cross_models", "cross_report_difference")


def model_name(model: str) -> str:
    return common.MODEL_LABELS.get(model, model)


def render_intro(results: dict | None) -> None:
    n_splits = results.get("cv_n_splits", N_SPLITS) if results else N_SPLITS
    st.markdown(
        "Bu sayfa projenin ana sorusunu ayrıntılı cevaplar: **bir IoT ağında eğitilen saldırı tespit modeli, "
        "hiç görmediği başka bir ağda çalışır mı?**\n\n"
        f"- *Set içi*: model aynı veri setinin bir kısmıyla eğitilir, geri kalanında test edilir "
        f"({n_splits} katlı zaman bloklu grup bölme). Modelin kendi ağındaki başarısıdır.\n"
        f"- *Çapraz*: model bir veri setinin **tamamıyla** eğitilir, öteki veri setinin **tamamında** test "
        f"edilir ({common.arrow_label('CICIoT2023', 'CICIoT2025')} ve "
        f"{common.arrow_label('CICIoT2025', 'CICIoT2023')}). Başka bir ağa taşındığındaki başarısıdır.\n\n"
        "Çapraz skor set içinin ne kadar altına düşüyorsa model, saldırının kendisinden çok eğitildiği ağın "
        "özelliklerini öğrenmiş demektir."
    )
    if results is None:
        return
    runs = results["runs"]
    within_run = common.HEADLINE_RUNS[common.SCENARIO_WITHIN]
    cross_run = common.HEADLINE_RUNS[common.SCENARIO_CROSS]
    parts = [f"Gösterilen kayıtlar: set içi `{within_run}` koşusu, çapraz `{cross_run}` koşusu."]
    if within_run in runs and cross_run in runs:
        same = (runs[within_run]["class_distribution_2023"] == runs[cross_run]["class_distribution_2023"])
        benign = runs[cross_run]["class_distribution_2023"]["benign"]
        if same:
            parts.append(f"İki koşuda CICIoT2023 verisi aynıdır (benign sınıfı {common.fmt_int(benign)} satıra "
                         f"örneklendi); bu yüzden set içi ve çapraz sonuçlar yan yana konabilir.")
    st.caption(" ".join(parts))


def render_summary(results: dict) -> None:
    st.markdown("#### Yön × algoritma özeti")
    st.dataframe(common.cross_summary_table(results), hide_index=True)
    st.caption("Makro F1: 5 sınıfın F1'lerinin ortalaması (her sınıfa eşit ağırlık; ana metrik). "
               "İkili F1: saldırı (pozitif) / benign ayrımı. Doğruluk: doğru tahmin edilen satırların payı.")
    seen = set()
    for row in common.comparison_rows(results):
        key = (row["scenario"], row["train"], row["test"])
        if row["record"] is None and key not in seen:
            seen.add(key)
            note = row["missing"]["note"] if row["missing"] else "Bu deney için sonuç kaydı bulunamadı."
            st.caption(f"**{row['label']}**: {common.NO_RESULT}. {note}")


def transfer_comment(results: dict, model: str) -> str | None:
    """Sınıfların taşınma durumunu sayılardan anlatan Markdown (çapraz yön yoksa None)."""
    pairs = common.cross_pairs(results, model)
    if not pairs:
        return None
    arrows = [common.arrow_label(p["row"]["train"], p["row"]["test"]) for p in pairs]
    transfer = common.class_transfer(results, model)

    def ratios(item: dict) -> str:
        return ", ".join(f"{a}: {common.fmt_pct(r)}" for a, r in zip(arrows, item["ratios"]) if r is not None)

    keep = f"%{round(100 * common.KEEP_RATIO)}"
    loss = f"%{round(100 * common.LOSS_RATIO)}"
    lines = []
    groups = (
        (common.TRANSFER_KEEP, f"bütün çapraz yönlerde korunma oranı en az {keep}"),
        (common.TRANSFER_LOSS, f"bütün çapraz yönlerde korunma oranı {loss} altında"),
        (common.TRANSFER_MIXED, "korunma yöne göre değişiyor"),
        (common.TRANSFER_UNKNOWN, "set içi skoru olmadığı için oran hesaplanamadı"),
    )
    for status, text in groups:
        items = [t for t in transfer if t["status"] == status]
        if items:
            detail = "; ".join(f"**{t['class']}** ({ratios(t)})" if ratios(t) else f"**{t['class']}**"
                               for t in items)
            lines.append(f"- *{status.capitalize()}* ({text}): {detail}.")
    return "**Yorum (sayılardan hesaplandı).**\n\n" + "\n".join(lines)


def render_class_f1(results: dict, model: str) -> None:
    st.markdown("#### Sınıf bazında F1: hangi sınıflar başka ağa taşınıyor?")
    rows = common.available_rows(results, model)
    series = [(row["label"], [row["record"]["scores"]["per_class_f1"][c] for c in CLASSES]) for row in rows]
    fig = charts.score_bars_figure(CLASSES, series, charts.AXIS_CLASS,
                                   title=f"Sınıf bazında F1 · {model_name(model)}")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(common.class_f1_table(results, model), hide_index=True)

    basis = []
    for pair in common.cross_pairs(results, model):
        arrow = common.arrow_label(pair["row"]["train"], pair["row"]["test"])
        if pair["ref"] is None:
            basis.append(f"{arrow}: karşılaştırılacak set içi sonuç yok")
        else:
            basis.append(f"{arrow} çapraz sonucu {pair['ref']['label']} ile "
                         f"({common.BASIS_LABELS[pair['basis']]})")
    st.caption(
        "Korunma = çapraz F1 / set içi F1. "
        + ("Karşılaştırmalar: " + "; ".join(basis) + ". " if basis else "")
        + "Test setleri farklıysa sınıfların payı da farklıdır; F1 sınıfın payına bağlı olduğu için oran "
          "%100'ü geçebilir (aşağıda *Test setlerinin sınıf dağılımı*)."
    )
    comment = transfer_comment(results, model)
    if comment:
        st.markdown(comment)


def pair_sentence(pair: dict) -> str:
    """Bir çapraz yönün set içiyle ikili F1 / makro F1 karşılaştırması (sayılar JSON'dan)."""
    row, ref = pair["row"], pair["ref"]
    cross, within = row["record"]["scores"], ref["record"]["scores"]
    c_parts = common.attack_breakdown(cross["confusion"])
    w_parts = common.attack_breakdown(within["confusion"])
    binary_drop = within["binary_f1"] - cross["binary_f1"]
    macro_drop = within["macro_f1"] - cross["macro_f1"]

    def change(key: str) -> str:
        return (f"{common.fmt_score(within[key])} → {common.fmt_score(cross[key])} "
                f"({common.fmt_delta(cross[key] - within[key])})")

    def share(parts: dict, key: str) -> str:
        return "—" if parts[key] is None else common.fmt_pct(parts[key])

    if binary_drop < macro_drop:
        verdict = "Saldırı/normal ayrımı, sınıf ayrımından daha az bozuluyor."
    else:
        verdict = "Saldırı/normal ayrımı da en az sınıf ayrımı kadar bozuluyor."
    return (
        f"- **{common.arrow_label(row['train'], row['test'])}** ({ref['label']} ile; "
        f"{common.BASIS_LABELS[pair['basis']]}): ikili F1 {change('binary_f1')}, makro F1 {change('macro_f1')}. "
        f"Yakalanan saldırı payı {share(c_parts, 'detected')} (set içinde {share(w_parts, 'detected')}), "
        f"doğru türe atanan saldırı payı {share(c_parts, 'correct_type')} (set içinde "
        f"{share(w_parts, 'correct_type')}), yanlış alarm payı {share(c_parts, 'false_alarm')} (set içinde "
        f"{share(w_parts, 'false_alarm')}). {verdict}"
    )


def render_binary_macro(results: dict, model: str) -> None:
    st.markdown("#### Saldırı/normal ayrımı mı, sınıf ayrımı mı bozuluyor?")
    rows = common.available_rows(results, model)
    labels = [row["label"] for row in rows]
    series = [("Makro F1 (5 sınıf)", [row["record"]["scores"]["macro_f1"] for row in rows]),
              ("İkili F1 (saldırı / normal)", [row["record"]["scores"]["binary_f1"] for row in rows])]
    fig = charts.score_bars_figure(labels, series, "Yön", title=f"Makro F1 ve ikili F1 · {model_name(model)}")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(common.binary_macro_table(results, model), hide_index=True)
    st.caption("Yakalanan saldırı: saldırı satırlarından herhangi bir saldırı sınıfı olarak tahmin edilenlerin "
               "payı (türü yanlış olsa da). Doğru tür: tam doğru saldırı sınıfı tahmin edilenlerin payı. "
               "Yanlış alarm: benign satırlardan saldırı olarak tahmin edilenlerin payı. Hepsi karışıklık "
               "matrisinden hesaplanır.")

    lines = []
    within = [r for r in rows if r["scenario"] == common.SCENARIO_WITHIN]
    for row in within:
        s = row["record"]["scores"]
        if s["binary_f1"] > s["macro_f1"]:
            lines.append(f"- **{row['label']}**: set içinde bile ikili F1 ({common.fmt_score(s['binary_f1'])}) "
                         f"makro F1'den ({common.fmt_score(s['macro_f1'])}) yüksek: saldırıyı normalden ayırmak, "
                         f"saldırının türünü bulmaktan kolay.")
    lines += [pair_sentence(p) for p in common.cross_pairs(results, model) if p["ref"] is not None]
    if lines:
        st.markdown("**Yorum (sayılardan hesaplandı).**\n\n" + "\n".join(lines))


def default_index(ids_by_key: dict, key: tuple, fallback: int) -> int:
    ids = list(ids_by_key.values())
    target = ids_by_key.get(key)
    return ids.index(target) if target in ids else min(fallback, len(ids) - 1)


def render_confusions(results: dict) -> None:
    st.markdown("#### Karışıklık matrisleri")
    rows = common.available_rows(results)
    if not rows:
        st.warning("Gösterilecek sonuç kaydı yok.", icon=":material/warning:")
        return
    by_id = {row["record"]["id"]: row for row in rows}
    ids_by_key = {(r["scenario"], r["train"], r["test"], r["model"]): r["record"]["id"] for r in rows}
    st.caption("Satır = gerçek sınıf, sütun = tahmin. Satır oranında köşegen, o sınıfın doğru tahmin payıdır "
               "(duyarlılık). Öntanımlı olarak aynı test seti (CICIoT2023) üzerinde set içi ve "
               f"{common.arrow_label('CICIoT2025', 'CICIoT2023')} çapraz sonuç yan yana: aradaki fark yalnızca "
               "eğitim verisinden gelir.")
    scale = st.radio("Gösterim", [SCALE_RATIO, SCALE_COUNT], horizontal=True, key=CM_SCALE_KEY)
    sides = ((CM_LEFT_KEY, "Sol matris", CM_DEFAULTS[0], 0), (CM_RIGHT_KEY, "Sağ matris", CM_DEFAULTS[1], 1))
    for col, (key, label, default, fallback) in zip(st.columns(2), sides):
        with col:
            index = default_index(ids_by_key, (*default, common.HEADLINE_MODEL), fallback)
            record_id = st.selectbox(label, list(by_id), index=index, key=key,
                                     format_func=lambda rid: common.row_option_label(by_id[rid]))
            row = by_id[record_id]
            record = row["record"]
            fig = charts.confusion_figure(record["scores"]["confusion"], results["classes"],
                                          title=common.row_option_label(row), normalize=(scale == SCALE_RATIO))
            fig.update_layout(height=CM_HEIGHT)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Kayıt `{record['id']}` · {common.fmt_int(record['scores']['n_test'])} test satırı · "
                       f"{record['source']}")
            st.dataframe(common.confusion_summary(record["scores"]["confusion"]), hide_index=True)


def sample_note(results: dict, dist: dict) -> str | None:
    """Test setinin benign örneklemi hakkında not (JSON'dan): 2023 örneklemli, 2025 örneklemsiz."""
    counts = dist["counts"]
    same = common.same_distribution(results, dist["dataset"], counts)
    for mid in same["models"]:
        data = results["models"][mid].get("training_data", {})
        if not data.get("benign_sample_applied", True) and data.get("benign_sample"):
            return (f"benign satır sayısı ({common.fmt_int(counts[common.NORMAL_CLASS])}) örneklem sınırından "
                    f"({common.fmt_int(data['benign_sample'])}) az olduğu için benign örneklemi uygulanmadı; "
                    f"bütün satırlar test edildi")
    if same["runs"]:
        runs = ", ".join(f"`{r}`" for r in same["runs"])
        return (f"benign sınıfı örneklemli: {common.fmt_int(counts[common.NORMAL_CLASS])} satır "
                f"({runs} koşuları)")
    return None


def render_test_distributions(results: dict) -> None:
    st.markdown("#### Test setlerinin sınıf dağılımı ve metriğe etkisi")
    try:
        dists = common.cross_test_distributions(results)
    except common.AppDataError as exc:
        common.show_error(exc)
        return
    if not dists:
        st.warning("Test setlerinin sınıf dağılımı sonuç dosyasında yok.", icon=":material/warning:")
        return
    titles = {d["dataset"]: f"{common.dataset_label(d['dataset'])} test seti" for d in dists}
    fig = charts.class_distribution_figure([(titles[d["dataset"]], d["counts"]) for d in dists], CLASSES)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(common.cross_distribution_table(dists), hide_index=True)

    lines = []
    for d in dists:
        arrows = sorted({common.arrow_label(r["train"], r["test"]) for r in common.comparison_rows(results)
                         if r["record"] is not None and r["record"]["id"] in d["records"]})
        info = common.imbalance(d["counts"])
        note = sample_note(results, d)
        lines.append(
            f"- **{titles[d['dataset']]}** ({', '.join(arrows)}): {common.fmt_int(d['total'])} satır, saldırı payı "
            f"{common.fmt_pct(d['attack_share'])}; en büyük sınıf {info['largest']} "
            f"({common.fmt_pct(info['largest_share'])}), en küçük {info['smallest']} "
            f"({common.fmt_pct(info['smallest_share'])})" + (f"; {note}." if note else ".")
        )
    st.markdown("\n".join(lines))
    if len(dists) > 1:
        low = min(dists, key=lambda d: d["attack_share"])
        st.markdown(
            "**Metriğe etkisi.** "
            f"İkili F1'de saldırı pozitif sınıftır; saldırı payı en düşük olan "
            f"{common.dataset_label(low['dataset'])} test setinde (saldırı payı {common.fmt_pct(low['attack_share'])}) "
            "aynı yanlış alarm oranı daha "
            "çok yanlış pozitif ve daha düşük kesinlik (precision) demektir. Doğruluk büyük sınıflara bağlıdır; "
            "makro F1 ise her sınıfa eşit ağırlık verir, en küçük sınıf da sonucu benign kadar etkiler. Sınıf "
            "payları farklı olduğu için farklı test setlerindeki skorlar (ör. 2023 set içi ile "
            f"{common.arrow_label('CICIoT2023', 'CICIoT2025')}) birebir değil, bu farkla birlikte okunmalıdır."
        )


def render_notes(results: dict) -> None:
    st.markdown("#### Notlar")
    notes = results["notes"]
    lines = [f"- {notes[key]}" for key in NOTE_KEYS if notes.get(key)]
    if lines:
        with st.container(border=True):
            st.markdown("\n".join(lines))


st.title("Çapraz karşılaştırma")

try:
    results = common.get_results()
except common.AppDataError:
    results = None   # hata mesajı main.py'de bir kez gösterilir

render_intro(results)

if results is None:
    st.warning(RESULTS_HELP, icon=":material/warning:")
else:
    render_summary(results)
    models = list(common.MODEL_LABELS)
    model = st.radio("Ayrıntılı karşılaştırmada algoritma", models, horizontal=True, key=MODEL_KEY,
                     index=models.index(common.HEADLINE_MODEL), format_func=model_name)
    render_class_f1(results, model)
    render_binary_macro(results, model)
    render_confusions(results)
    render_test_distributions(results)
    render_notes(results)
