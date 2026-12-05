"""Veri seti sayfası: iki veri setinin tanıtımı, sınıf dağılımı, öznitelikler ve örnek CSV.

Sayfa iki veri setini BİRLİKTE gösterir; kenar çubuğundaki veri seti/model seçimi bu sayfayı
değiştirmez (o seçim model kullanan sayfalar içindir). Gerekçe: bu sayfa "veri setleri neye
benziyor, aralarında ne fark var?" sorusunu cevaplar; fark ancak yan yana görülür.

Sınıf sayıları sonuç JSON'undan (`common.get_results`) okunur; hangi kayıtların gösterildiği
`common.DATASET_DISTRIBUTIONS`'ta açıkça seçilir. Öznitelik ve kolon listeleri
`ciciot_ids.features` sabitlerinden gelir; burada elle liste yazılmaz.
"""
import pandas as pd
import streamlit as st

import charts
import common
from ciciot_ids.data import BLOCK_SIZE
from ciciot_ids.features import CLASSES, FEATURES, LEAK_COLUMNS, TARGET_COLUMN

RESULTS_HELP = ("Sınıf dağılımı gösterilemiyor: sonuç dosyası okunamadı (ayrıntı sayfanın üstündeki hata "
                "mesajında). Öznitelikler ve örnek CSV aşağıda yine gösterilir.")
SCALE_SHARE, SCALE_COUNT = "Setteki payı (%)", "Satır sayısı (log ölçek)"
MINORITY_THRESHOLD = 0.05      # bütün dağılımlarda payı bunun altında kalan sınıflar "az örnekli" sayılır
PREVIEW_PER_CLASS = 4          # örnek CSV önizlemesinde her sınıftan gösterilen satır
VIEW_ALL, VIEW_MODEL, VIEW_OTHER = "Bütün kolonlar", "Yalnız modele giren öznitelikler", "Yalnız modele girmeyen kolonlar"


def render_intro() -> None:
    st.markdown(
        "İki veri seti de Kanada Siber Güvenlik Enstitüsü (CIC, University of New Brunswick) tarafından "
        "yayımlandı ve aynı biçime getirildi: **her satır, bir cihazın (MAC adresi) 1 saniyelik trafik "
        "penceresidir.** `src` öznitelikleri cihazın gönderdiği, `dst` öznitelikleri aldığı paketlerden "
        "hesaplanır. Paket olmayan (boş) pencereler eğitime ve teste alınmaz."
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"##### {common.dataset_label('CICIoT2023')}")
        st.markdown(
            "- IoT cihazlarından oluşan bir test ağında kaydedilmiş ham trafik (pcap).\n"
            "- Bu projede pcap'ler, 2025 setinin öznitelik yöntemiyle CSV'ye **yeniden dönüştürüldü** "
            "(`extractor/datasense_extractor.py`).\n"
            "- Boyutları nedeniyle DoS, DDoS ve Mirai dosyaları kapsam dışında bırakıldı."
        )
    with col_b:
        st.markdown(f"##### {common.dataset_label('CICIoT2025')}")
        st.markdown(
            "- Endüstriyel sensörler, IoT ve ağ cihazlarından oluşan bir ağ.\n"
            "- Cihaz bazlı, 1 saniyelik pencerelerden oluşan **resmî CSV'ler** olduğu gibi kullanıldı.\n"
            "- Yalnızca iki setin ortak sınıflarına ait satırlar karşılaştırmaya girer."
        )
    st.markdown(f"##### {len(CLASSES)} ortak sınıf")
    st.dataframe(pd.DataFrame({"Sınıf": list(CLASSES),
                               "Açıklama": [common.CLASS_DESCRIPTIONS[c] for c in CLASSES]}),
                 hide_index=True)


def render_label_fix() -> None:
    """Etiket düzeltmesi: yalnızca yöntem anlatılır. Sayısal etkisi yalnızca teknik raporda olduğu için
    burada sayı yazılmaz (sonuç dosyalarında karşılığı yok)."""
    leak = ", ".join(f"`{c}`" for c in sorted(LEAK_COLUMNS))
    with st.expander("CICIoT2023'te etiket düzeltmesi", icon=":material/rule:"):
        st.markdown(
            "CICIoT2023'te her saldırı ayrı bir pcap dosyasındadır. Daha önceki bir dönüşümde bir saldırı "
            "dosyasındaki **bütün cihazların bütün pencereleri** saldırı sayılmıştı: saldırıdan etkilenmeyen "
            "cihazlar ve saldırı başlamadan önceki saniyeler de \"saldırı\" etiketi alıyordu (ağır etiket "
            "gürültüsü).\n\n"
            f"Bu projede pencere başına saldırgandan gelen paket sayısı ({leak}) hesaplandı ve yalnızca "
            "**saldırgandan gerçekten paket alan kurban pencereleri** saldırı olarak etiketlendi "
            "(dönüştürücüde `--attack-windows-only`). Benign dosyasındaki bütün pencereler benign kaldı. "
            "Bu kolon etiketi doğrudan söylediği için modele **hiçbir zaman** girmez.\n\n"
            "Düzeltmenin satır sayılarına ve skorlara etkisi teknik raporda (Bölüm 3.3 ve 3.5) verilmiştir; "
            "o sayıların arayüzün sonuç dosyalarında karşılığı olmadığı için burada gösterilmez."
        )


def minority_classes(dists: list[dict], threshold: float = MINORITY_THRESHOLD) -> list[str]:
    """Gösterilen bütün dağılımlarda payı eşiğin altında kalan sınıflar (CLASSES sırasıyla)."""
    shown = [d for d in dists if d["counts"] is not None]
    if not shown:
        return []
    return [c for c in CLASSES if all(d["counts"][c] / d["total"] < threshold for d in shown)]


def imbalance_text(dist: dict) -> str:
    info = common.imbalance(dist["counts"])
    ratio = f"; aralarında yaklaşık {common.fmt_int(round(info['ratio']))} kat fark" if info["ratio"] else ""
    return (f"**{dist['spec'].title}**: en az örnekli sınıf **{info['smallest']}** "
            f"({common.fmt_int(info['smallest_count'])} satır, {common.fmt_pct(info['smallest_share'])}), "
            f"en çok örnekli **{info['largest']}** ({common.fmt_pct(info['largest_share'])}){ratio}.")


def dist_caption(results: dict, dist: dict, all_dists: list[dict]) -> str:
    """Bir dağılımın kaynağı ve notları (hepsi JSON'dan)."""
    spec = dist["spec"]
    parts = [f"**{spec.title}** · kaynak: {dist['source']}."]
    if spec.key == "2023_sampled":
        full = next((d for d in all_dists if d["spec"].key == "2023_all" and d["counts"]), None)
        benign = common.fmt_int(dist["counts"]["benign"])
        if full and all(full["counts"][c] == dist["counts"][c] for c in CLASSES if c != "benign"):
            parts.append(f"Diğer sınıflar tam; yalnızca benign sınıfı {benign} satıra rastgele örneklendi.")
        else:
            parts.append(f"Benign sınıfı {benign} satır.")
    if dist["note"] and spec.kind == common.DIST_FROM_MODEL:
        parts.append(dist["note"])
    used = usage_text(common.same_distribution(results, spec.dataset, dist["counts"]))
    if used:
        parts.append(f"Bu veriyi kullananlar: {used}.")
    return " ".join(parts)


def usage_text(same: dict) -> str:
    """`common.same_distribution` sonucunu cümleye çevirir (koşular, modeller, çapraz test yönleri)."""
    parts = []
    if same["runs"]:
        parts.append("koşular " + ", ".join(f"`{r}`" for r in same["runs"]))
    if same["models"]:
        parts.append("modeller " + ", ".join(f"`{m}`" for m in same["models"]) + " (eğitim + ayrılan kat)")
    if same["cross"]:
        arrows = sorted({common.arrow_label(r["train"], r["test"]) for r in same["cross"]})
        parts.append(f"çapraz testin test seti ({', '.join(arrows)})")
    return "; ".join(parts)


def render_distribution(results: dict) -> list[dict]:
    dists = common.class_distributions(results)
    shown = [d for d in dists if d["counts"] is not None]
    scale = st.radio("Ölçek", [SCALE_SHARE, SCALE_COUNT], horizontal=True, key="dataset_dist_scale",
                     help="Setlerin büyüklüğü çok farklı olduğu için karşılaştırma paylarla yapılır; "
                          "satır sayıları logaritmik eksende gösterilir.")
    if shown:
        fig = charts.class_distribution_figure([(d["spec"].title, d["counts"]) for d in shown], CLASSES,
                                               share=(scale == SCALE_SHARE))
        st.plotly_chart(fig, width="stretch")
    st.dataframe(common.distribution_table(dists), hide_index=True)
    for dist in dists:
        if dist["counts"] is None:
            st.caption(f"**{dist['spec'].title}**: {common.NO_RESULT} (JSON'da `{dist['spec'].ref}` kaydı yok).")
        else:
            st.caption(dist_caption(results, dist, dists))

    st.markdown("##### Sınıf dengesizliği")
    lines = [f"- {imbalance_text(d)}" for d in shown]
    minority = minority_classes(dists)
    if minority:
        lines.append(f"- Gösterilen bütün dağılımlarda payı {common.fmt_pct(MINORITY_THRESHOLD)}'in altında "
                     f"kalan sınıflar: **{', '.join(minority)}**.")
    st.markdown("\n".join(lines))
    st.markdown(
        "Bu dengesizlik nedeniyle ana metrik **makro F1**'dir: her sınıf eşit ağırlıkta sayılır, az örnekli "
        "sınıflardaki başarısızlık sonucu doğrudan düşürür (doğruluk oranı ise çoğunluk sınıfıyla yüksek "
        "görünebilir). Modeller sınıf ağırlıklı eğitilir. Değerlendirmede her dosyadaki ardışık "
        f"{BLOCK_SIZE} pencere bir grup olur; az örnekli sınıflarda grup sayısı da azdır, bu yüzden bu "
        "sınıfların skorları daha oynaktır."
    )
    return dists


def render_features() -> None:
    table = common.feature_table()
    counts = table["Grup"].value_counts()
    groups = ", ".join(f"{g} ({counts.get(g, 0)})" for g in common.FEATURE_GROUPS)
    st.markdown(
        f"Model yalnızca **{len(FEATURES)} sayısal ağ özniteliğini** görür (`network_` ile başlayan kolonlar; "
        f"liste kolonları ve hatalı bir kolon hariç). Her öznitelik bir cihazın 1 saniyelik penceresinden "
        f"hesaplanır. Gruplar: {groups}. İstatistikler (ortalama, en büyük, en küçük, standart sapma) "
        f"penceredeki paketler üzerinden hesaplanır."
    )
    st.dataframe(table, hide_index=True, height=360)

    st.markdown("##### Modele girmeyen kolonlar")
    # st.table: uzun "Neden" metinleri satır kaydırarak tam görünsün (st.dataframe hücreyi keser)
    st.table(pd.DataFrame([{"Grup": g.title, "Kolonlar": g.columns, "Neden": g.reason}
                           for g in common.COLUMN_GROUPS if not g.in_model]).set_index("Grup"))
    st.caption("Kullanıcının yüklediği CSV'de bu kolonlar varsa tahminden önce atılır; model yalnızca "
               "yukarıdaki öznitelikleri, aynı sırayla alır.")


def sample_caption(results: dict | None) -> str:
    info = (results or {}).get("samples", {}).get(common.DEFAULT_SAMPLE)
    if info is None:
        return (f"`data/{common.DEFAULT_SAMPLE}`: ayrılan kat bilgisi gösterilemiyor "
                f"(sonuç dosyasında `samples` kaydı yok).")
    models = ", ".join(f"`{m}`" for m in info["from_holdout_of"])
    dist = ", ".join(f"{c} {common.fmt_int(n)}" for c, n in common.ordered_counts(
        info["class_distribution"], f"samples.{common.DEFAULT_SAMPLE}").items())
    return (f"`data/{common.DEFAULT_SAMPLE}` · {common.dataset_label(info['dataset'])} · "
            f"{common.fmt_int(info['rows'])} satır. {models} modellerinin **ayrılan katından** "
            f"(kat {info['holdout_fold']}) üretildi: bu modeller bu satırları eğitimde görmedi. "
            f"Sınıf dağılımı: {dist}.")


def render_sample(results: dict | None) -> None:
    st.markdown(
        "Repoda yalnızca CICIoT2023'ten küçük bir örnek CSV vardır (tam CSV'ler boyut ve CIC kullanım "
        f"koşulları nedeniyle repoya konmaz; {common.dataset_label('CICIoT2025')} için örnek CSV yoktur)."
    )
    try:
        df = common.get_sample()
    except common.AppDataError as exc:
        common.show_error(exc)
        return
    st.caption(sample_caption(results))

    groups = common.column_groups(df.columns)
    titles = {g.key: g for g in (*common.COLUMN_GROUPS, common.OTHER_GROUP)}
    summary = pd.DataFrame([{"Grup": titles[k].title, "Kolon sayısı": len(cols),
                             "Modele girer mi": "Evet" if titles[k].in_model else "Hayır"}
                            for k, cols in groups.items() if cols])
    c1, c2, c3 = st.columns(3)
    c1.metric("Satır", common.fmt_int(len(df)))
    c2.metric("Kolon", common.fmt_int(len(df.columns)))
    c3.metric("Modele giren kolon", common.fmt_int(len(groups["feature"])))
    st.dataframe(summary, hide_index=True)

    st.markdown(
        ":orange[**Dikkat:**] Önizlemede etiket (`label…`), kimlik, zaman ve `attacker_packets` kolonları da "
        "görünür. Bunlar yalnızca bilgi içindir; **modele girmez**, tahminden önce atılır."
    )
    view = st.radio("Gösterilecek kolonlar", [VIEW_ALL, VIEW_MODEL, VIEW_OTHER], horizontal=True,
                    key="dataset_sample_view")
    if TARGET_COLUMN in df.columns:
        order = {c: i for i, c in enumerate(CLASSES)}
        preview = (df.groupby(TARGET_COLUMN, sort=False).head(PREVIEW_PER_CLASS)
                   .sort_values(TARGET_COLUMN, key=lambda s: s.map(order), kind="stable"))
    else:
        preview = df.head(PREVIEW_PER_CLASS * len(CLASSES))
    if view == VIEW_MODEL:
        preview = preview[groups["feature"]]
    elif view == VIEW_OTHER:
        preview = preview[[c for c in df.columns if c not in set(groups["feature"])]]
    st.dataframe(preview, hide_index=True)
    st.caption(f"Her sınıftan ilk {PREVIEW_PER_CLASS} satır ({len(preview)} satır, {len(preview.columns)} kolon).")


st.title("Veri seti")
st.caption("Bu sayfa iki veri setini yan yana gösterir; kenar çubuğundaki veri seti ve model seçimi bu "
           "sayfayı değiştirmez (Model testi sayfası içindir).")

try:
    results = common.get_results()
except common.AppDataError:
    results = None   # hata mesajı main.py'de bir kez gösterilir

st.markdown("#### İki veri seti")
render_intro()
render_label_fix()

st.markdown("#### Sınıf dağılımı")
if results is None:
    st.warning(RESULTS_HELP, icon=":material/warning:")
else:
    render_distribution(results)

st.markdown("#### Öznitelikler")
render_features()

st.markdown("#### Örnek CSV")
render_sample(results)
