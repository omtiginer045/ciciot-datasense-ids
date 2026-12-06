"""Hakkında sayfası: proje künyesi, yöntem özeti, veri kaynakları ve atıf, yazılım sürümleri, sınırlar
ve yapay zekâ kullanım beyanı.

Hedef kullanıcı danışman ve jüri. Sayılar elle yazılmaz: öznitelik sayısı, blok boyu, kat sayısı ve
hiperparametreler koddan (`ciciot_ids`), demo modelleri ve eğitim sürümleri model kartından, sabit
sürümler `requirements.txt`'ten, benign örneklemi ve notlar sonuç JSON'undan okunur. Künye, atıflar
ve beyan metni `common.py`'dedir (tek yerde).
"""
import streamlit as st

import common
from ciciot_ids.data import BLOCK_SIZE
from ciciot_ids.evaluate import N_SPLITS, SPLIT_SEED
from ciciot_ids.features import CLASSES, FEATURE_PREFIX, FEATURES, LEAK_COLUMNS

RESULTS_HELP = ("Sonuç dosyasına bağlı notlar gösterilemiyor: sonuç dosyası okunamadı (ayrıntı sayfanın "
                "üstündeki hata mesajında). Sayfanın geri kalanı koddan ve model kartından okunur.")
ABOUT_FILE = "about.py"


def render_identity() -> None:
    st.markdown("#### Proje künyesi")
    with st.container(border=True):
        st.markdown(
            f"**{common.PROJECT_TITLE}**\n\n"
            f"- **Tür:** {common.PROJECT_KIND}\n"
            f"- **Öğrenci:** {common.STUDENT}\n"
            f"- **Danışman:** {common.ADVISOR}\n"
            f"- **Bölüm:** {common.UNIVERSITY}, {common.FACULTY}, {common.DEPARTMENT}\n"
            f"- **Araştırma sorusu:** Bir IoT ağında eğitilen saldırı tespit modeli, hiç görmediği başka bir "
            f"ağda çalışır mı?\n"
            f"- **Raporlar (repoda):** " + ", ".join(f"`{f}`" for f in common.REPORT_FILES)
        )


def benign_sample_text(results: dict | None) -> str:
    """Benign örneklemi cümlesi (sayılar JSON'dan); JSON yoksa boş."""
    if results is None:
        return ""
    within_run = common.HEADLINE_RUNS[common.SCENARIO_WITHIN]
    cross_run = common.HEADLINE_RUNS[common.SCENARIO_CROSS]
    runs = results["runs"]
    if within_run not in runs:
        return ""
    benign = runs[within_run]["class_distribution_2023"]["benign"]
    used = [f"`{r}`" for r in (within_run, cross_run) if r in runs]
    text = (f" Set içi ve çapraz deneylerde CICIoT2023'ün benign sınıfı {common.fmt_int(benign)} satıra "
            f"örneklendi ({' ve '.join(used)} koşuları); bütün satırlarla yapılmış set içi koşu da arayüzde "
            f"var (Veri seti sayfası).")
    not_applied = [mid for mid, m in results["models"].items()
                   if m.get("dataset") == "CICIoT2025"
                   and m.get("training_data", {}).get("benign_sample_applied") is False]
    if not_applied:
        text += (f" {common.dataset_label('CICIoT2025')} setinde benign satırları bu sınırdan az olduğu için "
                 f"örneklem uygulanmadı.")
    return text


def render_method(results: dict | None) -> None:
    st.markdown("#### Yöntem özeti")

    st.markdown("##### 1. Veri: pcap → CSV")
    st.markdown(
        f"{common.dataset_label('CICIoT2023')} setinin ham trafik kayıtları (pcap), bu projede yazılan "
        f"dönüştürücüyle (`extractor/datasense_extractor.py`; yalnızca Python standart kütüphanesi ve "
        f"Wireshark/tshark) CSV'ye dönüştürüldü. Yöntem {common.dataset_label('CICIoT2025')} setininkidir: "
        f"**her satır bir cihazın (MAC adresi) 1 saniyelik trafik penceresidir**; `src` öznitelikleri cihazın "
        f"gönderdiği, `dst` öznitelikleri aldığı paketlerden hesaplanır. DataSense makalesi hesaplama kodunu "
        f"yayımlamadığı için tanımlar resmî CSV'ler ile ham pcap'ler karşılaştırılarak çıkarıldı ve kolon kolon "
        f"doğrulandı.\n\n"
        f"Saldırı dosyalarında yalnızca saldırgandan paket alan kurban pencereleri saldırı olarak etiketlendi "
        f"(`--attack-windows-only`); saldırganın kendi trafiği atıldı. İki setin etiketleri "
        f"{len(CLASSES)} ortak sınıfa eşlendi: {', '.join(CLASSES)}. Kullanım: `extractor/KULLANIM.md`."
    )

    st.markdown("##### 2. Modele giren ve girmeyen kolonlar")
    excluded = "\n".join(f"- **{g.title}**: {g.columns}" for g in common.excluded_column_groups())
    leak = ", ".join(f"`{c}`" for c in sorted(LEAK_COLUMNS))
    st.markdown(
        f"Model yalnızca `{FEATURE_PREFIX}` ile başlayan **{len(FEATURES)} sayısal özniteliği** görür; liste "
        f"tek yerde tanımlıdır (`src/ciciot_ids/features.py`). Modele girmeyen kolonlar:\n\n{excluded}\n\n"
        f"{leak} kolonu saldırı satırlarının hepsinde 0'dan büyüktür: modele girseydi etiketi doğrudan söylerdi "
        f"(sızıntı). Yüklenen bir CSV'de bu kolonlar varsa tahminden önce atılır. Paket içermeyen (boş) "
        f"pencereler (`{common.EMPTY_WINDOW_COLUMN}` = 0) eğitimden ve testten çıkarılır."
    )
    st.caption(f"Her kolon grubunun gerekçesi ve {len(FEATURES)} özniteliğin tek tek açıklaması Veri seti "
               f"sayfasında.")

    st.markdown("##### 3. Değerlendirme")
    st.markdown(
        f"Satırlar dosya (`label_full`) ve zamana (`timestamp_start`) göre sıralanır; her dosyada ardışık "
        f"**{BLOCK_SIZE} pencere bir grup** olur. Gruplar `StratifiedGroupKFold` ile **{N_SPLITS} kata** "
        f"ayrılır (`shuffle=True`, `random_state={SPLIT_SEED}`): bir grup yalnızca bir katta bulunur, zamanca "
        f"komşu ve birbirine çok benzeyen pencereler hem eğitimde hem testte olamaz. Rastgele satır bölmesi "
        f"kullanılmaz; kullanılsaydı komşu saniyeler iki tarafa düşer, skor gerçekte olduğundan yüksek "
        f"çıkabilirdi.{benign_sample_text(results)}\n\n"
        f"Ana metrik **{len(CLASSES)} sınıflı makro F1**'dir (her sınıfa eşit ağırlık; az örnekli saldırı "
        f"sınıfları da sonucu etkiler). Yanında saldırı/normal **ikili F1** (benign normal, diğer sınıflar "
        f"saldırı), sınıf bazında F1 ve karışıklık matrisi verilir."
    )

    st.markdown("##### 4. Algoritmalar ve hiperparametreler")
    st.markdown("İki algoritma kullanıldı; ikisi de sınıf ağırlıklıdır (az örnekli sınıflar eğitimde daha çok "
                "ağırlık alır). Tablodaki değerler koddan okunur (`src/ciciot_ids/evaluate.py`, `make_models`).")
    st.table(common.hyperparameter_table())
    st.caption("Ayarlanan: scikit-learn'ün öntanımlı değerinden farklı verilenler. Öntanımlı değerindekiler: "
               "değiştirilmeyen temel hiperparametreler. Demo modellerinin kartındaki değerler bunlarla aynıdır.")

    st.markdown("##### 5. Arayüzdeki demo modelleri")
    st.markdown(
        f"Arayüzde gösterilen bir model, test edildiği satırlarla eğitilmiş olamaz. Bu yüzden demo modellerinde "
        f"aynı bölmenin {N_SPLITS} katından biri ayrıldı, model kalan katlarla eğitildi. Repodaki örnek CSV "
        f"(`data/{common.DEFAULT_SAMPLE}`) 2023 modellerinin ayrılan katından üretildi; Model testi sayfası "
        f"örneğin gerçekten ayrılan kattan geldiğini model kartıyla denetler."
    )
    try:
        cards = common.read_model_cards(common.MODELS_DIR)
    except common.AppDataError as exc:
        common.show_error(exc)
    else:
        st.dataframe(common.demo_model_table(cards), hide_index=True)
        sample = cards["samples"].get(common.DEFAULT_SAMPLE)
        if sample:
            st.caption(f"Örnek CSV: {common.fmt_int(sample['rows'])} satır, sınıf başına en çok "
                       f"{common.fmt_int(sample['per_class_cap'])} satır (`models/model_card.json`)."
                       if "per_class_cap" in sample else
                       f"Örnek CSV: {common.fmt_int(sample['rows'])} satır (`models/model_card.json`).")

    st.markdown("##### 6. Çapraz test")
    st.markdown(
        f"Çapraz testte model bir setin **tamamıyla** eğitilir, öteki setin **tamamında** test edilir "
        f"({common.arrow_label('CICIoT2023', 'CICIoT2025')} ve {common.arrow_label('CICIoT2025', 'CICIoT2023')}). "
        f"Bu sonuçlar demo modelleriyle değil, deney programının (`experiments/test_2023.py --capraz`) "
        f"eğittiği modellerle üretildi (`{common.HEADLINE_RUNS[common.SCENARIO_CROSS]}` koşusu)."
    )


def render_sources() -> None:
    st.markdown("#### Veri kaynakları ve atıf")
    st.markdown(f"İki veri seti de **{common.DATASET_PUBLISHER}** tarafından yayımlanmıştır. Resmî sayfalar "
                f"veri setini kullananlardan aşağıdaki makalelere atıf yapmalarını ister.")
    for col, src in zip(st.columns(len(common.DATASET_SOURCES)), common.DATASET_SOURCES):
        with col, st.container(border=True):
            st.markdown(
                f"##### {common.dataset_label(src.dataset)}\n\n"
                f"- **Resmî sayfa (indirme):** <{src.page_url}>\n"
                f"- **Bu projedeki rolü:** {src.role}\n\n"
                f"**Atıf:** {src.citation} <{common.doi_url(src.doi)}>"
            )
    st.markdown(
        f"**Kullanım koşulları ve repo içeriği.** Veri setleri CIC'in resmî sayfalarından indirilir; pcap'ler ve "
        f"tam CSV'ler bu repoda yeniden dağıtılmaz. Repoda yalnızca küçük bir {common.dataset_label('CICIoT2023')} "
        f"örnek CSV'si (`data/{common.DEFAULT_SAMPLE}`) ve eğitilmiş modeller bulunur; "
        f"{common.dataset_label('CICIoT2025')} verisinden örnek CSV konmaz."
    )
    st.markdown("**Yazılım atıfları**\n\n" + "\n".join(f"- {ref}" for ref in common.SOFTWARE_REFERENCES))


def render_versions() -> None:
    st.markdown("#### Yazılım ve sürümler")
    try:
        pins = common.read_requirements()
        cards = common.read_model_cards(common.MODELS_DIR)
    except common.AppDataError as exc:
        common.show_error(exc)
        return
    table = common.software_table(pins, common.card_versions(cards), common.read_python_requirement())
    st.dataframe(table, hide_index=True)
    st.caption("İstenen: `requirements.txt`'teki sabit sürüm (Python için `pyproject.toml`). Model eğitiminde: "
               "modellerin kaydedildiği ortam (`models/model_card.json`). Bu ortamda: arayüzün şu an çalıştığı "
               "ortam. scikit-learn sürümü model kartındakiyle aynı olmalıdır; farklıysa modeller açılmaz. "
               "Dönüştürücü ek Python paketi istemez, Wireshark/tshark ister.")


def render_limits(results: dict | None) -> None:
    st.markdown("#### Sınırlar")
    items = [
        f"Karşılaştırma yalnızca iki setin **{len(CLASSES)} ortak sınıfında** ({', '.join(CLASSES)}) yapıldı. "
        f"{common.dataset_label('CICIoT2023')} setinin DoS, DDoS ve Mirai dosyaları boyutları nedeniyle "
        f"dönüştürülmedi.",
        f"Bölme ve modeller tek bir rastgele tohumla (`random_state={SPLIT_SEED}`) çalıştırıldı; az örnekli "
        f"sınıflarda skorlar başka bir tohumla değişebilir.",
        "Model testi sayfasındaki ayrılan kat skoru tek bir katın skorudur; "
        f"{N_SPLITS} katlı set içi sonuçla yan yana konabilir ama birebir aynı olması beklenmez.",
    ]
    if results is not None:
        for item in results["missing"]:
            items.append(f"{common.direction_label(item['scenario'], item['train'], item['test'])}: "
                         f"**{common.NO_RESULT}**. {item['note']}")
        for key in ("cross_models", "cross_report_difference"):
            note = results["notes"].get(key)
            if note:
                items.append(note)
    st.markdown("\n".join(f"- {item}" for item in items))
    if results is None:
        st.warning(RESULTS_HELP, icon=":material/warning:")


def render_ai_statement() -> None:
    st.markdown("#### Yapay zekâ kullanımı")
    with st.container(border=True):
        st.markdown(common.AI_STATEMENT)


def render_links() -> None:
    st.markdown("#### Sayfalar")
    others = [spec for spec in common.PAGES if spec.file != ABOUT_FILE]
    for col, spec in zip(st.columns(len(others)), others):
        with col:
            st.page_link(common.page_path(spec), label=spec.title, icon=spec.icon)
            st.caption(spec.summary)


st.title("Hakkında")
st.caption(common.PROJECT_SUBTITLE)

try:
    results = common.get_results()
except common.AppDataError:
    results = None   # hata mesajı main.py'de bir kez gösterilir

render_identity()
render_method(results)
render_sources()
render_versions()
render_limits(results)
render_ai_statement()
render_links()
