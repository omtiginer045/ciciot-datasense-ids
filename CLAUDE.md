# CLAUDE.md

## Proje
Balıkesir Üniversitesi Bilgisayar Mühendisliği bitirme projesi (Ömer Coşkun, danışman Ayhan İstanbullu).
Teslim: Ocak 2027 (varsayım). Repo private; bulutta yayın şimdilik yok.

Araştırma sorusu: Bir IoT ağında eğitilen saldırı tespit modeli, hiç görmediği başka bir ağda çalışır mı?
CICIoT2023 pcap'leri, CIC IIoT 2025 (DataSense) öznitelik yöntemiyle (cihaz bazlı, 1 saniyelik pencere)
CSV'ye dönüştürüldü. İki set 5 ortak sınıfta (benign, recon, mitm, web, bruteforce) set içi, çapraz ve
birleşik olarak karşılaştırılıyor. Ayrıntı: `docs/Teknik_Rapor_Omer_Coskun.pdf`, `docs/Proje_Gunlugu_Omer_Coskun.pdf`,
`docs/Arayuz_Adim_Raporu_1.pdf`.

## Klasör yapısı
- `extractor/`  pcap → CSV dönüştürücü (yalnız stdlib + tshark), cihaz listeleri, kolon doğrulama tablosu
- `experiments/`  `exp.py`, `test_2023.py`: rapordaki sonuçları üreten kodlar. **Geçmiş kayıt; değiştirilmez.**
- `src/ciciot_ids/`  ortak kütüphane: öznitelik listesi, veri okuma, gruplama, metrikler, model kaydet/yükle
- `scripts/`  model eğitimi, örnek CSV üretimi (tam veriyle kullanıcı bilgisayarında çalışır), sonuç dışa aktarımı,
  README'nin otomatik bölümleri (`update_readme.py`; bu ikisi tam veri istemez)
- `app/`  Streamlit + Plotly arayüzü (giriş: `app/main.py`); `app/data/sonuclar_arayuz.json` betikle üretilir
- `models/`  eğitilmiş modeller + `model_card.json`
- `data/`  yalnızca küçük 2023 örnek CSV'si (`ornek_ciciot2023_v2.csv`)
- `results/`  kullanıcı bilgisayarında üretilmiş test sonuçları (elle değiştirilmez)
- `tests/`  pytest testleri
- `docs/`  raporlar (PDF); `docs/img/` README ekran görüntüleri

## Kesin kurallar
1. Modele girdi olarak YALNIZCA `network_` ile başlayan 63 sayısal öznitelik verilir.
   - `network_macs_dst_count` hariç (resmî 2025 verisinde hatalı: her zaman `len(macs_src)`).
   - Liste kolonları (`_all`, `_src`, `_dst` ile bitenler: IP/MAC/port/protokol listeleri) hariç.
   - `log_*` kolonları hariç (2023'te hep 0).
2. `attacker_packets` ASLA modele girmez (etiketi doğrudan söyler: saldırı satırlarının tamamında > 0).
   Kimlik (`device_name`, `device_mac`), etiket (`label_full`, `label1`–`label4`) ve zaman
   (`timestamp`, `timestamp_start`, `timestamp_end`) kolonları da girmez.
   Öznitelik listesi tek yerde tanımlanır (`src/ciciot_ids/features.py`); başka yerde elle liste yazılmaz.
   Kullanıcının yüklediği CSV'de bu kolonlar varsa tahminden önce atılır.
3. Değerlendirme zaman bloklu grup bölmeyle yapılır: satırlar `label_full` + `timestamp_start`'a göre sıralanır,
   her dosyada ardışık 300 pencere bir grup olur, `StratifiedGroupKFold` (4 kat, `shuffle=True`, `random_state=0`).
   Rastgele bölme (`train_test_split`, `KFold`, `StratifiedKFold`) KULLANILMAZ.
4. Ana metrik 5 sınıflı makro F1; yanında saldırı/normal ikili F1, sınıf bazında F1 ve karışıklık matrisi.
5. Boş pencereler (`network_packets_all_count == 0`) eğitim ve testten çıkarılır.
6. Arayüzde gösterilen bir model, test edildiği satırlarla eğitilmiş olamaz: demo modeli 4 kattan 3'üyle eğitilir,
   `data/ornek_ciciot2023_v2.csv` ayrılan test katından üretilir.

## Veri ve dosya kuralları
- pcap/pcapng, tam CSV'ler, `.tar.xz`/`.gz` arşivleri repoya EKLENMEZ (GitHub 100 MB sınırı + CIC kullanım koşulları).
  İstisnalar: `data/ornek_ciciot2023_v2.csv`, `extractor/*.csv`, `results/**/*.csv` (`.gitignore`'da tanımlı).
- 2025 (DataSense) verisinden örnek CSV repoya KONMAZ. 2025 ile eğitilmiş model konabilir.
- Model dosyası 100 MB'ı geçemez; hedef < 50 MB. RF 50 MB'ı geçerse ana model HGB olur, RF küçültülür ve
  küçültmenin makro F1'e etkisi raporlanır.
- Sonuç sayıları elle yazılmaz; `results/` veya `models/model_card.json`'dan okunur.
- `results/benign_150k/` ve `results/tum_veri/` mevcut set içi sonuçlardır; karşılaştırma için korunur.

## Kullanıcı bilgisayarı (tam veri burada)
- Windows, PowerShell, Python 3.12.6. Kullanıcıya verilen komutlar PowerShell'e uygun ve tam yollu olmalı
  (`C:\Users\ocosk\...`; `%USERPROFILE%` ve `~` kullanılmaz).
- Repo klonu: `C:\Users\ocosk\Documents\GitHub\ciciot-datasense-ids` (betikler buradan çalıştırılır; önce `git pull`).
- 2023 birleşik CSV (718.297 satır): `C:\Users\ocosk\Downloads\CICIoT2023_v2_Birlesik\CICIoT2023_v2_birlesik.csv`
- 2025 arşivleri: `C:\Users\ocosk\Downloads\DataSense\attack_samples_1sec.csv.tar.xz`,
  `C:\Users\ocosk\Downloads\DataSense\benign_samples_1sec.csv.tar.xz`
- Bulut/CI testleri yalnızca repodaki örnek CSV ile yapılır; tam veriyle çalışan betikler kullanıcıda çalışır.

## Ortam
- Python 3.12. Kod Windows ve Linux'ta çalışmalı; yollar `pathlib` ile, `~` `expanduser` ile açılır.
- Kütüphane sürümleri `requirements.txt`'de sabit; kullanıcının ortamıyla aynı:
  numpy 2.4.5, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, joblib 1.6.0;
  ek olarak streamlit, plotly, pytest.
- Model dosyası scikit-learn sürümüne bağlıdır; eğitim ve arayüz aynı sürümü kullanır (`model_card.json`'a yazılır).
- Dönüştürücü ek Python paketi istemez, tshark (Wireshark) ister.

## Komutlar
- Kurulum: `pip install -r requirements.txt` (proje için ayrı `.venv` önerilir)
- Test: `pytest`
- Arayüz: `streamlit run app/main.py`
- Model eğitimi (kullanıcı bilgisayarı): `python scripts/train_model.py --dataset ... --model rf|hgb --csv ... --benign-sample ...`
- Örnek CSV (kullanıcı bilgisayarı, eğitimden sonra): `python scripts/make_sample.py --csv ...`
- Arayüz sonuç JSON'u (tam veri gerekmez; `results/` veya model kartı değişince): `python scripts/export_results.py`
- README'nin otomatik bölümleri (JSON ya da `common.py` metinleri değişince): `python scripts/update_readme.py`
  (`--check`: yalnızca denetler)

## Kod üslubu
- Arayüz metinleri Türkçe.
- Değişken ve fonksiyon adları İngilizce; yorumlar ve docstring'ler Türkçe.
- README ve arayüzde kanıtsız başarı iddiası yazılmaz; her sayı bir sonuç dosyasına dayanır.
- Yapay zekâ (Claude Code) kullanımı README'de belirtilir.

## Git akışı
- Çalışma kullanıcının yerel klonunda yapılır: `C:\Users\ocosk\Documents\GitHub\ciciot-datasense-ids`.
- Geliştirme dalı: `claude/epic-dijkstra-fveiiw` (`main`'e doğrudan çalışılmaz).
- Commit ve push'u kullanıcı GitHub Desktop ile yapar. Claude, istenmedikçe `git commit` / `git push` yapmaz.
- Her adım ayrı, küçük bir commit'tir. Adım sonunda Claude şunları verir: değişen/eklenen dosyalar,
  pytest sonucu (sayılarla), neyin nasıl doğrulandığı ve önerilen commit başlığı + açıklaması (Türkçe).
  Sonra durur; kullanıcı commit'leyip "devam" deyince sıradaki adıma geçilir.
- Commit önerisinden önce testler geçmeli. Test komutu (proje venv'indeki Python ile):
  `& "C:\Users\ocosk\Documents\GitHub\ciciot-datasense-ids\.venv\Scripts\python.exe" -m pytest`
- Kilometre taşlarında `main`'e PR'ı kullanıcı GitHub Desktop'tan açar (Create Pull Request); PR açıklamasına
  konacak kısa raporu Claude hazırlar: 6. adım (arka uç + model), 13. adım (arayüz), 14. adım (README).
  Kullanıcı inceleyip birleştirir.

## Yol haritası
1. ✅ CLAUDE.md + `.gitignore`
2. ✅ `requirements.txt`, `pyproject.toml`, `src/ciciot_ids/features.py`
3. ✅ `data.py` + `evaluate.py` (`test_2023.py` ile birebir aynı gruplar/skorlar)
4. ✅ `model_io.py`, `scripts/train_model.py`, `scripts/make_sample.py`
5. ✅ (Kullanıcıda) tam veriyle eğitim → `models/` + yeni örnek CSV; 2025 modeli
6. ✅ `scripts/export_results.py` + arayüz sonuç JSON'u (çapraz sonuçlar `results/capraz_150k/`) → **PR**
7. ✅ Arayüz iskeleti · 8. ✅ Ana sayfa · 9. ✅ Veri seti · 10–11. ✅ Model testi · 12. ✅ Çapraz karşılaştırma · 13. ✅ Hakkında → **PR**
14. ✅ README (kurulum, veri indirme sayfaları, atıf, `exp.py` geçmiş kayıt notu, yapay zekâ beyanı) → **PR**
- ✅ Ayrı commit: `extractor/KULLANIM.md` düzeltmeleri (95 kolon, `--attack-windows-only`).

## Durum notları
- Yol haritası 14. adımla bitti (README → PR #3). Sıradaki iş kullanıcıyla seçilecek; adaylar: arayüzdeki
  tablo taşmalarının düzeltilmesi, 2025→2025 4 katlı set içi sonucun üretilmesi (tam veri, kullanıcıda),
  teknik rapordaki çapraz sayıların güncellenmesi, dönem sonu işleri.
- README (14. adım, `README.md`): başlık + özet + araştırma sorusu, künye, ekran görüntüleri (`docs/img/ana_sayfa.png`,
  `docs/img/capraz.png`: 1280×960, açık tema, 128 renge indirilmiş PNG, ≤ 250 KB), sonuçlar, repoda ne var / ne yok,
  kurulum (Windows PowerShell + Linux/macOS; Linux/macOS denenmedi), arayüzü çalıştırma + sayfalar, testler,
  yöntem, sınırlar, veri setleri ve atıf, tam veriyle yeniden üretme (PowerShell değişkenleriyle yer tutucu:
  `$csv2023` vb.; PowerShell'de `<...>` yönlendirme işlecidir, yer tutucu olarak KULLANILMAZ), `experiments/`
  geçmiş kayıt notu, klasör yapısı, raporlar, yapay zekâ beyanı, lisans (kod MIT; veri setleri kapsam dışı).
  README'deki `<!-- ad:basla -->`…`<!-- ad:bitir -->` blokları (`kunye`, `sayfalar`, `sonuc-tablosu`, `kaynaklar`,
  `yz-beyani`) `scripts/update_readme.py` ile `common.py`'den ve sonuç JSON'undan üretilir; elle düzenlenmez.
  Sonuç tablosu `common.cross_summary_table` (Kaynak kolonu hariç; Çapraz sayfasıyla aynı); "kısa yorum"
  `common.generalization_comment` (Ana sayfa da bunu kullanır). Betik `common`'u içe aktarır; Streamlit dışında
  "No runtime found" uyarısı yazılmasın diye `streamlit.logger.set_log_level("error")` (ortam değişkeni işe yaramadı).
  README dosyaya LF ile yazılır. Testler `tests/test_readme.py`: README güncel, bütün göreli bağlantılar repoda,
  künye/atıf/DOI/sayfa/YZ beyanı `common`'la aynı, yöntem sayıları koddan (`len(FEATURES)`, `BLOCK_SIZE`,
  `N_SPLITS`, `SPLIT_SEED`), kod bloklarındaki betik yolları ve `--seçenek`ler betikte tanımlı, kullanıcıya özel
  yol yok, görseller `docs/img/` altında ve ≤ 250 KB. Yeni rapor/görsel README'ye bağlanırsa dosya da commit'lenmeli.
  Yapay zekâ beyanı (`common.AI_STATEMENT`) öğrencinin onayıyla bu hâliyle kesinleşti (artık taslak değil).
- Arayüz yapısı (7. adım): `app/main.py` `st.navigation` + `st.Page` ile 5 sayfa (sayfa adları/sırası/simgeleri
  `common.PAGES`'te (`PageSpec`; 8. adımda main.py'den taşındı), `common.page_path(spec)` → `st.page_link` yolu;
  kodları `app/views/`: `home`, `dataset`, `model_test`, `cross`, `about`; adresler `/dataset` vb.). `pages/`
  klasörü KULLANILMAZ. `app/common.py`: yollar (repo köküne göre), `get_results()` (`st.cache_data`),
  `get_model(model_id)` (`st.cache_resource`, `load_model` sarmalayıcı), `get_sample()`, `AppDataError`
  (Türkçe mesaj) + `show_error`, kenar çubuğu (`render_sidebar`; seçim `selected_dataset()` /
  `selected_model_id()`, öntanımlı `default_models`). Kenar çubuğu modeli AÇMAZ, yalnız `check_model_files`
  ile kartı/sürümü/dosyayı denetler (RF ~28 MB). `app/charts.py`: `confusion_figure` (sınıf sırası `classes`,
  satır = gerçek, `normalize=True` satır oranı). Testler: `tests/test_app.py` (AppTest; yol/ayar değişikliği
  `monkeypatch.setattr(common, "RESULTS_JSON" | "MODELS_DIR", ...)` ile).
- Ana sayfa (8. adım, `app/views/home.py`): araştırma sorusu, proje özeti (öznitelik sayısı, blok boyu, kat sayısı
  koddan/JSON'dan), 4 metrik kartı + iki algoritmalı tablo, kısa yorum, sayfa bağlantıları. Gösterilen kayıtlar
  `common.HEADLINE_*` ile açıkça seçilir: RandomForest; set içi `benign_150k` (çapraz koşuyla aynı benign örneklemi),
  çapraz `capraz_150k`; yönler 2023→2023, 2023→2025, 2025→2023, 2025→2025 (`missing` → "Sonuç yok" + not).
  Tabloda RF ve HGB birlikte. Kısa yorum ("zayıf genelleşiyor") yalnızca iki çapraz yön de set içinin altındaysa
  yazılır. Ana sayfa ayrılan kat (`holdout`) skorlarını GÖSTERMEZ. Yardımcılar `common.py`'de: `find_record`
  (koşu verilmezse ve birden çok kayıt eşleşirse AppDataError), `find_missing`, `headline_rows`, `direction_label`,
  `arrow_label`, `fmt_score` (Türkçe virgül, 3 basamak; None → "Sonuç yok"), `fmt_int` (150.000). Testler:
  `tests/test_home.py`. JSON yoksa ana sayfa tanıtım + uyarı + bağlantıları gösterir (hata main.py'de bir kez).
- Veri seti sayfası (9. adım, `app/views/dataset.py`): iki seti BİRLİKTE gösterir; kenar çubuğu seçimi bu sayfayı
  değiştirmez. Bölümler: iki setin tanıtımı + 5 sınıfın açıklaması (`common.CLASS_DESCRIPTIONS`), etiket
  düzeltmesi (yalnız metin, SAYISIZ: sayılar yalnızca teknik raporda), sınıf dağılımı (Plotly gruplu çubuk;
  ölçek "Setteki payı (%)" / "Satır sayısı (log ölçek)"; tablo satır = dağılım, hücre "sayı (pay)"), sınıf
  dengesizliği (en az/en çok örnekli sınıf ve kat farkı JSON'dan hesaplanır), 63 öznitelik tablosu
  (`common.feature_table`, adlar ayrıştırılarak gruplanır: `describe_feature`, `FEATURE_MEASURES`), modele
  girmeyen kolonlar (`common.COLUMN_GROUPS`, `st.table`; hücreler Markdown, kolon adları ters tırnakla), örnek CSV
  önizlemesi (kolon grubu özeti `column_groups`, her sınıftan 4 satır, görünüm: bütün / yalnız öznitelik / yalnız
  modele girmeyen). Gösterilen dağılımlar `common.DATASET_DISTRIBUTIONS`'ta açıkça seçilir: 2023 `runs.tum_veri`
  (bütün satırlar) ve `runs.benign_150k` (benign örneklemli), 2025 `models.ciciot2025_hgb.training_data`
  (benign örneklemi uygulanmadı). Bir dağılımı hangi koşu/model/çapraz kaydın kullandığı
  `common.same_distribution` ile hesaplanır. Sayı biçimi `fmt_pct` (%23,4; %1 altı iki basamak: %0,23).
  `features.py`'ye `FEATURE_PREFIX`, `LOG_PREFIX` eklendi. JSON yoksa dağılım yerine uyarı, öznitelik ve örnek
  yine görünür; örnek CSV yoksa o bölümde Türkçe `st.error`. Testler: `tests/test_dataset_page.py`.
- Model testi sayfası (10–11. adım, `app/views/model_test.py`): kenar çubuğundaki model `get_model` ile YALNIZ
  bu sayfada açılır. Bölümler: model bilgisi (karttan: algoritma, eğitim seti/satırı, dosya boyutu, bölme, sürüm;
  açılır kutuda eğitim dağılımı + hiperparametreler), test verisi (radyo: repodaki örnek CSV / `st.file_uploader`
  ile kendi CSV'si), girdi denetimi (atılan kolon grupları, boş pencereler atılır), değerlendirme türü,
  sonuçlar (etiket varsa: makro F1, ikili F1, doğruluk; kayıtlı skorlarla karşılaştırma; sınıf F1 tablosu;
  karışıklık matrisi oran/sayı; scikit-learn raporu), tahminler (tahmin dağılımı, önizleme: her sınıftan /
  yalnız yanlışlar / ilk satırlar, bütün tahminleri CSV indirme). Değerlendirme türü (`common.evaluation_context`,
  örneğin kaydı KARTTAN: `common.sample_info`): `holdout` (model `from_holdout_of`'ta ve `holdout_fingerprint`
  aynı; yeşil çerçeveli not), `cross` (model başka setle eğitilmiş, ör. `ciciot2025_hgb` → "Çapraz test
  (2025 → 2023)" `st.warning`; ayrılan kat gibi sunulmaz), `seen` (aynı set ama ayrılan kat farklı: skor
  GÖSTERİLMEZ, `st.error`), `unknown` (yüklenen CSV: kaynağı bilinmiyor uyarısı, skor yine hesaplanır).
  Karşılaştırma (`common.reference_scores`): holdout → kartın `holdout_scores` (katın bütünü) + JSON
  `models[id].holdout.comparable_cv` set içi kaydı; cross → `capraz_150k` aynı yön/algoritma kaydı; açıklama
  `notes.holdout_vs_cv` / `notes.cross_models`. Denetim (`common.complete_class_rows`): ayrılan kattaki satırlarının
  tamamı örnekte olan sınıfların (web, bruteforce) karışıklık matrisi satırı kartla birebir aynı olmalı.
  Yardımcılar `common.py`'de: `read_uploaded_csv`/`get_uploaded_csv`, `prepare_test_input` → `PreparedInput`
  (eksik/sayısal olmayan öznitelikte Türkçe AppDataError), `run_model_test` (`model_io.predict` → yalnız 63
  öznitelik; metrikler `evaluate.score`, etiketi 5 sınıftan biri olan satırlarda), `get_model_test` (önbellekli),
  `score_table`, `class_score_table`, `prediction_table`, `prediction_counts`, `fmt_decimal`. Sayfada `st.info`
  KULLANILMAZ (`test_app.py` dolu sayfada `len(info) == 0` bekler). Testler: `tests/test_model_test_page.py`
  (dosya yükleme AppTest'te `at.file_uploader[0].upload(ad, bayt, "text/csv")`).
- Çapraz karşılaştırma sayfası (12. adım, `app/views/cross.py`): kayıtlar ana sayfayla aynı açık seçim
  (`HEADLINE_DIRECTIONS`, `HEADLINE_RUNS`: set içi `benign_150k`, çapraz `capraz_150k`), iki algoritma. Bölümler:
  yön × algoritma özet tablosu (`common.cross_summary_table`; 2025→2025 "Sonuç yok" + `missing` notu),
  algoritma seçimi (radyo `cross_model`, öntanımlı RF), sınıf bazında F1 (`charts.score_bars_figure` + 
  `common.class_f1_table`; korunma oranı = çapraz F1 / set içi F1, `common.class_transfer`: hepsi ≥ `KEEP_RATIO`
  (0,8) → taşınıyor, hepsi < `LOSS_RATIO` (0,25) → taşınmıyor, arada → yöne bağlı; karşılaştırılan set içi
  `common.reference_row`: önce aynı test seti, yoksa aynı eğitim seti — 2023→2025 için 2025 set içi olmadığından
  2023 set içi, test seti farklı, oran %100'ü geçebilir), makro F1 / ikili F1 (`common.binary_macro_table`,
  `common.attack_breakdown`: yakalanan saldırı, doğru tür, yanlış alarm karışıklık matrisinden), yan yana
  karışıklık matrisleri (seçim kutuları `cross_cm_left`/`cross_cm_right`, öntanımlı 2023 set içi RF ve 2025→2023
  RF: aynı test seti; gösterim `cross_cm_scale`; altında `common.confusion_summary`), test setlerinin sınıf dağılımı
  (`common.cross_test_distributions` kayıtların `support`'undan; aynı test setinin dağılımı farklıysa AppDataError
  → yalnız o bölümde `st.error`; `common.cross_distribution_table` satır = sınıf), notlar (`notes.cross_models`,
  `notes.cross_report_difference`). Yorum cümleleri yalnızca bu hesaplardan üretilir. Türkçe ek tuzağı: sayıdan
  sonra ek getirmeyen kalıplar kullanıldı ("payı %36,6"). Testler: `tests/test_cross_page.py`.
- Hakkında sayfası (13. adım, `app/views/about.py`): proje künyesi (`common.STUDENT`, `ADVISOR`, `UNIVERSITY` vb.),
  yöntem özeti (pcap → CSV, 63 öznitelik ve modele girmeyen kolonlar `common.excluded_column_groups`, boş pencere,
  zaman bloklu grup bölme, metrikler; sayılar `len(FEATURES)`, `BLOCK_SIZE`, `N_SPLITS`, `SPLIT_SEED`'den; benign
  örneklemi JSON `runs`'tan), hiperparametre tablosu (`common.hyperparameter_table`: `make_models` + `tuned_params`
  (öntanımlıdan farklı) + `KEY_PARAMS` (öntanımlı değerinde gösterilen temel adlar); `st.table`), demo modelleri
  tablosu (`common.demo_model_table`, karttan), veri kaynakları ve atıf (`common.DATASET_SOURCES`: UNB CIC resmî
  sayfaları + makale atıfları + DOI; `SOFTWARE_REFERENCES`), yazılım sürümleri (`common.software_table`:
  `read_requirements` + `read_python_requirement` (pyproject) + `card_versions` (kart) + `installed_version`;
  Durum "aynı"/"farklı"), sınırlar (JSON `missing`, `notes.cross_models`, `notes.cross_report_difference`; JSON
  yoksa tek `st.warning`), yapay zekâ beyanı (`common.AI_STATEMENT`; metin öğrencinin onayıyla, değişirse orada),
  diğer sayfalara bağlantılar. Kart `common.read_model_cards` ile okunur (yoksa o bölümlerde Türkçe `st.error`).
  `notes.holdout_vs_cv` (içinde `within_cv` sözcüğü) bu sayfada KULLANILMAZ; kendi cümlesi var.
  `common.step_placeholder` kaldırıldı (bütün sayfalar dolu; `test_app.py` her sayfada `len(info) == 0` bekler).
  Testler: `tests/test_about_page.py`.
- Bilinen arayüz sınırı (13. adımda 1280 px'te ölçüldü): Veri seti sayfasının öznitelik tablosu (~110 px) ve
  dağılım tablosu (~20 px), Model testi sayfasının karşılaştırma tablosu (~170 px, uzun "Kaynak" yolu) ve tahmin
  önizlemesi yatay kaydırma ister; örnek CSV önizlemesi (95 kolon) zaten kaydırmalıdır.
- Arayüz sonuç JSON'u: `app/data/sonuclar_arayuz.json`, yalnızca `scripts/export_results.py` ile üretilir (elle
  düzenlenmez; `results/` altına yazılmaz). Kaynak: `results/{benign_150k,tum_veri,capraz_150k}/sonuclar.json`
  (+ `ozet.csv` tutarlılık denetimi) ve `models/model_card.json`. Alanlar: `classes` (karışıklık matrisi sırası,
  satır = gerçek), `runs` (koşu bilgisi), `within_cv` (4 katlı set içi; `scores`, `support`, `source`, `also_in`),
  `cross` (çapraz), `missing` (sonucu olmayan set içi deney), `models[<model_id>].holdout` (TEK ayrılan kat skoru;
  `comparable_cv` aynı veri/model/dağılımlı `within_cv` kaydının `id`'si), `default_models`, `samples`, `notes`
  (arayüz açıklama metinleri). Aynı deney iki dosyada varsa tek kayıt kalır (`benign_150k` set içi = `capraz_150k`
  set içi; skorlar farklıysa betik hata verir). `tests/test_export_results.py` repodaki JSON'un güncel olduğunu
  denetler: `results/` ya da kart değişirse betik yeniden çalıştırılıp JSON commit'lenmeli.
- 2025→2025 4 katlı set içi sonuç YOK (`missing`'de); 2025 için yalnızca `ciciot2025_hgb` ayrılan kat skoru var.
  `sonuclar.json` kat sayısını yazmaz; `cv_n_splits` proje kuralından (`evaluate.N_SPLITS`) gelir.
- `models/` (5. adım): `ciciot2023_rf` (**2023 ana modeli**; 50 MB'ın altında, küçültülmedi), `ciciot2023_hgb`,
  `ciciot2025_hgb` (2025 modeli). Hepsi `--benign-sample 150000 --holdout-fold 1`, rapordaki hiperparametrelerle
  (`--set` yok). Boyut, skor ve sınıf dağılımı kartta; sayılar elle yazılmaz. 2025'te benign 150 binden az
  olduğu için örneklem uygulanmadı (kartta `benign_sample` 150000 yazar, `class_distribution` gerçeği gösterir).
- `data/ornek_ciciot2023_v2.csv` iki 2023 modelinin ayrılan katından (kat 1) üretildi; sınıf başına ≤ 2000 satır,
  web/bruteforce ayrılan kattaki satırların tamamı. Örnekte bruteforce yalnızca 2 grup: `test_scripts.py` ayrılan
  kat 4'ü kullanır (2. katta bruteforce yok); örnek yeniden üretilirse bu varsayımlar gözden geçirilmeli.
- Model kartı: `models/model_card.json` tek dosya; `models[<model_id>]` (ör. `ciciot2023_rf`, dosya
  `<model_id>.joblib`) ve `samples[<dosya adı>]` (örnek CSV'nin hangi modellerin ayrılan katından üretildiği).
  Ayrılan kat 1'den numaralı (`--holdout-fold`, varsayılan 1); kartta `holdout_fingerprint` var, `make_sample.py`
  aynı okuma + örneklem + bölmeyle bulduğu katı bununla doğrular. Bütün 2023 modelleri aynı `--benign-sample`
  ve `--holdout-fold` ile eğitilmeli (yoksa `make_sample.py` `--model-id` ister).
- Modeller `prepare_features` çıktısıyla (DataFrame) eğitilir; `feature_names_in_` FEATURES ile aynı olmalı
  (`save_model`/`load_model` denetler). Kart sklearn sürümü kuruluyla farklıysa `load_model` hata verir.
- Test süresi: scikit-learn 1.9.1'de `class_weight='balanced'` HGB her eğitime ~3-4 sn sabit süre ekler;
  testlerde HGB az iterasyonla ve `class_weight=None` ile (iki tarafta aynı ayar) çalıştırılır.
- Çapraz sonuç farkı: `results/capraz_150k/` (`test_2023.py --capraz --benign-orneklem 150000`, tam veri) ile
  2025→2023 rapordakiyle aynı (makro F1: RF 0,332, HGB 0,347). 2023→2025 farklı: RF 0,409 (raporda 0,443;
  fark web sınıfında, F1 0,75 → 0,59), HGB 0,445 (raporda 0,448). En olası neden: rapordaki deney `exp.py` ile
  farklı bir 150 bin benign örneklemi kullandı. Arayüzde yeni, tekrarlanabilir sayılar kullanılır; fark
  Çapraz karşılaştırma sayfasında kısaca açıklanır (metin: sonuç JSON'unda `notes.cross_report_difference`;
  rapordaki eski sayılar JSON'a girmez).
