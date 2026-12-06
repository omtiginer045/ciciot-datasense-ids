# IoT Saldırı Tespiti: Ağlar Arası Genelleme

CICIoT2023 ve CIC IIoT 2025 (DataSense) veri setleriyle, bir IoT ağında eğitilen saldırı tespit modelinin
başka bir ağa ne kadar taşındığını ölçen bitirme projesi. Repoda pcap → CSV dönüştürücüsü, ortak Python
kütüphanesi, eğitilmiş modeller, sonuç dosyaları ve sonuçları gösteren bir Streamlit arayüzü var.

**Araştırma sorusu:** Bir IoT ağında eğitilen saldırı tespit modeli, hiç görmediği başka bir ağda çalışır mı?

<!-- kunye:basla -->
- **Tür:** Bitirme projesi
- **Öğrenci:** Ömer Coşkun
- **Danışman:** Ayhan İstanbullu
- **Bölüm:** Balıkesir Üniversitesi, Mühendislik Fakültesi, Bilgisayar Mühendisliği Bölümü
<!-- kunye:bitir -->

İki veri setinin öznitelikleri farklı yöntemlerle hesaplandığı için doğrudan karşılaştırılamıyordu. Bu
projede DataSense'in öznitelik yöntemi (cihaz bazlı, 1 saniyelik pencere) tersine çıkarıldı ve CICIoT2023'ün
ham trafiği (pcap) bu yöntemle CSV'ye dönüştürüldü. İki set 5 ortak sınıfta (benign, recon, mitm, web,
bruteforce) set içi ve çapraz olarak karşılaştırılıyor. Ayrıntılı anlatım teknik raporda:
[`docs/Teknik_Rapor_Omer_Coskun.pdf`](docs/Teknik_Rapor_Omer_Coskun.pdf).

> Bu README'deki `<!-- ...:basla -->` / `<!-- ...:bitir -->` işaretleri arasındaki bölümler (künye, sayfalar,
> sonuçlar, atıflar, yapay zekâ beyanı) [`scripts/update_readme.py`](scripts/update_readme.py) ile arayüzün
> kullandığı kaynaklardan üretilir; elle düzenlenmez. Sonuç sayıları elle yazılmaz.

## Ekran görüntüleri

Arayüzün Ana sayfası ve Çapraz karşılaştırma sayfası (1280 piksel genişlikte, sayfaların üst kısmı):

![Arayüz: Ana sayfa](docs/img/ana_sayfa.png)

![Arayüz: Çapraz karşılaştırma sayfası](docs/img/capraz.png)

## Sonuçlar

Ana metrik **5 sınıflı makro F1**'dir (her sınıfa eşit ağırlık verir; az örnekli saldırı sınıfları da sonucu
etkiler). Yanında saldırı/normal **ikili F1** verilir (benign normal, diğer sınıflar saldırı). Tablo, arayüzün
Çapraz karşılaştırma sayfasındaki özet tablonun aynısıdır. Sınıf bazında F1, karışıklık matrisleri ve
sınıfların başka ağa taşınıp taşınmadığı arayüzde.

<!-- sonuc-tablosu:basla -->
| Yön | Algoritma | Makro F1 | İkili F1 | Doğruluk | Test satırı |
| --- | --- | ---: | ---: | ---: | ---: |
| Set içi · 2023 → 2023 | RandomForest | 0,700 | 0,978 | 0,934 | 331.704 |
| Set içi · 2023 → 2023 | HistGradientBoosting | 0,668 | 0,977 | 0,923 | 331.704 |
| Çapraz · 2023 → 2025 | RandomForest | 0,409 | 0,525 | 0,468 | 106.590 |
| Çapraz · 2023 → 2025 | HistGradientBoosting | 0,445 | 0,474 | 0,408 | 106.590 |
| Çapraz · 2025 → 2023 | RandomForest | 0,332 | 0,777 | 0,745 | 331.704 |
| Çapraz · 2025 → 2023 | HistGradientBoosting | 0,347 | 0,773 | 0,709 | 331.704 |
| Set içi · 2025 → 2025 | RandomForest | Sonuç yok | Sonuç yok | Sonuç yok | — |
| Set içi · 2025 → 2025 | HistGradientBoosting | Sonuç yok | Sonuç yok | Sonuç yok | — |

F1 ve doğruluk 0–1 arasındadır (1 en iyisi). **Set içi:** aynı veri setinde 4 katlı zaman bloklu grup çapraz doğrulama (4 katın birlikte skoru). **Çapraz:** bir setin tamamıyla eğitim, öteki setin tamamında test.

Gösterilen koşular (hepsi [`app/data/sonuclar_arayuz.json`](app/data/sonuclar_arayuz.json) üzerinden):

- `benign_150k`: CICIoT2023 set içi; benign sınıfı örneklemli. CICIoT2023 tarafı 331.704 satır (benign 150.000). Kaynak: [`results/benign_150k/sonuclar.json`](results/benign_150k/sonuclar.json)
- `capraz_150k`: Çapraz: bir setin tamamıyla eğitim, diğer setin tamamında test (test_2023.py --capraz --benign-orneklem 150000). CICIoT2023 tarafı 331.704 satır (benign 150.000). Kaynak: [`results/capraz_150k/sonuclar.json`](results/capraz_150k/sonuclar.json)

- **Set içi · 2025 → 2025: Sonuç yok.** Bu veri seti için 4 katlı set içi sonuç dosyası yok; yalnızca demo modelinin ayrılan kat (tek kat) skoru vardır.
- Çapraz sonuçlar models/ içindeki demo modelleriyle değil, test_2023.py'nin bir setin tamamıyla eğittiği modellerle üretilmiştir.
- Çapraz sonuçlar tekrarlanabilir yeni koşudan (results/capraz_150k) alınmıştır. Teknik rapordaki 2023→2025 sayıları, exp.py'nin farklı bir benign örneklemiyle elde edildiği için biraz farklıdır (en belirgin fark web sınıfında); 2025→2023 sayıları raporla aynıdır. Arayüz yeni sayıları kullanır.

**Kısa yorum.** Çapraz testte makro F1 (2023 → 2025: 0,409 ve 2025 → 2023: 0,332), 2023 set içi sonucunun (0,700) belirgin biçimde altına düşüyor. Bu sonuçlara göre model, eğitildiği ağın dışına **zayıf genelleşiyor**. Hangi sınıfların taşındığı, hangilerinin kaybolduğu *Çapraz karşılaştırma* sayfasında.
<!-- sonuc-tablosu:bitir -->

## Repoda ne var, ne yok

Var:

- Kod: dönüştürücü ([`extractor/`](extractor/)), ortak kütüphane ([`src/ciciot_ids/`](src/ciciot_ids/)),
  betikler ([`scripts/`](scripts/)), arayüz ([`app/`](app/)), testler ([`tests/`](tests/)).
- Eğitilmiş demo modelleri ve model kartı ([`models/`](models/), [`models/model_card.json`](models/model_card.json)).
- Küçük bir CICIoT2023 örnek CSV'si ([`data/ornek_ciciot2023_v2.csv`](data/ornek_ciciot2023_v2.csv)): demo
  modellerinin eğitimde görmediği ayrılan kattan üretildi; arayüzün Model testi sayfası bununla çalışır.
- Tam veriyle üretilmiş sonuç dosyaları ([`results/`](results/)) ve arayüzün okuduğu tek sonuç dosyası
  ([`app/data/sonuclar_arayuz.json`](app/data/sonuclar_arayuz.json)).
- Raporlar ([`docs/`](docs/)).

Yok:

- pcap dosyaları, tam CSV'ler ve sıkıştırılmış arşivler: GitHub'ın 100 MB dosya sınırı ve veri setlerinin
  CIC tarafından resmî sayfalarından dağıtılması nedeniyle repoya konmaz (`.gitignore`'da engelli).
- CIC IIoT 2025 (DataSense) verisinden örnek CSV: konmaz; 2025 verisiyle eğitilmiş model repodadır.

Arayüzü çalıştırmak ve testler için tam veri **gerekmez**; tam veri yalnızca sonuçları yeniden üretmek için
gerekir ([Tam veriyle yeniden üretme](#tam-veriyle-yeniden-üretme)).

## Kurulum

Gerekenler: Python 3.12 ve repo klasörü (`git clone` ya da GitHub'dan ZIP). Komutlar **repo klasöründe**
çalıştırılır: `requirements.txt`'in son satırı (`-e .`) projenin kendi paketini (`src/ciciot_ids`) bulunduğu
klasörden kurar.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Kütüphane sürümleri `requirements.txt`'te sabittir. **scikit-learn sürümü önemlidir:** model dosyaları
kaydedildikleri sürümle açılır (sürüm `models/model_card.json`'da yazılı); farklı bir sürüm kuruluysa arayüz
modeli açmaz ve Türkçe bir hata mesajı gösterir. Proje Windows'ta geliştirildi ve test edildi; Linux/macOS
komutları eşdeğerdir ama bu sistemlerde denenmedi.

## Arayüzü çalıştırma

```powershell
.venv\Scripts\python.exe -m streamlit run app/main.py
```

(Linux/macOS: `.venv/bin/python -m streamlit run app/main.py`.) Tarayıcıda <http://localhost:8501> açılır.
Kenar çubuğundan veri seti ve model seçilir. Sayfalar:

<!-- sayfalar:basla -->
| Sayfa | Ne gösterir |
| --- | --- |
| Ana sayfa | Projenin özeti ve öne çıkan sonuçlar. |
| Veri seti | İki veri setinin sınıf dağılımı ve modele giren öznitelikler. |
| Model testi | Eğitilmiş modelle örnek CSV üzerinde tahmin; metrikler ve karışıklık matrisi. |
| Çapraz karşılaştırma | Set içi ve çapraz sonuçların sınıf bazında, ayrıntılı karşılaştırması. |
| Hakkında | Yöntem, veri kaynakları, atıf ve yapay zekâ kullanımı. |
<!-- sayfalar:bitir -->

Bilinen sınırlar: dar pencerelerde (ör. 1280 piksel) bazı geniş tablolar yatay kaydırma ister. Model testi
sayfasında kendi CSV'nizi yükleyebilirsiniz; CSV bu projenin dönüştürücüsüyle ya da DataSense yöntemiyle
üretilmiş olmalı (kolon adları aynı). pcap yükleme arayüzün kapsamı dışında.

## Testler

```powershell
.venv\Scripts\python.exe -m pytest
```

Testler yalnızca repodaki küçük dosyalarla (örnek CSV, modeller, sonuç dosyaları) çalışır; tam veri gerekmez.
Ortak kütüphanenin okuma, gruplama, bölme ve skorlarının eski deney koduyla
([`experiments/test_2023.py`](experiments/test_2023.py)) birebir aynı olduğunu, modele yalnızca izin verilen
özniteliklerin girdiğini, arayüz sayfalarının hatasız açıldığını ve gösterdikleri sayıların sonuç
dosyalarıyla aynı olduğunu, bu README'nin güncel olduğunu ve bağlantılarının repoda bulunduğunu denetler.

## Yöntem (kısaca)

Ayrıntı arayüzün Hakkında sayfasında ve teknik raporda.

- **Veri (pcap → CSV):** CICIoT2023 pcap'leri [`extractor/datasense_extractor.py`](extractor/datasense_extractor.py)
  ile (yalnızca Python standart kütüphanesi + Wireshark/tshark) CSV'ye dönüştürüldü. Her satır bir cihazın
  (MAC adresi) 1 saniyelik trafik penceresidir. Saldırı dosyalarında yalnızca saldırgandan paket alan kurban
  pencereleri saldırı olarak etiketlendi; saldırganın kendi trafiği atıldı. DataSense (2025) setinin resmî
  1 saniyelik CSV'leri olduğu gibi kullanıldı.
- **Öznitelikler:** Model yalnızca `network_` ile başlayan **63 sayısal özniteliği** görür (liste tek yerde:
  [`src/ciciot_ids/features.py`](src/ciciot_ids/features.py)). Liste kolonları (IP/MAC/port/protokol),
  resmî 2025 verisinde hatalı olan `network_macs_dst_count` ve 2023'te hep 0 olan `log_*` kolonları girmez.
  Kimlik, etiket ve zaman kolonları da girmez. `attacker_packets` kolonu saldırı satırlarının hepsinde
  0'dan büyük olduğu için etiketi doğrudan söyler; **modele asla girmez**.
- **Boş pencereler** (`network_packets_all_count` = 0) eğitimden ve testten çıkarılır.
- **Değerlendirme:** Satırlar dosya (`label_full`) ve zamana (`timestamp_start`) göre sıralanır; her dosyada
  ardışık **300 pencere bir grup** olur. Gruplar `StratifiedGroupKFold` ile **4 kata** ayrılır
  (`shuffle=True`, `random_state=0`): zamanca komşu, birbirine çok benzeyen pencereler hem eğitimde hem
  testte olamaz. Rastgele satır bölmesi kullanılmaz.
- **Algoritmalar:** scikit-learn RandomForest ve HistGradientBoosting (sınıf ağırlıklı); hiperparametreler
  [`src/ciciot_ids/evaluate.py`](src/ciciot_ids/evaluate.py)'de.
- **Demo modelleri** ([`models/`](models/)): aynı bölmenin 4 katından biri ayrılır, model kalan katlarla
  eğitilir; örnek CSV ayrılan kattan üretilir. Böylece arayüzde test edilen satırlar eğitimde görülmemiştir.
- **Çapraz test:** model bir setin tamamıyla eğitilir, öteki setin tamamında test edilir. Bu sonuçlar demo
  modelleriyle değil, deney programının ([`experiments/test_2023.py`](experiments/test_2023.py) `--capraz`)
  eğittiği modellerle üretildi.

## Sınırlar

- Karşılaştırma yalnızca iki setin 5 ortak sınıfında yapıldı. CICIoT2023'ün DoS, DDoS ve Mirai dosyaları
  boyutları nedeniyle dönüştürülmedi.
- Bölme ve modeller tek bir rastgele tohumla (`random_state=0`) çalıştırıldı; az örnekli sınıflarda skorlar
  başka bir tohumla değişebilir.
- Model testi sayfasındaki ayrılan kat skoru tek bir katın skorudur; 4 katlı set içi sonuçla birebir aynı
  olması beklenmez.
- Sonucu olmayan deneyler ve çapraz sonuçlarla ilgili notlar [Sonuçlar](#sonuçlar) bölümünde.
- Teknik raporda anlatılan birleşik eğitim (iki setle birlikte) sonuçları repoda ve arayüzde yok.

## Veri setleri ve atıf

<!-- kaynaklar:basla -->
İki veri seti de **Kanada Siber Güvenlik Enstitüsü (Canadian Institute for Cybersecurity, CIC), University of New Brunswick** tarafından yayımlanmıştır. Resmî sayfalar veri setini kullananlardan aşağıdaki makalelere atıf yapmalarını ister.

**CICIoT2023**

- Resmî sayfa (indirme): <https://www.unb.ca/cic/datasets/iotdataset-2023.html>
- Bu projedeki rolü: Ham trafik (pcap) bu projenin dönüştürücüsüyle (`extractor/`) 2025 setinin öznitelik yöntemiyle CSV'ye dönüştürüldü; etiketler saldırgandan paket alan pencerelere göre düzeltildi.
- Atıf: Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., Ghorbani, A. A. (2023). CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment. *Sensors*, 23(13), 5941. <https://doi.org/10.3390/s23135941>

**CIC IIoT 2025 (DataSense)**

- Resmî sayfa (indirme): <https://www.unb.ca/cic/datasets/iiot-dataset-2025.html>
- Bu projedeki rolü: Resmî 1 saniyelik cihaz bazlı CSV'ler olduğu gibi kullanıldı; öznitelik yöntemi bu setten tersine çıkarıldı ve kolon düzeyinde doğrulandı (`extractor/verify_by_column.csv`).
- Atıf: Firouzi, A., Dadkhah, S., Maret, S. A., Ghorbani, A. A. (2025). DataSense: A Real-Time Sensor-Based Benchmark Dataset for Attack Analysis in IIoT with Multi-Objective Feature Selection. *Electronics*, 14(20), 4095. <https://doi.org/10.3390/electronics14204095>

**Yazılım atıfları**

- Pedregosa, F. ve ark. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Wireshark Foundation. TShark – Terminal-based Wireshark. <https://www.wireshark.org/docs/man-pages/tshark.html>
<!-- kaynaklar:bitir -->

Veri setlerinin kullanım koşulları için CIC'in resmî sayfalarına bakın; bu reponun lisansı veri setlerini
kapsamaz. Repodaki örnek CSV ve modeller bu veri setlerinden türetilmiştir; kullanırken yukarıdaki makalelere
atıf yapın.

## Tam veriyle yeniden üretme

Bu adımlar tam veri ister (repoda yok; yukarıdaki resmî sayfalardan indirilir) ve uzun sürebilir. Komutlar
Windows PowerShell içindir, repo klasöründe çalıştırılır; önce kendi dosya yollarınızı değişkenlere yazın
(Linux/macOS'ta `.venv\Scripts\python.exe` yerine `.venv/bin/python`):

```powershell
$pcap2023   = "C:\...\CICIoT2023\PCAP"                     # indirilen CICIoT2023 pcap klasörü
$csvOut     = "C:\...\CICIoT2023\CSV_2025feat"             # dönüştürücünün çıktı klasörü
$csv2023    = "C:\...\CICIoT2023_v2_birlesik.csv"          # birleştirilmiş 2023 CSV'si
$attack2025 = "C:\...\attack_samples_1sec.csv.tar.xz"      # DataSense (2025) arşivleri
$benign2025 = "C:\...\benign_samples_1sec.csv.tar.xz"
```

1. **pcap → CSV** (Wireshark/tshark gerekir; ayrıntı ve süre tahmini:
   [`extractor/KULLANIM.md`](extractor/KULLANIM.md)):

   ```powershell
   .venv\Scripts\python.exe extractor\datasense_extractor.py --pcap $pcap2023 --devices extractor\devices_2023.csv --out $csvOut --skip-empty --attack-windows-only
   ```

   Dönüştürücü her pcap için bir CSV yazar. Projede yalnızca BenignTraffic ile Recon, Web, Brute force ve MITM
   saldırı dosyaları dönüştürüldü; deneyler bu CSV'lerin (aynı 95 kolon) tek dosyada birleştirilmiş hâlini
   kullanır. Birleştirme betiği repoda yok.

2. **Set içi ve çapraz sonuçlar** ([`results/`](results/)): geçmiş kayıt olan deney programıyla
   (aşağıya bakın). `results/capraz_150k/` bu düzenle (`--capraz --benign-orneklem 150000`) üretildi;
   çıktılar `--out` klasörüne yazılır:

   ```powershell
   .venv\Scripts\python.exe experiments\test_2023.py --csv $csv2023 --benign-orneklem 150000 --capraz --csv2025 $attack2025 $benign2025 --out sonuc_capraz
   ```

3. **Demo modelleri** ([`scripts/train_model.py`](scripts/train_model.py); model ve kart `models/`'e yazılır):

   ```powershell
   .venv\Scripts\python.exe scripts\train_model.py --dataset CICIoT2023 --model rf --csv $csv2023 --benign-sample 150000 --holdout-fold 1
   .venv\Scripts\python.exe scripts\train_model.py --dataset CICIoT2023 --model hgb --csv $csv2023 --benign-sample 150000 --holdout-fold 1
   .venv\Scripts\python.exe scripts\train_model.py --dataset CICIoT2025 --model hgb --csv $attack2025 $benign2025 --benign-sample 150000 --holdout-fold 1
   ```

4. **Örnek CSV** ([`scripts/make_sample.py`](scripts/make_sample.py); 2023 modellerinin ayrılan katından,
   model kartıyla doğrulanarak):

   ```powershell
   .venv\Scripts\python.exe scripts\make_sample.py --csv $csv2023
   ```

5. **Arayüz sonuç dosyası ve README** (tam veri gerekmez; `results/` ya da model kartı değişince):
   [`scripts/export_results.py`](scripts/export_results.py) `results/` ve model kartından
   `app/data/sonuclar_arayuz.json`'u, [`scripts/update_readme.py`](scripts/update_readme.py) bu README'nin
   otomatik bölümlerini üretir.

   ```powershell
   .venv\Scripts\python.exe scripts\export_results.py
   .venv\Scripts\python.exe scripts\update_readme.py
   ```

## Geçmiş kayıt: `experiments/`

[`experiments/exp.py`](experiments/exp.py) ve [`experiments/test_2023.py`](experiments/test_2023.py) teknik
rapordaki sonuçları üreten deney programlarıdır; **geçmiş kayıt olarak korunur ve değiştirilmez**. Aynı yöntem
(öznitelik listesi, okuma, zaman bloklu grup bölmesi, metrikler) ortak kütüphanede
([`src/ciciot_ids/`](src/ciciot_ids/)) yeniden yazıldı; testler okuma, grup, bölme ve skorların
`test_2023.py` ile birebir aynı olduğunu gösterir. Betikler ve arayüz bu kütüphaneyi kullanır. Teknik
rapordaki bazı çapraz sayılar `exp.py`'nin farklı bir benign örneklemiyle üretildiği için arayüzdekilerden biraz
farklıdır ([Sonuçlar](#sonuçlar) bölümündeki not).

## Klasör yapısı

| Klasör / dosya | İçerik |
| --- | --- |
| [`extractor/`](extractor/) | pcap → CSV dönüştürücü (yalnız standart kütüphane + tshark), cihaz listeleri, kolon doğrulama tablosu, [kullanım notu](extractor/KULLANIM.md) |
| [`experiments/`](experiments/) | `exp.py`, `test_2023.py`: rapordaki sonuçları üreten kodlar (geçmiş kayıt; değiştirilmez) |
| [`src/ciciot_ids/`](src/ciciot_ids/) | Ortak kütüphane: öznitelik listesi, veri okuma, gruplama, metrikler, model kaydet/yükle |
| [`scripts/`](scripts/) | Model eğitimi, örnek CSV, arayüz sonuç dosyası ve README üretimi |
| [`app/`](app/) | Streamlit + Plotly arayüzü (giriş: [`app/main.py`](app/main.py); sayfalar `app/views/`) |
| [`models/`](models/) | Eğitilmiş demo modelleri + [`model_card.json`](models/model_card.json) |
| [`data/`](data/) | Yalnızca küçük CICIoT2023 örnek CSV'si |
| [`results/`](results/) | Tam veriyle üretilmiş set içi ve çapraz sonuçlar (elle değiştirilmez) |
| [`tests/`](tests/) | pytest testleri |
| [`docs/`](docs/) | Raporlar (PDF) ve README görselleri |
| [`CLAUDE.md`](CLAUDE.md) | Projenin kuralları ve çalışma düzeni (Claude Code için talimat dosyası) |

## Raporlar

- [`docs/Teknik_Rapor_Omer_Coskun.pdf`](docs/Teknik_Rapor_Omer_Coskun.pdf): yöntem, deneyler ve sonuçlar.
- [`docs/Proje_Gunlugu_Omer_Coskun.pdf`](docs/Proje_Gunlugu_Omer_Coskun.pdf): projenin tarihli günlüğü.
- [`docs/Arayuz_Adim_Raporu_1.pdf`](docs/Arayuz_Adim_Raporu_1.pdf): arayüz planı ve araç seçimi.
- İlerleme raporları (her PR'dan sonra):
  [`PR1`](docs/PR1_Ilerleme_Raporu_Adim_1-6.pdf) (arka uç ve modeller),
  [`PR2`](docs/PR2_Ilerleme_Raporu_Adim_1-13.pdf) (arayüz),
  [`PR3`](docs/PR3_Ilerleme_Raporu_Adim_1-14.pdf) (README).

## Yapay zekâ kullanımı

<!-- yz-beyani:basla -->
Bu projede danışmanın izniyle Anthropic'in yapay zekâ asistanı Claude kullanılmıştır. Bu repodaki kod (pcap → CSV dönüştürücüsü, deney ve test programları, ortak kütüphane, arayüz ve testleri) **Claude Code** yardımıyla yazılmıştır.

Asistan, projenin kurallarına uyan kod, test ve açıklama metni önerdi. Araştırma sorusu, yöntem, kapsam ve hangi önerinin kabul edileceği kararları öğrenciye aittir. Dönüşüm, model eğitimi ve deneyler öğrencinin kendi bilgisayarında çalıştırılmış; sonuçlar ve arayüz öğrenci tarafından kontrol edilmiştir.

Arayüzdeki sayılar elle yazılmaz; sonuç dosyalarından ve model kartından okunur.
<!-- yz-beyani:bitir -->

## Lisans

Bu repodaki kod [MIT Lisansı](LICENSE) ile yayımlanmıştır. Veri setleri bu lisansın kapsamında değildir;
kullanım koşulları için CIC'in resmî sayfalarına bakın ([Veri setleri ve atıf](#veri-setleri-ve-atıf)).
