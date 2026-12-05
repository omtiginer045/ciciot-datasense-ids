# DataSense (2025) öznitelikleriyle CICIoT2023 → CSV dönüşümü

## 1. Kurulum (bir kez)

1. **Python 3**: https://www.python.org/downloads/ → kurulumun ilk ekranında **"Add python.exe to PATH"** kutusunu işaretle.
2. **Wireshark**: https://www.wireshark.org/download.html → Windows x64 Installer. Kurulumda **TShark** bileşeninin seçili olduğundan emin ol (varsayılan olarak seçili).
3. Kontrol: Komut İstemi'ni (cmd) aç ve şunları yaz:
   ```
   python --version
   "C:\Program Files\Wireshark\tshark.exe" --version
   ```
   İkisi de sürüm yazdırıyorsa hazırsın. Ek Python paketi gerekmez.

## 2. Klasör düzeni (öneri)

Diskte en az birkaç yüz GB boş yer olan bir sürücü seç (örnek: `D:`):

```
D:\CICIoT2023\
   PCAP\                      <- indirdiğin pcap'ler (alt klasörlerle olabilir: PCAP\DDoS-ICMP_Flood\DDoS-ICMP_Flood1.pcap ...)
   CSV_2025feat\              <- çıktılar buraya yazılır
   datasense_extractor.py
   devices_2023.csv
```

## 3. Çalıştırma

```
cd D:\CICIoT2023
python datasense_extractor.py --pcap PCAP --devices devices_2023.csv --out CSV_2025feat --skip-empty --attack-windows-only
```

Projedeki etiketi düzeltilmiş veri seti (v2, 15 CSV, 718.297 satır) bu komutla, yani `--skip-empty` ve
`--attack-windows-only` birlikte kullanılarak üretildi.

2023 için varsayılan davranış:
- `devices_2023.csv` içinde `role=attacker` olan cihaz (saldırgan Raspberry Pi `dc:a6:32:dc:27:d5`) çıkarılır (2025'te de saldırgan yoktu).
- Saldırı dosyalarında yalnızca **saldırganla paket alışverişi olan cihazların (kurbanların)** satırları yazılır;
  böylece saldırı dosyasındaki ilgisiz cihazların normal trafiği "attack" etiketi almaz. Benign dosyasında tüm cihazlar yazılır.
- `--skip-empty`: paket olmayan saniyeler için 0'lık satır yazılmaz. 2023 kayıtları saatlerce boşluk içerdiği için önerilir.
  (Karşılaştırma için 2025 tarafında da `network_packets_all_count == 0` satırlarını çıkarın.)
- `--attack-windows-only`: saldırı dosyalarında kurbanın yalnızca **saldırgandan gerçekten paket aldığı
  pencereleri** yazılır. Bu seçenek olmadan kurbanın bütün oturumu (saldırı başlamadan önceki saniyeler dahil)
  saldırı etiketi alır; önceki (v1) dönüşümde saldırı satırlarının yalnızca %10,7'si gerçek saldırı penceresiydi.
  Etiketleme kuralı:
  1. dosya benign ise → `benign`
  2. pencere saldırganın kendisine aitse → atılır
  3. `attacker_packets > 0` ise → dosyanın saldırı etiketi
  4. aksi hâlde → atılır

- Her pcap için aynı adlı bir CSV üretilir (`DDoS-ICMP_Flood1.pcap` → `DDoS-ICMP_Flood1.csv`).
- Dosyalar paralel işlenir (varsayılan: çekirdek sayısı − 1). Değiştirmek için: `--workers 4`
- **Kaldığı yerden devam eder**: Bilgisayar kapanırsa aynı komutu tekrar çalıştır; biten CSV'ler atlanır.
  Yarım kalan dosyalar `.csv.part` olarak kalır, onları silebilirsin.
- İlerleme ekrana ve `CSV_2025feat\_log.txt` dosyasına yazılır.
- `[uyari] etiket eslemesi bulunamadi` görürsen dosya adı `datasense_extractor.py` içindeki `MAP_2023` eşleme tablosunda yoktur; tabloya eklenmelidir.

Tek dosya denemek için:
```
python datasense_extractor.py --pcap PCAP\BrowserHijacking\BrowserHijacking.pcap --devices devices_2023.csv --out test.csv
```

## 4. Çıktı

95 kolon: resmî DataSense 2025 CSV'leriyle aynı 94 kolon (aynı sırada) + sonda `attacker_packets`:

- Her satır = **bir cihazın 1 saniyelik penceresi** (`device_name`, `device_mac`, `timestamp_start/end`).
- Etiketler 2025 düzeninde: `label1` (attack/benign), `label2` (ddos, dos, recon, web, bruteforce, mitm, malware, benign), `label3` (saldırı adı), `label4` (`kategori_saldırı`). `label_full` = pcap dosya adı (uzantısız, küçük harf).
- Paket olmayan saniyeler, `--skip-empty` verilmezse 0 değerli satır olarak yazılır (2025'teki gibi).
- `log_*` kolonları (sensör verisi) 2023'te olmadığı için 0'dır; **modelde kullanmayın**.
- `attacker_packets`: o pencerede cihazın saldırganla alışveriş ettiği paket sayısı (yardımcı kolon).
  Etiketi doğrudan ele verdiği için **asla modele girmez**; yalnızca etiketleme ve kontrol için vardır.
- Modelde kullanılan öznitelikler: `network_` ile başlayan 63 sayısal kolon
  (liste kolonları ve hatalı `network_macs_dst_count` hariç).

## 5. Bilinen farklar / notlar

- Resmî 2025 CSV'si bazı paketleri (şifreli SSH, telnet seçenek paketleri vb.) kendi işleme hattındaki
  hatalar yüzünden saymamış. Bu script tüm paketleri sayar.
- Resmî veriden bilerek kopyalanan tuhaflıklar: `network_macs_dst_count = len(macs_src)`,
  liste kolonları en fazla 1000 eleman.
- Hız: ~10–12 bin paket/sn/çekirdek (tshark'ın protokol çözümlemesi belirleyici). Tüm 2023 seti
  (~4,5 milyar paket) 8 çekirdekte kabaca 1–2 gün sürer. Önce küçük kategorilerle başla.
