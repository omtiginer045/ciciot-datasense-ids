#!/usr/bin/env python3
r"""
DataSense (CIC IIoT 2025) uyumlu ag oznitelik cikarici.

CIC IIoT 2025 / DataSense resmi CSV'lerindeki "network_*" oznitelikleri ile ayni
tanimlari kullanarak herhangi bir pcap/pcapng dosyasindan (or. CIC-IoT 2023) CSV uretir.

Tanimlar resmi 2025 CSV'si ile ham 2025 pcap'leri karsilastirilarak tersine
cikarilmistir (bruteforce kategorisi, paket kumesi ayni olan pencerelerde 63/63
oznitelik birebir esit).

Ozet:
  * Cihaz bazli pencere: bir cihazin satirlari, eth.src veya eth.dst'si o cihazin
    MAC'i olan paketlerden hesaplanir. Iki izlenen cihaz arasindaki paket her iki
    cihaza da sayilir.
  * Pencere: dosyadaki ilk paketin zamani (ms'ye kesilmis) baslangic; [start+i*W, start+(i+1)*W).
    Paket zamanlari ms'ye kesilerek pencereye atanir. Bos pencereler 0 degerli satir olarak yazilir.
  * src/dst yonu cihaza gore: src = cihazin gonderdigi, dst = cihazin aldigi paket.
  * *_avg/_max/_min/_std_deviation: alanin bulundugu paketler uzerinden; std populasyon std'si (ddof=0);
    alan hic yoksa 0.
  * Resmi verideki tuhafliklar bilerek korunur (bkz. QUIRKS).

Gereksinim: tshark (Wireshark) ve Python 3.8+. Ek Python paketi gerekmez.

Kullanim ornekleri:
  # 2023: tek dosya
  python datasense_extractor.py --pcap DDoS-ICMP_Flood1.pcap --devices devices_2023.csv \
      --out out/DDoS-ICMP_Flood1.csv --label-mode 2023

  # 2023: bir klasordeki tum pcap'ler, paralel (zaten olan CSV'ler atlanir, kaldigi yerden devam eder)
  python datasense_extractor.py --pcap D:\CICIoT2023\PCAP --devices devices_2023.csv --out D:\CICIoT2023\CSV_2025feat

  # 2025 dogrulama: sadece hedef cihaz (dosya adindaki)
  python3 datasense_extractor.py --pcap attack_bruteforce_dictionary-ssh_ap.pcap \
      --devices devices_2025.csv --out x.csv --label-mode 2025 --target-only

devices CSV formati: device_name,device_mac  (MAC kucuk harf, ':' ayracli)
"""
import argparse, csv, math, os, re, subprocess, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

QUIRKS = """
1) network_macs_dst_count, resmi veride her zaman len(network_macs_src)'ye esittir (resmi kod hatasi). Korunur.
2) Liste kolonlari (network_ips_all, ports_*, ...) en fazla 1000 eleman icerir (Elasticsearch terms
   aggregation siniri); *_count kolonlari ise sinirsiz benzersiz sayidir. Korunur (--list-cap ile degistirilebilir).
3) Liste sirasi: frekansa gore azalan, esitlikte deger artan (ES terms varsayilani).
4) Resmi 2025 CSV'sinde bazi paket tipleri (sifreli SSH, telnet secenek gorusmesi, 0x9000 loopback,
   bazi MQTT) Elasticsearch indeksleme hatalari nedeniyle eksik sayilmistir. Bu davranis kural olarak
   yeniden uretilemez; bu script TUM paketleri sayar.
5) log_* (sensor) oznitelikleri pcap'ten uretilemez; 0 / [] olarak yazilir.
"""

TSHARK_FIELDS = [
    "frame.time_epoch", "frame.len", "frame.time_delta", "frame.protocols",
    "eth.src", "eth.dst",
    "ip.src", "ip.dst", "ip.hdr_len", "ip.len", "ip.flags", "ip.flags.mf", "ip.frag_offset", "ip.ttl",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "tcp.srcport", "tcp.dstport", "tcp.flags", "tcp.window_size_value", "tcp.options.mss_val", "tcp.len",
    "udp.srcport", "udp.dstport", "udp.length",
]
F = {n: i for i, n in enumerate(TSHARK_FIELDS)}

STAT_FEATS = ["header-length", "ip-flags", "ip-length", "mss", "packet-size",
              "payload-length", "tcp-flags", "time-delta", "ttl", "window-size"]

COLUMNS = [
    "device_name", "device_mac", "label_full", "label1", "label2", "label3", "label4",
    "timestamp", "timestamp_start", "timestamp_end",
    "log_data-ranges_avg", "log_data-ranges_max", "log_data-ranges_min", "log_data-ranges_std_deviation",
    "log_data-types", "log_data-types_count", "log_interval-messages", "log_messages_count",
    "network_fragmentation-score", "network_fragmented-packets",
    "network_header-length_avg", "network_header-length_max", "network_header-length_min", "network_header-length_std_deviation",
    "network_interval-packets",
    "network_ip-flags_avg", "network_ip-flags_max", "network_ip-flags_min", "network_ip-flags_std_deviation",
    "network_ip-length_avg", "network_ip-length_max", "network_ip-length_min", "network_ip-length_std_deviation",
    "network_ips_all", "network_ips_all_count", "network_ips_dst", "network_ips_dst_count", "network_ips_src", "network_ips_src_count",
    "network_macs_all", "network_macs_all_count", "network_macs_dst", "network_macs_dst_count", "network_macs_src", "network_macs_src_count",
    "network_mss_avg", "network_mss_max", "network_mss_min", "network_mss_std_deviation",
    "network_packet-size_avg", "network_packet-size_max", "network_packet-size_min", "network_packet-size_std_deviation",
    "network_packets_all_count", "network_packets_dst_count", "network_packets_src_count",
    "network_payload-length_avg", "network_payload-length_max", "network_payload-length_min", "network_payload-length_std_deviation",
    "network_ports_all", "network_ports_all_count", "network_ports_dst", "network_ports_dst_count", "network_ports_src", "network_ports_src_count",
    "network_protocols_all", "network_protocols_all_count", "network_protocols_dst", "network_protocols_dst_count", "network_protocols_src", "network_protocols_src_count",
    "network_tcp-flags-ack_count", "network_tcp-flags-fin_count", "network_tcp-flags-psh_count", "network_tcp-flags-rst_count",
    "network_tcp-flags-syn_count", "network_tcp-flags-urg_count",
    "network_tcp-flags_avg", "network_tcp-flags_max", "network_tcp-flags_min", "network_tcp-flags_std_deviation",
    "network_time-delta_avg", "network_time-delta_max", "network_time-delta_min", "network_time-delta_std_deviation",
    "network_ttl_avg", "network_ttl_max", "network_ttl_min", "network_ttl_std_deviation",
    "network_window-size_avg", "network_window-size_max", "network_window-size_min", "network_window-size_std_deviation",
    "attacker_packets",
]


# ----------------------------------------------------------------------------- yardimcilar
def first(v):
    return v.split(",", 1)[0] if v else ""


def fnum(v):
    v = first(v)
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def fhex(v):
    v = first(v)
    if not v:
        return None
    try:
        return float(int(v, 16))
    except ValueError:
        return None


def ms_of(epoch_str):
    """frame.time_epoch -> ms'ye kesilmis tamsayi (ES @timestamp hassasiyeti)."""
    if "." in epoch_str:
        s, f = epoch_str.split(".", 1)
        return int(s) * 1000 + int((f + "000")[:3])
    return int(epoch_str) * 1000


def proto_label(fp):
    """frame.protocols -> en ust katman; ICMP hata mesajindaki ic paket (2. ip/ipv6) kesilir."""
    out, seen = [], 0
    for p in fp.split(":"):
        if p in ("ip", "ipv6"):
            seen += 1
            if seen > 1:
                break
        out.append(p)
    return out[-1] if out else ""


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


class Stat:
    """Akista ortalama/min/max/populasyon std (Welford). Bellek: O(1)."""
    __slots__ = ("n", "mean", "m2", "mx", "mn")

    def __init__(self):
        self.n = 0; self.mean = 0.0; self.m2 = 0.0; self.mx = None; self.mn = None

    def add(self, v):
        if v is None:
            return
        self.n += 1
        d = v - self.mean
        self.mean += d / self.n
        self.m2 += d * (v - self.mean)
        if self.mx is None or v > self.mx: self.mx = v
        if self.mn is None or v < self.mn: self.mn = v

    def out(self):
        if self.n == 0:
            return 0.0, 0.0, 0.0, 0.0
        return self.mean, self.mx, self.mn, math.sqrt(max(self.m2, 0.0) / self.n)


class Win:
    __slots__ = ("stats", "n", "n_src", "n_dst", "flags", "frag", "ms_first", "ms_last",
                 "ips_s", "ips_d", "macs_s", "macs_d", "ports_s", "ports_d", "pro_s", "pro_d")

    def __init__(self):
        self.stats = {k: Stat() for k in STAT_FEATS}
        self.n = self.n_src = self.n_dst = self.frag = 0
        self.flags = [0] * 6  # ack fin psh rst syn urg
        self.ms_first = self.ms_last = None
        for a in ("ips_s", "ips_d", "macs_s", "macs_d", "ports_s", "ports_d", "pro_s", "pro_d"):
            setattr(self, a, Counter())


FLAG_BITS = [16, 1, 8, 4, 2, 32]


def add_packet(w, p, out):
    st = w.stats
    st["packet-size"].add(p["flen"]); st["ip-length"].add(p["iplen"]); st["header-length"].add(p["hl"])
    st["ttl"].add(p["ttl"]); st["ip-flags"].add(p["ipfl"]); st["tcp-flags"].add(p["tcpfl"])
    st["window-size"].add(p["win"]); st["mss"].add(p["mss"]); st["payload-length"].add(p["pl"])
    st["time-delta"].add(p["td"])
    w.n += 1
    if out:
        w.n_src += 1
    else:
        w.n_dst += 1
    tf = int(p["tcpfl"]) if p["tcpfl"] is not None else 0
    for i, b in enumerate(FLAG_BITS):
        if tf & b:
            w.flags[i] += 1
    if p["frag"]:
        w.frag += 1
    ms = p["ms"]
    if w.ms_first is None or ms < w.ms_first:
        w.ms_first = ms
    if w.ms_last is None or ms > w.ms_last:
        w.ms_last = ms
    if p["ipsrc"]: w.ips_s[p["ipsrc"]] += 1
    if p["ipdst"]: w.ips_d[p["ipdst"]] += 1
    if p["esrc"]: w.macs_s[p["esrc"]] += 1
    if p["edst"]: w.macs_d[p["edst"]] += 1
    if p["sport"]: w.ports_s[p["sport"]] += 1
    if p["dport"]: w.ports_d[p["dport"]] += 1
    (w.pro_s if out else w.pro_d)[p["proto"]] += 1


def fmt_list(counter, cap):
    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    if cap:
        items = items[:cap]
    return str([k for k, _ in items])


def win_row(w, cap):
    r = {}
    if w is None or w.n == 0:
        for k in STAT_FEATS:
            for s in ("avg", "max", "min", "std_deviation"):
                r[f"network_{k}_{s}"] = 0.0
        for c in COLUMNS:
            if c.startswith("network_") and c not in r:
                r[c] = "[]" if not c.endswith(("_count", "-score", "-packets")) else 0
        r["network_fragmentation-score"] = 0.0
        r["network_interval-packets"] = 0.0
        return r
    for k in STAT_FEATS:
        a, mx, mn, sd = w.stats[k].out()
        r[f"network_{k}_avg"], r[f"network_{k}_max"], r[f"network_{k}_min"], r[f"network_{k}_std_deviation"] = a, mx, mn, sd
    r["network_packets_all_count"] = w.n
    r["network_packets_src_count"] = w.n_src
    r["network_packets_dst_count"] = w.n_dst
    for nm, v in zip(["ack", "fin", "psh", "rst", "syn", "urg"], w.flags):
        r[f"network_tcp-flags-{nm}_count"] = v
    r["network_fragmented-packets"] = w.frag
    r["network_fragmentation-score"] = w.frag / w.n
    r["network_interval-packets"] = (w.ms_last - w.ms_first) / (w.n - 1) if w.n > 1 else 0.0
    for key, s, d in (("ips", w.ips_s, w.ips_d), ("macs", w.macs_s, w.macs_d),
                      ("ports", w.ports_s, w.ports_d), ("protocols", w.pro_s, w.pro_d)):
        allc = s + d
        r[f"network_{key}_all"] = fmt_list(allc, cap)
        r[f"network_{key}_src"] = fmt_list(s, cap)
        r[f"network_{key}_dst"] = fmt_list(d, cap)
        r[f"network_{key}_all_count"] = len(allc)
        r[f"network_{key}_src_count"] = len(s)
        r[f"network_{key}_dst_count"] = len(d)
    # QUIRK 1: resmi veride macs_dst_count == len(macs_src)
    r["network_macs_dst_count"] = r["network_macs_src_count"]
    # resmi veride protocols_src = cihazin gonderdigi, protocols_dst = cihazin aldigi paketlerin protokolleri
    return r


# ----------------------------------------------------------------------------- etiketler
def labels_2025(fname):
    stem = os.path.splitext(os.path.basename(fname))[0]
    parts = stem.split("_")
    if parts[0] == "attack" and len(parts) >= 4:
        return dict(label_full=stem, label1="attack", label2=parts[1], label3=parts[2],
                    label4=f"{parts[1]}_{parts[2]}", target="_".join(parts[3:]))
    return dict(label_full=stem, label1="benign", label2="benign", label3="benign", label4="benign", target=None)


# CICIoT2023 saldiri adi -> (2025 kategori, 2025 tarzi saldiri adi)
MAP_2023 = {
    "ddos-ack_fragmentation": ("ddos", "ack-fragmentation"), "ddos-http_flood": ("ddos", "http-flood"),
    "ddos-icmp_flood": ("ddos", "icmp-flood"), "ddos-icmp_fragmentation": ("ddos", "icmp-fragmentation"),
    "ddos-pshack_flood": ("ddos", "pshack-flood"), "ddos-rstfinflood": ("ddos", "rstfin-flood"),
    "ddos-syn_flood": ("ddos", "syn-flood"), "ddos-slowloris": ("ddos", "slowloris"),
    "ddos-synonymousip_flood": ("ddos", "synonymousip-flood"), "ddos-tcp_flood": ("ddos", "tcp-flood"),
    "ddos-udp_flood": ("ddos", "udp-flood"), "ddos-udp_fragmentation": ("ddos", "udp-fragmentation"),
    "dos-http_flood": ("dos", "http-flood"), "dos-syn_flood": ("dos", "syn-flood"),
    "dos-tcp_flood": ("dos", "tcp-flood"), "dos-udp_flood": ("dos", "udp-flood"),
    "mirai-greeth_flood": ("malware", "mirai-greeth-flood"), "mirai-greip_flood": ("malware", "mirai-greip-flood"),
    "mirai-udpplain": ("malware", "mirai-udpplain"),
    "recon-hostdiscovery": ("recon", "host-discovery"), "recon-osscan": ("recon", "os-scan"),
    "recon-pingsweep": ("recon", "ping-sweep"), "recon-portscan": ("recon", "port-scan"),
    "vulnerabilityscan": ("recon", "vulnerability-scan"),
    "dns_spoofing": ("mitm", "dns-spoofing"), "mitm-arpspoofing": ("mitm", "arp-spoofing"),
    "dictionarybruteforce": ("bruteforce", "dictionary"),
    "sqlinjection": ("web", "sql-injection"), "xss": ("web", "xss"), "commandinjection": ("web", "command-injection"),
    "browserhijacking": ("web", "browser-hijacking"), "uploading_attack": ("web", "uploading-attack"),
    "backdoor_malware": ("web", "backdoor-malware"),
}


def labels_2023(fname):
    stem = os.path.splitext(os.path.basename(fname))[0]
    base = re.sub(r"\d+$", "", stem.lower())  # parca numarasini at (DDoS-ICMP_Flood7 -> ddos-icmp_flood)
    if base.startswith("benign"):
        return dict(label_full=stem.lower(), label1="benign", label2="benign", label3="benign", label4="benign", target=None)
    cat, name = MAP_2023.get(base, ("unknown", base))
    return dict(label_full=stem.lower(), label1="attack", label2=cat, label3=name, label4=f"{cat}_{name}", target=None)


# ----------------------------------------------------------------------------- ana akis
def fixed_cols(lab, name, mac, s, e):
    r = dict(device_name=name, device_mac=mac,
             label_full=lab["label_full"], label1=lab["label1"], label2=lab["label2"],
             label3=lab["label3"], label4=lab["label4"],
             timestamp=f"{iso(s)}_{iso(e)}", timestamp_start=iso(s), timestamp_end=iso(e))
    r.update({"log_data-ranges_avg": 0.0, "log_data-ranges_max": 0.0, "log_data-ranges_min": 0.0,
              "log_data-ranges_std_deviation": 0.0, "log_data-types": "[]", "log_data-types_count": 0,
              "log_interval-messages": 0.0, "log_messages_count": 0})
    return r


def find_tshark(t):
    import shutil
    if t and t != "tshark":
        return t
    p = shutil.which("tshark")
    if p:
        return p
    for c in (r"C:\Program Files\Wireshark\tshark.exe", r"C:\Program Files (x86)\Wireshark\tshark.exe",
              "/Applications/Wireshark.app/Contents/MacOS/tshark"):
        if os.path.exists(c):
            return c
    sys.exit("tshark bulunamadi. Wireshark'i kurun (tshark secenegi isaretli) veya --tshark ile yolunu verin.")


LAG = 5  # pencere; bu kadar geride kalan pencereler kapatilip diske yazilir (paketler zamana gore sirali gelir)


def run(pcap, devices, out_path, label_mode, target_only, window_s, cap, keep_empty_devices, tshark, skip_empty=False, exclude=(), victims_only=False, attack_windows_only=False):
    lab = labels_2025(pcap) if label_mode == "2025" else labels_2023(pcap)
    if lab["label2"] == "unknown":
        print(f"[uyari] etiket eslemesi bulunamadi: {os.path.basename(pcap)} -> label2=unknown", file=sys.stderr)
    name_by_mac = dict(devices)
    if target_only and lab.get("target"):
        tgt = set(lab["target"].replace("--", ",").split(","))
        name_by_mac = {m: n for m, n in name_by_mac.items() if n in tgt}
    for m in exclude:
        name_by_mac.pop(m, None)
    macset = set(name_by_mac)
    attackers = set(exclude)
    victims = set()
    victims_only = victims_only and lab["label1"] == "attack" and bool(attackers)
    attack_windows_only = attack_windows_only and lab["label1"] == "attack" and bool(attackers)
    attk = {}               # (mac, win_idx) -> saldirganla alisveris edilen paket sayisi
    W = window_s * 1000

    cmd = [tshark, "-n", "-r", pcap, "-T", "fields", "-E", "separator=/t", "-E", "occurrence=a", "-E", "aggregator=,"]
    for f in TSHARK_FIELDS:
        cmd += ["-e", f]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            encoding="utf-8", errors="replace", bufsize=1 << 20)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".part"
    fh = open(tmp, "w", newline="", encoding="utf-8")
    wr = csv.DictWriter(fh, fieldnames=COLUMNS)
    wr.writeheader()

    pending = {}            # win_idx -> {mac: Win}
    written = set()         # (mac, win_idx) dolu yazilan pencereler
    seen = set()
    start_ms = last_ms = None
    flushed_upto = -1       # bu indekse kadar (dahil) pencereler kapandi
    late = rows = npk = 0

    def flush(upto):
        nonlocal rows, flushed_upto
        for wi in sorted(k for k in pending if k <= upto):
            for mac, ww in sorted(pending[wi].items(), key=lambda kv: name_by_mac[kv[0]]):
                s = start_ms + wi * W
                ap_ = attk.get((mac, wi), 0)
                if attack_windows_only and ap_ == 0:
                    written.add((mac, wi)); continue   # saldiri dosyasi ama bu pencerede saldirgan trafigi yok
                r = fixed_cols(lab, name_by_mac[mac], mac, s, s + W)
                r.update(win_row(ww, cap)); r["attacker_packets"] = ap_
                wr.writerow(r); rows += 1
                written.add((mac, wi))
            del pending[wi]
        flushed_upto = max(flushed_upto, upto)

    for line in proc.stdout:
        c = line.rstrip("\n").split("\t")
        if len(c) < len(TSHARK_FIELDS):
            c += [""] * (len(TSHARK_FIELDS) - len(c))
        try:
            ms = ms_of(c[0])
        except ValueError:
            continue
        npk += 1
        if start_ms is None:
            start_ms = ms
        if last_ms is None or ms > last_ms:
            last_ms = ms
        wi = (ms - start_ms) // W
        if wi > flushed_upto + LAG:
            flush(wi - LAG)
        esrc, edst = first(c[F["eth.src"]]).lower(), first(c[F["eth.dst"]]).lower()
        if esrc in attackers and edst in macset:
            victims.add(edst)
            if wi >= 0: attk[(edst, wi)] = attk.get((edst, wi), 0) + 1
        elif edst in attackers and esrc in macset:
            victims.add(esrc)
            if wi >= 0: attk[(esrc, wi)] = attk.get((esrc, wi), 0) + 1
        if not (esrc in macset or edst in macset):
            continue
        if wi < 0 or wi <= flushed_upto:
            late += 1
            continue
        tcplen = fnum(c[F["tcp.len"]])
        mf, fo = fnum(c[F["ip.flags.mf"]]), fnum(c[F["ip.frag_offset"]])
        p = dict(
            ms=ms, flen=fnum(c[F["frame.len"]]), td=fnum(c[F["frame.time_delta"]]),
            iplen=fnum(c[F["ip.len"]]), hl=fnum(c[F["ip.hdr_len"]]), ttl=fnum(c[F["ip.ttl"]]),
            ipfl=fhex(c[F["ip.flags"]]), tcpfl=fhex(c[F["tcp.flags"]]),
            win=fnum(c[F["tcp.window_size_value"]]), mss=fnum(c[F["tcp.options.mss_val"]]),
            pl=tcplen if tcplen is not None else fnum(c[F["udp.length"]]),
            frag=(mf == 1) or (fo is not None and fo > 0),
            ipsrc=first(c[F["ip.src"]]) or first(c[F["arp.src.proto_ipv4"]]),
            ipdst=first(c[F["ip.dst"]]) or first(c[F["arp.dst.proto_ipv4"]]),
            esrc=esrc, edst=edst,
            sport=first(c[F["tcp.srcport"]]) or first(c[F["udp.srcport"]]),
            dport=first(c[F["tcp.dstport"]]) or first(c[F["udp.dstport"]]),
            proto=proto_label(c[F["frame.protocols"]]),
        )
        slot = pending.setdefault(wi, {})
        for mac, is_out in ((esrc, True), (edst, False)):
            if mac in macset and not (mac == esrc == edst and not is_out):
                seen.add(mac)
                ww = slot.get(mac)
                if ww is None:
                    ww = slot[mac] = Win()
                add_packet(ww, p, is_out)
    proc.wait()
    if start_ms is None:
        fh.close(); os.replace(tmp, out_path)
        print(f"[uyari] bos veya okunamayan pcap: {pcap}", file=sys.stderr)
        return 0
    nwin = max(1, (last_ms - start_ms) // W)
    for wi in list(pending):            # son tam olmayan pencereyi (>= nwin) at, resmi veriyle ayni
        if wi >= nwin:
            del pending[wi]
    flush(nwin - 1)
    # bos pencereler (paket olmayan saniyeler) -> 0 degerli satir, resmi 2025 verisindeki gibi
    macs_out = [] if skip_empty else sorted(macset if keep_empty_devices else seen, key=lambda m: name_by_mac[m])
    empty = win_row(None, cap)
    for mac in macs_out:
        for i in range(nwin):
            if (mac, i) not in written:
                s = start_ms + i * W
                r = fixed_cols(lab, name_by_mac[mac], mac, s, s + W); r.update(empty); r["attacker_packets"] = 0
                wr.writerow(r); rows += 1
    fh.close()
    if victims_only:
        # saldiri dosyasi: yalnizca saldirganla paket alisverisi olan (kurban) cihazlarin satirlari
        tmp2 = out_path + ".part2"; rows = 0
        with open(tmp, newline="", encoding="utf-8") as fi, open(tmp2, "w", newline="", encoding="utf-8") as fo:
            rd = csv.DictReader(fi); w2 = csv.DictWriter(fo, fieldnames=COLUMNS); w2.writeheader()
            for r in rd:
                if r["device_mac"] in victims:
                    w2.writerow(r); rows += 1
        os.remove(tmp); tmp = tmp2
        print(f"{os.path.basename(pcap)}: kurban cihaz sayisi {len(victims)}", file=sys.stderr)
    os.replace(tmp, out_path)
    if late:
        print(f"[uyari] {os.path.basename(pcap)}: zaman sirasi bozuk {late} paket atlandi", file=sys.stderr)
    return rows


def _job(args):
    pcap, devs, out, mode, tgt, win, cap, keep, tshark, skip, excl, vo, awo = args
    import time
    t = time.time()
    try:
        n = run(pcap, devs, out, mode, tgt, win, cap, keep, tshark, skip, excl, vo, awo)
        return pcap, n, time.time() - t, None
    except Exception as e:  # noqa
        return pcap, 0, time.time() - t, repr(e)


def run_dir(pcap_dir, devs, out_dir, mode, tgt, win, cap, keep, tshark, workers, skip=False, excl=(), vo=False, awo=False):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import time
    files = []
    for root, _, names in os.walk(pcap_dir):
        for n in names:
            if n.lower().endswith((".pcap", ".pcapng", ".cap")):
                files.append(os.path.join(root, n))
    files.sort(key=lambda p: os.path.getsize(p))   # kucukten buyuge: ilk sonuclar hizli gelir
    jobs = []
    for p in files:
        out = os.path.join(out_dir, os.path.splitext(os.path.basename(p))[0] + ".csv")
        if os.path.exists(out):
            print(f"[atla] zaten var: {out}")
            continue
        jobs.append((p, devs, out, mode, tgt, win, cap, keep, tshark, skip, excl, vo, awo))
    print(f"{len(jobs)} dosya islenecek, {workers} paralel is.")
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "_log.txt"), "a", encoding="utf-8")
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for f in as_completed(futs):
            pcap, n, dt, err = f.result(); done += 1
            msg = (f"[{done}/{len(jobs)}] {os.path.basename(pcap)}: " +
                   (f"HATA {err}" if err else f"{n} satir, {dt/60:.1f} dk") +
                   f"  (toplam {(time.time()-t0)/60:.1f} dk)")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()


def load_devices(path):
    out = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            out.append((r["device_mac"].strip().lower(), r["device_name"].strip()))
    return out


def load_attackers(path):
    out = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if (r.get("role") or "").strip().lower() == "attacker":
                out.append(r["device_mac"].strip().lower())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pcap", required=True, help="tek pcap dosyasi VEYA pcap klasoru (alt klasorler dahil)")
    ap.add_argument("--devices", required=True, help="device_name,device_mac CSV")
    ap.add_argument("--out", required=True, help="tek dosyada cikti CSV; klasor modunda cikti klasoru")
    ap.add_argument("--label-mode", choices=["2023", "2025"], default="2023")
    ap.add_argument("--target-only", action="store_true", help="2025: sadece dosya adindaki hedef cihaz(lar)")
    ap.add_argument("--window", type=int, default=1, help="pencere (saniye), varsayilan 1")
    ap.add_argument("--list-cap", type=int, default=1000, help="liste kolonlari icin eleman siniri (0=sinirsiz)")
    ap.add_argument("--keep-empty-devices", action="store_true",
                    help="dosyada hic paketi olmayan cihazlar icin de (tamami 0) satir yaz")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="klasor modunda paralel is sayisi (varsayilan: cekirdek-1)")
    ap.add_argument("--skip-empty", action="store_true",
                    help="paket olmayan saniyeler icin 0 satir YAZMA (2023'teki uzun bosluklu kayitlar icin onerilir)")
    ap.add_argument("--include-attackers", action="store_true",
                    help="devices CSV'de role=attacker olan cihazlari da dahil et (varsayilan: haric, 2025'teki gibi)")
    ap.add_argument("--attack-windows-only", action="store_true",
                    help="saldiri dosyalarinda yalnizca saldirganla paket alisverisi olan pencereleri yaz (etiket gurultusunu azaltir)")
    ap.add_argument("--all-devices", action="store_true",
                    help="saldiri dosyalarinda TUM cihazlarin satirlarini yaz (varsayilan 2023: sadece kurbanlar)")
    ap.add_argument("--tshark", default="tshark")
    a = ap.parse_args()
    tshark = find_tshark(a.tshark)
    devs = load_devices(a.devices)
    excl = () if a.include_attackers else tuple(load_attackers(a.devices))
    if excl:
        print(f"saldirgan olarak isaretli {len(excl)} cihaz haric tutuluyor (--include-attackers ile dahil edilir)")
    vo = (a.label_mode == "2023") and not a.all_devices
    if os.path.isdir(a.pcap):
        run_dir(a.pcap, devs, a.out, a.label_mode, a.target_only, a.window, a.list_cap,
                a.keep_empty_devices, tshark, a.workers, a.skip_empty, excl, vo, a.attack_windows_only)
    else:
        n = run(a.pcap, devs, a.out, a.label_mode, a.target_only, a.window, a.list_cap,
                a.keep_empty_devices, tshark, a.skip_empty, excl, vo, a.attack_windows_only)
        print(f"{a.pcap}: {n} satir -> {a.out}")


if __name__ == "__main__":
    main()
