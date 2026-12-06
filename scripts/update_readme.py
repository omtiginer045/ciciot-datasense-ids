#!/usr/bin/env python3
"""README.md'nin otomatik bölümlerini koddan ve arayüz sonuç JSON'undan üretir.

README'de `<!-- ad:basla -->` ile `<!-- ad:bitir -->` işaretleri arasındaki metin bu betikle yazılır;
elle düzenlenmez. README'nin geri kalanı elle yazılır ve betik ona dokunmaz.

Bölümler (hepsi arayüzle aynı kaynaktan, böylece README ile arayüz çelişmez):
  - kunye:          proje künyesi (`app/common.py`: STUDENT, ADVISOR, UNIVERSITY ...; Hakkında sayfası)
  - sayfalar:       arayüz sayfaları (`common.PAGES`)
  - sonuc-tablosu:  yön × algoritma sonuç tablosu (`common.cross_summary_table`; Çapraz karşılaştırma
                    sayfasındaki özet tabloyla aynı), sonucu olmayan deneyler ve notlar
                    (`app/data/sonuclar_arayuz.json`). Sonuç sayısı elle yazılmaz.
  - kaynaklar:      veri seti sayfaları, atıflar, DOI'ler ve yazılım atıfları (`common.DATASET_SOURCES`,
                    `SOFTWARE_REFERENCES`; Hakkında sayfası)
  - yz-beyani:      yapay zekâ kullanım beyanı (`common.AI_STATEMENT`; Hakkında sayfası)

Sonuç JSON'u (`scripts/export_results.py`) ya da `common.py`'deki metinler değişince yeniden çalıştırılır;
README'nin güncel olduğu `tests/test_readme.py`'de denetlenir.

  .venv\\Scripts\\python.exe scripts\\update_readme.py           (README'yi günceller)
  .venv\\Scripts\\python.exe scripts\\update_readme.py --check   (yalnızca denetler; güncel değilse 1)
"""
import argparse
import sys
from pathlib import Path

from streamlit import logger as st_logger

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:          # arayüzün ortak modülü (common.py) paket değil
    sys.path.insert(0, str(APP_DIR))
# common.py Streamlit önbellek süsleyicilerini kullanır; Streamlit dışında çalışınca her biri için
# "No runtime found" uyarısı yazılmasın.
st_logger.set_log_level("error")

import common  # noqa: E402
from ciciot_ids.evaluate import N_SPLITS  # noqa: E402

README = REPO_ROOT / "README.md"
BLOCKS = ("kunye", "sayfalar", "sonuc-tablosu", "kaynaklar", "yz-beyani")
DROPPED_COLUMNS = ("Kaynak",)             # kaynak dosyalar tablonun altında, bağlantıyla verilir


class ReadmeError(RuntimeError):
    pass


def markers(name: str) -> tuple[str, str]:
    return f"<!-- {name}:basla -->", f"<!-- {name}:bitir -->"


def link(path: str) -> str:
    """Repo köküne göre göreli Markdown bağlantısı (GitHub'da çalışır)."""
    return f"[`{path}`]({path})"


def cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(rows: list[dict], right: tuple[str, ...] = ()) -> str:
    columns = list(rows[0])
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---:" if c in right else "---" for c in columns) + " |"]
    lines += ["| " + " | ".join(cell(row[c]) for c in columns) + " |" for row in rows]
    return "\n".join(lines)


def identity_block() -> str:
    return "\n".join([
        f"- **Tür:** {common.PROJECT_KIND}",
        f"- **Öğrenci:** {common.STUDENT}",
        f"- **Danışman:** {common.ADVISOR}",
        f"- **Bölüm:** {common.UNIVERSITY}, {common.FACULTY}, {common.DEPARTMENT}",
    ])


def pages_block() -> str:
    return markdown_table([{"Sayfa": spec.title, "Ne gösterir": spec.summary} for spec in common.PAGES])


def results_block(results: dict) -> str:
    table = common.cross_summary_table(results).drop(columns=list(DROPPED_COLUMNS))
    rows = table.to_dict("records")
    parts = [
        markdown_table(rows, right=("Makro F1", "İkili F1", "Doğruluk", "Test satırı")),
        f"F1 ve doğruluk 0–1 arasındadır (1 en iyisi). **Set içi:** aynı veri setinde {N_SPLITS} katlı zaman "
        f"bloklu grup çapraz doğrulama ({N_SPLITS} katın birlikte skoru). **Çapraz:** bir setin tamamıyla "
        f"eğitim, öteki setin tamamında test.",
    ]

    used = [common.HEADLINE_RUNS[s] for s in (common.SCENARIO_WITHIN, common.SCENARIO_CROSS)]
    sources = []
    for run_id in dict.fromkeys(used):
        run = results["runs"].get(run_id)
        if run is None:
            raise ReadmeError(f"Sonuç JSON'unda koşu yok: {run_id}")
        benign = run["class_distribution_2023"]["benign"]
        sources.append(f"- `{run_id}`: {run['description']}. CICIoT2023 tarafı {common.fmt_int(run['rows_2023'])} "
                       f"satır (benign {common.fmt_int(benign)}). Kaynak: {link(run['source'])}")
    parts.append("Gösterilen koşular (hepsi [`app/data/sonuclar_arayuz.json`](app/data/sonuclar_arayuz.json) "
                 "üzerinden):\n\n" + "\n".join(sources))

    notes = [f"- **{common.direction_label(m['scenario'], m['train'], m['test'])}: {common.NO_RESULT}.** "
             f"{m['note']}" for m in results["missing"]]
    notes += [f"- {results['notes'][key]}" for key in ("cross_models", "cross_report_difference")
              if results["notes"].get(key)]
    if notes:
        parts.append("\n".join(notes))

    comment = common.generalization_comment(common.headline_rows(results))
    if comment:
        parts.append(comment)
    return "\n\n".join(parts)


def sources_block() -> str:
    parts = [f"İki veri seti de **{common.DATASET_PUBLISHER}** tarafından yayımlanmıştır. Resmî sayfalar veri "
             f"setini kullananlardan aşağıdaki makalelere atıf yapmalarını ister."]
    for src in common.DATASET_SOURCES:
        parts.append(f"**{common.dataset_label(src.dataset)}**\n\n"
                     f"- Resmî sayfa (indirme): <{src.page_url}>\n"
                     f"- Bu projedeki rolü: {src.role}\n"
                     f"- Atıf: {src.citation} <{common.doi_url(src.doi)}>")
    parts.append("**Yazılım atıfları**\n\n" + "\n".join(f"- {ref}" for ref in common.SOFTWARE_REFERENCES))
    return "\n\n".join(parts)


def build_blocks(results: dict) -> dict[str, str]:
    return {
        "kunye": identity_block(),
        "sayfalar": pages_block(),
        "sonuc-tablosu": results_block(results),
        "kaynaklar": sources_block(),
        "yz-beyani": common.AI_STATEMENT,
    }


def fill(text: str, blocks: dict[str, str]) -> str:
    """İşaretler arasını bloklarla değiştirir; işaret eksik, yinelenmiş ya da ters sıradaysa ReadmeError."""
    for name, body in blocks.items():
        start, end = markers(name)
        if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
            raise ReadmeError(f"README'de '{start}' ve '{end}' işaretleri birer kez ve bu sırayla olmalı")
        i, j = text.index(start) + len(start), text.index(end)
        text = text[:i] + "\n" + body.strip("\n") + "\n" + text[j:]
    return text


def render(text: str, results_path: Path = common.RESULTS_JSON) -> str:
    try:
        results = common.read_results(results_path)
    except common.AppDataError as exc:
        raise ReadmeError(str(exc)) from exc
    return fill(text, build_blocks(results))


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="README.md'nin otomatik bölümlerini koddan ve sonuç JSON'undan üretir.")
    ap.add_argument("--readme", default=str(README), help="README dosyası (varsayılan: README.md)")
    ap.add_argument("--results", default=str(common.RESULTS_JSON),
                    help="arayüz sonuç JSON'u (varsayılan: app/data/sonuclar_arayuz.json)")
    ap.add_argument("--check", action="store_true", help="yalnızca denetle; README güncel değilse 1 ile çık")
    a = ap.parse_args(argv)
    a.readme = Path(a.readme).expanduser().resolve()
    a.results = Path(a.results).expanduser().resolve()
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        if not a.readme.exists():
            raise ReadmeError(f"README bulunamadı: {a.readme}")
        current = a.readme.read_text(encoding="utf-8")       # satır sonları LF'ye çevrilerek okunur
        new = render(current, a.results)
    except ReadmeError as e:
        print(f"HATA: {e}", file=sys.stderr)
        return 1
    if a.check:
        if new != current:
            print("README güncel değil. Güncellemek için repo klasöründe: python scripts/update_readme.py",
                  file=sys.stderr)
            return 1
        print("README güncel.")
        return 0
    if new == current:
        print(f"Değişiklik yok: {a.readme}")
        return 0
    a.readme.write_text(new, encoding="utf-8", newline="\n")
    print(f"Yazıldı: {a.readme} ({', '.join(BLOCKS)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
