"""README.md: otomatik bölümlerinin güncelliği (`scripts/update_readme.py`), bağlantıların repoda olması,
Hakkında sayfasıyla tutarlılık (künye, atıflar, yapay zekâ beyanı) ve komutlardaki seçeneklerin gerçekten
var olması.

Beklenen değerler koddan (`common.py`, `ciciot_ids`) okunur; testte sabit sayı yazılmaz.
"""
import re
import sys

import pytest

from ciciot_ids.data import BLOCK_SIZE
from ciciot_ids.evaluate import N_SPLITS, SPLIT_SEED
from ciciot_ids.features import CLASSES, FEATURES
from conftest import REPO_ROOT, load_module

APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

README = REPO_ROOT / "README.md"
IMAGE_DIR = REPO_ROOT / "docs" / "img"
MAX_IMAGE_KB = 250
# [metin](hedef) ve ![alt](hedef); hedefte boşluk yok
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
SCRIPT_RE = re.compile(r"((?:scripts|experiments|extractor)[\\/][\w.]+\.py)")
OPTION_RE = re.compile(r"(?<![\w-])(--[a-z][\w-]*)")


@pytest.fixture(scope="module")
def update_readme():
    return load_module("update_readme", REPO_ROOT / "scripts" / "update_readme.py")


@pytest.fixture(scope="module")
def text() -> str:
    return README.read_text(encoding="utf-8")


def code_blocks(text: str) -> list[str]:
    return re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S)


def test_readme_is_up_to_date(update_readme, text):
    """Otomatik bölümler sonuç JSON'u ve common.py ile aynı (değilse: python scripts/update_readme.py)."""
    assert update_readme.render(text) == text, "README güncel değil: python scripts/update_readme.py"


def test_every_block_is_filled(update_readme, text):
    for name in update_readme.BLOCKS:
        start, end = update_readme.markers(name)
        body = text[text.index(start) + len(start):text.index(end)]
        assert body.strip(), name


def test_fill_rejects_missing_or_repeated_markers(update_readme):
    start, end = update_readme.markers("kunye")
    with pytest.raises(update_readme.ReadmeError):
        update_readme.fill("işaret yok", {"kunye": "x"})
    with pytest.raises(update_readme.ReadmeError):
        update_readme.fill(f"{start}{end}{start}{end}", {"kunye": "x"})
    with pytest.raises(update_readme.ReadmeError):
        update_readme.fill(f"{end}{start}", {"kunye": "x"})
    once = update_readme.fill(f"a\n{start}\neski\n{end}\nb", {"kunye": "yeni"})
    assert once == f"a\n{start}\nyeni\n{end}\nb"
    assert update_readme.fill(once, {"kunye": "yeni"}) == once


def test_main_check_and_write(update_readme, tmp_path, text):
    """--check güncel olmayan README'de 1 döner ve dosyaya yazmaz; yazma modu LF ile günceller."""
    start, end = update_readme.markers("kunye")
    stale = text.replace(update_readme.identity_block(), "eski künye")
    path = tmp_path / "README.md"
    path.write_bytes(stale.encode("utf-8"))
    assert update_readme.main(["--readme", str(path), "--check"]) == 1
    assert path.read_bytes() == stale.encode("utf-8")
    assert update_readme.main(["--readme", str(path)]) == 0
    assert path.read_bytes() == text.encode("utf-8")       # aynı içerik, satır sonları LF
    assert update_readme.main(["--readme", str(path), "--check"]) == 0
    assert start in text and end in text


def test_main_reports_missing_results(update_readme, tmp_path):
    path = tmp_path / "README.md"
    path.write_text(README.read_text(encoding="utf-8"), encoding="utf-8")
    assert update_readme.main(["--readme", str(path), "--results", str(tmp_path / "yok.json")]) == 1


def test_links_point_to_existing_files(text):
    """Göreli bağlantılar (dosya ve klasör) repoda var; GitHub'da çalışsın diye göreli yol."""
    targets = [t for t in LINK_RE.findall(text) if not t.startswith(("http://", "https://", "mailto:", "#"))]
    assert targets
    missing = [t for t in targets if not (REPO_ROOT / t.split("#", 1)[0]).exists()]
    assert not missing, f"README'de bağlantısı olan ama repoda olmayan: {missing}"
    absolute = [t for t in targets if t.startswith("/") or re.match(r"^[A-Za-z]:", t)]
    assert not absolute


def test_images_are_small(text):
    images = [t for t in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text)]
    assert images, "README'de ekran görüntüsü yok"
    for image in images:
        path = REPO_ROOT / image
        assert path.parent == IMAGE_DIR and path.suffix == ".png", image
        assert path.stat().st_size <= MAX_IMAGE_KB * 1024, f"{image}: {path.stat().st_size // 1024} KB"


def test_identity_and_sources_match_about_page(text):
    """Künye, veri seti sayfaları, atıflar, DOI'ler ve yazılım atıfları Hakkında sayfasıyla aynı."""
    assert text.startswith(f"# {common.PROJECT_TITLE}\n")
    for value in (common.STUDENT, common.ADVISOR, common.UNIVERSITY, common.FACULTY, common.DEPARTMENT,
                  common.DATASET_PUBLISHER):
        assert value in text
    for src in common.DATASET_SOURCES:
        assert f"<{src.page_url}>" in text
        assert f"{src.citation} <{common.doi_url(src.doi)}>" in text
        assert src.role in text
    for ref in common.SOFTWARE_REFERENCES:
        assert ref in text
    for spec in common.PAGES:
        assert f"| {spec.title} | {spec.summary} |" in text


def test_ai_statement_matches_about_page(text):
    assert common.AI_STATEMENT in text
    assert "Claude Code" in text


def test_method_constants_match_code(text):
    """Yöntem bölümündeki sayılar koddaki sabitlerle aynı."""
    assert f"**{len(FEATURES)} sayısal özniteliği**" in text
    assert f"**{BLOCK_SIZE} pencere bir grup**" in text
    assert f"**{N_SPLITS} kata**" in text
    assert f"`random_state={SPLIT_SEED}`" in text
    assert f"{len(CLASSES)} ortak sınıf" in text
    assert ", ".join(CLASSES) in text.replace("\n", " ")


def test_commands_use_existing_scripts_and_options(text):
    """Kod bloklarındaki betik yolları repoda var; verilen her `--seçenek` o betikte tanımlı."""
    checked = 0
    for block in code_blocks(text):
        for line in block.replace("`\n", " ").splitlines():
            scripts = SCRIPT_RE.findall(line)
            if not scripts:
                continue
            path = REPO_ROOT / scripts[0].replace("\\", "/")
            assert path.exists(), scripts[0]
            source = path.read_text(encoding="utf-8")
            for option in OPTION_RE.findall(line.split(scripts[0], 1)[1]):
                assert f'"{option}"' in source or f"'{option}'" in source, f"{scripts[0]}: {option}"
                checked += 1
    assert checked


def test_no_personal_paths(text):
    """README'deki komutlar başka bilgisayarda da çalışmalı: kullanıcıya özel yol yok."""
    for bad in ("C:\\Users", "C:/Users", "%USERPROFILE%", "ocosk"):
        assert bad not in text


def test_install_commands_present(text):
    """Kurulum, arayüz ve test komutları README'de (repo klasörüne göre göreli)."""
    blocks = "\n".join(code_blocks(text))
    for command in ("-m pip install -r requirements.txt", "-m streamlit run app/main.py", "-m pytest"):
        assert command in blocks
