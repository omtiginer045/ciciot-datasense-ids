"""scripts/export_results.py testleri.

Kaynaklar repodaki results/*/sonuclar.json, ozet.csv ve models/model_card.json'dur; hata
senaryolarında bunların tmp_path'teki kopyaları değiştirilir. Testlerde sonuç sayısı yazılmaz:
beklenen değerler hep kaynak dosyalardan okunur.
"""
import json
import shutil

import pytest

from ciciot_ids.features import CLASSES
from conftest import REPO_ROOT, load_module

COMMITTED = REPO_ROOT / "app" / "data" / "sonuclar_arayuz.json"


@pytest.fixture(scope="module")
def export():
    return load_module("export_results", REPO_ROOT / "scripts" / "export_results.py")


@pytest.fixture(scope="module")
def built(export):
    return export.build_export(REPO_ROOT / "results", REPO_ROOT / "models")


@pytest.fixture
def sources(tmp_path, export):
    """results/<koşu>/{sonuclar.json, ozet.csv} ve models/model_card.json'un geçici kopyası (kök: tmp_path)."""
    for run in export.RUNS:
        dst = tmp_path / "results" / run
        dst.mkdir(parents=True)
        for name in (export.RESULTS_FILE, export.SUMMARY_FILE):
            if (REPO_ROOT / "results" / run / name).exists():
                shutil.copy(REPO_ROOT / "results" / run / name, dst / name)
    (tmp_path / "models").mkdir()
    shutil.copy(REPO_ROOT / "models" / export.CARD_FILE, tmp_path / "models" / export.CARD_FILE)
    return tmp_path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def build_from(export, root):
    return export.build_export(root / "results", root / "models", root=root)


def numbers(obj):
    """JSON yapısındaki bütün sayılar (bool hariç)."""
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in numbers(v)]
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return [obj]
    return []


# ------------------------------------------------------------------ yapı
def test_structure(built, export):
    assert built["format"] == export.FORMAT
    assert built["classes"] == list(CLASSES)
    assert set(built) >= {"runs", "within_cv", "cross", "missing", "models", "default_models", "samples", "notes"}
    assert list(built["runs"]) == list(export.RUNS)
    assert {r["scenario"] for r in built["within_cv"]} == {export.SCENARIO_WITHIN}
    assert {r["scenario"] for r in built["cross"]} == {export.SCENARIO_CROSS}
    ids = [r["id"] for r in built["within_cv"] + built["cross"]]
    assert len(ids) == len(set(ids))
    for r in built["within_cv"] + built["cross"]:
        assert set(r["scores"]) == set(export.SCORE_KEYS)
        assert list(r["scores"]["per_class_f1"]) == list(CLASSES)
        assert len(r["scores"]["confusion"]) == len(CLASSES)
    for d, model_id in built["default_models"].items():
        assert built["models"][model_id]["dataset"] == d


def test_holdout_kept_apart_from_cv(built, export):
    """Ayrılan kat (tek kat) skoru yalnızca models[..].holdout'ta; 4 katlı sonuçlar within_cv'de."""
    for r in built["within_cv"]:
        assert "holdout" not in r
    within_ids = {r["id"] for r in built["within_cv"]}
    for m in built["models"].values():
        h = m["holdout"]
        assert set(h["scores"]) == set(export.SCORE_KEYS)
        assert h["fold"] not in h["train_folds"]
        assert h["comparable_cv"] is None or h["comparable_cv"] in within_ids
    assert "holdout_vs_cv" in built["notes"]


def test_comparable_cv_matches_training_data(built):
    """comparable_cv, aynı veri seti + model + sınıf dağılımıyla yapılmış 4 katlı sonucu gösterir."""
    within = {r["id"]: r for r in built["within_cv"]}
    for m in built["models"].values():
        cid = m["holdout"]["comparable_cv"]
        if cid is None:
            continue
        rec = within[cid]
        assert (rec["train"], rec["test"], rec["model"]) == (m["dataset"], m["dataset"], m["model"])
        assert built["runs"][rec["run"]]["class_distribution_2023"] == m["training_data"]["class_distribution"]


# ------------------------------------------------------------------ sayılar kaynakla aynı
def test_result_numbers_equal_source(built, export):
    seen = 0
    for run in export.RUNS:
        data = load(REPO_ROOT / "results" / run / export.RESULTS_FILE)
        for r in data["sonuclar"]:
            target = built["within_cv"] if r["senaryo"] == export.SCENARIO_WITHIN else built["cross"]
            matches = [x for x in target
                       if (x["model"], x["train"], x["test"]) == (r["model"], r["egitim"], r["test"])
                       and f"results/{run}/{export.RESULTS_FILE}" in [x["source"], *x["also_in"]]]
            assert len(matches) == 1, (run, r["senaryo"], r["model"], r["egitim"], r["test"])
            assert matches[0]["scores"] == {k: r[k] for k in export.SCORE_KEYS}
            seen += 1
    exported = sum(1 + len(x["also_in"]) for x in built["within_cv"] + built["cross"])
    assert exported == seen                     # her kaynak kaydı tam bir kez temsil edilir


def test_holdout_numbers_equal_card(built, export):
    cards = load(REPO_ROOT / "models" / export.CARD_FILE)["models"]
    assert set(built["models"]) == set(cards)
    for model_id, m in built["models"].items():
        card = cards[model_id]
        assert m["holdout"]["scores"] == {k: card["holdout_scores"][k] for k in export.SCORE_KEYS}
        assert m["holdout"]["fold"] == card["split"]["holdout_fold"]
        assert m["training_data"]["class_distribution"] == card["training_data"]["class_distribution"]
        assert m["holdout"]["support"] == card["training_data"]["holdout_class_distribution"]
        applied = m["training_data"]["benign_sample_applied"]
        assert applied == (card["training_data"]["class_distribution"]["benign"]
                           == card["training_data"]["benign_sample"])


def test_no_number_without_source(built, export):
    """Çıktıdaki her sayı bir kaynak dosyada geçer ya da karışıklık matrisi satır toplamıdır."""
    allowed = set()
    cards = load(REPO_ROOT / "models" / export.CARD_FILE)
    allowed.update(numbers(cards))
    for run in export.RUNS:
        data = load(REPO_ROOT / "results" / run / export.RESULTS_FILE)
        allowed.update(numbers(data))
        for r in data["sonuclar"]:
            allowed.update(sum(row) for row in r["confusion"])
    extra = [n for n in numbers(built) if n not in allowed]
    assert extra == []


def test_missing_within_is_flagged(built):
    """4 katlı set içi sonucu olmayan veri seti (bkz. CLAUDE.md: 2025→2025 yok) uydurulmaz, eksik yazılır."""
    have = {r["train"] for r in built["within_cv"] if r["train"] == r["test"]}
    datasets = {m["dataset"] for m in built["models"].values()}
    datasets |= {r["train"] for r in built["cross"]} | {r["test"] for r in built["cross"]}
    assert {m["train"] for m in built["missing"]} == datasets - have
    for m in built["missing"]:
        assert m["train"] == m["test"]
        assert not any(r["train"] == r["test"] == m["train"] for r in built["within_cv"])


def test_committed_file_is_up_to_date(built):
    """Repodaki app/data/sonuclar_arayuz.json, kaynaklardan yeniden üretilenle aynı olmalı."""
    assert COMMITTED.exists(), "app/data/sonuclar_arayuz.json yok: python scripts/export_results.py"
    assert load(COMMITTED) == built, "Sonuç JSON'u eski: python scripts/export_results.py ile yeniden üretin"


# ------------------------------------------------------------------ main + hatalar
def test_main_writes_file(tmp_path, export, built):
    out = tmp_path / "app" / "sonuc.json"
    assert export.main(["--out", str(out)]) == 0
    assert load(out) == built
    assert out.read_bytes().endswith(b"}\n") and b"\r\n" not in out.read_bytes()


def test_output_refused_under_results(sources, export, capsys):
    out = sources / "results" / "arayuz.json"
    code = export.main(["--results", str(sources / "results"), "--models", str(sources / "models"),
                        "--out", str(out)])
    assert code == 1 and not out.exists()
    assert "results/" in capsys.readouterr().err


def test_missing_results_file(sources, export, capsys):
    missing = sources / "results" / "tum_veri" / export.RESULTS_FILE
    missing.unlink()
    with pytest.raises(export.ExportError, match="Sonuç dosyası.*tum_veri.*bulunamadı"):
        build_from(export, sources)
    code = export.main(["--results", str(sources / "results"), "--models", str(sources / "models"),
                        "--out", str(sources / "out.json")])
    assert code == 1 and not (sources / "out.json").exists()
    assert "HATA" in capsys.readouterr().err


def test_missing_card(sources, export):
    (sources / "models" / export.CARD_FILE).unlink()
    with pytest.raises(export.ExportError, match="Model kartı bulunamadı"):
        build_from(export, sources)


def test_invalid_json(sources, export):
    (sources / "results" / "benign_150k" / export.RESULTS_FILE).write_text("{", encoding="utf-8")
    with pytest.raises(export.ExportError, match="geçersiz JSON"):
        build_from(export, sources)


def test_sources_are_relative(sources, export):
    data = build_from(export, sources)
    for r in data["within_cv"] + data["cross"]:
        assert r["source"].startswith("results/") and r["source"].endswith(export.RESULTS_FILE)
    assert all(m["source"] == f"models/{export.CARD_FILE}" for m in data["models"].values())


def test_conflicting_duplicate_detected(sources, export, built):
    """Aynı deney iki dosyada (ör. benign_150k ve capraz_150k set içi) farklı skor verirse hata."""
    dup = next((r for r in built["within_cv"] + built["cross"] if r["also_in"]), None)
    if dup is None:
        pytest.skip("kaynaklarda iki dosyada geçen deney yok")
    path = sources / dup["also_in"][0]
    data = load(path)
    rec = next(r for r in data["sonuclar"] if (r["senaryo"], r["model"], r["egitim"], r["test"])
               == (dup["scenario"], dup["model"], dup["train"], dup["test"]))
    rec["accuracy"] = rec["accuracy"] / 2
    save(path, data)
    (path.parent / export.SUMMARY_FILE).unlink(missing_ok=True)        # ozet.csv denetimine takılmasın
    with pytest.raises(export.ExportError, match="farklı sonuç"):
        build_from(export, sources)


def test_summary_csv_mismatch(sources, export):
    path = sources / "results" / "capraz_150k" / export.RESULTS_FILE
    data = load(path)
    data["sonuclar"][-1]["macro_f1"] = data["sonuclar"][-1]["macro_f1"] / 2
    save(path, data)
    with pytest.raises(export.ExportError, match="ozet.csv ile sonuclar.json farklı"):
        build_from(export, sources)


def test_confusion_order_checked(sources, export):
    """Karışıklık matrisi satırlarının sırası değişirse (sınıf dağılımı tutmaz) hata."""
    path = sources / "models" / export.CARD_FILE
    cards = load(path)
    card = next(iter(cards["models"].values()))
    conf = card["holdout_scores"]["confusion"]
    conf[0], conf[1] = conf[1], conf[0]
    save(path, cards)
    with pytest.raises(export.ExportError, match="satır toplamları"):
        build_from(export, sources)


def test_class_order_checked(sources, export):
    path = sources / "results" / "benign_150k" / export.RESULTS_FILE
    data = load(path)
    data["siniflar"] = sorted(data["siniflar"])
    save(path, data)
    with pytest.raises(export.ExportError, match="sınıf sırası"):
        build_from(export, sources)
