"""
BÖLÜM 4 — SON KALİTE KONTROL VE 2x SIFIRDAN TEMİZ ÇALIŞTIRMA DOĞRULAYICISI
Aşağıdaki tüm kalite kapılarını otomatik olarak test eder (biri bile geçmezse AssertionError fırlatır):
1. Sıfırdan iki kez temiz klasörde (temp_run_1 ve temp_run_2) Aşama A -> J1 -> J2 -> K çalıştırılır;
   süre sütunları hariç tüm CSV dosyaları ve sayımlar birbirleriyle ve ana proje çıktılarıyla birebir aynı çıkmalıdır.
2. Sayılar: 10 dev, 5 val, 15 test; testte 3 blok x 5 ardışık; boşluk (|i-j|>=6) ve çakışma kuralları assert ile doğrulanır.
3. Kilit dosyaları olmadan test GT okuma fonksiyonu çağrıldığında RuntimeError fırlattığı kanıtlanır.
4. MAE, RMSE, Bias ve Exact-count Accuracy bağımsız olarak yeniden hesaplanıp CSV ile birebir aynı olduğu doğrulanır.
5. Teknik PDF rapor metninde Tablo 1–5 ve Şekil 1–6'nın tamamına atıf yapıldığı ve sayfa sayısının kurala uyduğu doğrulanır.
6. Hiçbir Python veya Notebook dosyasında derin öğrenme kütüphanesi (torch, tensorflow, keras, cellpose, stardist, ultralytics) import edilmediği doğrulanır.
7. GitHub main.ipynb dosyasında gömülü çıktı (outputs) bulunmadığı doğrulanır.
"""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pypdfium2 as pdfium

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stage_a_c_data import SEED, ensure_dataset, validate_selection_dataframe
from src.stage_d_j1_experiments import run_pre_lock_pipeline
from src.stage_j2_lock import run_stage_j2_lock
from src.stage_k_test_eval import run_stage_k_test
from src.test_gt_guarded import read_test_references_after_lock

FORBIDDEN_DL_PACKAGES = {
    "torch", "torchvision", "tensorflow", "keras", "jax", "flax",
    "cellpose", "stardist", "ultralytics", "detectron2", "segmentation_models_pytorch", "monai",
}


def check_no_deep_learning_imports(proj: Path):
    for py_file in proj.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0].lower()
                    assert root_pkg not in FORBIDDEN_DL_PACKAGES, f"Yasaklı DL paketi ({root_pkg}) bulundu: {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_pkg = node.module.split(".")[0].lower()
                assert root_pkg not in FORBIDDEN_DL_PACKAGES, f"Yasaklı DL paketi ({root_pkg}) bulundu: {py_file}"

    nb_path = proj / "main.ipynb"
    assert nb_path.is_file(), "main.ipynb bulunamadı!"
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb_data.get("cells", [])):
        if cell.get("cell_type") == "code":
            assert len(cell.get("outputs", [])) == 0, f"main.ipynb hücre {idx} içinde temizlenmemiş çıktı var!"
            src_txt = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else str(cell.get("source", ""))
            tree = ast.parse(src_txt, filename=f"main.ipynb:cell_{idx}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0].lower() not in FORBIDDEN_DL_PACKAGES
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0].lower() not in FORBIDDEN_DL_PACKAGES


def check_lock_guard_blocks_unlocked_access(dataset_root: Path):
    with tempfile.TemporaryDirectory() as tmpdir:
        blocked = False
        try:
            read_test_references_after_lock(tmpdir, dataset_root)
        except RuntimeError:
            blocked = True
        assert blocked, "Kilit dosyası yokken read_test_references_after_lock hata fırlatmadı!"


def check_independent_metrics(proj: Path):
    df_res = pd.read_csv(proj / "test_results.csv")
    df_sum = pd.read_csv(proj / "test_metrics_summary.csv")
    assert len(df_res) == 15

    for idx_row, pred_col in [(0, "baseline_pred"), (1, "final_pred")]:
        trues = [int(x) for x in df_res["true_count"].tolist()]
        preds = [int(x) for x in df_res[pred_col].tolist()]
        errs = [p - t for p, t in zip(preds, trues)]
        mae = sum(abs(e) for e in errs) / 15.0
        rmse = math.sqrt(sum(e * e for e in errs) / 15.0)
        bias = sum(errs) / 15.0
        exact = sum(1 for e in errs if e == 0) / 15.0

        row = df_sum.iloc[idx_row]
        assert abs(round(mae, 4) - float(row["MAE"])) < 1e-6
        assert abs(round(rmse, 4) - float(row["RMSE"])) < 1e-6
        assert abs(round(bias, 4) - float(row["Bias"])) < 1e-6
        assert abs(round(exact, 4) - float(row["Exact_Count_Accuracy"])) < 1e-6


def check_pdf_report_references(proj: Path):
    pdfs = list(proj.glob("*Teknik_Rapor.pdf"))
    assert len(pdfs) == 1, f"Proje dizininde tam 1 PDF rapor bekleniyordu, bulunan: {pdfs}"
    doc = pdfium.PdfDocument(str(pdfs[0]))
    total_pages = len(doc)
    # Son sayfa Kaynakça; ana metin total_pages - 1 sayfa olmalı ve 6-8 sayfa aralığında kalmalı
    main_pages = total_pages - 1
    assert 6 <= main_pages <= 8, f"Ana metin 6-8 sayfa olmalı, bulunan: {main_pages} (toplam {total_pages})"

    full_text = "\n".join(doc[i].get_textpage().get_text_range() for i in range(total_pages))
    doc.close()
    for t_i in range(1, 6):
        assert f"Tablo {t_i}" in full_text, f"Rapor metninde Tablo {t_i} bulunamadı!"
    for s_i in range(1, 7):
        assert f"Şekil {s_i}" in full_text, f"Rapor metninde Şekil {s_i} bulunamadı!"


def strip_time_cols(df: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in df.columns if "time" not in c.lower() and "sec" not in c.lower()]
    return df[keep].reset_index(drop=True)


def check_two_clean_reruns_identical(proj: Path, dataset_root: Path):
    csv_names = [
        "selected_frames.csv",
        "dev_val_references.csv",
        "experiments.csv",
        "validation_results.csv",
        "test_predictions_locked.csv",
        "test_results.csv",
        "test_metrics_summary.csv",
    ]
    old_env = os.environ.get("FLUO_DATASET_ROOT")
    os.environ["FLUO_DATASET_ROOT"] = str(dataset_root)
    try:
        with tempfile.TemporaryDirectory() as tmp_parent:
            run_dirs = []
            for r_idx in (1, 2):
                r_dir = Path(tmp_parent) / f"clean_run_{r_idx}"
                r_dir.mkdir(parents=True, exist_ok=True)
                run_pre_lock_pipeline(r_dir)
                run_stage_j2_lock(r_dir)
                run_stage_k_test(r_dir)
                run_dirs.append(r_dir)

            for cname in csv_names:
                df_orig = strip_time_cols(pd.read_csv(proj / cname))
                df_r1 = strip_time_cols(pd.read_csv(run_dirs[0] / cname))
                df_r2 = strip_time_cols(pd.read_csv(run_dirs[1] / cname))
                pd.testing.assert_frame_equal(df_r1, df_r2, check_dtype=False)
                pd.testing.assert_frame_equal(df_orig, df_r1, check_dtype=False)
                print(f"  [2x TEMİZ KOŞU BİREBİR AYNI] {cname} ({len(df_orig)} satır)")
    finally:
        if old_env is None:
            os.environ.pop("FLUO_DATASET_ROOT", None)
        else:
            os.environ["FLUO_DATASET_ROOT"] = old_env


def run_all_quality_gates(project_dir: str | Path | None = None):
    proj = Path(project_dir or Path(__file__).resolve().parent.parent).resolve()
    dataset_root = ensure_dataset(proj)

    print("1/6 Seçim ve boşluk kuralları doğrulanıyor...")
    df_sel = pd.read_csv(proj / "selected_frames.csv", dtype={"sequence": str})
    validate_selection_dataframe(df_sel, dataset_root, expected_seed=SEED)

    print("2/6 Kilit öncesi 02_GT erişim engeli test ediliyor...")
    check_lock_guard_blocks_unlocked_access(dataset_root)

    print("3/6 Metrikler bağımsız saf-Python formülleriyle yeniden doğrulanıyor...")
    check_independent_metrics(proj)

    print("4/6 Derin öğrenme yasağı ve main.ipynb çıktı temizliği denetleniyor...")
    check_no_deep_learning_imports(proj)

    print("5/6 PDF teknik rapor sayfa sınırı ve Tablo/Şekil atıfları denetleniyor...")
    check_pdf_report_references(proj)

    print("6/6 Sıfırdan İKİ KEZ temiz yeniden çalıştırma deterministiklik testi yürütülüyor...")
    check_two_clean_reruns_identical(proj, dataset_root)

    print("\n=== TÜM SON KALİTE KONTROLLERİ (%100) BAŞARIYLA GEÇTİ ===")


if __name__ == "__main__":
    run_all_quality_gates()
