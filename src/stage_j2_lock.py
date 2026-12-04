"""
AŞAMA J (2/2) — KİLİTLEME (Test Veri Sızıntısını Önleyen Zorunlu Aşama)
- pre_lock_summary.json ve selected_frames.csv SHA-256 özetini doğrular.
- final_pipeline.json dosyasını (tüm parametreler, adım sırası, seed, kütüphane sürümleri,
  baseline konfigürasyonu ve selected_frames.csv SHA-256 özeti ile) yazar.
- Sequence 02'deki 15 test görüntüsüne (referansları OKUMADAN!) otomatik tahmin yapar ve
  test_predictions_locked.csv dosyasına kaydeder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import scipy
import skimage
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stage_a_c_data import (
    COURSE_NAME,
    GITHUB_USER,
    SEED,
    STUDENT_NAME,
    STUDENT_NO,
    ensure_dataset,
    read_tiff_safe,
    sha256_file,
    to_uint8_deterministic,
    validate_selection_dataframe,
)
from src.operators import (
    evaluate_on_memory_images,
    execute_pipeline,
    pipeline_complexity,
    run_baseline_fixed,
)


def run_stage_j2_lock(project_dir: str | Path | None = None) -> dict:
    proj = Path(project_dir or Path(__file__).resolve().parent.parent).resolve()
    locked_csv = proj / "test_predictions_locked.csv"
    final_json = proj / "final_pipeline.json"

    if locked_csv.exists() or final_json.exists():
        raise RuntimeError("Kilit dosyaları zaten mevcut! Kilitlenmiş tahminler sonradan değiştirilemez.")

    pre_lock_path = proj / "pre_lock_summary.json"
    if not pre_lock_path.is_file():
        raise FileNotFoundError("Önce stage_d_j1_experiments.py çalıştırılmalıdır!")

    pre_state = json.loads(pre_lock_path.read_text(encoding="utf-8"))
    sel_csv = proj / "selected_frames.csv"
    current_sha = sha256_file(sel_csv)
    assert current_sha == pre_state["selected_frames_sha256"], "selected_frames.csv SHA-256 özeti değişmiş!"

    dataset_root = ensure_dataset(proj)
    df_sel = pd.read_csv(sel_csv, dtype={"sequence": str})
    validate_selection_dataframe(df_sel, dataset_root, expected_seed=SEED)

    winner_name = pre_state["selected_winner_pipeline"]
    winner_cfg = pre_state["selected_winner_config"]
    baseline_min_area = int(pre_state["baseline_min_area_frozen"])
    hist_ref_rel = pre_state["hist_match_reference_dev_frame"]
    hist_ref_u8 = to_uint8_deterministic(read_tiff_safe(dataset_root / hist_ref_rel))

    # Adım sırasının açık tanımı
    if winner_cfg.get("filter_first", False):
        step_order = [
            "1_read_uint8_grayscale",
            f"2_spatial_filter:{winner_cfg.get('filter')}",
            f"3_intensity_transform:{winner_cfg.get('intensity')}",
            f"4_segmentation:{winner_cfg.get('segmentation')}",
            f"5_morphology:{winner_cfg.get('morph_ops')}_fill_holes={winner_cfg.get('fill_holes')}",
            f"6_object_counting:watershed={winner_cfg.get('watershed')}_min_area={winner_cfg.get('min_area')}",
        ]
    else:
        step_order = [
            "1_read_uint8_grayscale",
            f"2_intensity_transform:{winner_cfg.get('intensity')}",
            f"3_spatial_filter:{winner_cfg.get('filter')}",
            f"4_segmentation:{winner_cfg.get('segmentation')}",
            f"5_morphology:{winner_cfg.get('morph_ops')}_fill_holes={winner_cfg.get('fill_holes')}",
            f"6_object_counting:watershed={winner_cfg.get('watershed')}_min_area={winner_cfg.get('min_area')}",
        ]

    final_payload = {
        "student_no": STUDENT_NO,
        "student_name": STUDENT_NAME,
        "github_user": GITHUB_USER,
        "course": COURSE_NAME,
        "seed": SEED,
        "selected_frames_sha256": current_sha,
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "scipy": scipy.__version__,
            "scikit_image": skimage.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "tifffile": tifffile.__version__,
        },
        "baseline_config": {
            "method": "grayscale_otsu_connected_components",
            "min_area": baseline_min_area,
            "tuned_on": "dev_10_frames_only",
        },
        "selected_pipeline_name": winner_name,
        "step_order": step_order,
        "complexity_steps": pipeline_complexity(winner_cfg),
        "final_pipeline_config": winner_cfg,
        "hist_match_reference_dev_frame": hist_ref_rel,
        "validation_metrics": pre_state["selected_winner_validation_metrics"],
        "locked_before_reading_test_references": True,
    }
    final_json.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 15 test karesinde YALNIZCA ham görüntüler okunur (02_GT/TRA'ya kesinlikle erişilmez!)
    df_test = df_sel[df_sel["group"] == "test"].sort_values(["block_id", "frame_index"]).reset_index(drop=True)
    assert len(df_test) == 15

    locked_rows = []
    for _, row in df_test.iterrows():
        f_idx = int(row["frame_index"])
        im_u8 = to_uint8_deterministic(read_tiff_safe(dataset_root / str(row["image_filename"])))

        # Okuma hariç 3 tekrar ortalamalı süre ölçümü
        _, b_preds, b_secs = evaluate_on_memory_images([im_u8], [0], lambda x: run_baseline_fixed(x, baseline_min_area)[0], n_repeats=3)
        _, f_preds, f_secs = evaluate_on_memory_images([im_u8], [0], lambda x: execute_pipeline(x, winner_cfg, hist_ref_u8), n_repeats=3)

        locked_rows.append({
            "frame_index": f_idx,
            "image_filename": str(row["image_filename"]),
            "block_id": int(row["block_id"]),
            "baseline_pred": int(b_preds[0]),
            "final_pred": int(f_preds[0]),
            "baseline_time_s": round(float(b_secs[0]), 6),
            "final_time_s": round(float(f_secs[0]), 6),
        })

    pd.DataFrame(locked_rows).to_csv(locked_csv, index=False)
    print(f"[KİLİTLENDİ] {final_json.name} ve {locked_csv.name} yazıldı (02_GT okunmadı).")
    return final_payload


if __name__ == "__main__":
    run_stage_j2_lock()
