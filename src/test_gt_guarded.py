"""
DEĞİŞMEZ KURAL 1 — KORUMALI TEST REFERANS (02_GT/TRA) OKUYUCU MODÜLÜ
Bu modül Aşama K'ye (nihai pipeline ve test tahminleri diske yazılıp kilitlenene) kadar ÇAĞRILMAZ.
Çağrıldığında `final_pipeline.json` ve `test_predictions_locked.csv` dosyaları diskte yoksa veya
`selected_frames.csv` SHA-256 özeti eşleşmiyorsa anında RuntimeError fırlatarak okumayı reddeder.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .stage_a_c_data import read_tiff_safe, sha256_file


def read_test_references_after_lock(project_dir: str | Path, dataset_root: str | Path) -> dict[int, int]:
    """
    Yalnızca kilit dosyaları (`final_pipeline.json` + `test_predictions_locked.csv`) mevcut ve
    tutarlı olduğunda Sequence 02 test karelerinin TRA referans hücre sayılarını döndürür.
    """
    proj = Path(project_dir).resolve()
    ds = Path(dataset_root).resolve()

    final_json = proj / "final_pipeline.json"
    locked_csv = proj / "test_predictions_locked.csv"
    sel_csv = proj / "selected_frames.csv"

    if not final_json.is_file() or not locked_csv.is_file():
        raise RuntimeError(
            "KİLİT HATASI (Kural 1): final_pipeline.json ve test_predictions_locked.csv diske "
            "yazılıp kilitlenmeden Sequence 02 test referansları ASLA okunamaz!"
        )
    if not sel_csv.is_file():
        raise FileNotFoundError(f"selected_frames.csv bulunamadı: {sel_csv}")

    meta = json.loads(final_json.read_text(encoding="utf-8"))
    expected_sha = meta.get("selected_frames_sha256", "")
    actual_sha = sha256_file(sel_csv)
    if not expected_sha or expected_sha != actual_sha:
        raise RuntimeError(
            f"selected_frames.csv SHA-256 uyuşmazlığı! Beklenen: {expected_sha}, Bulunan: {actual_sha}"
        )

    import pandas as pd
    df_locked = pd.read_csv(locked_csv)
    assert len(df_locked) == 15, f"Kilitli tahmin dosyasında 15 kare olmalı, bulunan: {len(df_locked)}"
    forbidden_cols = ("gt", "ref", "gercek", "actual", "true")
    for col in df_locked.columns:
        if any(w in col.lower() for w in forbidden_cols):
            raise RuntimeError(f"Kilit dosyasında yasaklı referans sütunu tespit edildi: {col}")

    ref_map: dict[int, int] = {}
    for f_idx in df_locked["frame_index"].astype(int).tolist():
        tra_path = ds / "02_GT" / "TRA" / f"man_track{f_idx:03d}.tif"
        mask = read_tiff_safe(tra_path)
        pos_ids = np.unique(mask)
        pos_ids = pos_ids[pos_ids > 0]
        ref_map[int(f_idx)] = int(len(pos_ids))
    return ref_map
