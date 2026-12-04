"""
AŞAMA K — BAĞIMSIZ TEST DEĞERLENDİRMESİ VE ZAMANSAL ANALİZ
Yalnızca kilit dosyaları (final_pipeline.json ve test_predictions_locked.csv) diske yazılıp
commit'lendikten sonra çalıştırılır. Kilitlenen tahminleri yeniden hesaplananlarla assert ile
doğrular ve test_results.csv ile Şekil 5 / Şekil 6 görsellerini üretir.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stage_a_c_data import (
    SEED,
    ensure_dataset,
    read_tiff_safe,
    sha256_file,
    to_uint8_deterministic,
    validate_selection_dataframe,
)
from src.operators import execute_pipeline, run_baseline_fixed
from src.test_gt_guarded import read_test_references_after_lock
from src.stage_d_j1_experiments import enhance_vis

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def draw_test_overlay(img_u8: np.ndarray, labels: np.ndarray, tra_mask: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(enhance_vis(img_u8), cv2.COLOR_GRAY2RGB)
    for lbl in np.unique(labels):
        if lbl <= 0:
            continue
        m = (labels == lbl).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, cnts, -1, (40, 235, 90), 2)
        ys, xs = np.where(m > 0)
        cv2.circle(rgb, (int(xs.mean()), int(ys.mean())), 4, (255, 230, 0), -1)
    for gid in np.unique(tra_mask):
        if gid > 0:
            ys, xs = np.where(tra_mask == gid)
            cv2.drawMarker(rgb, (int(xs.mean()), int(ys.mean())), (255, 65, 65), cv2.MARKER_CROSS, 12, 2)
    return rgb


def run_stage_k_test(project_dir: str | Path | None = None) -> dict:
    proj = Path(project_dir or Path(__file__).resolve().parent.parent).resolve()
    fig_dir = proj / "output_figures"
    public_fig_dir = proj / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    public_fig_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = ensure_dataset(proj)
    final_meta = json.loads((proj / "final_pipeline.json").read_text(encoding="utf-8"))
    sel_csv = proj / "selected_frames.csv"
    assert sha256_file(sel_csv) == final_meta["selected_frames_sha256"], "SHA-256 uyuşmazlığı!"
    validate_selection_dataframe(pd.read_csv(sel_csv, dtype={"sequence": str}), dataset_root, expected_seed=SEED)

    # Korumalı test GT okuyucu (kilit dosyaları yoksa hata fırlatır)
    ref_map = read_test_references_after_lock(proj, dataset_root)

    df_locked = pd.read_csv(proj / "test_predictions_locked.csv")
    winner_cfg = final_meta["final_pipeline_config"]
    winner_name = final_meta["selected_pipeline_name"]
    base_min_area = int(final_meta["baseline_config"]["min_area"])
    hist_ref_u8 = to_uint8_deterministic(read_tiff_safe(dataset_root / str(final_meta["hist_match_reference_dev_frame"])))

    # Yeniden hesaplama deterministik doğrulaması (kilitlenen tahminlerle birebir aynı çıkmalı!)
    for _, r in df_locked.iterrows():
        im_u8 = to_uint8_deterministic(read_tiff_safe(dataset_root / str(r["image_filename"])))
        re_base = run_baseline_fixed(im_u8, base_min_area)[0]
        re_final = execute_pipeline(im_u8, winner_cfg, ref_img_u8=hist_ref_u8)
        assert int(re_base) == int(r["baseline_pred"]), f"Baseline tahmini kilitli değerle uyuşmuyor: kare {r['frame_index']}"
        assert int(re_final) == int(r["final_pred"]), f"Nihai tahmin kilitli değerle uyuşmuyor: kare {r['frame_index']}"

    df_res = df_locked.copy()
    df_res["true_count"] = [ref_map[int(f)] for f in df_res["frame_index"]]
    df_res["baseline_signed_err"] = df_res["baseline_pred"] - df_res["true_count"]
    df_res["final_signed_err"] = df_res["final_pred"] - df_res["true_count"]
    df_res["baseline_abs_err"] = df_res["baseline_signed_err"].abs()
    df_res["final_abs_err"] = df_res["final_signed_err"].abs()
    df_res.to_csv(proj / "test_results.csv", index=False)

    # Bağımsız çift yollu metrik doğrulaması (saf Python math vs NumPy)
    summary_rows = []
    for label, col_p, col_t in [
        (f"Baseline (Otsu+CCL, A>={base_min_area})", "baseline_pred", "baseline_time_s"),
        (f"Nihai ({winner_name})", "final_pred", "final_time_s"),
    ]:
        y_true = df_res["true_count"].astype(float).to_numpy()
        y_pred = df_res[col_p].astype(float).to_numpy()
        diffs = y_pred - y_true

        mae_np = float(np.mean(np.abs(diffs)))
        rmse_np = float(np.sqrt(np.mean(diffs ** 2)))
        bias_np = float(np.mean(diffs))
        exact_np = float(np.mean(diffs == 0))

        # Saf Python döngüsü ile bağımsız doğrulama
        n = len(y_true)
        mae_py = sum(abs(float(p) - float(t)) for p, t in zip(y_pred, y_true)) / n
        rmse_py = math.sqrt(sum((float(p) - float(t)) ** 2 for p, t in zip(y_pred, y_true)) / n)
        bias_py = sum(float(p) - float(t) for p, t in zip(y_pred, y_true)) / n
        exact_py = sum(1 for p, t in zip(y_pred, y_true) if int(p) == int(t)) / n

        assert abs(mae_np - mae_py) < 1e-12
        assert abs(rmse_np - rmse_py) < 1e-12
        assert abs(bias_np - bias_py) < 1e-12
        assert abs(exact_np - exact_py) < 1e-12

        summary_rows.append({
            "method": label,
            "MAE": round(mae_np, 4),
            "RMSE": round(rmse_np, 4),
            "Bias": round(bias_np, 4),
            "Exact_Count_Accuracy": round(exact_np, 4),
            "mean_time_s": round(float(df_res[col_t].mean()), 6),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(proj / "test_metrics_summary.csv", index=False)

    # Şekil 5: Üç Test Bloğu Zamansal Değişim Grafiği
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=175, sharey=True)
    for idx_b, blk_id in enumerate([1, 2, 3]):
        sub = df_res[df_res["block_id"] == blk_id].sort_values("frame_index")
        x = sub["frame_index"].to_numpy()
        ax = axes[idx_b]
        ax.plot(x, sub["true_count"], "-o", color="#111827", lw=2.2, ms=5.8, label="Gerçek Sayı (GT)")
        ax.plot(x, sub["final_pred"], "--s", color="#1D4ED8", lw=2.0, ms=5.4, label=f"Nihai ({winner_name})")
        ax.plot(x, sub["baseline_pred"], ":^", color="#DC2626", lw=1.8, ms=5.4, label=f"Baseline (A≥{base_min_area})")
        ax.set_title(
            f"Test Blok {blk_id} (t{x[0]:03d}–t{x[-1]:03d})\nNihai MAE={sub['final_abs_err'].mean():.2f} | Base MAE={sub['baseline_abs_err'].mean():.2f}",
            fontsize=9.0, fontweight="bold"
        )
        ax.set_xticks(x)
        ax.set_xticklabels([f"t{k:03d}" for k in x], fontsize=7.8)
        ax.set_xlabel("Kare Numarası (Sequence 02)", fontsize=8.5)
        ax.grid(True, ls="--", alpha=0.35)
        if idx_b == 0:
            ax.set_ylabel("Hücre Sayısı", fontsize=8.8)
        if idx_b == 1:
            ax.legend(loc="best", fontsize=7.6, frameon=True)
    fig.suptitle("Şekil 5 — Üç Test Bloğu İçin Gerçek, Baseline ve Nihai Pipeline Hücre Sayılarının Zamansal Değişimi", fontsize=10.0, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "sekil5_zamansal_analiz.png", dpi=175, bbox_inches="tight", facecolor="white")
    fig.savefig(public_fig_dir / "sekil5_zamansal_analiz.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Şekil 6: Başarılı, Hatalı ve Zorlayıcı Sayım Örnekleri (veriden otomatik seçilir)
    best_row = df_res.sort_values(["final_abs_err", "baseline_abs_err"], ascending=[True, False]).iloc[0]
    worst_row = df_res.sort_values(["final_abs_err", "true_count"], ascending=[False, False]).iloc[0]
    rem = df_res[~df_res["frame_index"].isin([best_row["frame_index"], worst_row["frame_index"]])]
    tough_row = rem.sort_values(["true_count", "baseline_abs_err"], ascending=[False, False]).iloc[0]

    cases = [
        (best_row, "Başarılı Sayım Örneği"),
        (worst_row, "En Yüksek Hatalı Örnek"),
        (tough_row, "Zorlayıcı Yüksek Yoğunluk Örneği"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 11.2), dpi=175)
    for r_i, (crow, ctitle) in enumerate(cases):
        f_idx = int(crow["frame_index"])
        im_c = to_uint8_deterministic(read_tiff_safe(dataset_root / str(crow["image_filename"])))
        tra_c = read_tiff_safe(dataset_root / "02_GT" / "TRA" / f"man_track{f_idx:03d}.tif")
        gt_n = int(crow["true_count"])

        b_cnt, b_lbl, _, _ = run_baseline_fixed(im_c, base_min_area)
        f_cnt, f_inter = execute_pipeline(im_c, winner_cfg, ref_img_u8=hist_ref_u8, return_intermediates=True)

        gt_vis = cv2.cvtColor(enhance_vis(im_c), cv2.COLOR_GRAY2RGB)
        for gid in np.unique(tra_c):
            if gid > 0:
                ys, xs = np.where(tra_c == gid)
                cv2.drawMarker(gt_vis, (int(xs.mean()), int(ys.mean())), (255, 65, 65), cv2.MARKER_CROSS, 13, 2)

        axes[r_i, 0].imshow(gt_vis)
        axes[r_i, 0].set_title(f"{ctitle} (02/t{f_idx:03d}.tif)\nReferans GT = {gt_n} Hücre (γ-önizleme)", fontsize=8.3, fontweight="bold")
        axes[r_i, 1].imshow(draw_test_overlay(im_c, b_lbl, tra_c))
        axes[r_i, 1].set_title(f"Baseline (Otsu+CCL, A≥{base_min_area})\nTahmin={b_cnt} | |Hata|={abs(b_cnt - gt_n)}", fontsize=8.3, fontweight="bold")
        axes[r_i, 2].imshow(draw_test_overlay(im_c, f_inter["labels"], tra_c))
        axes[r_i, 2].set_title(f"Nihai ({winner_name})\nTahmin={f_cnt} | |Hata|={abs(f_cnt - gt_n)}", fontsize=8.3, fontweight="bold")
        for c_i in range(3):
            axes[r_i, c_i].axis("off")

    fig.suptitle("Şekil 6 — Bağımsız Test Kümesi Başarılı, Hatalı ve Zorlayıcı Sayım Örnekleri\n(Yeşil: Bölüt Sınırı, Sarı: Tahmin Merkezi, Kırmızı +: Referans TRA Merkezi)", fontsize=9.8, fontweight="bold", y=1.005)
    plt.tight_layout(pad=0.4)
    fig.savefig(fig_dir / "sekil6_test_ornekleri.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("=== AŞAMA K BAĞIMSIZ TEST ÖZET METRİKLERİ ===")
    print(df_summary.to_string(index=False))
    return {"summary": summary_rows}


if __name__ == "__main__":
    run_stage_k_test()
