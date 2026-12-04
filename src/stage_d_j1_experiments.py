"""
AŞAMA D, E, F, G, H, I ve J(1/2):
- Baseline min_area ızgara araması (yalnızca dev üzerinde) ve sabitleme
- Yoğunluk, Filtre, Segmentasyon (sabit T ve adaptif B/C ızgara taramaları dahil), Morfoloji ve Watershed deneyleri
- Tüm denenen kombinasyonların experiments.csv'ye kaydedilmesi (görüntü okuma hariç 3 tekrar perf_counter ortalaması)
- Aday pipeline'ların 5 doğrulama (val) karesinde değerlendirilmesi ve nihai adayın kodla belirlenmesi
NOT: Bu betik Aşama J(2/2) kilitleme ve Aşama K test referans okuması ÖNCESİNDE durur; 02_GT'ye ASLA dokunmaz.
"""

from __future__ import annotations

import json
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
    STUDENT_NAME,
    STUDENT_NO,
    ensure_dataset,
    read_tiff_safe,
    run_stage_a,
    run_stage_b,
    run_stage_c,
    sha256_file,
    to_uint8_deterministic,
    validate_selection_dataframe,
)
from src.operators import (
    apply_filter,
    apply_intensity,
    apply_morphology,
    apply_segmentation,
    count_objects,
    evaluate_on_memory_images,
    execute_pipeline,
    pipeline_complexity,
    run_baseline_fixed,
)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def morph_desc(ops: list, fill_holes: bool, watershed: bool, min_dist: int) -> str:
    parts = [f"{op}({k})" for op, k in ops] if ops else ["none"]
    if fill_holes:
        parts.append("fill_holes")
    if watershed:
        parts.append(f"watershed(d={min_dist})")
    return "+".join(parts)


def enhance_vis(img_u8: np.ndarray) -> np.ndarray:
    hi = max(float(np.percentile(img_u8, 99.8)), 10.0)
    return (np.power(np.clip(img_u8.astype(np.float32) / hi, 0.0, 1.0), 0.48) * 255.0).astype(np.uint8)


def overlay_contours(img_u8: np.ndarray, labels: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(enhance_vis(img_u8), cv2.COLOR_GRAY2RGB)
    for lbl in np.unique(labels):
        if lbl <= 0:
            continue
        m = (labels == lbl).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, cnts, -1, (40, 235, 90), 2)
        ys, xs = np.where(m > 0)
        cv2.circle(rgb, (int(xs.mean()), int(ys.mean())), 4, (255, 230, 0), -1)
    return rgb


def run_pre_lock_pipeline(project_dir: str | Path | None = None) -> dict:
    proj = Path(project_dir or Path(__file__).resolve().parent.parent).resolve()
    fig_dir = proj / "output_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Kilit veya test dosyası zaten varsa üzerine yazmayı reddet
    if (proj / "test_predictions_locked.csv").exists() or (proj / "test_results.csv").exists():
        raise RuntimeError("Kilitli test çıktısı zaten mevcut! Aşama A–J(1/2) yeniden çalıştırılarak değiştirilemez.")

    dataset_root = ensure_dataset(proj)
    print(f"[AŞAMA A] Veri dizini: {dataset_root} | Hesaplanan Seed: {SEED}")

    # AŞAMA A
    stage_a_info = run_stage_a(dataset_root, fig_dir)

    # AŞAMA B
    df_sel, sel_sha256 = run_stage_b(dataset_root, proj, seed=SEED)
    print(f"[AŞAMA B] selected_frames.csv yazıldı | SHA-256: {sel_sha256}")

    # AŞAMA C (YALNIZCA dev ve val referansları!)
    assert sha256_file(proj / "selected_frames.csv") == sel_sha256, "SHA-256 doğrulama hatası!"
    validate_selection_dataframe(pd.read_csv(proj / "selected_frames.csv", dtype={"sequence": str}), dataset_root, SEED)
    df_dv, stage_c_notes = run_stage_c(dataset_root, df_sel, fig_dir)
    df_dv.to_csv(proj / "dev_val_references.csv", index=False)

    df_dev = df_dv[df_dv["group"] == "dev"].reset_index(drop=True)
    df_val = df_dv[df_dv["group"] == "val"].reset_index(drop=True)

    # Görüntüleri belleğe bir kez oku (Aşama I kuralı: süre ölçümüne disk okuma dahil edilmez!)
    dev_imgs = [to_uint8_deterministic(read_tiff_safe(dataset_root / str(r["image_filename"]))) for _, r in df_dev.iterrows()]
    dev_gts = df_dev["ref_count"].astype(int).tolist()

    val_imgs = [to_uint8_deterministic(read_tiff_safe(dataset_root / str(r["image_filename"]))) for _, r in df_val.iterrows()]
    val_gts = df_val["ref_count"].astype(int).tolist()

    # Histogram Matching için geliştirme kümesinden deterministik referans seçimi:
    # Geliştirme karelerinin p99 parlaklıklarının medyanına en yakın kare seçilir ve kayıt altına alınır.
    dev_p99s = [float(np.percentile(im, 99)) for im in dev_imgs]
    med_p99 = float(np.median(dev_p99s))
    ref_dev_pos = int(np.argmin([abs(p - med_p99) for p in dev_p99s]))
    hist_match_ref_filename = str(df_dev.loc[ref_dev_pos, "image_filename"])
    hist_match_ref_img = dev_imgs[ref_dev_pos]
    print(f"[AŞAMA E] Histogram Matching referans karesi (yalnızca dev içinden): {hist_match_ref_filename} (p99={dev_p99s[ref_dev_pos]:.1f})")

    # =========================================================================
    # AŞAMA D: BASELINE (min_area ızgara taraması yalnızca dev üzerinde!)
    # =========================================================================
    assert sha256_file(proj / "selected_frames.csv") == sel_sha256
    baseline_area_grid = [0, 15, 25, 35, 40, 50, 65, 80, 100, 150, 200, 300]
    baseline_grid_results = []
    for ma in baseline_area_grid:
        m, preds, _ = evaluate_on_memory_images(dev_imgs, dev_gts, lambda im, a=ma: run_baseline_fixed(im, a)[0], n_repeats=3)
        baseline_grid_results.append({
            "min_area": int(ma),
            "dev_MAE": round(m["MAE"], 4),
            "dev_RMSE": round(m["RMSE"], 4),
            "dev_Bias": round(m["Bias"], 4),
            "mean_time_s": round(m["mean_time_s"], 6),
            "preds": preds,
        })

    # MAE en küçük olan (eşitlikte RMSE küçük, sonra gürültüye dayanıklılık için büyük min_area) seçilir
    best_base_row = sorted(
        baseline_grid_results,
        key=lambda r: (r["dev_MAE"], r["dev_RMSE"], -r["min_area"]),
    )[0]
    BASELINE_MIN_AREA = int(best_base_row["min_area"])
    print(f"[AŞAMA D] Baseline min_area ızgara taraması tamamlandı -> Sabitlenen min_area = {BASELINE_MIN_AREA} px (Dev MAE={best_base_row['dev_MAE']:.2f})")

    # Aşama D Görselleştirmesi (01/t034.tif)
    im_demo = dev_imgs[0]
    demo_fname = str(df_dev.loc[0, "image_filename"])
    demo_gt = int(dev_gts[0])
    b_cnt, b_lbl, b_bw, b_thr = run_baseline_fixed(im_demo, BASELINE_MIN_AREA)
    raw_cc_n = cv2.connectedComponents(b_bw.astype(np.uint8))[0] - 1
    vis_b = cv2.cvtColor(enhance_vis(im_demo), cv2.COLOR_GRAY2RGB)
    for cid in range(1, b_cnt + 1):
        ys, xs = np.where(b_lbl == cid)
        cv2.rectangle(vis_b, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (255, 140, 30), 2)
        cv2.putText(vis_b, str(cid), (int(xs.mean()) - 8, int(ys.mean()) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 245, 255), 2)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), dpi=175)
    axes[0].imshow(im_demo, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"(a) Orijinal Gri Görüntü ({demo_fname})\n[Referans GT = {demo_gt}]", fontsize=8.6, fontweight="bold")
    axes[1].imshow(b_bw, cmap="gray")
    axes[1].set_title(f"(b) Otsu İkili Maskesi (T={b_thr:.0f})\n[Alan Filtresiz Ham Bileşen = {raw_cc_n}]", fontsize=8.6, fontweight="bold")
    axes[2].imshow(vis_b)
    axes[2].set_title(f"(c) Sabitlenmiş Baseline (min_area={BASELINE_MIN_AREA} px)\n[Tespit Edilen Nesne = {b_cnt}]", fontsize=8.6, fontweight="bold")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(fig_dir / "asama_d_baseline_gorsel.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # =========================================================================
    # AŞAMA E, F, G, H ve I: TÜM KONTROLLÜ DENEYLER VE IZGARA TARAMALARI
    # =========================================================================
    all_experiment_specs: list[tuple[str, bool, dict]] = []

    # 1) Baseline (E01)
    all_experiment_specs.append((
        "E01_baseline_otsu", True,
        {"intensity": "original", "filter": "none", "segmentation": "otsu", "morph_ops": [], "fill_holes": False, "watershed": False, "min_area": BASELINE_MIN_AREA}
    ))

    # 2) Aşama E — Yoğunluk Dönüşümleri (gauss_5x5_s12 + otsu + open3_close5 + fill_holes + min_area=250 sabit)
    for code, int_m in [
        ("E02_int_original", "original"),
        ("E03_int_stretch_p1_99", "stretch_p1_99"),
        ("E04_int_stretch_p05_995", "stretch_p05_995"),
        ("E05_int_hist_eq", "hist_eq"),
        ("E06_int_clahe_2_8", "clahe_2_8"),
        ("E07_int_clahe_4_16", "clahe_4_16"),
        ("E08_int_hist_match", "hist_match"),
        ("E09_int_log", "log"),
    ]:
        all_experiment_specs.append((
            code, True,
            {"intensity": int_m, "filter": "gauss_5x5_s12", "filter_first": False, "segmentation": "otsu",
             "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True, "watershed": False, "min_area": 250,
             "hist_match_ref": hist_match_ref_filename if int_m == "hist_match" else None}
        ))

    # 3) Aşama F — Uzamsal Filtreler (ön filtre -> log + otsu + open3_close5 + fill_holes + min_area=250 sabit)
    for code, flt_m in [
        ("E10_flt_none", "none"),
        ("E11_flt_gauss3_s08", "gauss_3x3_s08"),
        ("E12_flt_gauss5_s12", "gauss_5x5_s12"),
        ("E13_flt_gauss7_s16", "gauss_7x7_s16"),
        ("E14_flt_median3", "median_3x3"),
        ("E15_flt_median5", "median_5x5"),
        ("E16_flt_laplacian_sharpen", "laplacian_sharpen"),
        ("E17_flt_unsharp5", "unsharp_5x5"),
    ]:
        all_experiment_specs.append((
            code, True,
            {"intensity": "log", "filter": flt_m, "filter_first": True, "segmentation": "otsu",
             "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True, "watershed": False, "min_area": 250}
        ))

    # 4) Aşama G — Sabit Eşik (Fixed Threshold) Izgara Taraması (yalnızca dev üzerinde!)
    fixed_grid_vals = [15, 20, 25, 30, 40, 55, 70, 90]
    fixed_scan_scores = []
    for t_val in fixed_grid_vals:
        cfg_t = {
            "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12", "segmentation": "fixed",
            "seg_params": {"thresh": t_val}, "morph_ops": [["open", 3], ["close", 5]],
            "fill_holes": True, "watershed": False, "min_area": 250,
        }
        m_t, _, _ = evaluate_on_memory_images(dev_imgs, dev_gts, lambda im, c=cfg_t: execute_pipeline(im, c, hist_match_ref_img), n_repeats=1)
        fixed_scan_scores.append((m_t["MAE"], m_t["RMSE"], t_val))
        all_experiment_specs.append((f"G_fixed_T{t_val:02d}", False, cfg_t))

    best_fixed_T = sorted(fixed_scan_scores)[0][2]
    print(f"[AŞAMA G] Sabit eşik ızgara taraması -> En iyi dev T = {best_fixed_T} (MAE={sorted(fixed_scan_scores)[0][0]:.2f})")

    # 5) Aşama G — Adaptif Gauss Blok Boyutu ve C Izgara Taraması (yalnızca dev üzerinde!)
    adapt_scan_scores = []
    for bs in [51, 91, 121, 151]:
        for c_off in [-2.0, -4.0, -6.0]:
            cfg_a = {
                "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12", "segmentation": "adaptive_gauss",
                "seg_params": {"block_size": bs, "C": c_off}, "morph_ops": [["open", 3], ["close", 5]],
                "fill_holes": True, "watershed": False, "min_area": 250,
            }
            m_a, _, _ = evaluate_on_memory_images(dev_imgs, dev_gts, lambda im, c=cfg_a: execute_pipeline(im, c, hist_match_ref_img), n_repeats=1)
            adapt_scan_scores.append((m_a["MAE"], m_a["RMSE"], bs, c_off))
            all_experiment_specs.append((f"G_adapt_B{bs}_C{int(abs(c_off))}", False, cfg_a))

    best_adapt_B, best_adapt_C = sorted(adapt_scan_scores)[0][2], sorted(adapt_scan_scores)[0][3]
    print(f"[AŞAMA G] Adaptif Gauss ızgara taraması -> En iyi dev (block={best_adapt_B}, C={best_adapt_C}) (MAE={sorted(adapt_scan_scores)[0][0]:.2f})")

    # Rapor ana karşılaştırması için Aşama G temsilcileri (aynı stretch_p05_995 + gauss_5x5_s12 altında)
    all_experiment_specs.extend([
        ("E18_seg_fixed_best", True, {
            "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12", "segmentation": "fixed",
            "seg_params": {"thresh": best_fixed_T}, "morph_ops": [["open", 3], ["close", 5]],
            "fill_holes": True, "watershed": False, "min_area": 250}),
        ("E19_seg_adapt_gauss_best", True, {
            "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12", "segmentation": "adaptive_gauss",
            "seg_params": {"block_size": best_adapt_B, "C": best_adapt_C}, "morph_ops": [["open", 3], ["close", 5]],
            "fill_holes": True, "watershed": False, "min_area": 250}),
        ("E20_seg_adapt_mean", True, {
            "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12", "segmentation": "adaptive_mean",
            "seg_params": {"block_size": best_adapt_B, "C": best_adapt_C}, "morph_ops": [["open", 3], ["close", 5]],
            "fill_holes": True, "watershed": False, "min_area": 250}),
        ("E21_seg_triangle", True, {
            "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12", "segmentation": "triangle",
            "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True, "watershed": False, "min_area": 250}),
        ("E22_seg_kmeans_k2", True, {
            "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12", "segmentation": "kmeans_k2",
            "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True, "watershed": False, "min_area": 250}),
    ])

    # 6) Aşama H — Morfoloji, Yapılandırma Elemanı Boyutu, İşlem Sırası ve Watershed min_distance Taraması
    base_seg_cfg = {
        "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12",
        "segmentation": "adaptive_gauss", "seg_params": {"block_size": best_adapt_B, "C": best_adapt_C},
    }
    morph_variations = [
        ("E23_morph_none", True, [], False, False, 22),
        ("E24_morph_erode3", False, [["erode", 3]], False, False, 22),
        ("E25_morph_erode5", True, [["erode", 5]], False, False, 22),
        ("E26_morph_dilate3", False, [["dilate", 3]], False, False, 22),
        ("E27_morph_dilate5", True, [["dilate", 5]], False, False, 22),
        ("E28_morph_open3", True, [["open", 3]], False, False, 22),
        ("E29_morph_open5", True, [["open", 5]], False, False, 22),
        ("E30_morph_open7", False, [["open", 7]], False, False, 22),
        ("E31_morph_close5", True, [["close", 5]], False, False, 22),
        ("E32_morph_close5_open3_fill", True, [["close", 5], ["open", 3]], True, False, 22),
        ("E33_morph_open7_close9_fill", True, [["open", 7], ["close", 9]], True, False, 22),
    ]
    for m_code, is_hl, m_ops, fh, ws_flag, md in morph_variations:
        all_experiment_specs.append((
            m_code, is_hl,
            {**base_seg_cfg, "morph_ops": m_ops, "fill_holes": fh, "watershed": ws_flag, "min_area": 250, "min_distance": md}
        ))

    # Watershed min_distance taraması (yalnızca dev üzerinde: Log + Gauss5 + Otsu + Open3->Close5+Fill altında)
    ws_scan_scores = []
    for d_cand in [14, 18, 22, 26]:
        cfg_ws = {
            "intensity": "log", "filter": "gauss_5x5_s12", "filter_first": True, "segmentation": "otsu",
            "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True,
            "watershed": True, "min_area": 250, "min_distance": d_cand, "h_prominence": 4.0, "dist_sigma": 3.0,
        }
        m_w, _, _ = evaluate_on_memory_images(dev_imgs, dev_gts, lambda im, c=cfg_ws: execute_pipeline(im, c, hist_match_ref_img), n_repeats=1)
        ws_scan_scores.append((m_w["MAE"], m_w["RMSE"], -d_cand, d_cand))
        all_experiment_specs.append((f"H_watershed_d{d_cand}", False, cfg_ws))

    best_ws_dist = sorted(ws_scan_scores)[0][3]
    print(f"[AŞAMA H] Watershed min_distance taraması -> En iyi dev d_min = {best_ws_dist} px (MAE={sorted(ws_scan_scores)[0][0]:.2f})")

    # 7) Aşama I — 4 Tam Aday Pipeline (A, B, C, D) Tanımı
    candidate_pipelines = {
        "Pipeline_A": {
            "id": "P_A_clahe_adapt_morph_ccl",
            "description": "CLAHE(2.0,8x8) -> Gaussian 5x5 (s=1.2) -> Adaptif Gauss -> Open(3)+Close(5)+HoleFill -> CCL",
            "config": {
                "intensity": "clahe_2_8", "filter": "gauss_5x5_s12", "filter_first": False,
                "segmentation": "adaptive_gauss", "seg_params": {"block_size": best_adapt_B, "C": best_adapt_C},
                "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True,
                "watershed": False, "min_area": 250,
            },
        },
        "Pipeline_B": {
            "id": "P_B_stretch_adapt_morph_ws",
            "description": f"Stretch(p0.5-99.5) -> Gaussian 5x5 (s=1.2) -> Adaptif Gauss(B={best_adapt_B},C={best_adapt_C}) -> Open(3)+Close(5)+HoleFill -> Watershed(d={best_ws_dist})",
            "config": {
                "intensity": "stretch_p05_995", "filter": "gauss_5x5_s12", "filter_first": False,
                "segmentation": "adaptive_gauss", "seg_params": {"block_size": best_adapt_B, "C": best_adapt_C},
                "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True,
                "watershed": True, "min_area": 250, "min_distance": best_ws_dist, "h_prominence": 4.0, "dist_sigma": 3.0,
            },
        },
        "Pipeline_C": {
            "id": "P_C_gauss_triangle_morph_ws",
            "description": f"Original -> Gaussian 5x5 (s=1.2) -> Zack Triangle -> Open(3)+Close(5)+HoleFill -> Watershed(d={best_ws_dist})",
            "config": {
                "intensity": "original", "filter": "gauss_5x5_s12", "filter_first": False,
                "segmentation": "triangle", "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True,
                "watershed": True, "min_area": 250, "min_distance": best_ws_dist, "h_prominence": 4.0, "dist_sigma": 3.0,
            },
        },
        "Pipeline_D": {
            "id": "P_D_gauss_log_otsu_morph_ws",
            "description": f"Gaussian 5x5 (s=1.2, ön) -> Log Dönüşümü -> Küresel Otsu -> Open(3)+Close(5)+HoleFill -> Watershed(d={best_ws_dist})",
            "config": {
                "intensity": "log", "filter": "gauss_5x5_s12", "filter_first": True,
                "segmentation": "otsu", "morph_ops": [["open", 3], ["close", 5]], "fill_holes": True,
                "watershed": True, "min_area": 250, "min_distance": best_ws_dist, "h_prominence": 4.0, "dist_sigma": 3.0,
            },
        },
    }

    for p_name, p_meta in candidate_pipelines.items():
        all_experiment_specs.append((p_meta["id"], True, p_meta["config"]))

    # Tüm deneylerin (ızgara dahil!) 10 dev görüntüsünde 3 tekrar ortalamalı çalıştırılıp experiments.csv'ye yazılması
    exp_rows = []
    for exp_id, report_hl, cfg in all_experiment_specs:
        m, preds, _ = evaluate_on_memory_images(
            dev_imgs, dev_gts,
            lambda im, c=cfg: execute_pipeline(im, c, ref_img_u8=hist_match_ref_img),
            n_repeats=3,
        )
        params_record = {**cfg, "report_highlight": bool(report_hl)}
        exp_rows.append({
            "exp_id": exp_id,
            "intensity": cfg.get("intensity", "original") + (" (post-filter)" if cfg.get("filter_first", False) else ""),
            "filter": cfg.get("filter", "none"),
            "segmentation": cfg.get("segmentation", "otsu"),
            "morphology": morph_desc(
                cfg.get("morph_ops", []),
                bool(cfg.get("fill_holes", False)),
                bool(cfg.get("watershed", False)),
                int(cfg.get("min_distance", 22)),
            ),
            "parameters": json.dumps(params_record, ensure_ascii=False, sort_keys=True),
            "count_MAE": round(m["MAE"], 4),
            "RMSE": round(m["RMSE"], 4),
            "bias": round(m["Bias"], 4),
            "mean_time_s": round(m["mean_time_s"], 6),
        })

    df_exp = pd.DataFrame(exp_rows)
    df_exp.to_csv(proj / "experiments.csv", index=False)
    print(f"[AŞAMA I] Toplam {len(df_exp)} deney (ızgara taramaları dahil) experiments.csv dosyasına yazıldı.")

    # =========================================================================
    # AŞAMA J (1/2): 5 DOĞRULAMA KARESİNDE ADAY PIPELINE KARŞILAŞTIRMASI
    # =========================================================================
    assert sha256_file(proj / "selected_frames.csv") == sel_sha256, "Doğrulama öncesi SHA-256 kontrolü başarısız!"
    val_rows = []
    for p_name, p_meta in candidate_pipelines.items():
        cfg = p_meta["config"]
        m_val, v_preds, _ = evaluate_on_memory_images(
            val_imgs, val_gts,
            lambda im, c=cfg: execute_pipeline(im, c, ref_img_u8=hist_match_ref_img),
            n_repeats=3,
        )
        m_dev_row = df_exp[df_exp["exp_id"] == p_meta["id"]].iloc[0]
        val_rows.append({
            "pipeline": p_name,
            "exp_id": p_meta["id"],
            "description": p_meta["description"],
            "dev_MAE": float(m_dev_row["count_MAE"]),
            "validation_MAE": round(m_val["MAE"], 4),
            "validation_RMSE": round(m_val["RMSE"], 4),
            "validation_bias": round(m_val["Bias"], 4),
            "mean_time_s": round(m_val["mean_time_s"], 6),
            "complexity_steps": pipeline_complexity(cfg),
            "val_predictions": json.dumps(v_preds),
        })

    # Seçim Kuralı (kodla): en düşük validation_MAE -> eşitlikte validation_RMSE -> mean_time_s -> complexity_steps
    val_sorted = sorted(
        val_rows,
        key=lambda r: (r["validation_MAE"], r["validation_RMSE"], r["mean_time_s"], r["complexity_steps"]),
    )
    winner_pipeline_name = val_sorted[0]["pipeline"]
    for r in val_rows:
        r["selected"] = bool(r["pipeline"] == winner_pipeline_name)

    df_val_out = pd.DataFrame(val_rows)
    df_val_out.to_csv(proj / "validation_results.csv", index=False)

    # Rapor ve görsel inceleme için Aşama E/F/G/H şekillerinin üretimi (yalnızca dev/val görüntüleriyle!)
    _generate_dev_val_figures(
        im_demo, demo_fname, demo_gt, hist_match_ref_img, hist_match_ref_filename,
        val_imgs[1], str(df_val.loc[1, "image_filename"]), int(val_gts[1]),
        candidate_pipelines[winner_pipeline_name]["config"], winner_pipeline_name,
        best_fixed_T, best_adapt_B, best_adapt_C, best_ws_dist, fig_dir,
    )

    # Aşama J(2/2) kilitleme aşaması için ara durum kaydı (HENÜZ test tahminleri veya 02_GT yok!)
    pre_lock_state = {
        "student_no": STUDENT_NO,
        "student_name": STUDENT_NAME,
        "seed": SEED,
        "selected_frames_sha256": sel_sha256,
        "stage_a_summary": stage_a_info,
        "stage_c_visual_check_notes": stage_c_notes,
        "baseline_grid": baseline_grid_results,
        "baseline_min_area_frozen": BASELINE_MIN_AREA,
        "hist_match_reference_dev_frame": hist_match_ref_filename,
        "best_fixed_thresh_dev": best_fixed_T,
        "best_adaptive_params_dev": {"block_size": best_adapt_B, "C": best_adapt_C},
        "best_watershed_min_distance_dev": best_ws_dist,
        "candidate_pipelines": candidate_pipelines,
        "selected_winner_pipeline": winner_pipeline_name,
        "selected_winner_config": candidate_pipelines[winner_pipeline_name]["config"],
        "selected_winner_validation_metrics": val_sorted[0],
        "test_references_read": False,
    }
    (proj / "pre_lock_summary.json").write_text(
        json.dumps(pre_lock_state, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Test GT'ye hiç dokunulmadığını ve kilit/test dosyalarının henüz oluşmadığını doğrula
    assert not (proj / "test_predictions_locked.csv").exists()
    assert not (proj / "test_results.csv").exists()

    print("\n=== AŞAMA J (1/2) DOĞRULAMA SONUÇLARI VE SEÇİM ===")
    print(df_val_out[["pipeline", "dev_MAE", "validation_MAE", "validation_RMSE", "mean_time_s", "complexity_steps", "selected"]].to_string(index=False))
    print(f"\n[ONAY BEKLENİYOR] Seçilen Nihai Aday: {winner_pipeline_name} (Val MAE={val_sorted[0]['validation_MAE']:.4f})")
    print("02_GT (Sequence 02 test referansları) HİÇ OKUNMADI.")
    return pre_lock_state


def _generate_dev_val_figures(
    im_demo: np.ndarray, demo_fname: str, demo_gt: int,
    ref_img_u8: np.ndarray, ref_fname: str,
    val_sample_im: np.ndarray, val_fname: str, val_gt: int,
    winner_cfg: dict, winner_name: str,
    best_fixed_T: int, best_adapt_B: int, best_adapt_C: float, best_ws_dist: int,
    fig_dir: Path,
):
    from matplotlib.patches import FancyBboxPatch
    from skimage import feature

    # Şekil 1: Nihai Pipeline Akış Diyagramı
    fig, ax = plt.subplots(figsize=(11.6, 3.1), dpi=175)
    ax.set_xlim(0, 12.2); ax.set_ylim(0, 3.0); ax.axis("off")
    boxes = [
        ("1. Gri Görüntü", "uint8 (1024×1024)\nHam mikroskopi karesi", "#E8EEF5", "#2B4C7E"),
        ("2. Ön Filtreleme", "Gaussian 5×5 (σ=1.2)\nFoton gürültüsü bastırma", "#E6F4EA", "#1E7E34"),
        ("3. Yoğunluk", "Logaritmik Dönüşüm\ns = c·ln(1+r), p99.9", "#FFF4E5", "#B85D00"),
        ("4. Segmentasyon", "Küresel Otsu Eşikleme\nOtomatik ikili maske", "#F3E8FD", "#6A1B9A"),
        ("5. Morfoloji", "Open(3×3) → Close(5×5)\n+ Delik Doldurma", "#FCE8E6", "#B71C1C"),
        ("6. Hücre Ayırma", f"Uzaklık + Watershed\nd_min={best_ws_dist}, A≥250 px", "#E0F2F1", "#00695C"),
    ]
    xs = [0.15, 2.18, 4.21, 6.24, 8.27, 10.30]
    w, h, y0 = 1.68, 2.0, 0.35
    for i, (t_str, b_str, bg_c, ed_c) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((xs[i], y0), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=bg_c, edgecolor=ed_c, lw=1.7))
        ax.text(xs[i] + w / 2, y0 + h - 0.34, t_str, ha="center", va="center", fontsize=8.4, fontweight="bold", color=ed_c)
        ax.plot([xs[i] + 0.12, xs[i] + w - 0.12], [y0 + h - 0.62, y0 + h - 0.62], color=ed_c, lw=0.8, alpha=0.5)
        ax.text(xs[i] + w / 2, y0 + 0.72, b_str, ha="center", va="center", fontsize=7.6, color="#1F2937", linespacing=1.35)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.04, y0 + h / 2), xytext=(xs[i] + w + 0.04, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.32", lw=1.7, color="#374151"))
    ax.text(6.1, 2.72, f"Şekil 1 — Seçilen Nihai Görüntü İşleme Pipeline Akış Diyagramı ({winner_name})", ha="center", va="center", fontsize=9.8, fontweight="bold")
    plt.tight_layout(pad=0.2)
    fig.savefig(fig_dir / "sekil1_pipeline_akis.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Şekil 2: Yoğunluk Dönüşümleri ve Histogramlar (7 konfigürasyon: 2 CLAHE dahil!)
    int_items = [
        ("Orijinal\n[Yok]", apply_intensity(im_demo, "original")),
        ("Stretch\n[p0.5–p99.5]", apply_intensity(im_demo, "stretch_p05_995")),
        ("Hist. Eq.\n[Global]", apply_intensity(im_demo, "hist_eq")),
        ("CLAHE-1\n[clip=2, 8×8]", apply_intensity(im_demo, "clahe_2_8")),
        ("CLAHE-2\n[clip=4, 16×16]", apply_intensity(im_demo, "clahe_4_16")),
        (f"Hist. Match\n[Ref:{ref_fname}]", apply_intensity(im_demo, "hist_match", ref_img_u8)),
        ("Log Dönüşüm\n[Gauss5+ln(1+r)]", apply_intensity(apply_filter(im_demo, "gauss_5x5_s12"), "log")),
    ]
    fig, axes = plt.subplots(2, 7, figsize=(16.5, 5.0), dpi=175, gridspec_kw={"height_ratios": [1.35, 1.0]})
    for idx, (lbl, im_v) in enumerate(int_items):
        axes[0, idx].imshow(im_v, cmap="gray", vmin=0, vmax=255)
        axes[0, idx].set_title(lbl, fontsize=7.8, fontweight="bold")
        axes[0, idx].axis("off")
        _, t_o = apply_segmentation(im_v, "otsu")
        hist = cv2.calcHist([im_v], [0], None, [256], [0, 256]).ravel()
        axes[1, idx].bar(np.arange(256), hist, width=1.0, color="#2B5C8F")
        axes[1, idx].set_yscale("log")
        axes[1, idx].axvline(t_o, color="#D62828", ls="--", lw=1.2, label=f"T={t_o:.0f}")
        axes[1, idx].set_xlim(0, 255)
        axes[1, idx].tick_params(labelsize=6.5)
        axes[1, idx].legend(loc="upper right", fontsize=6.3)
        axes[1, idx].set_xlabel("Yoğunluk", fontsize=7.0)
        if idx == 0:
            axes[1, idx].set_ylabel("Frekans (log)", fontsize=7.3)
    fig.suptitle(f"Şekil 2 — {demo_fname} (GT={demo_gt}) Üzerinde Yoğunluk Dönüşümleri ve Log-Ölçekli Histogramlar", fontsize=10.0, fontweight="bold", y=1.02)
    plt.tight_layout(pad=0.4)
    fig.savefig(fig_dir / "sekil2_yogunluk_histogram.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Şekil 3: Segmentasyon ve Morfoloji / Watershed Karşılaştırması
    cs_g5 = apply_filter(apply_intensity(im_demo, "stretch_p05_995"), "gauss_5x5_s12")
    bw_fix, _ = apply_segmentation(cs_g5, "fixed", {"thresh": best_fixed_T})
    bw_ots, t_oc = apply_segmentation(cs_g5, "otsu")
    bw_adp, _ = apply_segmentation(cs_g5, "adaptive_gauss", {"block_size": best_adapt_B, "C": best_adapt_C})
    bw_tri, t_tr = apply_segmentation(cs_g5, "triangle")

    def _cnt_oc(bw_in):
        m = apply_morphology(bw_in, [("open", 3), ("close", 5)], fill_holes=True)
        return count_objects(m, min_area=250, use_watershed=False)[0]

    seg_panels = [
        (f"Sabit Eşik (T={best_fixed_T})\nSayım={_cnt_oc(bw_fix)}", bw_fix),
        (f"Otsu (T={t_oc:.0f})\nSayım={_cnt_oc(bw_ots)}", bw_ots),
        (f"Adaptif Gauss (B={best_adapt_B},C={best_adapt_C:.0f})\nSayım={_cnt_oc(bw_adp)}", bw_adp),
        (f"Triangle (T={t_tr:.0f})\nSayım={_cnt_oc(bw_tri)}", bw_tri),
    ]
    m_e5 = apply_morphology(bw_adp, [("erode", 5)])
    m_d5 = apply_morphology(bw_adp, [("dilate", 5)])
    m_o5 = apply_morphology(bw_adp, [("open", 5)])
    m_oc = apply_morphology(bw_adp, [("open", 3), ("close", 5)], fill_holes=True)
    ws_n, ws_l, _ = count_objects(m_oc, min_area=250, use_watershed=True, min_distance=best_ws_dist)

    morph_panels = [
        (f"Erosion (5×5 Elips)\nSayım={count_objects(m_e5,250)[0]}", m_e5),
        (f"Dilation (5×5 Elips)\nSayım={count_objects(m_d5,250)[0]}", m_d5),
        (f"Opening (5×5 Elips)\nSayım={count_objects(m_o5,250)[0]}", m_o5),
        (f"Open(3)→Close(5)+Fill+WS\nSayım={ws_n} (GT={demo_gt})", overlay_contours(im_demo, ws_l)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.5), dpi=175)
    for j, (t_s, im_p) in enumerate(seg_panels):
        axes[0, j].imshow(im_p, cmap="gray")
        axes[0, j].set_title(t_s, fontsize=8.1, fontweight="bold")
        axes[0, j].axis("off")
    for j, (t_s, im_p) in enumerate(morph_panels):
        axes[1, j].imshow(im_p if im_p.ndim == 3 else im_p, cmap=None if im_p.ndim == 3 else "gray")
        axes[1, j].set_title(t_s, fontsize=8.1, fontweight="bold")
        axes[1, j].axis("off")
    fig.suptitle(f"Şekil 3 — {demo_fname} (GT={demo_gt}) Üzerinde Segmentasyon (Üst) ve Morfoloji/Watershed (Alt) Çıktıları", fontsize=10.0, fontweight="bold", y=1.01)
    plt.tight_layout(pad=0.4)
    fig.savefig(fig_dir / "sekil3_segmentasyon_morfoloji.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Şekil 4: Nihai Pipeline Aşama Aşama Çıktıları (Doğrulama karesi val_fname)
    w_cnt, inter = execute_pipeline(val_sample_im, winner_cfg, ref_img_u8=ref_img_u8, return_intermediates=True)
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.8), dpi=175)
    axes[0, 0].imshow(val_sample_im, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"(a) Orijinal Gri Görüntü ({val_fname})\n[min={val_sample_im.min()}, max={val_sample_im.max()}]", fontsize=8.5, fontweight="bold")
    axes[0, 1].imshow(inter["filtered"], cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("(b) Ön Filtre + Yoğunluk Dönüşümü\n[Gaussian 5×5 (σ=1.2) + Log p99.9]", fontsize=8.5, fontweight="bold")
    axes[0, 2].imshow(inter["binary_raw"], cmap="gray")
    axes[0, 2].set_title(f"(c) Küresel Otsu İkili Maskesi\n[Eşik T = {inter['threshold']:.0f}]", fontsize=8.5, fontweight="bold")
    axes[1, 0].imshow(inter["binary_morph"], cmap="gray")
    axes[1, 0].set_title("(d) Morfolojik İyileştirme\n[Open(3×3) → Close(5×5) + HoleFill]", fontsize=8.5, fontweight="bold")
    if inter["dist_map"] is not None:
        coords = feature.peak_local_max(
            inter["dist_map"], min_distance=int(winner_cfg.get("min_distance", 22)),
            threshold_abs=float(winner_cfg.get("h_prominence", 4.0)), labels=inter["binary_morph"]
        )
        axes[1, 1].imshow(inter["dist_map"], cmap="magma")
        if len(coords) > 0:
            axes[1, 1].scatter(coords[:, 1], coords[:, 0], c="cyan", s=16, edgecolors="black", lw=0.5, label=f"Tohum={len(coords)}")
            axes[1, 1].legend(loc="upper right", fontsize=7.3)
        axes[1, 1].set_title(f"(e) Öklid Uzaklık Haritası & Tohumlar\n[d_min={winner_cfg.get('min_distance', 22)} px]", fontsize=8.5, fontweight="bold")
    else:
        axes[1, 1].imshow(inter["labels"] > 0, cmap="gray")
        axes[1, 1].set_title("(e) Bağlı Bileşen Maskesi", fontsize=8.5, fontweight="bold")
    axes[1, 2].imshow(overlay_contours(val_sample_im, inter["labels"]))
    axes[1, 2].set_title(f"(f) Nihai Sayım Çıktısı ({winner_name})\n[Tahmin = {w_cnt} | Referans GT = {val_gt}]", fontsize=8.5, fontweight="bold")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Şekil 4 — {val_fname} Üzerinde Nihai Pipeline'ın Aşama Aşama Çıktıları", fontsize=10.0, fontweight="bold", y=1.01)
    plt.tight_layout(pad=0.4)
    fig.savefig(fig_dir / "sekil4_pipeline_asamalari.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    run_pre_lock_pipeline()
