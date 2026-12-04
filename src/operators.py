"""
AŞAMA D, E, F, G ve H: Klasik Görüntü İşleme Operatörleri ve Pipeline Yürütücüsü
Derin öğrenme veya önceden eğitilmiş hiçbir model içermez; yalnızca OpenCV, NumPy, SciPy ve scikit-image
tabanlı deterministik klasik algoritmalar kullanılır.
"""

from __future__ import annotations

import time
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, feature, filters, segmentation


# ============================================================================
# AŞAMA E: YOĞUNLUK DÖNÜŞÜMLERİ
# ============================================================================

def apply_intensity(img_u8: np.ndarray, mode: str, ref_img_u8: np.ndarray | None = None) -> np.ndarray:
    assert img_u8.dtype == np.uint8, f"8-bit gri görüntü bekleniyor, bulunan: {img_u8.dtype}"
    if mode == "original":
        return img_u8.copy()

    if mode == "stretch_p1_99":
        lo, hi = map(float, np.percentile(img_u8, [1.0, 99.0]))
        if hi <= lo:
            hi = max(lo + 1.0, float(img_u8.max()), 1.0)
        res = exposure.rescale_intensity(img_u8.astype(np.float32), in_range=(lo, hi), out_range=(0.0, 255.0))
        return np.clip(np.round(res), 0, 255).astype(np.uint8)

    if mode == "stretch_p05_995":
        lo, hi = map(float, np.percentile(img_u8, [0.5, 99.5]))
        if hi <= lo:
            hi = max(lo + 1.0, float(img_u8.max()), 1.0)
        res = exposure.rescale_intensity(img_u8.astype(np.float32), in_range=(lo, hi), out_range=(0.0, 255.0))
        return np.clip(np.round(res), 0, 255).astype(np.uint8)

    if mode == "hist_eq":
        return cv2.equalizeHist(img_u8)

    if mode == "clahe_2_8":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img_u8)

    if mode == "clahe_4_16":
        return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(16, 16)).apply(img_u8)

    if mode == "hist_match":
        if ref_img_u8 is None:
            raise ValueError("hist_match için geliştirme kümesinden seçilmiş referans görüntü zorunludur!")
        matched = exposure.match_histograms(img_u8, ref_img_u8)
        return np.clip(np.round(matched), 0, 255).astype(np.uint8)

    if mode == "log":
        img_f = img_u8.astype(np.float32)
        r_max = max(float(np.percentile(img_f, 99.9)), float(img_f.max()), 1.0)
        c = 255.0 / np.log1p(r_max)
        return np.clip(np.round(c * np.log1p(np.clip(img_f, 0.0, r_max))), 0, 255).astype(np.uint8)

    raise ValueError(f"Bilinmeyen yoğunluk dönüşümü: {mode}")


# ============================================================================
# AŞAMA F: UZAMSAL FİLTRELER (YUMUŞATMA VE KESKİNLEŞTİRME)
# ============================================================================

def apply_filter(img_u8: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return img_u8.copy()
    if mode == "gauss_3x3_s08":
        return cv2.GaussianBlur(img_u8, (3, 3), sigmaX=0.8, sigmaY=0.8)
    if mode == "gauss_5x5_s12":
        return cv2.GaussianBlur(img_u8, (5, 5), sigmaX=1.2, sigmaY=1.2)
    if mode == "gauss_7x7_s16":
        return cv2.GaussianBlur(img_u8, (7, 7), sigmaX=1.6, sigmaY=1.6)
    if mode == "median_3x3":
        return cv2.medianBlur(img_u8, 3)
    if mode == "median_5x5":
        return cv2.medianBlur(img_u8, 5)
    if mode == "laplacian_sharpen":
        # 8-komşuluklu izotropik Laplace çekirdeği: g = f - alpha * nabla^2 f (alpha = 0.4)
        kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32)
        lap = cv2.filter2D(img_u8.astype(np.float32), cv2.CV_32F, kernel)
        return np.clip(np.round(img_u8.astype(np.float32) - 0.4 * lap), 0, 255).astype(np.uint8)
    if mode == "unsharp_5x5":
        blur = cv2.GaussianBlur(img_u8.astype(np.float32), (5, 5), sigmaX=1.2, sigmaY=1.2)
        mask = img_u8.astype(np.float32) - blur
        return np.clip(np.round(img_u8.astype(np.float32) + 1.0 * mask), 0, 255).astype(np.uint8)
    raise ValueError(f"Bilinmeyen filtre: {mode}")


# ============================================================================
# AŞAMA G: SEGMENTASYON YÖNTEMLERİ
# ============================================================================

def apply_segmentation(img_u8: np.ndarray, mode: str, params: dict | None = None) -> tuple[np.ndarray, float]:
    p = params or {}
    if mode == "otsu":
        t_val, bw = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw > 0, float(t_val)

    if mode == "fixed":
        t_fixed = int(p.get("thresh", 25))
        t_val, bw = cv2.threshold(img_u8, t_fixed, 255, cv2.THRESH_BINARY)
        return bw > 0, float(t_val)

    if mode == "adaptive_gauss":
        bs = int(p.get("block_size", 121))
        if bs % 2 == 0:
            bs += 1
        c_val = float(p.get("C", -4.0))
        bw = cv2.adaptiveThreshold(img_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c_val)
        return bw > 0, c_val

    if mode == "adaptive_mean":
        bs = int(p.get("block_size", 121))
        if bs % 2 == 0:
            bs += 1
        c_val = float(p.get("C", -4.0))
        bw = cv2.adaptiveThreshold(img_u8, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, c_val)
        return bw > 0, c_val

    if mode == "triangle":
        t_val = float(filters.threshold_triangle(img_u8))
        return (img_u8 > t_val), t_val

    if mode == "kmeans_k2":
        # Deterministik 1B 2-küme K-Means (başlangıç merkezleri: min ve max yoğunluk)
        vals = img_u8.astype(np.float32)
        c0, c1 = float(vals.min()), float(vals.max())
        if c1 <= c0:
            return np.zeros_like(img_u8, dtype=bool), 0.0
        for _ in range(25):
            mid = 0.5 * (c0 + c1)
            m1 = vals > mid
            m0 = ~m1
            if not np.any(m1) or not np.any(m0):
                break
            new_c0 = float(vals[m0].mean())
            new_c1 = float(vals[m1].mean())
            if abs(new_c0 - c0) < 1e-3 and abs(new_c1 - c1) < 1e-3:
                c0, c1 = new_c0, new_c1
                break
            c0, c1 = new_c0, new_c1
        t_km = 0.5 * (c0 + c1)
        return (img_u8 > t_km), float(t_km)

    raise ValueError(f"Bilinmeyen segmentasyon yöntemi: {mode}")


# ============================================================================
# AŞAMA H: MORFOLOJİ VE TEMAS EDEN HÜCRE AYIRMA (WATERSHED)
# ============================================================================

def _ellipse_se(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k)))


def apply_morphology(mask_bool: np.ndarray, ops: list[tuple[str, int]], fill_holes: bool = False) -> np.ndarray:
    cur = (mask_bool.astype(np.uint8)) * 255
    for op_name, ksize in ops:
        se = _ellipse_se(int(ksize))
        if op_name == "erode":
            cur = cv2.erode(cur, se, iterations=1)
        elif op_name == "dilate":
            cur = cv2.dilate(cur, se, iterations=1)
        elif op_name == "open":
            cur = cv2.morphologyEx(cur, cv2.MORPH_OPEN, se)
        elif op_name == "close":
            cur = cv2.morphologyEx(cur, cv2.MORPH_CLOSE, se)
        else:
            raise ValueError(f"Bilinmeyen morfolojik işlem: {op_name}")
    out_bool = cur > 0
    if fill_holes:
        out_bool = ndi.binary_fill_holes(out_bool)
    return out_bool


def count_objects(
    mask_bool: np.ndarray,
    min_area: int = 200,
    use_watershed: bool = False,
    min_distance: int = 22,
    h_prominence: float = 4.0,
    dist_sigma: float = 3.0,
) -> tuple[int, np.ndarray, np.ndarray | None]:
    """
    Küçük nesneleri temizler (area >= min_area). use_watershed=True ise Öklid uzaklık dönüşümü
    ve yerel maksimum tohumları ile bitişik hücreleri ayırır.
    """
    n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    valid_cc = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= int(min_area)) + 1
    clean_bool = np.isin(cc_labels, valid_cc)

    if not np.any(clean_bool):
        empty = np.zeros(mask_bool.shape, dtype=np.int32)
        return 0, empty, (empty.astype(np.float32) if use_watershed else None)

    if not use_watershed:
        relabeled = np.zeros_like(cc_labels, dtype=np.int32)
        for new_id, old_id in enumerate(valid_cc, start=1):
            relabeled[cc_labels == old_id] = new_id
        return int(len(valid_cc)), relabeled, None

    fg_filled = ndi.binary_fill_holes(clean_bool)
    dist = ndi.distance_transform_edt(fg_filled).astype(np.float32)
    dist_s = cv2.GaussianBlur(dist, (0, 0), float(dist_sigma)) if dist_sigma > 0 else dist

    coords = feature.peak_local_max(
        dist_s,
        min_distance=int(min_distance),
        threshold_abs=float(h_prominence),
        labels=fg_filled,
    )
    marker_mask = np.zeros(fg_filled.shape, dtype=bool)
    if len(coords) > 0:
        marker_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(marker_mask)

    ws = segmentation.watershed(-dist_s, markers=markers, mask=fg_filled)
    # Tepe yüksekliği h_prominence altında kalan bağımsız küçük hücreleri koru
    missed = fg_filled & (ws == 0)
    if np.any(missed):
        m_lbl, n_m = ndi.label(missed)
        cur_max = int(ws.max())
        for mid in range(1, n_m + 1):
            m_reg = m_lbl == mid
            if int(np.sum(m_reg)) >= int(min_area):
                cur_max += 1
                ws[m_reg] = cur_max

    u_ids, u_counts = np.unique(ws[ws > 0], return_counts=True)
    keep_ids = u_ids[u_counts >= int(min_area)]
    lut = np.zeros(int(ws.max()) + 1, dtype=np.int32)
    lut[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
    out_labels = lut[ws]
    return int(len(keep_ids)), out_labels, dist_s


def run_baseline_fixed(img_u8: np.ndarray, min_area: int) -> tuple[int, np.ndarray, np.ndarray, float]:
    """Aşama D Sabitlenmiş Baseline: Gri görüntü -> Otsu -> Bağlı Bileşen Analizi -> Sayım."""
    bw_bool, t_val = apply_segmentation(img_u8, "otsu")
    cnt, labels, _ = count_objects(bw_bool, min_area=int(min_area), use_watershed=False)
    return cnt, labels, bw_bool, t_val


def execute_pipeline(
    img_u8: np.ndarray,
    config: dict,
    ref_img_u8: np.ndarray | None = None,
    return_intermediates: bool = False,
):
    """
    Tam parametrik klasik görüntü işleme pipeline'ı.
    filter_first=True ise (örn. log dönüşümü öncesi foton gürültüsü bastırma): filtre -> yoğunluk.
    Varsayılan: yoğunluk -> filtre -> segmentasyon -> morfoloji -> sayım/watershed.
    """
    int_mode = config.get("intensity", "original")
    flt_mode = config.get("filter", "none")
    filter_first = bool(config.get("filter_first", False))

    if filter_first:
        s1 = apply_filter(img_u8, flt_mode)
        s2 = apply_intensity(s1, int_mode, ref_img_u8=ref_img_u8)
        im_int, im_flt = s2, s2
    else:
        im_int = apply_intensity(img_u8, int_mode, ref_img_u8=ref_img_u8)
        im_flt = apply_filter(im_int, flt_mode)

    seg_mode = config.get("segmentation", "otsu")
    seg_params = config.get("seg_params", {})
    bw_raw, t_val = apply_segmentation(im_flt, seg_mode, seg_params)

    morph_ops = [tuple(x) for x in config.get("morph_ops", [])]
    fill_holes = bool(config.get("fill_holes", False))
    bw_morph = apply_morphology(bw_raw, morph_ops, fill_holes=fill_holes)

    cnt, labels, dist_map = count_objects(
        bw_morph,
        min_area=int(config.get("min_area", 250)),
        use_watershed=bool(config.get("watershed", False)),
        min_distance=int(config.get("min_distance", 22)),
        h_prominence=float(config.get("h_prominence", 4.0)),
        dist_sigma=float(config.get("dist_sigma", 3.0)),
    )

    if not return_intermediates:
        return int(cnt)

    return int(cnt), {
        "original": img_u8,
        "intensity": im_int,
        "filtered": im_flt,
        "binary_raw": bw_raw,
        "binary_morph": bw_morph,
        "labels": labels,
        "dist_map": dist_map,
        "threshold": t_val,
    }


def pipeline_complexity(config: dict) -> int:
    """Aşama J eşitlik bozucu için aktif işlem adımı sayısını hesaplar."""
    steps = 1  # segmentasyon + bağlı bileşen her zaman var
    if config.get("intensity", "original") != "original":
        steps += 1
    if config.get("filter", "none") != "none":
        steps += 1
    steps += len(config.get("morph_ops", []))
    if config.get("fill_holes", False):
        steps += 1
    if config.get("watershed", False):
        steps += 1
    return int(steps)


def evaluate_on_memory_images(
    images_u8: list[np.ndarray],
    gt_counts: list[int],
    fn_single,
    n_repeats: int = 3,
) -> tuple[dict, list[int], list[float]]:
    """
    Aşama I Süre Kuralı: Görüntü okuma HARİÇ (bellekteki görüntüler üzerinde),
    her görüntü için `n_repeats` tekrarın ortalama işlem süresini (saniye) ölçer.
    """
    preds: list[int] = []
    per_image_sec: list[float] = []

    for im in images_u8:
        rep_times = []
        last_cnt = 0
        for _ in range(int(n_repeats)):
            t0 = time.perf_counter()
            last_cnt = int(fn_single(im))
            rep_times.append(time.perf_counter() - t0)
        preds.append(last_cnt)
        per_image_sec.append(float(np.mean(rep_times)))

    gt_arr = np.asarray(gt_counts, dtype=np.float64)
    pr_arr = np.asarray(preds, dtype=np.float64)
    err = pr_arr - gt_arr

    metrics = {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Bias": float(np.mean(err)),
        "Exact_Accuracy": float(np.mean(err == 0)),
        "mean_time_s": float(np.mean(per_image_sec)),
    }
    return metrics, preds, per_image_sec
