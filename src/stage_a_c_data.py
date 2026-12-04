"""
AŞAMA A, B ve C: Ortam/Veri İncelemesi, Deterministik Görüntü Seçimi ve Dev/Val Referans Sayıları
DEĞİŞMEZ KURAL 1 KORUMASI: Bu modül Sequence 02 test referans maskelerini (02_GT/TRA/*.tif)
KESİNLİKLE okumaz; 02_GT/TRA altında yalnızca hangi kare indekslerinde dosya bulunduğunu isimden doğrular.

Öğrenci: Halil İbrahim Korkmaz (264327009)
Seed = 27009 + 2026 = 29035
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

STUDENT_NO = "264327009"
STUDENT_NAME = "Halil İbrahim Korkmaz"
GITHUB_USER = "halilibrahimkorkmaz"
COURSE_NAME = "YZM507 Sayısal Görüntü İşleme (Yüksek Lisans) – Ara Sınav Projesi"
SEED = int(STUDENT_NO[-5:]) + 2026  # 27009 + 2026 = 29035
DATASET_URL = "https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip"

RAW_REGEX = re.compile(r"^t(\d+)\.(?:tif|tiff)$", re.IGNORECASE)
TRA_REGEX = re.compile(r"^man_track(\d+)\.(?:tif|tiff)$", re.IGNORECASE)
SEG_REGEX = re.compile(r"^man_seg(\d+)\.(?:tif|tiff)$", re.IGNORECASE)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_tiff_safe(path: str | Path) -> np.ndarray:
    """Türkçe karakter içeren Windows yollarında ve LZW TIFF dosyalarında güvenli görüntü okuma."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dosya bulunamadı: {p}")
    try:
        arr = tifffile.imread(str(p))
    except Exception:
        with Image.open(p) as im:
            arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError(f"2B gri seviyeli görüntü bekleniyordu, bulunan boyut: {arr.shape} ({p})")
    return np.ascontiguousarray(arr)


def to_uint8_deterministic(img: np.ndarray) -> np.ndarray:
    """
    Aşama A 16-bit / 8-bit Kuralı:
    - Veri uint8 ise doğrudan kopyası döndürülür (veri kaybı veya keyfi ölçekleme yapılmaz).
    - Veri uint16 ise her görüntüye aynı deterministik doğrusal dönüşüm uygulanır:
      tam 16-bit aralığı veya pozitif dinamik tepe değeri [0, 255] aralığına ölçeklenir.
    """
    if img.dtype == np.uint8:
        return img.copy()
    if img.dtype == np.uint16:
        hi = float(img.max())
        if hi <= 0.0:
            return np.zeros_like(img, dtype=np.uint8)
        scale = 255.0 / hi
        return np.clip(np.round(img.astype(np.float32) * scale), 0, 255).astype(np.uint8)
    raise TypeError(f"Beklenmeyen piksel veri tipi: {img.dtype}")


def ensure_dataset(project_dir: str | Path) -> Path:
    """Veriyi project_dir/data veya üst dizindeki data/ altında arar; yoksa resmî adresten indirir."""
    proj = Path(project_dir).resolve()
    candidates = [
        *([Path(os.environ["FLUO_DATASET_ROOT"])] if os.environ.get("FLUO_DATASET_ROOT") else []),
        proj / "data" / "Fluo-N2DH-GOWT1",
        proj.parent / "data" / "Fluo-N2DH-GOWT1",
    ]
    for c in candidates:
        if (c / "01").is_dir() and (c / "02").is_dir():
            return c

    data_dir = proj / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "Fluo-N2DH-GOWT1.zip"
    parent_zip = proj.parent / "data" / "Fluo-N2DH-GOWT1.zip"
    if parent_zip.is_file() and not zip_path.is_file():
        zip_path = parent_zip
    elif not zip_path.is_file():
        print(f"Eğitim veri seti indiriliyor: {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, str(zip_path))

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    target = data_dir / "Fluo-N2DH-GOWT1"
    assert (target / "01").is_dir() and (target / "02").is_dir(), "Veri arşivi beklenen klasör yapısını içermiyor!"
    return target


def scan_index_map(folder: Path, pattern: re.Pattern) -> dict[int, Path]:
    """Dosya adı kalıbını varsaymadan klasördeki dosyaları tarayıp kare indeks haritası döndürür."""
    if not folder.is_dir():
        return {}
    mapping: dict[int, Path] = {}
    for entry in sorted(folder.iterdir()):
        if entry.is_file():
            m = pattern.match(entry.name)
            if m:
                idx = int(m.group(1))
                if idx in mapping:
                    raise RuntimeError(f"Mükerrer kare indeksi ({idx}): {entry}")
                mapping[idx] = entry
    return dict(sorted(mapping.items()))


def run_stage_a(dataset_root: Path, fig_dir: Path) -> dict:
    """
    AŞAMA A: Klasör yapısını listeler, sekans istatistiklerini ve hücre/arka plan özelliklerini
    sayısal ve görsel olarak belgeler (02_GT piksel içerikleri kesinlikle okunmaz).
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    subdirs = sorted([p.relative_to(dataset_root).as_posix() for p in dataset_root.rglob("*") if p.is_dir()])

    seq_reports = {}
    for seq in ("01", "02"):
        raw_map = scan_index_map(dataset_root / seq, RAW_REGEX)
        tra_map = scan_index_map(dataset_root / f"{seq}_GT" / "TRA", TRA_REGEX)
        gt_seg_map = scan_index_map(dataset_root / f"{seq}_GT" / "SEG", SEG_REGEX)
        st_seg_map = scan_index_map(dataset_root / f"{seq}_ST" / "SEG", SEG_REGEX)

        shapes, dtypes = set(), set()
        mins, maxs, means, stds, medians, bg_dark_pcts = [], [], [], [], [], []
        for idx, fpath in raw_map.items():
            im = read_tiff_safe(fpath)
            shapes.add(im.shape)
            dtypes.add(str(im.dtype))
            mins.append(int(im.min()))
            maxs.append(int(im.max()))
            means.append(float(im.mean()))
            stds.append(float(im.std()))
            medians.append(float(np.median(im)))
            bg_dark_pcts.append(float(np.mean(im <= 6) * 100.0))

        assert len(shapes) == 1 and len(dtypes) == 1, f"Sekans {seq} içinde tutarsız boyut/dtype: {shapes}, {dtypes}"
        both_raw_and_tra = sorted(set(raw_map.keys()) & set(tra_map.keys()))

        seq_reports[seq] = {
            "n_raw_frames": len(raw_map),
            "raw_index_range": [min(raw_map.keys()), max(raw_map.keys())],
            "n_tra_annotated_frames": len(tra_map),
            "n_both_raw_and_tra": len(both_raw_and_tra),
            "n_gold_seg_frames": len(gt_seg_map),
            "n_silver_seg_frames": len(st_seg_map),
            "shape": list(next(iter(shapes))),
            "dtype": next(iter(dtypes)),
            "global_min": int(min(mins)),
            "global_max": int(max(maxs)),
            "mean_of_frame_means": round(float(np.mean(means)), 4),
            "mean_of_frame_stds": round(float(np.mean(stds)), 4),
            "median_of_frame_medians": round(float(np.median(medians)), 2),
            "mean_pct_pixels_le_6": round(float(np.mean(bg_dark_pcts)), 2),
            "sample_filename_pattern": raw_map[min(raw_map.keys())].name,
            "sample_tra_pattern": tra_map[min(tra_map.keys())].name,
        }

    # Sequence 01 üzerinde hücrelerin parlak, arka planın karanlık olduğunun ve çeşitliliğin veriden doğrulanması
    im0 = read_tiff_safe(dataset_root / "01" / "t000.tif")
    st0 = read_tiff_safe(dataset_root / "01_ST" / "SEG" / "man_seg000.tif")
    fg_pixels = im0[st0 > 0]
    bg_pixels = im0[st0 == 0]
    assert float(fg_pixels.mean()) > float(bg_pixels.mean()), "Beklenmeyen kontrast yönü!"

    cell_areas, cell_means = [], []
    for cid in np.unique(st0):
        if cid > 0:
            pix = im0[st0 == cid]
            cell_areas.append(int(pix.size))
            cell_means.append(round(float(pix.mean()), 2))
    cc_st0 = cv2.connectedComponents((st0 > 0).astype(np.uint8))[0] - 1

    polarity_and_diversity = {
        "verified_on": "01/t000.tif + 01_ST/SEG/man_seg000.tif",
        "cells_bright_bg_dark": bool(float(fg_pixels.mean()) > float(bg_pixels.mean())),
        "foreground_mean_intensity": round(float(fg_pixels.mean()), 2),
        "background_mean_intensity": round(float(bg_pixels.mean()), 2),
        "background_p99_intensity": float(np.percentile(bg_pixels, 99)),
        "cell_count_in_t000": len(cell_areas),
        "binary_cc_in_t000": int(cc_st0),
        "cell_area_min_px": int(min(cell_areas)),
        "cell_area_max_px": int(max(cell_areas)),
        "cell_mean_intensity_min": float(min(cell_means)),
        "cell_mean_intensity_max": float(max(cell_means)),
        "uint8_conversion_note": "Görüntüler doğrudan uint8 (8-bit) olduğundan kayıpsız olduğu gibi kullanılır; 16-bit gelmesi halinde to_uint8_deterministic() tanımlıdır.",
    }

    # Aşama A Görsel Ön İnceleme Şekli (Sequence 01 & 02 t000 + histogramlar)
    im02_0 = read_tiff_safe(dataset_root / "02" / "t000.tif")
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2), dpi=175)
    axes[0, 0].imshow(im0, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"Seq 01 — t000.tif (Orijinal uint8)\nmin={im0.min()}, max={im0.max()}, ort={im0.mean():.2f}", fontsize=8.8, fontweight="bold")
    axes[0, 1].imshow(np.power(im0 / max(float(im0.max()), 1.0), 0.45), cmap="gray")
    axes[0, 1].set_title("Seq 01 — t000.tif (γ=0.45 Görsel İnceleme)\nSoluk Hücreler ve Karanlık Nükleol Boşlukları", fontsize=8.8, fontweight="bold")
    axes[0, 2].hist(im0.ravel(), bins=128, range=(0, 255), color="#1D4ED8", log=True)
    axes[0, 2].set_title("Seq 01 — t000.tif Yoğunluk Histogramı (log)", fontsize=8.8, fontweight="bold")
    axes[0, 2].set_xlabel("Yoğunluk [0-255]"); axes[0, 2].set_ylabel("Frekans (log)"); axes[0, 2].grid(alpha=0.3, linestyle="--")

    axes[1, 0].imshow(im02_0, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title(f"Seq 02 — t000.tif (Orijinal uint8)\nmin={im02_0.min()}, max={im02_0.max()}, ort={im02_0.mean():.2f}", fontsize=8.8, fontweight="bold")
    axes[1, 1].imshow(np.power(im02_0 / max(float(im02_0.max()), 1.0), 0.45), cmap="gray")
    axes[1, 1].set_title("Seq 02 — t000.tif (γ=0.45 Görsel İnceleme)\nDaha Düşük Dinamik Aralık ve Yoğun Hücreler", fontsize=8.8, fontweight="bold")
    axes[1, 2].hist(im02_0.ravel(), bins=128, range=(0, 255), color="#059669", log=True)
    axes[1, 2].set_title("Seq 02 — t000.tif Yoğunluk Histogramı (log)", fontsize=8.8, fontweight="bold")
    axes[1, 2].set_xlabel("Yoğunluk [0-255]"); axes[1, 2].set_ylabel("Frekans (log)"); axes[1, 2].grid(alpha=0.3, linestyle="--")

    for r in (0, 1):
        for c in (0, 1):
            axes[r, c].axis("off")
    plt.tight_layout()
    fig.savefig(fig_dir / "asama_a_veri_on_inceleme.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "seed": SEED,
        "subdirs": subdirs,
        "sequences": seq_reports,
        "polarity_and_diversity": polarity_and_diversity,
    }


def validate_selection_dataframe(df: pd.DataFrame, dataset_root: Path, expected_seed: int = SEED):
    """Aşama B ve tüm sonraki aşamalarda çağrılan katı seçim doğrulama assert'leri."""
    assert len(df) == 30, f"Toplam 30 kare olmalı, bulunan: {len(df)}"
    expected_cols = ["group", "sequence", "frame_index", "image_filename", "block_id", "seed"]
    assert list(df.columns) == expected_cols, f"Sütun isimleri uyuşmuyor: {list(df.columns)}"
    assert (df["seed"].astype(int) == int(expected_seed)).all(), "Seed değeri tüm satırlarda eşleşmiyor!"

    counts = df["group"].value_counts().to_dict()
    assert counts == {"test": 15, "dev": 10, "val": 5}, f"Grup sayıları 10/5/15 olmalı: {counts}"
    assert df[["sequence", "frame_index"]].duplicated().sum() == 0, "Çakışan (mükerrer) kare bulundu!"

    dev_df = df[df["group"] == "dev"]
    val_df = df[df["group"] == "val"]
    test_df = df[df["group"] == "test"]
    assert (dev_df["sequence"] == "01").all() and (val_df["sequence"] == "01").all(), "dev ve val Sequence 01 olmalı!"
    assert (test_df["sequence"] == "02").all(), "test Sequence 02 olmalı!"

    dev_idx = sorted(dev_df["frame_index"].astype(int).tolist())
    val_idx = sorted(val_df["frame_index"].astype(int).tolist())
    for i in dev_idx:
        for j in val_idx:
            assert abs(i - j) >= 6, f"Dev ({i}) ve Val ({j}) arasında en az 5 ara kare (|i-j|>=6) kuralı ihlali!"

    blocks = []
    for b_id in sorted(test_df["block_id"].unique()):
        b_frames = sorted(test_df[test_df["block_id"] == b_id]["frame_index"].astype(int).tolist())
        assert len(b_frames) == 5, f"Blok {b_id} 5 kare içermeli!"
        assert b_frames == list(range(b_frames[0], b_frames[0] + 5)), f"Blok {b_id} ardışık değil: {b_frames}"
        blocks.append(b_frames)
    assert len(blocks) == 3, "Tam 3 test bloğu olmalı!"
    blocks.sort(key=lambda b: b[0])
    for k in range(2):
        assert blocks[k + 1][0] - blocks[k][-1] >= 6, (
            f"Test blokları arasında en az 5 ara kare boşluk olmalı: {blocks[k]} vs {blocks[k+1]}"
        )

    for _, row in df.iterrows():
        img_p = dataset_root / str(row["image_filename"])
        assert img_p.is_file(), f"Seçilen görüntü dosyası diskte yok: {img_p}"


def run_stage_b(dataset_root: Path, out_dir: Path, seed: int = SEED) -> tuple[pd.DataFrame, str]:
    """
    AŞAMA B: Hem görüntüsü hem TRA anotasyonu bulunan aday kareler arasından
    Seed = 29035 ile tekrarlanabilir seçim yapar, selected_frames.csv'yi yazar ve SHA-256 döndürür.
    """
    raw01 = scan_index_map(dataset_root / "01", RAW_REGEX)
    tra01 = scan_index_map(dataset_root / "01_GT" / "TRA", TRA_REGEX)
    cand01 = sorted(set(raw01.keys()) & set(tra01.keys()))

    raw02 = scan_index_map(dataset_root / "02", RAW_REGEX)
    tra02 = scan_index_map(dataset_root / "02_GT" / "TRA", TRA_REGEX)
    cand02 = sorted(set(raw02.keys()) & set(tra02.keys()))
    cand02_set = set(cand02)

    rng = np.random.default_rng(seed)

    # Sequence 01: önce 5 val, sonra |i - j| >= 6 koşulunu sağlayan 10 dev
    val_selected, dev_selected = None, None
    for _ in range(10_000):
        val_draw = sorted(int(x) for x in rng.choice(cand01, size=5, replace=False))
        eligible_dev = [x for x in cand01 if all(abs(int(x) - int(v)) >= 6 for v in val_draw)]
        if len(eligible_dev) >= 10:
            dev_draw = sorted(int(x) for x in rng.choice(eligible_dev, size=10, replace=False))
            val_selected, dev_selected = val_draw, dev_draw
            break
    if val_selected is None or dev_selected is None:
        # Deterministik yedek prosedür: seed'li permütasyon üzerinde açgözlü (greedy) arama
        perm01 = [int(x) for x in rng.permutation(cand01)]
        val_selected = sorted(perm01[:5])
        eligible_dev = [x for x in perm01[5:] if all(abs(x - v) >= 6 for v in val_selected)]
        dev_selected = sorted(eligible_dev[:10])

    # Sequence 02: her birinden 5 ardışık aday kare çıkabilen geçerli başlangıç noktaları
    valid_starts = [s for s in cand02 if all((s + d) in cand02_set for d in range(5))]
    starts_selected = None
    for _ in range(100_000):
        s_draw = sorted(int(x) for x in rng.choice(valid_starts, size=3, replace=False))
        if all(s_draw[k + 1] - (s_draw[k] + 4) >= 6 for k in range(2)):
            starts_selected = s_draw
            break
    if starts_selected is None:
        perm_starts = [int(x) for x in rng.permutation(valid_starts)]
        greedy = []
        for s in perm_starts:
            if all(abs(s - g) >= 10 for g in greedy):
                greedy.append(s)
            if len(greedy) == 3:
                starts_selected = sorted(greedy)
                break

    rows = []
    for idx in dev_selected:
        rows.append({
            "group": "dev",
            "sequence": "01",
            "frame_index": int(idx),
            "image_filename": f"01/{raw01[idx].name}",
            "block_id": 0,
            "seed": int(seed),
        })
    for idx in val_selected:
        rows.append({
            "group": "val",
            "sequence": "01",
            "frame_index": int(idx),
            "image_filename": f"01/{raw01[idx].name}",
            "block_id": 0,
            "seed": int(seed),
        })
    for blk_no, s in enumerate(starts_selected, start=1):
        for idx in range(s, s + 5):
            rows.append({
                "group": "test",
                "sequence": "02",
                "frame_index": int(idx),
                "image_filename": f"02/{raw02[idx].name}",
                "block_id": int(blk_no),
                "seed": int(seed),
            })

    df_sel = pd.DataFrame(rows)
    validate_selection_dataframe(df_sel, dataset_root, expected_seed=seed)

    out_csv = out_dir / "selected_frames.csv"
    df_sel.to_csv(out_csv, index=False)
    digest = sha256_file(out_csv)
    return df_sel, digest


def count_dev_val_tra_reference(dataset_root: Path, sequence: str, frame_index: int) -> tuple[int, np.ndarray]:
    """
    AŞAMA C Referans Okuyucu: YALNIZCA Sequence 01 (dev/val) için çalışır.
    Sequence 02 (test) referansı istenirse anında PermissionError fırlatır!
    """
    if str(sequence) != "01":
        raise PermissionError(
            "DEĞİŞMEZ KURAL 1 İHLALİ ENGELLENDİ: Sequence 02 (test) referansları Aşama C'de okunamaz!"
        )
    tra_path = dataset_root / "01_GT" / "TRA" / f"man_track{int(frame_index):03d}.tif"
    mask = read_tiff_safe(tra_path)
    unique_pos = np.unique(mask)
    unique_pos = unique_pos[unique_pos > 0]
    return int(len(unique_pos)), mask


def run_stage_c(dataset_root: Path, df_sel: pd.DataFrame, fig_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """
    AŞAMA C: Yalnızca dev (10) ve val (5) referanslarını hesaplar, etiketleri ham görüntüler
    üzerine bindirerek 15 karenin tamamını görsel olarak kontrol eder ve notları kaydeder.
    """
    sub = df_sel[df_sel["group"].isin(["dev", "val"])].copy().reset_index(drop=True)
    ref_counts = []
    notes = []

    fig, axes = plt.subplots(3, 5, figsize=(15.5, 9.5), dpi=165)
    for idx_row, row in sub.iterrows():
        f_idx = int(row["frame_index"])
        seq = str(row["sequence"])
        cnt, tra_mask = count_dev_val_tra_reference(dataset_root, seq, f_idx)
        ref_counts.append(cnt)

        raw_im = to_uint8_deterministic(read_tiff_safe(dataset_root / str(row["image_filename"])))
        st_path = dataset_root / "01_ST" / "SEG" / f"man_seg{f_idx:03d}.tif"
        st_mask = read_tiff_safe(st_path) if st_path.is_file() else (tra_mask > 0).astype(np.uint16)
        bin_cc = cv2.connectedComponents((st_mask > 0).astype(np.uint8))[0] - 1

        # Görsel kontrol için gamma düzeltmeli arka plan + kırmızı TRA merkezleri
        hi = max(float(np.percentile(raw_im, 99.8)), 10.0)
        vis_gray = (np.power(np.clip(raw_im.astype(np.float32) / hi, 0.0, 1.0), 0.48) * 255.0).astype(np.uint8)
        rgb = cv2.cvtColor(vis_gray, cv2.COLOR_GRAY2RGB)

        dim_cells_in_frame = 0
        for gid in np.unique(tra_mask):
            if gid <= 0:
                continue
            ys, xs = np.where(tra_mask == gid)
            cx, cy = int(xs.mean()), int(ys.mean())
            mean_val = float(raw_im[ys, xs].mean())
            if mean_val < 8.0:
                dim_cells_in_frame += 1
            cv2.drawMarker(rgb, (cx, cy), (255, 60, 60), cv2.MARKER_CROSS, 14, 2)

        ax = axes[idx_row // 5, idx_row % 5]
        ax.imshow(rgb)
        ax.set_title(
            f"{row['group'].upper()} | t{f_idx:03d}.tif\nTRA GT={cnt} | ST_CC={bin_cc} | Soluk={dim_cells_in_frame}",
            fontsize=8.0, fontweight="bold"
        )
        ax.axis("off")

        if cnt != bin_cc or dim_cells_in_frame > 0:
            notes.append({
                "group": row["group"],
                "frame_index": f_idx,
                "tra_count": cnt,
                "st_binary_cc": int(bin_cc),
                "dim_marker_count_mean_lt_8": dim_cells_in_frame,
                "note": (
                    "Temas eden hücre veya ST/TRA sınır farkı mevcut" if cnt != bin_cc
                    else "Çok düşük parlaklıklı (soluk GFP) hücreler mevcut"
                ),
            })

    sub["ref_count"] = ref_counts
    fig.suptitle(
        "Aşama C Görsel Kontrol: Geliştirme (10) ve Doğrulama (5) Karelerinde Ham Görüntü Üzerine TRA Referans İşaretçileri",
        fontsize=10.2, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "asama_c_dev_val_tra_kontrol.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return sub, notes
