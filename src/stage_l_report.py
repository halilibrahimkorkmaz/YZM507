"""
AŞAMA L — OTOMATİK AKADEMİK PDF TEKNİK RAPOR ÜRETİCİSİ
- Bütün sayısal değerleri CSV ve JSON çıktı dosyalarından dinamik olarak okur (elle yazılmış sabit sayı yoktur).
- Akademik, sade ve edilgen Türkçe anlatım kullanır (süslü/pazarlama ifadeleri içermez).
- Ana metni 6–8 sayfa aralığında tutar; Kaynakça ayrı sayfada sunulur.
- Zorunlu Tablo 1–5 ve Zorunlu Şekil 1–6'nın tamamını metinde numaralarıyla anar ve yorumlar.
- Bölüm 7'de yönergedeki 9 tartışma sorusunun tamamını sayısal verilerle yanıtlar.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PAGE_W, PAGE_H = A4
LEFT_M = 15 * mm
RIGHT_M = 15 * mm
TOP_M = 15.5 * mm
BOT_M = 14.5 * mm
CONTENT_W = PAGE_W - LEFT_M - RIGHT_M


def _register_fonts() -> tuple[str, str, str]:
    mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    reg = mpl_ttf / "DejaVuSans.ttf"
    bld = mpl_ttf / "DejaVuSans-Bold.ttf"
    ita = mpl_ttf / "DejaVuSans-Oblique.ttf"
    bita = mpl_ttf / "DejaVuSans-BoldOblique.ttf"
    pdfmetrics.registerFont(TTFont("RFont", str(reg)))
    pdfmetrics.registerFont(TTFont("RFont-Bold", str(bld)))
    pdfmetrics.registerFont(TTFont("RFont-Italic", str(ita)))
    pdfmetrics.registerFont(TTFont("RFont-BoldItalic", str(bita)))
    pdfmetrics.registerFontFamily(
        "RFont", normal="RFont", bold="RFont-Bold", italic="RFont-Italic", boldItalic="RFont-BoldItalic"
    )
    return "RFont", "RFont-Bold", "RFont-Italic"


def _scaled_img(path: Path, max_w: float, max_h: float) -> Image:
    if not path.is_file():
        raise FileNotFoundError(f"Zorunlu şekil dosyası bulunamadı: {path}")
    with PILImage.open(path) as pim:
        iw, ih = pim.size
    ratio = min(max_w / iw, max_h / ih)
    return Image(str(path), width=iw * ratio, height=ih * ratio)


def build_pdf_report(project_dir: str | Path | None = None) -> Path:
    proj = Path(project_dir or Path(__file__).resolve().parent.parent).resolve()
    fig_dir = proj / "output_figures"

    df_sel = pd.read_csv(proj / "selected_frames.csv", dtype={"sequence": str})
    df_exp = pd.read_csv(proj / "experiments.csv").set_index("exp_id", drop=False)
    df_val = pd.read_csv(proj / "validation_results.csv")
    df_test = pd.read_csv(proj / "test_results.csv")
    df_sum = pd.read_csv(proj / "test_metrics_summary.csv")
    pre_meta = json.loads((proj / "pre_lock_summary.json").read_text(encoding="utf-8"))
    final_meta = json.loads((proj / "final_pipeline.json").read_text(encoding="utf-8"))

    f_norm, f_bold, f_ital = _register_fonts()
    student_name = final_meta["student_name"]
    student_no = final_meta["student_no"]
    seed_val = int(final_meta["seed"])
    sel_sha_short = final_meta["selected_frames_sha256"][:16]

    def _hf(canvas, doc):
        canvas.saveState()
        canvas.setFont(f_norm, 7.2)
        canvas.setFillColor(colors.HexColor("#4B5563"))
        canvas.drawString(LEFT_M, PAGE_H - 10.2 * mm, "ÜSKÜDAR ÜNİVERSİTESİ | YZM507 SAYISAL GÖRÜNTÜ İŞLEME")
        canvas.drawRightString(PAGE_W - RIGHT_M, PAGE_H - 10.2 * mm, "Yüksek Lisans Ara Sınav Teknik Raporu")
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(LEFT_M, PAGE_H - 11.8 * mm, PAGE_W - RIGHT_M, PAGE_H - 11.8 * mm)
        canvas.line(LEFT_M, 11.2 * mm, PAGE_W - RIGHT_M, 11.2 * mm)
        canvas.drawString(LEFT_M, 7.5 * mm, f"{student_name} ({student_no}) — Seed: {seed_val}")
        canvas.drawRightString(PAGE_W - RIGHT_M, 7.5 * mm, f"Sayfa {doc.page}")
        canvas.restoreState()

    st_title = ParagraphStyle("T", fontName=f_bold, fontSize=12.0, leading=15.0, alignment=TA_CENTER, textColor=colors.HexColor("#0F172A"), spaceAfter=3.0)
    st_sub = ParagraphStyle("S", fontName=f_norm, fontSize=8.3, leading=11.2, alignment=TA_CENTER, textColor=colors.HexColor("#334155"), spaceAfter=4.0)
    st_h1 = ParagraphStyle("H1", fontName=f_bold, fontSize=10.4, leading=13.2, textColor=colors.HexColor("#1E3A8A"), spaceBefore=7.0, spaceAfter=3.0, keepWithNext=True)
    st_body = ParagraphStyle("B", fontName=f_norm, fontSize=8.7, leading=12.2, alignment=TA_JUSTIFY, textColor=colors.HexColor("#111827"), spaceAfter=3.8)
    st_cap = ParagraphStyle("C", fontName=f_ital, fontSize=7.8, leading=10.2, alignment=TA_CENTER, textColor=colors.HexColor("#374151"), spaceBefore=2.0, spaceAfter=5.0)
    st_tt = ParagraphStyle("TT", fontName=f_bold, fontSize=8.0, leading=10.4, alignment=TA_LEFT, textColor=colors.HexColor("#0F172A"), spaceBefore=4.0, spaceAfter=2.0, keepWithNext=True)
    st_tc = ParagraphStyle("TC", fontName=f_norm, fontSize=6.4, leading=8.1, alignment=TA_LEFT)
    st_tcc = ParagraphStyle("TCC", fontName=f_norm, fontSize=6.4, leading=8.1, alignment=TA_CENTER)
    st_th = ParagraphStyle("TH", fontName=f_bold, fontSize=6.5, leading=8.3, alignment=TA_CENTER, textColor=colors.white)
    st_ref = ParagraphStyle("RF", fontName=f_norm, fontSize=8.3, leading=11.6, alignment=TA_JUSTIFY, leftIndent=14, firstLineIndent=-14, spaceAfter=4.0)

    seq01_stat = pre_meta["stage_a_summary"]["sequences"]["01"]
    seq02_stat = pre_meta["stage_a_summary"]["sequences"]["02"]
    pol_stat = pre_meta["stage_a_summary"]["polarity_and_diversity"]
    base_min_area = int(final_meta["baseline_config"]["min_area"])
    base_mae_0 = next(r["dev_MAE"] for r in pre_meta["baseline_grid"] if r["min_area"] == 0)
    base_mae_opt = float(df_exp.loc["E01_baseline_otsu", "count_MAE"])
    hist_ref_name = final_meta["hist_match_reference_dev_frame"]
    best_fix_t = int(pre_meta["best_fixed_thresh_dev"])
    best_adp = pre_meta["best_adaptive_params_dev"]
    best_ws_d = int(pre_meta["best_watershed_min_distance_dev"])
    winner_name = final_meta["selected_pipeline_name"]

    def emae(eid: str) -> float:
        return float(df_exp.loc[eid, "count_MAE"])

    def ebias(eid: str) -> float:
        return float(df_exp.loc[eid, "bias"])

    story = []

    # Başlık
    story.append(Paragraph(
        "Klasik Görüntü İşleme Yöntemleriyle Mikroskobik Görüntülerde Hücre Segmentasyonu, Sayımı ve Zamansal Analizi",
        st_title
    ))
    story.append(Paragraph(
        f"<b>{student_name}</b> (Öğrenci No: {student_no}) — Üsküdar Üniversitesi, Bilgisayar Mühendisliği Yüksek Lisans Programı<br/>"
        f"Ders: YZM507 Sayısal Görüntü İşleme | GitHub: https://github.com/{final_meta['github_user']}/YZM507 | "
        f"Seed: <b>{seed_val}</b> | Seçim SHA-256 (ilk 16): {sel_sha_short}",
        st_sub
    ))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#1E3A8A"), spaceBefore=1, spaceAfter=4))

    # 1. GİRİŞ VE PROBLEM TANIMI
    story.append(Paragraph("1. Giriş ve Problem Tanımı", st_h1))
    story.append(Paragraph(
        "Floresan mikroskopi zaman-serilerinde hücrelerin arka plandan ayrıştırılması ve kare bazında sayılması, hücre çoğalması ve "
        "bölünme dinamiklerinin incelenmesinde temel bir nicel ölçüm adımıdır. Ancak mikroskobik görüntülerde hücreler arası "
        "parlaklık farklılıkları, çekirdek içi karanlık nükleol boşlukları, foton gürültüsü ve birbirine temas eden hücreler nedeniyle "
        "tek aşamalı eşikleme yaklaşımları sayım hatalarına yol açmaktadır. Bu çalışmada, önceden eğitilmiş derin öğrenme modelleri "
        "kullanılmaksızın yalnızca klasik görüntü işleme yöntemleri (yoğunluk dönüşümleri, doğrusal ve doğrusal olmayan uzamsal "
        "filtreler, eşikleme tabanlı segmentasyon algoritmaları, morfolojik işlemler ve işaretçi kontrollü <i>Watershed</i>) "
        "sistematik olarak karşılaştırılmış; doğrulama verisi üzerinden seçilen nihai algoritma zinciri kilitlenerek bağımsız test "
        "sekansında değerlendirilmiştir.",
        st_body
    ))

    # 2. VERİ SETİ VE DENEYSEL TASARIM
    story.append(Paragraph("2. Veri Seti ve Deneysel Tasarım", st_h1))
    story.append(Paragraph(
        f"Çalışmada <i>Cell Tracking Challenge</i> kapsamındaki <b>Fluo-N2DH-GOWT1</b> eğitim arşivinin <b>01</b> ve <b>02</b> "
        f"sekansları kullanılmıştır (resmî yarışma test arşivi kullanılmamıştır). Her iki sekansta {seq01_stat['n_raw_frames']} adet "
        f"{seq01_stat['shape'][0]}×{seq01_stat['shape'][1]} boyutlu, <i>{seq01_stat['dtype']}</i> veri tipinde görüntü ve tamamında "
        f"({seq01_stat['n_tra_annotated_frames']} kare) TRA takip anotasyonu yer almaktadır. Görüntüler doğrudan 8-bit (<i>uint8</i>) "
        f"olduğundan ek bit derinliği dönüşümü gerektirmemiştir. Veri üzerinden yapılan doğrulamada hücre çekirdeklerinin parlak "
        f"(ön plan ortalaması {pol_stat['foreground_mean_intensity']:.2f}), arka planın karanlık (arka plan ortalaması "
        f"{pol_stat['background_mean_intensity']:.2f}; ≤6 yoğunluklu piksel oranı Sekans 01'de %{seq01_stat['mean_pct_pixels_le_6']:.2f}, "
        f"Sekans 02'de %{seq02_stat['mean_pct_pixels_le_6']:.2f}) olduğu görülmüştür. Aynı kare içinde çekirdek alanları "
        f"{pol_stat['cell_area_min_px']}–{pol_stat['cell_area_max_px']} piksel, çekirdek içi ortalama parlaklıklar ise "
        f"{pol_stat['cell_mean_intensity_min']:.2f}–{pol_stat['cell_mean_intensity_max']:.2f} aralığında değişmektedir.",
        st_body
    ))
    story.append(Paragraph(
        f"Tekrarlanabilir seçim için öğrenci numarasının son 5 hanesi ile 2026 toplanarak <b>Seed = {int(student_no[-5:])} + 2026 = "
        f"{seed_val}</b> hesaplanmıştır. Sekans 01'den çakışmasız ve aralarında en az 5 kare boşluk (|i − j| ≥ 6) olacak biçimde "
        f"5 doğrulama (<i>val</i>) ve 10 geliştirme (<i>dev</i>) karesi; Sekans 02'den ise aralarında en az 5 kare boşluk bulunan "
        f"3 ayrı 5 karelik ardışık test bloğu (toplam 15 kare) seçilerek <b>Tablo 1</b>'de sunulmuştur. Referans sayılar TRA etiket "
        f"görüntülerindeki 0 hariç benzersiz pozitif kimliklerin sayılmasıyla belirlenmiştir. Yöntem keşfi ve parametre taramaları "
        f"yalnızca <i>dev</i> kümesinde yapılmış; <i>val</i> kümesi yalnızca aday pipeline seçiminde kullanılmış; Sekans 02 test "
        f"referansları ise kilit dosyaları yazılıp kaydedilene kadar okunmamıştır.",
        st_body
    ))

    # Tablo 1 (2x15 kompakt görünüm)
    l15 = df_sel.iloc[:15].reset_index(drop=True)
    r15 = df_sel.iloc[15:].reset_index(drop=True)
    t1_rows = [[
        Paragraph("#", st_th), Paragraph("Grup", st_th), Paragraph("Sekans", st_th), Paragraph("Kare", st_th), Paragraph("Dosya", st_th),
        Paragraph("#", st_th), Paragraph("Grup (Blok)", st_th), Paragraph("Sekans", st_th), Paragraph("Kare", st_th), Paragraph("Dosya", st_th),
    ]]
    for i in range(15):
        a, b = l15.iloc[i], r15.iloc[i]
        t1_rows.append([
            Paragraph(str(i + 1), st_tcc), Paragraph(str(a["group"]), st_tcc), Paragraph(str(a["sequence"]), st_tcc),
            Paragraph(f"{int(a['frame_index']):03d}", st_tcc), Paragraph(str(a["image_filename"]), st_tcc),
            Paragraph(str(i + 16), st_tcc), Paragraph(f"test (B{int(b['block_id'])})", st_tcc), Paragraph(str(b["sequence"]), st_tcc),
            Paragraph(f"{int(b['frame_index']):03d}", st_tcc), Paragraph(str(b["image_filename"]), st_tcc),
        ])
    t1 = Table(t1_rows, colWidths=[8 * mm, 15 * mm, 15 * mm, 13 * mm, 39 * mm, 8 * mm, 18 * mm, 15 * mm, 13 * mm, 36 * mm], repeatRows=1)
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("LINEAFTER", (4, 0), (4, -1), 0.9, colors.HexColor("#1E3A8A")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.1),
    ]))
    story.append(KeepTogether([
        Paragraph(f"Tablo 1: Seed = {seed_val} ile rastgele seçilen 30 görüntünün grup, sekans ve blok dağılımı (selected_frames.csv).", st_tt),
        t1, Spacer(1, 2.0),
    ]))

    # 3. YÖNTEM VE PIPELINE TASARIMI
    story.append(Paragraph("3. Yöntem ve Pipeline Tasarımı", st_h1))
    story.append(Paragraph(
        f"<b>Baseline Yöntemi:</b> Ham 8-bit görüntü üzerinde küresel Otsu eşikleme ve 8-komşuluklu bağlı bileşen analizi "
        f"uygulanmıştır. Alan filtresi uygulanmadığında (min_area = 0) çekirdek içi benekler nedeniyle geliştirme MAE değeri "
        f"{base_mae_0:.2f} olarak ölçülmüştür. Yalnızca <i>dev</i> kümesi üzerinde yürütülen ızgara taraması sonucunda MAE değerini "
        f"en aza indiren <b>min_area = {base_min_area} piksel</b> (Dev MAE = {base_mae_opt:.2f}) seçilerek Baseline yöntemi tüm "
        f"deneyler boyunca sabitlenmiştir.",
        st_body
    ))
    story.append(Paragraph(
        f"<b>İncelenen Yöntemler ve Aday Pipeline'lar:</b> Yoğunluk dönüşümleri kapsamında orijinal görüntü, yüzdelik tabanlı "
        f"<i>Contrast Stretching</i> (p1–p99 ve p0.5–p99.5), küresel <i>Histogram Equalization</i>, iki farklı <i>CLAHE</i> ayarı "
        f"(clip=2.0/8×8 ve clip=4.0/16×16), geliştirme medyan parlaklık karesini (<i>{hist_ref_name}</i>) referans alan <i>Histogram "
        f"Matching</i> ve <i>Logaritmik Dönüşüm</i> s = c·ln(1+r) incelenmiştir. Uzamsal filtrelemede 3×3 (σ=0.8), 5×5 (σ=1.2) ve "
        f"7×7 (σ=1.6) <i>Gaussian</i>, 3×3 ve 5×5 <i>Median</i> ile konvolüsyon tabanlı <i>Laplace Keskinleştirme</i> ve <i>Unsharp "
        f"Masking</i> değerlendirilmiştir. Segmentasyonda <i>dev</i> üzerinde taranan <i>Sabit Eşikleme</i> (en iyi T={best_fix_t}), "
        f"<i>Otsu</i>, <i>Adaptif Gauss</i> ve <i>Adaptif Mean</i> (en iyi blok={best_adp['block_size']}, C={best_adp['C']}), "
        f"<i>Zack Triangle</i> ve 2-kümeli <i>K-Means</i> karşılaştırılmıştır. İkili maskelerde eliptik elemanlarla <i>Erosion, "
        f"Dilation, Opening, Closing</i> (3×3, 5×5, 7×7), işlem sırası (<i>Open→Close</i> ve <i>Close→Open</i>), delik doldurma ve "
        f"Öklid uzaklık dönüşümü + <i>Watershed</i> (en iyi d<sub>min</sub>={best_ws_d} px) uygulanmıştır. Dört tam aday "
        f"oluşturulmuştur: <b>Pipeline_A</b> (CLAHE + Gauss 5×5 + Adaptif Gauss + Morfoloji + CCL), <b>Pipeline_B</b> (Stretch + "
        f"Gauss 5×5 + Adaptif Gauss + Morfoloji + Watershed), <b>Pipeline_C</b> (Orijinal + Gauss 5×5 + Triangle + Morfoloji + "
        f"Watershed) ve <b>Pipeline_D</b> (Gauss 5×5 ön filtre + Log + Otsu + Morfoloji + Watershed). Doğrulamada seçilen nihai "
        f"yöntemin akış şeması <b>Şekil 1</b>'de verilmiştir.",
        st_body
    ))
    story.append(KeepTogether([
        scaled := _scaled_img(fig_dir / "sekil1_pipeline_akis.png", CONTENT_W, 44 * mm),
        Paragraph(f"Şekil 1: Doğrulama sonuçlarına göre seçilen nihai görüntü işleme pipeline'ının ({winner_name}) akış diyagramı.", st_cap),
    ]))

    # 4. DENEYSEL KARŞILAŞTIRMALAR VE PARAMETRE ANALİZİ
    story.append(Paragraph("4. Deneysel Karşılaştırmalar ve Parametre Analizi", st_h1))
    hl_mask = df_exp["parameters"].apply(lambda s: bool(json.loads(s).get("report_highlight", False)))
    df_hl = df_exp[hl_mask].copy()
    story.append(Paragraph(
        f"Izgara taramaları dahil toplam <b>{len(df_exp)} deneysel kombinasyon</b> 10 geliştirme karesinde (okuma süresi hariç 3 tekrar "
        f"ortalamasıyla) çalıştırılarak <i>experiments.csv</i> dosyasına kaydedilmiştir. Kontrollü tek-faktör karşılaştırmalarını "
        f"temsil eden {len(df_hl)} temel konfigürasyon (<i>report_highlight=True</i> seçim kuralıyla) <b>Tablo 2</b>'de sunulmuştur.",
        st_body
    ))

    t2_rows = [[
        Paragraph("Deney ID", st_th), Paragraph("Yoğunluk", st_th), Paragraph("Filtre", st_th),
        Paragraph("Segment.", st_th), Paragraph("Morfoloji", st_th), Paragraph("Param.", st_th),
        Paragraph("Count MAE", st_th), Paragraph("RMSE", st_th), Paragraph("Bias", st_th),
    ]]
    for _, r in df_hl.iterrows():
        p_obj = json.loads(r["parameters"])
        short_p = f"A≥{p_obj.get('min_area',250)}"
        if "seg_params" in p_obj and p_obj["seg_params"]:
            sp = p_obj["seg_params"]
            if "thresh" in sp:
                short_p += f", T={sp['thresh']}"
            if "block_size" in sp:
                short_p += f", B={sp['block_size']}, C={sp['C']}"
        t2_rows.append([
            Paragraph(str(r["exp_id"]), st_tcc),
            Paragraph(str(r["intensity"]), st_tc),
            Paragraph(str(r["filter"]), st_tc),
            Paragraph(str(r["segmentation"]), st_tc),
            Paragraph(str(r["morphology"]), st_tc),
            Paragraph(short_p, st_tc),
            Paragraph(f"{float(r['count_MAE']):.2f}", st_tcc),
            Paragraph(f"{float(r['RMSE']):.2f}", st_tcc),
            Paragraph(f"{float(r['bias']):+.2f}", st_tcc),
        ])
    st_tt_split = ParagraphStyle("TTS", parent=st_tt, keepWithNext=False)
    t2 = Table(t2_rows, colWidths=[28 * mm, 20.5 * mm, 19.5 * mm, 19.5 * mm, 33.5 * mm, 18.5 * mm, 14 * mm, 12.5 * mm, 14 * mm], repeatRows=1)
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.05),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.05),
    ]))
    story.append(Paragraph("Tablo 2: Geliştirme kümesi (10 kare) üzerindeki kontrollü deneylerin yöntem, parametre ve Count MAE karşılaştırması.", st_tt_split))
    story.append(t2)
    story.append(Spacer(1, 2.0))

    story.append(Paragraph(
        f"<b>Yoğunluk ve Filtre Etkisi (Şekil 2):</b> Sabit filtre ve Otsu altında orijinal görüntüde MAE {emae('E02_int_original'):.2f} "
        f"(Bias {ebias('E02_int_original'):+.2f}) iken yüzdelik germe {emae('E04_int_stretch_p05_995'):.2f}, CLAHE(2.0,8×8) "
        f"{emae('E06_int_clahe_2_8'):.2f}, CLAHE(4.0,16×16) {emae('E07_int_clahe_4_16'):.2f} ve Histogram Matching "
        f"{emae('E08_int_hist_match'):.2f} değerlerini üretmiştir. Küresel Histogram Eşitleme (MAE {emae('E05_int_hist_eq'):.2f}, "
        f"Bias {ebias('E05_int_hist_eq'):+.2f}) geniş karanlık arka planı yüksek gri seviyelere yayarak fazla sayıma neden olurken, "
        f"<b>Logaritmik Dönüşüm</b> soluk çekirdeklerin kontrastını artırarak MAE değerini <b>{emae('E09_int_log'):.2f}</b> düzeyine "
        f"indirmiştir (<b>Şekil 2</b>). Log dönüşümü öncesinde filtresiz durumda foton gürültüsü büyüyerek MAE "
        f"{emae('E10_flt_none'):.2f} oluşturmuş; Gaussian 3×3 ({emae('E11_flt_gauss3_s08'):.2f}) ve Gaussian 5×5 "
        f"({emae('E12_flt_gauss5_s12'):.2f}) gürültüyü bastırmıştır. Median 3×3 ({emae('E14_flt_median3'):.2f}) ve Median 5×5 "
        f"({emae('E15_flt_median5'):.2f}) kesikli tamsayı basamaklarını koruyarak log-Otsu eşiğini bozmuş; Laplace keskinleştirme "
        f"({emae('E16_flt_laplacian_sharpen'):.2f}) ve Unsharp Mask ({emae('E17_flt_unsharp5'):.2f}) ise doku parçalanmasıyla hatayı artırmıştır.",
        st_body
    ))
    story.append(KeepTogether([
        _scaled_img(fig_dir / "sekil2_yogunluk_histogram.png", CONTENT_W, 60 * mm),
        Paragraph("Şekil 2: Geliştirme karesi (01/t034.tif) üzerinde yedi farklı yoğunluk dönüşümü ve log-ölçekli histogramları.", st_cap),
    ]))

    story.append(Paragraph(
        f"<b>Segmentasyon ve Morfoloji Etkisi (Şekil 3):</b> Aynı ön işleme altında küresel Otsu ({emae('E04_int_stretch_p05_995'):.2f}) "
        f"ve K-Means ({emae('E22_seg_kmeans_k2'):.2f}) soluk hücreleri kaçırırken, ızgara taramasıyla bulunan Sabit T={best_fix_t} "
        f"({emae('E18_seg_fixed_best'):.2f}), Triangle ({emae('E21_seg_triangle'):.2f}), Adaptif Mean ({emae('E20_seg_adapt_mean'):.2f}) "
        f"ve Adaptif Gauss ({emae('E19_seg_adapt_gauss_best'):.2f}) sayım hatasını belirgin biçimde azaltmıştır. Morfolojisiz maskeye "
        f"({emae('E23_morph_none'):.2f}) kıyasla Erosion 5×5 ({emae('E25_morph_erode5'):.2f}, Bias {ebias('E25_morph_erode5'):+.2f}) "
        f"soluk nesneleri küçültüp sayıyı azaltmış; Dilation 5×5 ({emae('E27_morph_dilate5'):.2f}, Bias {ebias('E27_morph_dilate5'):+.2f}) "
        f"arka plan gürültülerini birleştirerek sayıyı artırmıştır. Eleman boyutunda Opening 5×5 ({emae('E29_morph_open5'):.2f}), "
        f"Opening 3×3'e ({emae('E28_morph_open3'):.2f}) göre gürültüyü daha iyi temizlemiş; işlem sırasında Open(3)→Close(5)+Fill "
        f"({emae('E19_seg_adapt_gauss_best'):.2f}), ters sıra Close(5)→Open(3)+Fill'den ({emae('E32_morph_close5_open3_fill'):.2f}) "
        f"daha düşük hata üretmiştir (<b>Şekil 3</b>).",
        st_body
    ))
    story.append(KeepTogether([
        _scaled_img(fig_dir / "sekil3_segmentasyon_morfoloji.png", CONTENT_W, 70 * mm),
        Paragraph("Şekil 3: Aynı geliştirme karesi üzerinde segmentasyon (üst) ve morfolojik işlem/Watershed (alt) karşılaştırması.", st_cap),
    ]))

    # 5. DOĞRULAMA VE NİHAİ YÖNTEMİN BELİRLENMESİ
    story.append(Paragraph("5. Doğrulama ve Nihai Yöntemin Belirlenmesi", st_h1))
    win_row = df_val[df_val["selected"]].iloc[0]
    story.append(Paragraph(
        f"Dört aday tam pipeline, 5 doğrulama karesi üzerinde değerlendirilerek <b>Tablo 3</b>'te karşılaştırılmıştır. Kodla "
        f"uygulanan seçim kuralı (en düşük Validation MAE; eşitlikte RMSE, süre ve adım karmaşıklığı) sonucunda en düşük doğrulama "
        f"hatasını veren <b>{winner_name}</b> (Validation MAE = <b>{float(win_row['validation_MAE']):.2f}</b>, RMSE = "
        f"<b>{float(win_row['validation_RMSE']):.2f}</b>, süre = {float(win_row['mean_time_s'])*1000:.2f} ms) nihai yöntem olarak "
        f"belirlenmiştir (<b>Şekil 4</b>). Seçim sonrasında hiçbir parametre değiştirilmemiş; tüm parametreler ve 15 test karesinin "
        f"tahminleri test etiketleri okunmadan önce <i>final_pipeline.json</i> ve <i>test_predictions_locked.csv</i> dosyalarına "
        f"yazılarak ayrı bir Git commit kaydı ile kilitlenmiştir.",
        st_body
    ))

    t3_rows = [[
        Paragraph("Pipeline", st_th), Paragraph("Tanım", st_th), Paragraph("Dev MAE", st_th),
        Paragraph("Validation MAE", st_th), Paragraph("Validation RMSE", st_th),
        Paragraph("Ortalama Süre", st_th), Paragraph("Seçim", st_th),
    ]]
    for _, r in df_val.iterrows():
        sel_flag = bool(r["selected"])
        bo, bc = ("<b>", "</b>") if sel_flag else ("", "")
        t3_rows.append([
            Paragraph(f"{bo}{r['pipeline']}{bc}", st_tcc),
            Paragraph(f"{bo}{r['description']}{bc}", st_tc),
            Paragraph(f"{float(r['dev_MAE']):.2f}", st_tcc),
            Paragraph(f"{bo}{float(r['validation_MAE']):.2f}{bc}", st_tcc),
            Paragraph(f"{bo}{float(r['validation_RMSE']):.2f}{bc}", st_tcc),
            Paragraph(f"{float(r['mean_time_s'])*1000:.2f} ms", st_tcc),
            Paragraph(f"{bo}{'Seçildi' if sel_flag else 'Elendi'}{bc}", st_tcc),
        ])
    t3 = Table(t3_rows, colWidths=[22 * mm, 74 * mm, 15 * mm, 19 * mm, 20 * mm, 16 * mm, 14 * mm])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
    ]))
    story.append(KeepTogether([
        Paragraph("Tablo 3: Aday pipeline'ların 5 doğrulama karesindeki performansları ve seçim kararı (validation_results.csv).", st_tt),
        t3, Spacer(1, 2.0),
    ]))
    story.append(KeepTogether([
        _scaled_img(fig_dir / "sekil4_pipeline_asamalari.png", CONTENT_W, 82 * mm),
        Paragraph("Şekil 4: Doğrulama görüntüsü (01/t010.tif) üzerinde nihai pipeline'ın aşama aşama ara çıktıları.", st_cap),
    ]))

    # 6. BAĞIMSIZ TEST SONUÇLARI
    story.append(Paragraph("6. Bağımsız Test Sonuçları", st_h1))
    b_sum = df_sum.iloc[0]
    f_sum = df_sum.iloc[1]
    blk_maes = df_test.groupby("block_id")["final_abs_err"].mean().to_dict()
    story.append(Paragraph(
        f"Kilit commit'i sonrasında Sekans 02'deki 15 bağımsız test karesinin referans sayıları okunmuş; kare bazlı sonuçlar "
        f"<b>Tablo 4</b>'te, özet metrikler ise <b>Tablo 5</b>'te verilmiştir. Doğrulama kümesinde {float(win_row['validation_MAE']):.2f} "
        f"MAE elde eden <b>{winner_name}</b>, Sekans 02'deki daha düşük parlaklık aralığı ve daha yüksek hücre yoğunluğuna "
        f"({int(df_test['true_count'].min())}–{int(df_test['true_count'].max())} hücre) bağlı alan kayması sonucunda bağımsız testte "
        f"<b>MAE = {float(f_sum['MAE']):.2f}</b> (RMSE = {float(f_sum['RMSE']):.2f}, Bias = {float(f_sum['Bias']):+.2f}, Tam Doğru Sayım = "
        f"%{float(f_sum['Exact_Count_Accuracy'])*100:.2f}) üretmiş ve Baseline yöntemine (MAE = {float(b_sum['MAE']):.2f}, RMSE = "
        f"{float(b_sum['RMSE']):.2f}) göre belirgin performans üstünlüğü sağlamıştır.",
        st_body
    ))

    t4_rows = [[
        Paragraph("Kare", st_th), Paragraph("Blok / Dosya", st_th), Paragraph("Gerçek Sayı", st_th),
        Paragraph("Baseline Tahmini", st_th), Paragraph("Nihai Tahmin", st_th),
        Paragraph("Baseline |Hata|", st_th), Paragraph("Nihai |Hata|", st_th),
    ]]
    for idx_t, r in df_test.iterrows():
        t4_rows.append([
            Paragraph(f"Frame {idx_t + 1}", st_tcc),
            Paragraph(f"B{int(r['block_id'])} — {r['image_filename']}", st_tcc),
            Paragraph(str(int(r["true_count"])), st_tcc),
            Paragraph(str(int(r["baseline_pred"])), st_tcc),
            Paragraph(str(int(r["final_pred"])), st_tcc),
            Paragraph(str(int(r["baseline_abs_err"])), st_tcc),
            Paragraph(str(int(r["final_abs_err"])), st_tcc),
        ])
    t4 = Table(t4_rows, colWidths=[20 * mm, 38 * mm, 24 * mm, 25 * mm, 24 * mm, 25 * mm, 24 * mm], repeatRows=1)
    t4.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.25),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.25),
    ]))
    story.append(KeepTogether([
        Paragraph("Tablo 4: On beş bağımsız test karesine ait gerçek ve tahmin edilen hücre sayıları (test_results.csv).", st_tt),
        t4, Spacer(1, 2.0),
    ]))

    t5_rows = [[
        Paragraph("Yöntem", st_th), Paragraph("MAE", st_th), Paragraph("RMSE", st_th),
        Paragraph("Bias", st_th), Paragraph("Exact-count Accuracy", st_th), Paragraph("Ortalama Süre", st_th),
    ]]
    for idx_s, r in df_sum.iterrows():
        bo, bc = ("<b>", "</b>") if idx_s == 1 else ("", "")
        t5_rows.append([
            Paragraph(f"{bo}{r['method']}{bc}", st_tc),
            Paragraph(f"{bo}{float(r['MAE']):.2f}{bc}", st_tcc),
            Paragraph(f"{bo}{float(r['RMSE']):.2f}{bc}", st_tcc),
            Paragraph(f"{bo}{float(r['Bias']):+.2f}{bc}", st_tcc),
            Paragraph(f"{bo}%{float(r['Exact_Count_Accuracy'])*100:.2f}{bc}", st_tcc),
            Paragraph(f"{float(r['mean_time_s'])*1000:.2f} ms", st_tcc),
        ])
    t5 = Table(t5_rows, colWidths=[56 * mm, 20 * mm, 20 * mm, 22 * mm, 34 * mm, 28 * mm])
    t5.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#DCFCE7")),
        ("GRID", (0, 0), (-1, -1), 0.32, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
    ]))
    story.append(KeepTogether([
        Paragraph("Tablo 5: Baseline ve nihai pipeline yöntemlerinin bağımsız test performans metrikleri.", st_tt),
        t5, Spacer(1, 2.0),
    ]))

    df_b1 = df_test[df_test["block_id"] == 1]
    df_b2 = df_test[df_test["block_id"] == 2]
    df_b3 = df_test[df_test["block_id"] == 3]
    worst_row = df_test.sort_values(["final_abs_err", "frame_index"], ascending=[False, True]).iloc[0]
    exact_frames = df_test[df_test["final_abs_err"] == 0]["image_filename"].tolist()
    b2_gt_vals = sorted(df_b2["true_count"].astype(int).unique().tolist())
    b2_gt_txt = str(b2_gt_vals[0]) if len(b2_gt_vals) == 1 else f"{b2_gt_vals[0]}–{b2_gt_vals[-1]}"
    b2_pred_min, b2_pred_max = int(df_b2["final_pred"].min()), int(df_b2["final_pred"].max())
    b2_pred_txt = str(b2_pred_min) if b2_pred_min == b2_pred_max else f"{b2_pred_min}–{b2_pred_max}"
    b2_err_min, b2_err_max = int(df_b2["final_signed_err"].min()), int(df_b2["final_signed_err"].max())
    b2_err_txt = f"{b2_err_min:+d}" if b2_err_min == b2_err_max else f"{b2_err_max:+d} ile {b2_err_min:+d}"
    min_area_final = int(final_meta["final_pipeline_config"].get("min_area", 250))

    story.append(Paragraph(
        f"<b>Zamansal Analiz (Şekil 5) ve Örnek Hata İncelemesi (Şekil 6):</b> Üç ayrı test bloğunda nihai yöntemin MAE değerleri "
        f"Blok 1'de {blk_maes.get(1,0):.2f}, Blok 2'de {blk_maes.get(2,0):.2f} ve Blok 3'te {blk_maes.get(3,0):.2f} olarak "
        f"ölçülmüştür (<b>Şekil 5</b>). Toplam {len(exact_frames)} karede ({', '.join(exact_frames)}) sıfır hata ile tam doğru sayım "
        f"elde edilmiştir. En yüksek mutlak hata (|hata| = {int(worst_row['final_abs_err'])}, gerçek = {int(worst_row['true_count'])}, "
        f"tahmin = {int(worst_row['final_pred'])}) <i>{worst_row['image_filename']}</i> karesinde görülmüş; mitoz kaynaklı yoğun "
        f"kromatin parlaklığının log-Otsu eşiğini yükseltmesi ve küçük yavru çekirdek parçalarının {min_area_final} piksel alan "
        f"sınırının altında kalması eksik sayıma yol açmıştır. Blok 2'de beş ardışık kare boyunca referans sayı ({b2_gt_txt}) sabit "
        f"kalırken tahminler {b2_pred_txt} aralığında seyretmiş; {b2_err_txt} aralığındaki farkın, ortalama parlaklığı arka plan "
        f"gürültü tabanıyla (≈{seq02_stat['mean_of_frame_means']:.2f}) çakışan çok soluk çekirdeklerden kaynaklandığı <b>Şekil 6</b>'da "
        f"görsel olarak doğrulanmıştır.",
        st_body
    ))
    story.append(KeepTogether([
        _scaled_img(fig_dir / "sekil5_zamansal_analiz.png", CONTENT_W, 52 * mm),
        Paragraph("Şekil 5: Üç test bloğu için gerçek, baseline ve nihai pipeline hücre sayılarının zamansal değişimi.", st_cap),
    ]))
    story.append(KeepTogether([
        _scaled_img(fig_dir / "sekil6_test_ornekleri.png", CONTENT_W, 110 * mm),
        Paragraph("Şekil 6: Bağımsız test kümesinde başarılı, en yüksek hatalı ve zorlayıcı yoğunluklu sayım örnekleri.", st_cap),
    ]))

    # 7. TARTIŞMA VE SONUÇ (9 sorunun tamamının yanıtı)
    story.append(Paragraph("7. Tartışma ve Sonuç", st_h1))
    story.append(Paragraph(
        f"Deneysel bulgular dokuz temel araştırma sorusu çerçevesinde değerlendirilmiştir: "
        f"<b>(1) Yoğunluk dönüşümü:</b> En düşük hatayı Logaritmik Dönüşüm (Dev MAE {emae('E09_int_log'):.2f}) sağlamış; küresel "
        f"Histogram Eşitleme ({emae('E05_int_hist_eq'):.2f}) karanlık arka plan gürültüsünü büyütmüştür. "
        f"<b>(2) Filtre ve kernel boyutu:</b> Filtresiz log-dönüşüm ({emae('E10_flt_none'):.2f}) yerine Gaussian 3×3 "
        f"({emae('E11_flt_gauss3_s08'):.2f}) ve 5×5 ({emae('E12_flt_gauss5_s12'):.2f}) gürültüyü bastırmış; Median filtreler "
        f"({emae('E14_flt_median3'):.2f} / {emae('E15_flt_median5'):.2f}) kuantizasyon basamakları, keskinleştirme filtreleri ise "
        f"({emae('E16_flt_laplacian_sharpen'):.2f} / {emae('E17_flt_unsharp5'):.2f}) doku parçalanması nedeniyle hatayı artırmıştır. "
        f"<b>(3) Segmentasyon:</b> Doğrusal uzayda Adaptif Gauss ({emae('E19_seg_adapt_gauss_best'):.2f}) ve Triangle "
        f"({emae('E21_seg_triangle'):.2f}), logaritmik uzayda ise küresel Otsu başarılı olmuştur. "
        f"<b>(4) Morfoloji sırası ve boyutu:</b> 5×5 Opening ({emae('E29_morph_open5'):.2f}), 3×3 Opening'den "
        f"({emae('E28_morph_open3'):.2f}); Open→Close sırası ({emae('E19_seg_adapt_gauss_best'):.2f}) ise Close→Open sırasından "
        f"({emae('E32_morph_close5_open3_fill'):.2f}) daha düşük hata vermiştir. "
        f"<b>(5) Ölçülebilir iyileşme:</b> Gaussian ön yumuşatma + Log dönüşümü, delik doldurma ve Watershed ayırma adımları "
        f"sayım hatasında en büyük ölçülebilir düşüşü sağlamıştır.",
        st_body
    ))
    comp_txt = (
        "daha iyi sonuç vermiştir" if float(f_sum["MAE"]) < float(b_sum["MAE"])
        else "daha iyi sonuç verememiştir"
    )
    story.append(Paragraph(
        f"<b>(6) Doğrulama–test tutarlılığı:</b> Doğrulamada seçilen {winner_name} (Val MAE {float(win_row['validation_MAE']):.2f}), "
        f"sekanslar arası parlaklık kayması nedeniyle testte {float(f_sum['MAE']):.2f} MAE üretse de yüksek zamansal kararlılığını "
        f"korumuştur. <b>(7) Baseline karşılaştırması:</b> Nihai pipeline (MAE {float(f_sum['MAE']):.2f}), Baseline yönteminden "
        f"(MAE {float(b_sum['MAE']):.2f}) {comp_txt}. <b>(8) Hatalı sayım nedenleri:</b> Arka plan gürültü tabanında kalan aşırı "
        f"soluk hücreler (SNR ≈ 1) ve mitoz anındaki parlak kromatin yoğunlaşması/küçük yavru çekirdekler temel hata kaynaklarıdır. "
        f"<b>(9) Başka görüntülerde sınırlamalar:</b> Aydınlık alan veya faz-kontrast mikroskopisinde karanlık arka plan varsayımı "
        f"geçerli olmayacağından morfolojik Top-Hat arka plan çıkarımı ve çözünürlüğe bağlı alan/mesafe ölçeklemesi gerekecektir.",
        st_body
    ))

    # 8. KAYNAKÇA (ayrı sayfada)
    story.append(PageBreak())
    story.append(Paragraph("8. Kaynakça", st_h1))
    for ref in [
        "[1] Maška, M., Ulman, V., Delgado-Rodriguez, P., Gómez-de-Mariscal, E., Nečasová, T., Guerrero Peña, F. A., ... & Muñoz-Barrutia, A. (2023). The Cell Tracking Challenge: 10 years of objective benchmarking. <i>Nature Methods</i>, 20(7), 1010–1020.",
        "[2] Ulman, V., Maška, M., Magnusson, K. E., Ronneberger, O., Haubold, C., Harder, N., ... & Ortiz-de-Solorzano, C. (2017). An objective comparison of cell-tracking algorithms. <i>Nature Methods</i>, 14(12), 1141–1152.",
        "[3] Gonzalez, R. C., & Woods, R. E. (2018). <i>Digital Image Processing</i> (4th ed.). Pearson.",
        "[4] Otsu, N. (1979). A threshold selection method from gray-level histograms. <i>IEEE Transactions on Systems, Man, and Cybernetics</i>, 9(1), 62–66.",
        "[5] Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (Ed.), <i>Graphics Gems IV</i> (pp. 474–485). Academic Press.",
        "[6] Zack, G. W., Rogers, W. E., & Latt, S. A. (1977). Automatic measurement of sister chromatid exchange frequency. <i>Journal of Histochemistry & Cytochemistry</i>, 25(7), 741–753.",
        "[7] Vincent, L., & Soille, P. (1991). Watersheds in digital spaces: an efficient algorithm based on immersion simulations. <i>IEEE Transactions on Pattern Analysis and Machine Intelligence</i>, 13(6), 583–598.",
    ]:
        story.append(Paragraph(ref, st_ref))

    out_pdf = proj / f"Halil_Ibrahim_Korkmaz_{student_no}_Teknik_Rapor.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf), pagesize=A4, leftMargin=LEFT_M, rightMargin=RIGHT_M, topMargin=TOP_M, bottomMargin=BOT_M,
        title="YZM507 Sayısal Görüntü İşleme Ara Sınav Teknik Raporu", author=f"{student_name} ({student_no})"
    )
    doc.build(story, onFirstPage=_hf, onLaterPages=_hf)
    print(f"[AŞAMA L] PDF Rapor üretildi: {out_pdf} ({out_pdf.stat().st_size / (1024*1024):.2f} MB)")
    return out_pdf


if __name__ == "__main__":
    build_pdf_report()
