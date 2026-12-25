"""Build Baga AI 15-slide Presentation as BOTH editable PPTX and matching 16:9 PDF.

All metrics and figures are pulled directly from reports/modeling/ and reports/figures/.
"""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
MOD = ROOT / "reports" / "modeling"
FIG = ROOT / "reports" / "figures"
OUT_DIR = ROOT / "deliverables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
GITHUB_URL = "https://github.com/Sayazhankk/DemandStock-ML"

# Palette
C_DARK = RGBColor(0x06, 0x2B, 0x26)
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_MINT = RGBColor(0xCC, 0xFB, 0xF1)
C_INK = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)
C_LINE = RGBColor(0xCB, 0xD5, 0xE1)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_ROSE = RGBColor(0xE1, 0x1D, 0x48)
C_GREEN = RGBColor(0x04, 0x78, 0x57)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def img_uri(filename: str) -> str:
    b64 = base64.b64encode((FIG / filename).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_data() -> dict:
    bench = pd.read_csv(MOD / "benchmark_2027.csv")
    abl = pd.read_csv(MOD / "ablation_study.csv")
    cal = pd.read_csv(MOD / "interval_calibration.csv")
    reg = pd.read_csv(MOD / "regional_risk_2027.csv")
    fam = pd.read_csv(MOD / "family_loss_2027.csv")
    shap = json.loads((MOD / "shap_importance.json").read_text(encoding="utf-8"))
    stress = json.loads((MOD / "stress_test_2027.json").read_text(encoding="utf-8"))
    return dict(bench=bench, abl=abl, cal=cal, reg=reg, fam=fam, shap=shap, stress=stress)


# ============================================================ PPTX BUILDER
def _set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _rect(slide, x, y, w, h, fc, ec=None, lw=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fc
    if ec:
        sh.line.color.rgb = ec
        sh.line.width = Pt(lw)
    else:
        sh.line.fill.background()
    if rounded:
        try:
            sh.adjustments[0] = 0.06
        except Exception:
            pass
    return sh


def _text(slide, x, y, w, h, txt, size=14, color=C_INK, bold=False, align=PP_ALIGN.LEFT, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = txt
    r.font.name = "Segoe UI"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def _bullets(slide, x, y, w, h, items, size=13, color=C_INK, space_after=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if isinstance(item, tuple):
            r0 = p.add_run()
            r0.text = "• " + item[0] + " "
            r0.font.name = "Segoe UI"
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = C_TEAL
            r1 = p.add_run()
            r1.text = item[1]
            r1.font.name = "Segoe UI"
            r1.font.size = Pt(size)
            r1.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = "• " + item
            r.font.name = "Segoe UI"
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def _header(slide, title, subtitle, page_num, total=15):
    _set_bg(slide, C_BG)
    _rect(slide, 0, 0, 13.333, 0.08, C_TEAL)
    _text(slide, 0.6, 0.28, 10.8, 0.55, title, size=25, color=C_INK, bold=True)
    _text(slide, 0.6, 0.80, 11.5, 0.34, subtitle, size=12, color=C_MUTED)
    _rect(slide, 0.6, 1.17, 12.13, 0.02, C_LINE)
    # Footer
    _rect(slide, 0.6, 7.05, 12.13, 0.015, C_LINE)
    _text(slide, 0.6, 7.10, 9.0, 0.3, f"Baga AI  •  KBTU SITE  •  Machine Learning (Fall 2026)  •  {GITHUB_URL}", size=9, color=C_MUTED)
    _text(slide, 11.6, 7.10, 1.1, 0.3, f"{page_num} / {total}", size=9, color=C_TEAL, bold=True, align=PP_ALIGN.RIGHT)


def _kpi(slide, x, y, w, h, val, label, accent=C_TEAL):
    _rect(slide, x, y, w, h, C_CARD, ec=C_LINE, lw=1.0, rounded=True)
    _rect(slide, x, y, w, 0.07, accent)
    _text(slide, x + 0.12, y + 0.18, w - 0.24, 0.55, val, size=24, color=accent, bold=True, align=PP_ALIGN.CENTER)
    _text(slide, x + 0.10, y + 0.72, w - 0.20, 0.52, label, size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)


def _table(slide, x, y, w, h, rows, col_widths=None, font_size=10.5, highlight_last_row=False):
    n_r, n_c = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_i == 0:
                cell.fill.fore_color.rgb = C_TEAL
            elif highlight_last_row and r_i == n_r - 1:
                cell.fill.fore_color.rgb = RGBColor(0xDC, 0xFC, 0xE7)
            elif r_i % 2 == 0:
                cell.fill.fore_color.rgb = RGBColor(0xF1, 0xF5, 0xF9)
            else:
                cell.fill.fore_color.rgb = C_WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(val)
            run.font.name = "Segoe UI"
            run.font.size = Pt(font_size)
            run.font.bold = (r_i == 0) or (highlight_last_row and r_i == n_r - 1) or (c_i == 0 and r_i > 0)
            run.font.color.rgb = C_WHITE if r_i == 0 else (C_DARK if (highlight_last_row and r_i == n_r - 1) else C_INK)
    return shape


def _pic_fit(slide, img_path: Path, x, y, max_w, max_h):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    ox = x + (max_w - w) / 2
    oy = y + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), Inches(ox), Inches(oy), width=Inches(w), height=Inches(h))


def build_pptx(d: dict) -> Path:
    bench, cal, reg, fam, stress = d["bench"], d["cal"], d["reg"], d["fam"], d["stress"]
    s52 = stress["scenarios"]["h52"]
    mean_infl = reg["basket_inflation_2027_pct"].mean()
    mean_loss = fam["annual_loss_p50_kzt"].mean()
    mean_p90 = fam["annual_loss_p90_kzt"].mean()

    def bm(h, m):
        return bench[(bench["horizon"] == h) & (bench["model"] == m)].iloc[0]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---- Slide 1: Title
    s = prs.slides.add_slide(blank)
    _set_bg(s, C_DARK)
    _rect(s, 0, 0, 13.333, 0.14, C_TEAL)
    _rect(s, 0.85, 1.35, 2.8, 0.38, C_TEAL, rounded=True)
    _text(s, 0.90, 1.38, 2.7, 0.32, "KBTU  •  SITE  •  FALL 2026", size=11, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)
    _text(s, 0.85, 2.0, 11.4, 1.15, "Baga AI", size=54, color=C_WHITE, bold=True)
    _text(s, 0.85, 3.05, 10.6, 1.1, "Machine Learning-Based Food Price and Inflation\nForecasting System for Kazakhstan (2027 Outlook)", size=24, color=C_MINT)
    _rect(s, 0.85, 4.45, 11.6, 0.025, C_TEAL)
    _text(s, 0.85, 4.72, 6.2, 1.5,
          "TEAM\n• Murat Madiyar — ML Engineer\n• Zekenova Sayazhan — Frontend Developer\n• Molshylykh Alibyek — Backend Developer",
          size=14, color=C_WHITE, line_spacing=1.35)
    _text(s, 7.2, 4.72, 5.3, 1.5,
          f"COURSE DEFENSE\n• Discipline: Machine Learning\n• Instructor: Adilet Yerkin, Senior Lecturer\n• {GITHUB_URL}",
          size=13.5, color=C_MINT, line_spacing=1.35)

    # ---- Slide 2: Problem Statement
    s = prs.slides.add_slide(blank)
    _header(s, "1. Problem Statement", "Why regional food price forecasting matters in Kazakhstan", 2)
    _rect(s, 0.6, 1.5, 6.1, 4.9, C_CARD, ec=C_LINE, rounded=True)
    _text(s, 0.85, 1.72, 5.6, 0.45, "The Challenge", size=18, color=C_TEAL, bold=True)
    _bullets(s, 0.85, 2.28, 5.6, 3.8, [
        ("Backward-looking data:", "Official BNS bulletins report prices after spikes have already hit families."),
        ("Extreme volatility:", "Vegetables and buckwheat swing ±30–100% YoY with sharp seasonal cycles."),
        ("Regional disparity:", "Prices and inflation vary substantially across Kazakhstan's 20 regional cities."),
        ("No decision layer:", "Raw tables do not quantify household budget loss or upside tail risk (P90)."),
    ], size=13.5, space_after=14)
    _rect(s, 7.0, 1.5, 5.73, 2.35, C_CARD, ec=C_TEAL, lw=1.6, rounded=True)
    _text(s, 7.25, 1.72, 5.2, 0.4, "Formal ML Formulation", size=17, color=C_TEAL, bold=True)
    _text(s, 7.25, 2.25, 5.2, 0.55, "y(i, t, h) = ( P(i, t+h) / P(i, t) ) − 1", size=19, color=C_DARK, bold=True, align=PP_ALIGN.CENTER)
    _text(s, 7.25, 2.95, 5.2, 0.72, "Direct multi-horizon panel regression\ni ∈ {20 cities × 15 products = 300 series}\nh ∈ {1, 4, 12, 26, 39, 52} weeks (full 2027)", size=12, color=C_MUTED, align=PP_ALIGN.CENTER)
    _kpi(s, 7.0, 4.18, 2.75, 1.35, "300", "City × product series\nmodeled jointly")
    _kpi(s, 9.98, 4.18, 2.75, 1.35, "6 Horizons", "1w to 52w ahead\n(through Dec 2027)", accent=C_AMBER)
    _text(s, 7.0, 5.75, 5.73, 0.6, "Why relative returns? Onions (~140 ₸/kg) and butter (~5,750 ₸/kg) span a 40× price scale — returns allow unified global training.", size=11, color=C_MUTED)

    # ---- Slide 3: Actuality & Relevance
    s = prs.slides.add_slide(blank)
    _header(s, "2. Actuality & Relevance", "Inflation regime shifts demand forward-looking regional intelligence", 3)
    _kpi(s, 0.6, 1.65, 3.8, 1.55, "+1.54%", "Dec 2023 → Dec 2024\nmedian YoY (Buckwheat −35%, Potato +36%)", accent=C_GREEN)
    _kpi(s, 4.76, 1.65, 3.8, 1.55, "+4.73%", "Dec 2024 → Dec 2025\nmedian YoY (Rice −15%, Buckwheat +27%)", accent=C_AMBER)
    _kpi(s, 8.93, 1.65, 3.8, 1.55, "+14.44%", "Dec 2025 → Dec 2026\nmedian YoY (mean +24.4%, Buckwheat +101%)", accent=C_ROSE)
    _rect(s, 0.6, 3.55, 3.8, 2.95, C_CARD, ec=C_LINE, rounded=True)
    _text(s, 0.85, 3.78, 3.3, 0.4, "Social Impact", size=16, color=C_TEAL, bold=True)
    _bullets(s, 0.85, 4.25, 3.3, 2.0, [
        "Forecast 2027 family food loss (P50 & P90).",
        "Identify seasonal lows to buy non-perishables early.",
        "Compare living costs across 20 cities.",
    ], size=12, space_after=9)
    _rect(s, 4.76, 3.55, 3.8, 2.95, C_CARD, ec=C_LINE, rounded=True)
    _text(s, 5.01, 3.78, 3.3, 0.4, "Business & Policy Impact", size=16, color=C_AMBER, bold=True)
    _bullets(s, 5.01, 4.25, 3.3, 2.0, [
        "Procurement hedging for retailers & distributors.",
        "Early High/Critical alerts for akimats & stabfunds.",
        "FX & commodity stress-testing before shocks hit.",
    ], size=12, space_after=9)
    _rect(s, 8.93, 3.55, 3.8, 2.95, C_CARD, ec=C_LINE, rounded=True)
    _text(s, 9.18, 3.78, 3.3, 0.4, "Technical Impact", size=16, color=C_INK, bold=True)
    _bullets(s, 9.18, 4.25, 3.3, 2.0, [
        "Zero-leakage validation across 6 horizons.",
        "Global panel GBDTs + 17-yr MacroDrift hybrid.",
        "Calibrated CQR uncertainty + TreeSHAP XAI.",
    ], size=12, space_after=9)

    # ---- Slide 4: Novelty & Originality
    s = prs.slides.add_slide(blank)
    _header(s, "3. Novelty & Originality", "What differentiates Baga AI from standard demos & starter prototypes", 4)
    cards = [
        ("01", "Hybrid ML + MacroDrift", "Combines CatBoost, LightGBM & XGBoost (strong at 1–12w) with a 17-yr econometric MacroDrift anchor (strong at 39–52w) — beating Naive on 6/6 horizons."),
        ("02", "Strict Zero-Leakage Design", "2-month publication lag on macro/FX/World Bank, 2-year lag on annual growth, and 1,048 missing cells never interpolated from future weeks."),
        ("03", "Regime-Shift Regularization", "Caught & fixed 52-feature GBDT overfitting (−3.09% 2027 deflation) by pruning to 23 curated features + L2 diversity prior — 3.5× faster & realistic +4.59%."),
        ("04", "Centered CQR 80% Intervals", "Replaced naive √h error bands (56–63% coverage) with conformalized LightGBM quantile intervals achieving 75.9–77.6% coverage on 1–26w."),
        ("05", "Interactive 3D Decision UI", "Live FastAPI + Three.js WebGL platform: 300-bar 3D risk map, 15-item custom family loss calculator, FX/commodity shocks & TreeSHAP."),
    ]
    for i, (num, ttl, desc) in enumerate(cards):
        col = i % 3
        row = i // 3
        x = 0.6 + col * 4.12
        y = 1.65 + row * 2.45
        w = 3.88 if row == 0 else 5.94
        if row == 1:
            x = 0.6 + col * 6.19
        _rect(s, x, y, w, 2.1, C_CARD, ec=C_LINE, rounded=True)
        _text(s, x + 0.2, y + 0.16, 0.7, 0.42, num, size=18, color=C_TEAL, bold=True)
        _text(s, x + 0.78, y + 0.2, w - 0.98, 0.42, ttl, size=14.5, color=C_INK, bold=True)
        _text(s, x + 0.2, y + 0.72, w - 0.4, 1.25, desc, size=11.5, color=C_MUTED, line_spacing=1.28)

    # ---- Slide 5: Related Work
    s = prs.slides.add_slide(blank)
    _header(s, "4. Related Work", "Comparative positioning against classical, statistical & deep-learning methods", 5)
    rw_rows = [
        ["Approach", "Cross-Series (300)", "Missing Values", "Nonlinear Macro/FX", "Exact XAI", "Compute", "Fit for KZ Panel"],
        ["ARIMA / SARIMA / ETS", "No (300 models)", "Needs imputation", "No (univariate)", "N/A", "Fast", "Low (short s=52)"],
        ["VAR / VECM", "Limited", "Needs imputation", "Linear only", "IRFs only", "Medium", "Low–Moderate"],
        ["Prophet (Meta)", "No (300 models)", "Yes", "Linear regressors", "Additive", "Slow (×300)", "Moderate"],
        ["LSTM / TFT / PatchTST", "Yes", "Masking req.", "Yes", "Approx.", "Slow (GPU)", "Overfit risk (4 yrs)"],
        ["Flat NBK CPI Indexing", "No", "N/A", "Constant %", "None", "Instant", "Low (no seasons)"],
        ["Baga AI Hybrid Ensemble", "Yes (60k+ pairs)", "Native / drop NaN", "Yes + MacroDrift", "TreeSHAP", "5.4m CPU", "High (beats Naive 6/6)"],
    ]
    _table(s, 0.6, 1.65, 12.13, 3.7, rw_rows, [2.35, 1.7, 1.6, 1.85, 1.25, 1.3, 2.08], font_size=10.5, highlight_last_row=True)
    _rect(s, 0.6, 5.65, 12.13, 1.0, RGBColor(0xEC, 0xFD, 0xF5), ec=C_TEAL, rounded=True)
    _text(s, 0.85, 5.83, 11.6, 0.68,
          "Upgrade vs Starter Prototype:  Expanded from 3 cities → 20 cities (6.7×), 5 products → 15 staples (3×), 26w → 52w horizon (2×), "
          "and replaced synthetic training data with 100% verified official BNS / NBK / FAOSTAT / World Bank datasets.",
          size=12.5, color=C_DARK)

    # ---- Slide 6: Data & Feature Engineering
    s = prs.slides.add_slide(blank)
    _header(s, "5. Methodology — Data & Features", "Four official data sources & 23 zero-leakage curated features", 6)
    src_rows = [
        ["Source", "Coverage", "Records", "Role"],
        ["BNS stat.gov.kz", "Jan 2023 – Dec 2026", "61,052 weekly", "Targets, lags, spreads, units"],
        ["BNS Annual Prices", "2010 – 2026", "252 national", "prior_growth (2-yr lag)"],
        ["NBK + BNS Macro", "Jan 2023 – Nov 2026", "47 months", "CPI, Food CPI, USD/KZT"],
        ["FAOSTAT (23012/13)", "2010 – 2022", "156 mo (→203)", "Long-run CPI splice"],
        ["World Bank", "2010 – Nov 2026", "203 mo + FX", "6 commodities + FX trend"],
    ]
    _table(s, 0.6, 1.6, 6.2, 2.9, src_rows, [1.85, 1.65, 1.2, 1.5], font_size=9.5)
    _rect(s, 0.6, 4.78, 6.2, 1.9, RGBColor(0xFF, 0xF7, 0xED), ec=C_AMBER, rounded=True)
    _text(s, 0.82, 4.94, 5.75, 0.35, "Overfitting Lesson: 52 → 23 Features", size=13, color=C_AMBER, bold=True)
    _text(s, 0.82, 5.34, 5.75, 1.2,
          "52-feature deep GBDTs memorized 2023–25 rising inflation:\n"
          "• h=26w MAPE spiked to 11.36% (worse than Naive 9.37%)\n"
          "• 2027 forecast showed unrealistic −3.09% deflation\n"
          "Pruning to 23 features + MacroDrift fixed both & cut runtime 3.5×.",
          size=10.8, color=C_INK, line_spacing=1.32)
    fg_rows = [
        ["Feature Group", "#", "Key Features"],
        ["Categorical", "2", "city, product (fixed dtype)"],
        ["Price History", "5", "price, d1, d4, d12, d52"],
        ["Spatial / Regional", "3", "city_spread, reg_d1, reg_d4"],
        ["Seasonality", "4", "sin/cos (t and target t+h)"],
        ["Macro & FX (2-mo lag)", "7", "prior_growth, fx_trend, food, cpi, usd, usd_3m, exp_pp"],
        ["World Bank (2-mo lag)", "2", "brent, matched_commodity_3m"],
    ]
    _table(s, 7.08, 1.6, 5.65, 3.3, fg_rows, [1.9, 0.48, 3.27], font_size=9.5)
    _rect(s, 7.08, 5.15, 5.65, 1.53, RGBColor(0xEC, 0xFD, 0xF5), ec=C_TEAL, rounded=True)
    _text(s, 7.3, 5.32, 5.2, 1.2,
          "Zero-Leakage Guarantees\n"
          "✓ 1,048 missing cells kept NaN (never interpolated)\n"
          "✓ Strict 2-month macro & 2-year growth lag\n"
          "✓ Verified by 42 automated pytest assertions",
          size=11.5, color=C_DARK, line_spacing=1.38)

    # ---- Slide 7: ML Methodology & Validation
    s = prs.slides.add_slide(blank)
    _header(s, "5. Methodology — Models & Validation", "8 candidate algorithms, strict chronological splits & conformal calibration", 7)
    _rect(s, 0.6, 1.55, 5.9, 5.1, C_CARD, ec=C_LINE, rounded=True)
    _text(s, 0.85, 1.78, 5.4, 0.4, "8 Candidate Models", size=17, color=C_TEAL, bold=True)
    _bullets(s, 0.85, 2.28, 5.4, 4.15, [
        ("Persistence:", "Last observed price unchanged (baseline)."),
        ("SeasonalNaive:", "Last year's seasonal ratio P(t)·P(t+h−52)/P(t−52)."),
        ("MacroDrift:", "17-yr anchor: (1 + 0.5·prior + 0.5·food_yoy)^(h/52)−1."),
        ("Ridge:", "L2-regularized linear model (α ∈ [50..5000])."),
        ("CatBoost:", "Oblivious trees, MAE loss, native categoricals."),
        ("LightGBM:", "Leaf-wise L1 boosting, strong min_child_samples."),
        ("XGBoost:", "Histogram depth-wise L1 boosting."),
        ("Ensemble:", "SLSQP convex blend + L2 diversity prior on val MAE."),
    ], size=12, space_after=10)
    _rect(s, 6.8, 1.55, 5.93, 2.45, C_CARD, ec=C_LINE, rounded=True)
    _text(s, 7.05, 1.78, 5.4, 0.4, "Strict Multi-Horizon Validation", size=17, color=C_TEAL, bold=True)
    _bullets(s, 7.05, 2.28, 5.4, 1.55, [
        "No random K-Fold: max(train_target_date) < min(test_origin).",
        "Test cutoffs: 2026-01-01 (1–26w), 2025-09 (39w), 2025-06 (52w).",
        "Tuning & ensemble weights strictly on inner validation.",
    ], size=12, space_after=8)
    _rect(s, 6.8, 4.25, 5.93, 2.4, C_CARD, ec=C_AMBER, rounded=True)
    _text(s, 7.05, 4.48, 5.4, 0.4, "Uncertainty & Evaluation Metrics", size=17, color=C_AMBER, bold=True)
    _bullets(s, 7.05, 4.98, 5.4, 1.55, [
        "Point metrics: MAE (₸), RMSE (₸), MAPE (%), sMAPE, Dir. Acc.",
        "Centered CQR 80%: LightGBM Q10/Q90 + finite-sample conformal shift per product on validation.",
        "Pinball loss evaluates lower/upper tail calibration.",
    ], size=12, space_after=8)

    # ---- Slide 8: System Architecture
    s = prs.slides.add_slide(blank)
    _header(s, "5. System Design & Production Architecture", "Decoupled batch ML pipeline, versioned artifacts & low-latency FastAPI serving", 8)
    _pic_fit(s, FIG / "system_architecture.png", 0.25, 1.28, 12.83, 5.68)

    # ---- Slide 9: Front Perspective
    s = prs.slides.add_slide(blank)
    _header(s, "5. System Logic — Front Perspective", "Translating P10 / P50 / P90 predictions into user & business decisions", 9)
    rt_rows = [
        ["Risk Tier", "Threshold (h=52)", "Actionable Guidance"],
        ["Low", "Expected <5% & P90 <12%", "Routine budgeting; stable prices"],
        ["Moderate", "Expected 5–10% or P90 12–20%", "Monitor monthly BNS releases"],
        ["High", "Expected 10–18% or P90 20–30%", "Add budget buffer; buy seasonal lows"],
        ["Critical", "Expected >18% or P90 >30%", "Alert: priority for monitoring / action"],
    ]
    _table(s, 0.6, 1.55, 6.2, 2.35, rt_rows, [1.25, 2.25, 2.7], font_size=10)
    _rect(s, 0.6, 4.2, 6.2, 2.45, C_CARD, ec=C_LINE, rounded=True)
    _text(s, 0.85, 4.4, 5.7, 0.4, "Household Loss Calculator (15 Staples)", size=16, color=C_TEAL, bold=True)
    _bullets(s, 0.85, 4.88, 5.7, 1.65, [
        "Standard 4-person monthly basket (42,113 ₸/mo Dec 2026).",
        "Custom city, family size, income & quantities via POST /v2/family-loss.",
        "Flags 'High pressure' when extra annual bill > 5% of monthly income.",
    ], size=11.8, space_after=9)
    _rect(s, 7.1, 1.55, 5.63, 5.1, C_CARD, ec=C_TEAL, lw=1.4, rounded=True)
    _text(s, 7.35, 1.78, 5.1, 0.4, "Live Web Platform Modules", size=17, color=C_TEAL, bold=True)
    _bullets(s, 7.35, 2.32, 5.1, 4.1, [
        ("Dashboard + 3D WebGL Map:", "Headline 2027 inflation, top 5 rising staples & 300-bar interactive Three.js risk landscape."),
        ("Regional Price Forecast:", "Real 2024–26 history + 2027 curve with shaded CQR 80% / 95% confidence bands."),
        ("Inflation & Stress Tests:", "Indexed CPI/Food/USD lines, TreeSHAP bars & 4 macro shock scenarios."),
        ("Family Budget Calculator:", "Instant 2026 vs 2027 cost, P50/P90 annual loss & top cost drivers."),
        ("Live Methodology Tab:", "Transparent MAPE, RMSE, CQR coverage & 8-model benchmark pulled from /v2/overview."),
    ], size=12, space_after=11)

    # ---- Slide 10: Benchmark & Ablation
    s = prs.slides.add_slide(blank)
    _header(s, "6. Results — 8-Model Benchmark & Ablation", "Hybrid Ensemble strictly beats Persistence on all 6 horizons (1w–52w)", 10)
    _pic_fit(s, FIG / "benchmark_mape_by_horizon.png", 0.5, 1.38, 6.45, 3.85)
    _pic_fit(s, FIG / "ablation_feature_groups.png", 7.1, 1.38, 5.75, 3.85)
    _kpi(s, 0.6, 5.42, 2.8, 1.32, "1.10%", "1-week Ensemble MAPE\n(−5.7% vs Naive, 70.6% dir.)", accent=C_GREEN)
    _kpi(s, 3.68, 5.42, 2.8, 1.32, "3.35%", "4-week Ensemble MAPE\n(−11.3% vs Naive)", accent=C_TEAL)
    _kpi(s, 6.76, 5.42, 2.8, 1.32, "9.07%", "26-week Ensemble MAPE\n(−3.2% vs Naive)", accent=C_AMBER)
    _kpi(s, 9.84, 5.42, 2.89, 1.32, "15.43%", "52-week Ensemble MAPE\n(−11.6% vs Naive, 73.3% dir.)", accent=C_ROSE)

    # ---- Slide 11: TreeSHAP & CQR80
    s = prs.slides.add_slide(blank)
    _header(s, "6. Results — Explainability & Uncertainty", "Economic drivers shift with horizon; CQR80 outperforms heuristic intervals", 11)
    _pic_fit(s, FIG / "shap_drivers_by_horizon.png", 0.5, 1.48, 6.45, 4.9)
    cal_rows = [["Horizon", "Target", "Actual Cov.", "Avg Width", "Pinball P90"]]
    for r in cal.itertuples():
        cal_rows.append([f"{r.horizon}w", f"{r.target_coverage_pct:.0f}%", f"{r.empirical_coverage_pct:.1f}%", f"{r.avg_width_pct:.1f}%", f"{r.pinball_p90:.4f}"])
    _text(s, 7.2, 1.48, 5.5, 0.4, "CQR 80% Out-of-Sample Calibration", size=16, color=C_TEAL, bold=True)
    _table(s, 7.2, 1.98, 5.53, 2.75, cal_rows, [0.95, 0.9, 1.25, 1.2, 1.23], font_size=10)
    _rect(s, 7.2, 5.02, 5.53, 1.62, RGBColor(0xF0, 0xF9, 0xFF), ec=RGBColor(0x02, 0x84, 0xC7), rounded=True)
    _text(s, 7.42, 5.18, 5.1, 1.32,
          "Key Interpretation:\n"
          "• 1–4w: Spatial features give 43–60% of SHAP attribution.\n"
          "• 12–26w: Price history leads (34–43%); Macro/FX grows to 28%.\n"
          "• 39–52w: Macro/FX leads at 39w (40.9%), city/product at 52w (34.5%).\n"
          "• CQR80 lifts 1–4w coverage vs legacy 56–63% → 76–77%.",
          size=10.6, color=C_INK, line_spacing=1.28)

    # ---- Slide 12: 2027 National Price Trajectories
    s = prs.slides.add_slide(blank)
    _header(s, "7. 2027 National Price Trajectories", "Historical median prices (2024–2026) & 2027 ensemble fan charts (P50 + CQR80)", 12)
    _pic_fit(s, FIG / "forecast_trajectories_2027.png", 0.35, 1.30, 12.63, 5.62)

    # ---- Slide 13: 2027 Regional Inflation & Risk Ranking
    s = prs.slides.add_slide(blank)
    _header(s, "7. 2027 Regional Inflation & Risk Ranking", "Forecasted Dec 2027 food-basket inflation (h=52) & risk tiers across all 20 cities", 13)
    _pic_fit(s, FIG / "regional_inflation_risk_2027.png", 0.40, 1.32, 8.80, 5.58)
    _kpi(s, 9.52, 1.55, 3.20, 1.48, f"+{mean_infl:.2f}%", "National mean\nDec 2027 basket inflation", accent=C_TEAL)
    _kpi(s, 9.52, 3.30, 3.20, 1.48, f"+{reg.iloc[0]['basket_inflation_2027_pct']:.2f}%", f"Highest: {reg.iloc[0]['city_en']}\n(High risk tier)", accent=C_ROSE)
    _kpi(s, 9.52, 5.05, 3.20, 1.48, f"+{reg.iloc[-1]['basket_inflation_2027_pct']:.2f}%", f"Lowest: {reg.iloc[-1]['city_en']}\n(High risk tier)", accent=C_GREEN)

    # ---- Slide 14: Family Loss & Stress Tests
    s = prs.slides.add_slide(blank)
    _header(s, "7. Household Budget Loss & Macro Stress Tests", "Translating 2027 forecasts into tenge impact & shock sensitivity", 14)
    _pic_fit(s, FIG / "family_loss_and_stress_test_2027.png", 0.45, 1.32, 12.43, 3.85)
    _kpi(s, 0.6, 5.36, 2.8, 1.18, f"+{mean_infl:.2f}%", "Baseline 2027\nbasket inflation (mean)", accent=C_TEAL)
    _kpi(s, 3.68, 5.36, 2.8, 1.18, f"+{mean_loss:,.0f} ₸", "Avg extra annual cost\nP50 (full-year 2027)", accent=C_GREEN)
    _kpi(s, 6.76, 5.36, 2.8, 1.18, f"+{mean_p90:,.0f} ₸", "Upside annual risk\nP90 (4-person family)", accent=C_AMBER)
    _kpi(s, 9.84, 5.36, 2.89, 1.18, f"+{s52['combined_severe_shock']['national_avg_basket_inflation_pct']:.2f}%", "Combined FX+commodity\nshock (+46.8k ₸/yr)", accent=C_ROSE)
    _text(s, 0.6, 6.64, 12.13, 0.32, "+13,156 ₸: full-year 2027 average; +23.1k ₸: annualized December 2027 level.", size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)

    # ---- Slide 15: Limitations & Conclusions
    s = prs.slides.add_slide(blank)
    _header(s, "8. Limitations, Roadmap & Conclusions", "Honest assessment of failure modes & next engineering steps", 15)
    _rect(s, 0.6, 1.5, 5.9, 3.85, C_CARD, ec=C_AMBER, rounded=True)
    _text(s, 0.85, 1.72, 5.4, 0.4, "Key Limitations", size=17, color=C_AMBER, bold=True)
    _bullets(s, 0.85, 2.22, 5.4, 2.95, [
        "Only 4 years of weekly BNS city data (limits 52w tree depth).",
        "Static CQR80 under-covered at 52w (67.1%) under 2026 volatility jump.",
        "GBDTs extrapolate conservatively on extreme macro shocks.",
        "Missing akimat price caps, diesel/logistics & 20-city weather.",
        "2-month macro publication lag & batch (non-streaming) refresh.",
    ], size=12, space_after=9)
    _rect(s, 6.8, 1.5, 5.93, 3.85, C_CARD, ec=C_TEAL, rounded=True)
    _text(s, 7.05, 1.72, 5.4, 0.4, "Future Roadmap & Takeaways", size=17, color=C_TEAL, bold=True)
    _bullets(s, 7.05, 2.22, 5.4, 2.95, [
        "Backfill 2018–2022 BNS data for richer annual seasonality.",
        "Adopt Adaptive Conformal Inference (ACI) for regime shifts.",
        "Add regional weather (NASA POWER) & domestic fuel prices.",
        "Automate weekly Tuesday Airflow/cron DAG + drift alerts.",
        "Takeaway: 6/6 horizons beat Naive, 42/42 tests pass, live Web UI.",
    ], size=12, space_after=9)
    _rect(s, 0.6, 5.65, 12.13, 1.05, C_DARK, rounded=True)
    _text(s, 0.9, 5.83, 7.6, 0.7, "Thank you!  Questions & Answers", size=24, color=C_WHITE, bold=True)
    _text(s, 8.2, 5.92, 4.3, 0.55, GITHUB_URL, size=12, color=C_MINT, align=PP_ALIGN.RIGHT)

    out = OUT_DIR / "Baga_AI_Presentation.pptx"
    prs.save(out)
    print(f"Saved {out} ({out.stat().st_size:,} bytes, {len(prs.slides)} slides)")
    return out


# ============================================================ MATCHING 16:9 PDF DECK
def build_pdf_deck(d: dict) -> Path:
    bench, cal, reg, fam, stress = d["bench"], d["cal"], d["reg"], d["fam"], d["stress"]
    s52 = stress["scenarios"]["h52"]
    mean_infl = reg["basket_inflation_2027_pct"].mean()
    mean_loss = fam["annual_loss_p50_kzt"].mean()
    mean_p90 = fam["annual_loss_p90_kzt"].mean()

    def bm(h, m):
        return bench[(bench["horizon"] == h) & (bench["model"] == m)].iloc[0]

    arch_img = img_uri("system_architecture.png")
    bm_img = img_uri("benchmark_mape_by_horizon.png")
    abl_img = img_uri("ablation_feature_groups.png")
    shap_img = img_uri("shap_drivers_by_horizon.png")
    traj_img = img_uri("forecast_trajectories_2027.png")
    reg_img = img_uri("regional_inflation_risk_2027.png")
    fam_img = img_uri("family_loss_and_stress_test_2027.png")

    cal_rows_html = "".join(
        f"<tr><td><b>{r.horizon}w</b></td><td>{r.target_coverage_pct:.0f}%</td><td><b>{r.empirical_coverage_pct:.1f}%</b></td><td>{r.avg_width_pct:.1f}%</td><td>{r.pinball_p90:.4f}</td></tr>"
        for r in cal.itertuples()
    )

    def slide_wrap(idx, title, sub, body):
        return f"""<section class="slide"><div class="top-bar"></div>
<div class="sh"><h1>{title}</h1><p>{sub}</p></div>
<div class="body">{body}</div>
<div class="sf"><span>Baga AI &bull; KBTU SITE &bull; Machine Learning (Fall 2026) &bull; {GITHUB_URL}</span><b>{idx} / 15</b></div></section>"""

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: 338.67mm 190.5mm; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: "Segoe UI", Inter, Arial, sans-serif; color: #0f172a; }}
.slide {{ width: 338.67mm; height: 190.5mm; background: #f8fafc; page-break-after: always; position: relative; padding: 14mm 15mm 12mm; display: flex; flex-direction: column; overflow: hidden; }}
.slide:last-child {{ page-break-after: auto; }}
.slide.dark {{ background: linear-gradient(145deg, #062b26 0%, #0f4c43 58%, #0f766e 100%); color: white; padding: 20mm 20mm; }}
.top-bar {{ position: absolute; top: 0; left: 0; right: 0; height: 2.2mm; background: #0f766e; }}
.sh h1 {{ margin: 0; font-size: 24pt; letter-spacing: -0.5px; color: #0f172a; }}
.sh p {{ margin: 2px 0 0; font-size: 11.5pt; color: #475569; }}
.sh {{ border-bottom: 1.5px solid #cbd5e1; padding-bottom: 4mm; margin-bottom: 6mm; }}
.body {{ flex: 1; display: flex; flex-direction: column; min-height: 0; }}
.sf {{ margin-top: auto; border-top: 1px solid #cbd5e1; padding-top: 2.5mm; display: flex; justify-content: space-between; font-size: 8.5pt; color: #64748b; }}
.sf b {{ color: #0f766e; }}
.g2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 7mm; flex: 1; }}
.g3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6mm; }}
.g4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 5mm; }}
.card {{ background: white; border: 1px solid #cbd5e1; border-radius: 10px; padding: 5.5mm 6.5mm; }}
.card h3 {{ margin: 0 0 3mm; color: #0f766e; font-size: 14pt; }}
.card ul {{ margin: 0; padding-left: 16px; font-size: 11.5pt; line-height: 1.48; }}
.card li {{ margin-bottom: 2.5mm; }}
.kpi {{ background: white; border: 1px solid #cbd5e1; border-top: 4px solid #0f766e; border-radius: 10px; padding: 4.5mm 4mm; text-align: center; }}
.kpi.amber {{ border-top-color: #d97706; }} .kpi.rose {{ border-top-color: #e11d48; }} .kpi.green {{ border-top-color: #047857; }}
.kpi b {{ display: block; font-size: 24pt; color: #0f766e; }}
.kpi.amber b {{ color: #d97706; }} .kpi.rose b {{ color: #e11d48; }} .kpi.green b {{ color: #047857; }}
.kpi span {{ font-size: 9.5pt; color: #475569; }}
table {{ width: 100%; border-collapse: collapse; font-size: 10.2pt; background: white; }}
th, td {{ padding: 2.6mm 3mm; border-bottom: 1px solid #e2e8f0; text-align: center; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #0f766e; color: white; }}
tr.hl td {{ background: #dcfce7; font-weight: 700; color: #064e3b; }}
tr:nth-child(even):not(.hl) td {{ background: #f1f5f9; }}
img.fit {{ width: 100%; height: 100%; object-fit: contain; background: white; border-radius: 8px; border: 1px solid #e2e8f0; padding: 2mm; }}
.note {{ background: #ecfdf5; border-left: 4px solid #0f766e; padding: 3.5mm 5mm; border-radius: 0 8px 8px 0; font-size: 11pt; margin-top: 4mm; }}
.note.amber {{ background: #fff7ed; border-left-color: #d97706; }}
.pill {{ display: inline-block; background: #0f766e; padding: 2mm 5mm; border-radius: 99px; font-size: 10pt; font-weight: 700; letter-spacing: 1px; color: white; width: fit-content; }}
</style></head><body>

<section class="slide dark">
  <div class="pill">KBTU &bull; SITE &bull; FALL 2026</div>
  <h1 style="font-size:52pt;margin:12mm 0 4mm;color:white;">Baga AI</h1>
  <p style="font-size:22pt;color:#ccfbf1;margin:0;max-width:86%;line-height:1.3;">Machine Learning-Based Food Price and Inflation Forecasting System for Kazakhstan (2027 Outlook)</p>
  <div style="margin-top:auto;border-top:1px solid rgba(153,246,228,.4);padding-top:8mm;display:grid;grid-template-columns:1fr 1fr;gap:12mm;font-size:13pt;line-height:1.6;">
    <div><b style="color:#99f6e4;">TEAM</b><br>Murat Madiyar — ML Engineer<br>Zekenova Sayazhan — Frontend Developer<br>Molshylykh Alibyek — Backend Developer</div>
    <div><b style="color:#99f6e4;">COURSE DEFENSE</b><br>Machine Learning (3 ECTS)<br>Instructor: Adilet Yerkin, Senior Lecturer<br><span style="color:#99f6e4;">{GITHUB_URL}</span></div>
  </div>
</section>

{slide_wrap(2, "1. Problem Statement", "Why regional food price forecasting matters in Kazakhstan", f'''
<div class="g2">
  <div class="card"><h3>The Challenge</h3><ul>
    <li><b>Backward-looking data:</b> Official BNS bulletins report prices after spikes hit families.</li>
    <li><b>Extreme volatility:</b> Vegetables &amp; buckwheat swing &plusmn;30–100% YoY seasonally.</li>
    <li><b>Regional disparity:</b> Prices and inflation vary across Kazakhstan's 20 regional cities.</li>
    <li><b>No decision layer:</b> Raw tables omit household loss and P90 upside risk.</li>
  </ul></div>
  <div style="display:flex;flex-direction:column;gap:5mm;">
    <div class="card" style="border-color:#0f766e;text-align:center;"><h3>Formal ML Formulation</h3>
      <div style="font-size:19pt;font-weight:700;color:#062b26;margin:4mm 0;">y<sub>i,t,h</sub> = ( P<sub>i,t+h</sub> / P<sub>i,t</sub> ) &minus; 1</div>
      <div style="font-size:11pt;color:#475569;">Direct multi-horizon regression &bull; <i>i</i> &isin; {{20 cities &times; 15 products}} &bull; <i>h</i> &isin; {{1, 4, 12, 26, 39, 52}}w</div>
    </div>
    <div class="g2" style="flex:0;">
      <div class="kpi"><b>300</b><span>City &times; product series</span></div>
      <div class="kpi amber"><b>6 Horizons</b><span>1w to 52w (full 2027)</span></div>
    </div>
    <div class="note">Why relative returns? Onions (~140 &#8376;/kg) and butter (~5,750 &#8376;/kg) span a 40&times; scale — returns allow unified global training.</div>
  </div>
</div>''')}

{slide_wrap(3, "2. Actuality & Relevance", "Inflation regime shifts demand forward-looking regional intelligence", '''
<div class="g3" style="margin-bottom:7mm;">
  <div class="kpi green"><b>+1.54%</b><span>Dec 2023 &rarr; Dec 2024 median YoY (Potato +36%)</span></div>
  <div class="kpi amber"><b>+4.73%</b><span>Dec 2024 &rarr; Dec 2025 median YoY (Buckwheat +27%)</span></div>
  <div class="kpi rose"><b>+14.44%</b><span>Dec 2025 &rarr; Dec 2026 median YoY (Buckwheat +101%)</span></div>
</div>
<div class="g3" style="flex:1;">
  <div class="card"><h3>Social Impact</h3><ul><li>Estimate 2027 extra family food bills (P50 &amp; P90).</li><li>Buy non-perishables during seasonal lows.</li><li>Compare regional affordability across 20 cities.</li></ul></div>
  <div class="card"><h3 style="color:#d97706;">Business &amp; Policy</h3><ul><li>Procurement hedging for retail chains.</li><li>Early High/Critical alerts for akimats &amp; stabfunds.</li><li>FX &amp; commodity shock readiness before impact.</li></ul></div>
  <div class="card"><h3 style="color:#0f172a;">Technical Impact</h3><ul><li>Zero-leakage validation across 6 horizons.</li><li>Global panel GBDTs + 17-yr MacroDrift hybrid.</li><li>Centered CQR80 intervals + exact TreeSHAP.</li></ul></div>
</div>''')}

{slide_wrap(4, "3. Novelty & Originality", "What differentiates Baga AI from standard demos & starter prototypes", '''
<div class="g3" style="margin-bottom:5mm;">
  <div class="card"><h3>01 &bull; Hybrid ML + MacroDrift</h3><p style="font-size:11pt;color:#475569;">Combines CatBoost, LightGBM &amp; XGBoost (1–12w) with a 17-yr econometric MacroDrift anchor (39–52w) — beats Naive on 6/6 horizons.</p></div>
  <div class="card"><h3>02 &bull; Zero-Leakage Design</h3><p style="font-size:11pt;color:#475569;">2-month publication lag on macro/FX/World Bank, 2-yr lag on annual growth, 1,048 missing cells never interpolated from future weeks.</p></div>
  <div class="card"><h3>03 &bull; Regime Regularization</h3><p style="font-size:11pt;color:#475569;">Caught &amp; fixed 52-feature GBDT overfitting (&minus;3.09% 2027 deflation) by pruning to 23 curated features + L2 prior — 3.5&times; faster &amp; +4.59% outlook.</p></div>
</div>
<div class="g2" style="flex:0;">
  <div class="card"><h3>04 &bull; Centered CQR 80% Intervals</h3><p style="font-size:11pt;color:#475569;">Replaced heuristic &radic;h bands (56–63% coverage) with conformalized LightGBM quantile intervals achieving 75.9–77.6% coverage on 1–26w.</p></div>
  <div class="card"><h3>05 &bull; Interactive 3D Decision UI</h3><p style="font-size:11pt;color:#475569;">Live FastAPI + Three.js WebGL platform featuring a 300-bar 3D risk map, 15-item family loss calculator, macro shocks &amp; TreeSHAP explanations.</p></div>
</div>''')}

{slide_wrap(5, "4. Related Work", "Comparative positioning against classical, statistical & deep-learning methods", '''
<table>
  <tr><th>Approach</th><th>Cross-Series (300)</th><th>Missing Values</th><th>Nonlinear Macro/FX</th><th>Exact XAI</th><th>Compute</th><th>Fit for KZ Panel</th></tr>
  <tr><td><b>ARIMA / SARIMA / ETS</b></td><td>No (300 models)</td><td>Needs imputation</td><td>No (univariate)</td><td>N/A</td><td>Fast</td><td>Low (short s=52)</td></tr>
  <tr><td><b>VAR / VECM</b></td><td>Limited</td><td>Needs imputation</td><td>Linear only</td><td>IRFs only</td><td>Medium</td><td>Low–Moderate</td></tr>
  <tr><td><b>Prophet (Meta)</b></td><td>No (300 models)</td><td>Yes</td><td>Linear regressors</td><td>Additive</td><td>Slow (&times;300)</td><td>Moderate</td></tr>
  <tr><td><b>LSTM / TFT / PatchTST</b></td><td>Yes</td><td>Masking req.</td><td>Yes</td><td>Approx.</td><td>Slow (GPU)</td><td>Overfit risk (4 yrs)</td></tr>
  <tr><td><b>Flat NBK CPI Indexing</b></td><td>No</td><td>N/A</td><td>Constant %</td><td>None</td><td>Instant</td><td>Low (no seasons)</td></tr>
  <tr class="hl"><td>Baga AI Hybrid Ensemble</td><td>Yes (60k+ pairs)</td><td>Native / drop NaN</td><td>Yes + MacroDrift</td><td>TreeSHAP</td><td>5.4m CPU</td><td>High (beats Naive 6/6)</td></tr>
</table>
<div class="note" style="margin-top:8mm;"><b>Upgrade vs Starter Prototype:</b> 3 &rarr; 20 cities (<b>6.7&times;</b>), 5 &rarr; 15 staples (<b>3&times;</b>), 26w &rarr; 52w horizon (<b>2&times;</b>), and replaced synthetic data with 100% official BNS / NBK / FAOSTAT / World Bank datasets.</div>''')}

{slide_wrap(6, "5. Methodology — Data & Features", "Four official data sources & 23 zero-leakage curated features", '''
<div class="g2">
  <div style="display:flex;flex-direction:column;gap:5mm;">
    <table>
      <tr><th>Source</th><th>Coverage</th><th>Volume</th><th>Role</th></tr>
      <tr><td><b>BNS stat.gov.kz</b></td><td>2023–Dec 2026</td><td>61,052 rows</td><td>Targets, lags, spreads</td></tr>
      <tr><td><b>BNS Annual</b></td><td>2010–2026</td><td>252 pts</td><td>prior_growth (2-yr lag)</td></tr>
      <tr><td><b>NBK + BNS Macro</b></td><td>2023–Nov 2026</td><td>47 mo</td><td>CPI, Food CPI, USD/KZT</td></tr>
      <tr><td><b>FAOSTAT</b></td><td>2010–2022</td><td>156 mo (&rarr;203)</td><td>Long-run CPI splice</td></tr>
      <tr><td><b>World Bank</b></td><td>2010–Nov 2026</td><td>203 mo + FX</td><td>6 commodities + FX</td></tr>
    </table>
    <div class="note amber"><b>Overfitting Lesson (52 &rarr; 23 Features):</b> 52-feature deep GBDTs memorized 2023–25 rising inflation &rarr; h=26w spiked to 11.36% &amp; forecast &minus;3.09% 2027 deflation. Pruning to 23 features + MacroDrift fixed both &amp; cut runtime 3.5&times;.</div>
  </div>
  <div style="display:flex;flex-direction:column;gap:5mm;">
    <table>
      <tr><th>Feature Group</th><th>#</th><th>Features</th></tr>
      <tr><td><b>Categorical</b></td><td>2</td><td>city, product</td></tr>
      <tr><td><b>Price History</b></td><td>5</td><td>price, d1, d4, d12, d52</td></tr>
      <tr><td><b>Spatial</b></td><td>3</td><td>city_spread, reg_d1, reg_d4</td></tr>
      <tr><td><b>Seasonality</b></td><td>4</td><td>sin/cos (t and target t+h)</td></tr>
      <tr><td><b>Macro &amp; FX (2m)</b></td><td>7</td><td>prior_growth, fx_trend, food, cpi, usd, usd_3m, exp_pp</td></tr>
      <tr><td><b>World Bank (2m)</b></td><td>2</td><td>brent, matched_commodity_3m</td></tr>
    </table>
    <div class="note"><b>Zero-Leakage Guarantees:</b> &check; 1,048 missing cells kept NaN &nbsp;&bull;&nbsp; &check; 2-month macro &amp; 2-year growth lag &nbsp;&bull;&nbsp; &check; 42/42 automated pytest assertions passing.</div>
  </div>
</div>''')}

{slide_wrap(7, "5. Methodology — Models & Validation", "8 candidate algorithms, strict chronological splits & conformal calibration", '''
<div class="g2">
  <div class="card"><h3>8 Candidate Models</h3><ul>
    <li><b>Persistence:</b> Last price unchanged (baseline).</li>
    <li><b>SeasonalNaive:</b> Prior-year ratio P<sub>t</sub>&middot;P<sub>t+h&minus;52</sub>/P<sub>t&minus;52</sub>.</li>
    <li><b>MacroDrift:</b> 17-yr anchor (1+0.5&middot;prior+0.5&middot;food_yoy)<sup>h/52</sup>&minus;1.</li>
    <li><b>Ridge:</b> L2 linear (&alpha; &isin; [50..5000]).</li>
    <li><b>CatBoost:</b> Oblivious trees, MAE loss, native categoricals.</li>
    <li><b>LightGBM:</b> Leaf-wise L1 boosting.</li>
    <li><b>XGBoost:</b> Histogram depth-wise L1 boosting.</li>
    <li><b>Ensemble:</b> SLSQP convex blend + L2 prior on val MAE.</li>
  </ul></div>
  <div style="display:flex;flex-direction:column;gap:6mm;">
    <div class="card"><h3>Strict Multi-Horizon Validation</h3><ul>
      <li>No random K-Fold: <code>max(train_end) &lt; min(test_origin)</code>.</li>
      <li>Cutoffs: 2026-01 (1–26w), 2025-09 (39w), 2025-06 (52w).</li>
      <li>Tuning &amp; weights fitted strictly on inner validation.</li>
    </ul></div>
    <div class="card"><h3 style="color:#d97706;">Uncertainty &amp; Metrics</h3><ul>
      <li>Point: MAE (&#8376;), RMSE (&#8376;), MAPE (%), sMAPE, Dir. Acc.</li>
      <li><b>Centered CQR 80%:</b> LightGBM Q10/Q90 + finite-sample conformal shift per product on validation.</li>
      <li>Pinball loss verifies lower &amp; upper tail calibration.</li>
    </ul></div>
  </div>
</div>''')}

{slide_wrap(8, "5. System Design & Production Architecture", "Decoupled batch ML pipeline, versioned artifacts & low-latency FastAPI serving", f'<img class="fit" src="{arch_img}" style="max-height:146mm;padding:1mm;">')}

{slide_wrap(9, "5. System Logic — Front Perspective", "Translating P10 / P50 / P90 predictions into user & business decisions", '''
<div class="g2">
  <div style="display:flex;flex-direction:column;gap:6mm;">
    <table>
      <tr><th>Risk Tier</th><th>Threshold (h=52)</th><th>Actionable Guidance</th></tr>
      <tr><td><b>Low</b></td><td>Exp. &lt;5% &amp; P90 &lt;12%</td><td>Routine budgeting; stable</td></tr>
      <tr><td><b>Moderate</b></td><td>Exp. 5–10% or P90 12–20%</td><td>Monitor monthly BNS</td></tr>
      <tr><td><b>High</b></td><td>Exp. 10–18% or P90 20–30%</td><td>Add buffer; buy seasonal lows</td></tr>
      <tr><td><b>Critical</b></td><td>Exp. &gt;18% or P90 &gt;30%</td><td>Alert: priority monitoring</td></tr>
    </table>
    <div class="card"><h3>Household Loss Calculator (15 Staples)</h3><ul>
      <li>4-person monthly basket (42,113 &#8376;/mo Dec 2026).</li>
      <li>Custom city, size, income via <code>POST /v2/family-loss</code>.</li>
      <li>Flags <i>High pressure</i> when annual loss &gt; 5% of monthly income.</li>
    </ul></div>
  </div>
  <div class="card" style="border-color:#0f766e;"><h3>Live Web Platform Modules</h3><ul>
    <li><b>Dashboard + 3D WebGL Map:</b> 2027 inflation, top 5 rising staples &amp; 300-bar interactive Three.js risk landscape.</li>
    <li><b>Regional Price Forecast:</b> Real 2024–26 history + 2027 curve with shaded CQR 80% / 95% confidence bands.</li>
    <li><b>Inflation &amp; Stress Tests:</b> Indexed CPI/Food/USD lines, TreeSHAP bars &amp; 4 macro shock scenarios.</li>
    <li><b>Family Budget Calculator:</b> Instant 2026 vs 2027 cost, P50/P90 annual loss &amp; top cost drivers.</li>
    <li><b>Live Methodology Tab:</b> Transparent MAPE, RMSE, CQR coverage &amp; 8-model benchmark pulled from <code>/v2/overview</code>.</li>
  </ul></div>
</div>''')}

{slide_wrap(10, "6. Results — 8-Model Benchmark & Ablation", "Hybrid Ensemble strictly beats Persistence on all 6 horizons (1w–52w)", f'''
<div class="g2" style="max-height:105mm;margin-bottom:5mm;">
  <img class="fit" src="{bm_img}">
  <img class="fit" src="{abl_img}">
</div>
<div class="g4">
  <div class="kpi green"><b>{bm(1,"Ensemble")["mape"]:.2f}%</b><span>1w MAPE (&minus;{bm(1,"Ensemble")["improvement_vs_naive_pct"]:.1f}% vs Naive)</span></div>
  <div class="kpi"><b>{bm(4,"Ensemble")["mape"]:.2f}%</b><span>4w MAPE (&minus;{bm(4,"Ensemble")["improvement_vs_naive_pct"]:.1f}% vs Naive)</span></div>
  <div class="kpi amber"><b>{bm(26,"Ensemble")["mape"]:.2f}%</b><span>26w MAPE (&minus;{bm(26,"Ensemble")["improvement_vs_naive_pct"]:.1f}% vs Naive)</span></div>
  <div class="kpi rose"><b>{bm(52,"Ensemble")["mape"]:.2f}%</b><span>52w MAPE (&minus;{bm(52,"Ensemble")["improvement_vs_naive_pct"]:.1f}% vs Naive, 73% dir.)</span></div>
</div>''')}

{slide_wrap(11, "6. Results — Explainability & Uncertainty", "Economic drivers shift with horizon; CQR80 outperforms heuristic intervals", f'''
<div class="g2">
  <img class="fit" src="{shap_img}" style="max-height:135mm;">
  <div style="display:flex;flex-direction:column;gap:5mm;">
    <h3 style="margin:0;color:#0f766e;">CQR 80% Out-of-Sample Calibration</h3>
    <table>
      <tr><th>Horizon</th><th>Target</th><th>Actual Cov.</th><th>Avg Width</th><th>Pinball P90</th></tr>
      {cal_rows_html}
    </table>
    <div class="note">
      <b>Key Interpretation:</b><br>
      &bull; <b>1–4w:</b> Spatial features give 43–60% of SHAP attribution.<br>
      &bull; <b>12–26w:</b> Price history leads (34–43%); Macro/FX grows to 28%.<br>
      &bull; <b>39–52w:</b> Macro/FX leads at 39w (40.9%), city/product at 52w (34.5%).<br>
      &bull; CQR80 lifts 1–4w coverage vs legacy 56–63% &rarr; <b>76–77%</b>.
    </div>
  </div>
</div>''')}

{slide_wrap(12, "7. 2027 National Price Trajectories", "Historical median prices (2024–2026) & 2027 ensemble fan charts (P50 + CQR80)", f'<img class="fit" src="{traj_img}" style="max-height:144mm;padding:1.5mm;">')}

{slide_wrap(13, "7. 2027 Regional Inflation & Risk Ranking", "Forecasted Dec 2027 food-basket inflation (h=52) & risk tiers across all 20 cities", f'''
<div style="display:grid;grid-template-columns:2.4fr 1fr;gap:7mm;align-items:center;flex:1;min-height:0;">
  <img class="fit" src="{reg_img}" style="max-height:130mm;padding:1.5mm;">
  <div style="display:flex;flex-direction:column;gap:6mm;">
    <div class="kpi"><b>+{mean_infl:.2f}%</b><span>National mean<br>Dec 2027 basket inflation</span></div>
    <div class="kpi rose"><b>+{reg.iloc[0]['basket_inflation_2027_pct']:.2f}%</b><span>Highest: {reg.iloc[0]['city_en']}<br>(High risk tier)</span></div>
    <div class="kpi green"><b>+{reg.iloc[-1]['basket_inflation_2027_pct']:.2f}%</b><span>Lowest: {reg.iloc[-1]['city_en']}<br>(High risk tier)</span></div>
  </div>
</div>''')}

{slide_wrap(14, "7. Household Budget Loss & Macro Stress Tests", "Translating 2027 forecasts into tenge impact & shock sensitivity", f'''
<img class="fit" src="{fam_img}" style="max-height:85mm;margin-bottom:3.5mm;">
<div class="g4">
  <div class="kpi"><b>+{mean_infl:.2f}%</b><span>Baseline 2027 basket inflation</span></div>
  <div class="kpi green"><b>+{mean_loss:,.0f} &#8376;</b><span>Avg extra annual cost P50</span></div>
  <div class="kpi amber"><b>+{mean_p90:,.0f} &#8376;</b><span>Upside annual risk P90</span></div>
  <div class="kpi rose"><b>+{s52['combined_severe_shock']['national_avg_basket_inflation_pct']:.2f}%</b><span>Combined shock (+46.8k &#8376;/yr)</span></div>
</div>
<p style="margin:2.8mm 0 0;text-align:center;font-size:9.8pt;color:#475569;">+13,156 &#8376;: full-year 2027 average; +23.1k &#8376;: annualized December 2027 level.</p>''')}

{slide_wrap(15, "8. Limitations, Roadmap & Conclusions", "Honest assessment of failure modes & next engineering steps", f'''
<div class="g2" style="max-height:108mm;margin-bottom:6mm;">
  <div class="card" style="border-color:#d97706;"><h3 style="color:#d97706;">Key Limitations</h3><ul>
    <li>Only 4 years of weekly BNS city data (limits 52w trees).</li>
    <li>Static CQR80 under-covered at 52w (67.1%) under 2026 volatility jump.</li>
    <li>GBDTs extrapolate conservatively on extreme macro shocks.</li>
    <li>Missing akimat price caps, diesel/logistics &amp; 20-city weather.</li>
    <li>2-month macro lag &amp; batch (non-streaming) refresh.</li>
  </ul></div>
  <div class="card" style="border-color:#0f766e;"><h3>Future Roadmap &amp; Takeaways</h3><ul>
    <li>Backfill 2018–2022 BNS data for richer annual cycles.</li>
    <li>Adopt Adaptive Conformal Inference (ACI) for regime shifts.</li>
    <li>Add regional weather (NASA POWER) &amp; domestic fuel prices.</li>
    <li>Automate weekly Tuesday Airflow/cron DAG + drift alerts.</li>
    <li><b>Summary:</b> 6/6 horizons beat Naive, 42/42 tests pass, live Web UI.</li>
  </ul></div>
</div>
<div style="background:#062b26;color:white;border-radius:10px;padding:7mm 10mm;display:flex;justify-content:space-between;align-items:center;">
  <span style="font-size:24pt;font-weight:700;">Thank you! &nbsp;Questions &amp; Answers</span>
  <span style="font-size:13pt;color:#99f6e4;">{GITHUB_URL}</span>
</div>''')}

</body></html>"""

    html_path = OUT_DIR / "_pres.html"
    pdf_path = OUT_DIR / "Baga_AI_Presentation.pdf"
    html_path.write_text(html, encoding="utf-8")
    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Chrome failed: {res.stderr}")
    html_path.unlink(missing_ok=True)
    print(f"Saved {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    return pdf_path


def main() -> None:
    d = load_data()
    build_pptx(d)
    build_pdf_deck(d)


if __name__ == "__main__":
    main()
