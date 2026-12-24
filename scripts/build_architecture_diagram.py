"""Generate high-DPI End-to-End ML System Architecture & Production Data Flow diagram."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("reports/figures/system_architecture.png")


def box(ax, x, y, w, h, title, lines, fc="#ffffff", ec="#0f766e", title_bg=None, tc="#0f172a", lw=1.4, title_fs=8.8, body_fs=6.25):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    if title_bg:
        hdr_h = min(0.044, h * 0.28)
        hdr = FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h,
            boxstyle="round,pad=0.003,rounding_size=0.010",
            facecolor=title_bg, edgecolor=ec, linewidth=lw * 0.8, zorder=4,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color="white", zorder=5)
        body_top = y + h - hdr_h - 0.011
    else:
        ax.text(x + w / 2, y + h - 0.016, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=tc, zorder=5)
        body_top = y + h - 0.044
    body_text = "\n".join(lines)
    ax.text(x + 0.008, body_top, body_text, ha="left", va="top",
            fontsize=body_fs, color="#334155", linespacing=1.34, zorder=5)


def arrow(ax, x1, y1, x2, y2, color="#0f766e", lw=1.8, rad=0.0, ls="-", label=None, lx=None, ly=None):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=2,
    )
    ax.add_patch(arr)
    if label:
        ax.text(lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2,
                label, ha="center", va="center", fontsize=7.0,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="none"), zorder=6)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.6, 6.9), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    # Header banner
    ax.text(0.5, 0.962, "Baga AI — End-to-End ML System Architecture & Production Data Flow",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.925, "Batch Offline Training Pipeline  •  Zero-Leakage Time-Series Alignment  •  Online FastAPI Serving  •  Interactive Decision UI",
            ha="center", va="center", fontsize=9.2, color="#475569")

    # Column lane backgrounds
    lanes = [
        (0.015, 0.165, "#eff6ff", "#bfdbfe", "1. DATA SOURCES"),
        (0.195, 0.180, "#ecfdf5", "#a7f3d0", "2. FEATURE PIPELINE"),
        (0.390, 0.215, "#fef3c7", "#fde68a", "3. OFFLINE ML TRAINING"),
        (0.620, 0.175, "#f3e8ff", "#d8b4fe", "4. REGISTRY & API"),
        (0.810, 0.175, "#ffe4e6", "#fecdd3", "5. FRONT & DECISIONS"),
    ]
    for lx, lw, fc, ec, lbl in lanes:
        bg = FancyBboxPatch((lx, 0.185), lw, 0.70,
                            boxstyle="round,pad=0.004,rounding_size=0.018",
                            facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=0)
        ax.add_patch(bg)
        ax.text(lx + lw / 2, 0.865, lbl, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#1e293b", zorder=1)

    # Layer 1: Data Sources
    box(ax, 0.026, 0.675, 0.143, 0.155, "BNS stat.gov.kz",
        ["• 207 weekly Excel bulletins", "• 20 cities × 15 food products", "• 61,052 rows (2023–Dec 2026)", "• 252 annual prices (2010–26)"],
        ec="#1d4ed8", title_bg="#1d4ed8")
    box(ax, 0.026, 0.510, 0.143, 0.140, "NBK + BNS Macro",
        ["• Monthly Headline CPI (YoY)", "• Monthly Food CPI (YoY)", "• Monthly USD/KZT FX rate", "• 2023–Nov 2026 official"],
        ec="#1d4ed8", title_bg="#2563eb")
    box(ax, 0.026, 0.360, 0.143, 0.125, "FAOSTAT (2010–22)",
        ["• Indices 23012 & 23013", "• Spliced w/ BNS → 203 mo", "• 17-year continuous CPI"],
        ec="#1d4ed8", title_bg="#3b82f6")
    box(ax, 0.026, 0.215, 0.143, 0.120, "World Bank",
        ["• Pink Sheet: Brent, Wheat,", "  Sugar, Sunflower, Rice, Urea", "• Annual FX (1960–2025)"],
        ec="#1d4ed8", title_bg="#3b82f6")

    # Layer 2: Feature Pipeline
    box(ax, 0.205, 0.640, 0.160, 0.190, "Integrity & Alignment",
        ["• W-TUE grid (207 × 300)", "• Assert price > 0, no dupes", "• 1,048 missing kept NaN", "  (no future interpolation!)", "• Relative return target:", "  y = P(t+h) / P(t) − 1"],
        ec="#047857", title_bg="#047857")
    box(ax, 0.205, 0.420, 0.160, 0.195, "23 Curated Features",
        ["• Price history (5): d1..d52", "• Spatial (3): spread, reg_d", "• Seasonality (4): sin/cos", "• Macro/FX (7): CPI, USD,", "  prior_growth, Ridge exp.", "• World Bank (2): Brent, match", "• Categorical (2): city, prod."],
        ec="#047857", title_bg="#059669")
    box(ax, 0.205, 0.215, 0.160, 0.180, "Zero-Leakage Guards",
        ["• Macro / WB lag: 2 months", "• Annual growth lag: 2 years", "• MacroDrift anchor (17-yr):", "  0.5·prior + 0.5·next_food", "  (1 + μ)^(h/52) − 1", "• Unit-tested (42 pytest)"],
        ec="#047857", title_bg="#10b981")

    # Layer 3: Offline ML Training
    box(ax, 0.401, 0.675, 0.193, 0.155, "Chronological Splits",
        ["• 6 horizons: 1, 4, 12, 26, 39, 52w", "• Inner train → Val → Strict Test", "• max(train_end) < min(test_origin)", "• Test: 7,196–14,692 pairs/h", "• Zero random K-Fold shuffling"],
        ec="#b45309", title_bg="#b45309")
    box(ax, 0.401, 0.450, 0.193, 0.200, "8-Model Benchmark & Ensemble",
        ["• Baselines: Persistence, Seas.Naive,", "  econometric MacroDrift", "• Linear: Ridge (L2-regularized)", "• GBDTs: CatBoost (MAE),", "  LightGBM (L1), XGBoost (L1)", "• SLSQP convex blend + L2 prior", "• Final refit through Dec 15, 2026"],
        ec="#b45309", title_bg="#d97706")
    box(ax, 0.401, 0.215, 0.193, 0.210, "Uncertainty, XAI & Simulation",
        ["• Centered CQR (80% target):", "  LightGBM Q10/Q90 + conf. adj.", "• Exact TreeSHAP attribution:", "  group shares + top 20 feat./h", "• Ablation study (5 subsets)", "• Risk scoring & 4-person basket", "• Stress: FX +15%, Cmdty +25%"],
        ec="#b45309", title_bg="#f59e0b")

    # Layer 4: Registry & API
    box(ax, 0.630, 0.610, 0.155, 0.220, "Model & Report Registry",
        ["models/modeling/:", "• catboost_h{1..52}.cbm", "• bundle_h{1..52}.joblib", "  (LGBM, XGB, Ridge, CQR)", "reports/modeling/:", "• forecast_2027.csv (1,800)", "• benchmark, risk, loss CSVs", "• shap & stress JSONs"],
        ec="#6d28d9", title_bg="#6d28d9")
    box(ax, 0.630, 0.355, 0.155, 0.230, "FastAPI Serving Layer",
        ["backend/main.py (<50 ms)", "BagaModelSuite (@lru_cache)", "• GET  /v2/overview", "• GET  /v2/forecast", "• GET  /v2/risk", "• POST /v2/family-loss", "• GET  /v2/stress-test", "• Legacy /predict, /docs"],
        ec="#6d28d9", title_bg="#7c3aed")
    box(ax, 0.630, 0.215, 0.155, 0.115, "Tests & CI Verification",
        ["• 42/42 pytest passing", "• Leakage, schema & API tests", "• 2 executed Jupyter notebooks"],
        ec="#6d28d9", title_bg="#8b5cf6")

    # Layer 5: Front Perspective & Decisions
    box(ax, 0.820, 0.595, 0.155, 0.235, "Baga AI Web Platform",
        ["Apple-Glass SPA + Three.js", "• Dashboard & 3D risk map", "  (20×15 = 300 bars)", "• Regional price forecast", "  (2024–26 + 2027 P10–P90)", "• Inflation & TreeSHAP view", "• 15-item budget calculator", "• Live 8-model Methodology"],
        ec="#be123c", title_bg="#be123c")
    box(ax, 0.820, 0.370, 0.155, 0.200, "Decision Translation",
        ["Risk Tiers (h=52 + P90):", "• Low (<5%, <12% P90)", "• Moderate (5–10%)", "• High (10–18%)", "• Critical (>18% / >30% P90)", "Household Loss (KZT/yr):", "• P50 expected & P90 upside"],
        ec="#be123c", title_bg="#e11d48")
    box(ax, 0.820, 0.215, 0.155, 0.130, "Real-World Users",
        ["• Households (budgeting)", "• Retail & supply chains", "• Akimats / policy analysts", "  (early inflation warnings)"],
        ec="#be123c", title_bg="#f43f5e")

    # Horizontal data flow arrows
    arrow(ax, 0.168, 0.74, 0.207, 0.74, color="#1d4ed8")
    arrow(ax, 0.168, 0.56, 0.207, 0.52, color="#1d4ed8")
    arrow(ax, 0.168, 0.41, 0.207, 0.49, color="#1d4ed8")
    arrow(ax, 0.168, 0.27, 0.207, 0.31, color="#1d4ed8")

    arrow(ax, 0.363, 0.73, 0.403, 0.75, color="#047857")
    arrow(ax, 0.363, 0.51, 0.403, 0.55, color="#047857")
    arrow(ax, 0.363, 0.30, 0.403, 0.32, color="#047857")

    arrow(ax, 0.592, 0.72, 0.632, 0.72, color="#b45309")
    arrow(ax, 0.592, 0.55, 0.632, 0.68, color="#b45309")
    arrow(ax, 0.592, 0.32, 0.632, 0.45, color="#b45309")

    arrow(ax, 0.707, 0.614, 0.707, 0.576, color="#6d28d9")
    arrow(ax, 0.783, 0.47, 0.822, 0.69, color="#6d28d9")
    arrow(ax, 0.783, 0.45, 0.822, 0.47, color="#6d28d9")
    arrow(ax, 0.897, 0.374, 0.897, 0.341, color="#be123c")

    # Bottom Production MLOps Feedback Loop bar
    mlops = FancyBboxPatch((0.028, 0.045), 0.944, 0.095,
                           boxstyle="round,pad=0.008,rounding_size=0.015",
                           facecolor="#0f172a", edgecolor="#334155", linewidth=1.4, zorder=3)
    ax.add_patch(mlops)
    ax.text(0.50, 0.112, "PRODUCTION MLOps & MONITORING LOOP (TARGET DEPLOYMENT)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#38bdf8", zorder=5)
    ax.text(0.50, 0.072,
            "Weekly BNS Ingestion (Tue)   →   Schema & Outlier Checks   →   Error & Drift Monitoring (rolling MAPE vs CQR coverage)   →   Scheduled Retrain (5.4 min CPU)   →   Adaptive Conformal Recalibration (ACI)",
            ha="center", va="center", fontsize=7.8, color="#e2e8f0", zorder=5)

    # Feedback arrows from Layer 5 & 4 down to MLOps and back to Layer 1
    arrow(ax, 0.897, 0.214, 0.897, 0.142, color="#475569", lw=1.4, ls="--")
    arrow(ax, 0.097, 0.142, 0.097, 0.214, color="#38bdf8", lw=1.6, ls="--",
          label="Refresh cycle", lx=0.097, ly=0.172)

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, dpi=240, facecolor="#f8fafc", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
