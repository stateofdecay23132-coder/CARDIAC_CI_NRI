"""AHA 16-segment Bull's-Eye plots and 1-page clinical cardiology dashboards."""

from __future__ import annotations

import math

import numpy as np


def _draw_bullseye_axis(ax, values16, cmap, vmin, vmax, title, unit, fmt="{:.1f}"):
    """Draw a standard AHA 16-segment polar bull's-eye diagram onto a polar matplotlib axis."""
    import matplotlib.cm as cm
    import matplotlib.colors as colors

    vals = np.asarray(values16, dtype=float)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    mapper = cm.ScalarMappable(norm=norm, cmap=cmap)

    # Rings: Apical [0.0..0.35], Mid [0.35..0.68], Basal [0.68..1.0]
    rings = [
        (0.68, 1.00, 6, 0),   # Basal 1-6 (indices 0..5)
        (0.35, 0.68, 6, 6),   # Mid 7-12 (indices 6..11)
        (0.05, 0.35, 4, 12),  # Apical 13-16 (indices 12..15)
    ]

    ax.set_theta_zero_location("N")    # Anterior on top
    ax.set_theta_direction(1)          # Counter-clockwise: Ant -> Ant-Sep (left) -> Inf -> Lat (right)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)

    for r_in, r_out, n_sec, offset in rings:
        dtheta = 2.0 * math.pi / n_sec
        for i in range(n_sec):
            theta_center = i * dtheta
            v = vals[offset + i]
            col = mapper.to_rgba(v) if np.isfinite(v) else (0.85, 0.85, 0.85, 1.0)
            ax.bar(theta_center, r_out - r_in, width=dtheta, bottom=r_in,
                   color=col, edgecolor="white", linewidth=1.6, align="center")
            r_txt = 0.5 * (r_in + r_out)
            lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
            txt_col = "white" if lum < 0.52 else "#111"
            ax.text(theta_center, r_txt, fmt.format(v) if np.isfinite(v) else "-",
                    ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)

    # Anatomical compass labels
    for ang, lbl in ((0.0, "ANT"), (math.pi / 2, "SEP"), (math.pi, "INF"), (3 * math.pi / 2, "LAT")):
        ax.text(ang, 1.13, lbl, ha="center", va="center", fontsize=8, color="#444", fontweight="bold")
    ax.set_title(f"{title} ({unit})", fontsize=10.5, pad=18)
    return mapper


def plot_aha_bullseye(path: str, aha16: dict, title: str = "AHA 16-Segment LV Mechanics"):
    """Save a 2-panel AHA 16-segment Bull's-Eye figure: ED wall thickness + systolic thickening."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10.5, 4.8))
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    m1 = _draw_bullseye_axis(ax1, aha16["thickness_ed_mm"], cmap="YlOrRd", vmin=4.0, vmax=20.0,
                             title="ED Wall Thickness", unit="mm", fmt="{:.1f}")
    cb1 = fig.colorbar(m1, ax=ax1, fraction=0.046, pad=0.10)
    cb1.set_label("mm (>15 mm = hypertrophy)", fontsize=8.5)

    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    m2 = _draw_bullseye_axis(ax2, aha16["thickening_pct"], cmap="RdYlGn", vmin=-10.0, vmax=80.0,
                             title="Systolic Wall Thickening", unit="%", fmt="{:.0f}%")
    cb2 = fig.colorbar(m2, ax=ax2, fraction=0.046, pad=0.10)
    cb2.set_label("% (<15% = hypokinesia/infarct)", fontsize=8.5)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_clinical_dashboard(
    path: str,
    patient: str,
    biomarkers: dict,
    mid_img_ed: np.ndarray,
    mid_lab_ed: np.ndarray,
    mid_img_es: np.ndarray,
    mid_lab_es: np.ndarray,
    diagnosis: dict | None = None,
):
    """Save a 1-page clinical report: ED/ES overlays, volume & mass curves, AHA Bull's-Eye, summary."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.35, wspace=0.28)

    def _overlay(ax, img, lab, ttl):
        ax.imshow(np.rot90(img), cmap="gray")
        rot = np.rot90(lab)
        rgba = np.zeros((*rot.shape, 4), dtype=np.float32)
        rgba[rot == 1] = [0.23, 0.44, 0.82, 0.42]   # RV blue
        rgba[rot == 2] = [0.20, 0.72, 0.38, 0.45]   # MYO green
        rgba[rot == 3] = [0.85, 0.18, 0.18, 0.42]   # LV red
        ax.imshow(rgba)
        ax.set_title(ttl, fontsize=10)
        ax.axis("off")

    _overlay(fig.add_subplot(gs[0, 0]), mid_img_ed, mid_lab_ed, f"Mid-slice ED (frame {biomarkers['ed_frame']})")
    _overlay(fig.add_subplot(gs[0, 1]), mid_img_es, mid_lab_es, f"Mid-slice ES (frame {biomarkers['es_frame']})")

    # Panel 3: Full-cycle volume & myocardial mass conservation curves
    ax_v = fig.add_subplot(gs[0, 2])
    curves = biomarkers["curves"]
    T = len(curves["lv_ml"])
    phase = np.linspace(0, 100, T) if T > 1 else np.array([0.0])
    ax_v.plot(phase, curves["lv_ml"], color="#c62828", lw=2.2, label=f"LV (EF {biomarkers['lv_ef_pct']:.1f}%)")
    ax_v.plot(phase, curves["rv_ml"], color="#3b6fd1", lw=2.0, label=f"RV (EF {biomarkers['rv_ef_pct']:.1f}%)")
    ax_v.plot(phase, curves["myo_g"], color="#2e8b57", lw=1.8, ls="--",
              label=f"MYO mass ({biomarkers['myo_mass_mean_g']:.0f}g, CV {biomarkers['myo_mass_cv_pct']:.1f}%)")
    ax_v.set_xlabel("% cardiac cycle", fontsize=9)
    ax_v.set_ylabel("volume (mL) / mass (g)", fontsize=9)
    ax_v.set_title("Full-Cycle Volumetry & Mass Conservation", fontsize=10)
    ax_v.legend(fontsize=7.5)
    ax_v.grid(True, alpha=0.25)

    # Bottom row: AHA Bull's-Eye (thickness + thickening) + clinical summary card
    aha = biomarkers["aha16"]
    ax_b1 = fig.add_subplot(gs[1, 0], projection="polar")
    _draw_bullseye_axis(ax_b1, aha["thickness_ed_mm"], cmap="YlOrRd", vmin=4.0, vmax=20.0,
                        title="ED Wall Thickness", unit="mm", fmt="{:.1f}")
    ax_b2 = fig.add_subplot(gs[1, 1], projection="polar")
    _draw_bullseye_axis(ax_b2, aha["thickening_pct"], cmap="RdYlGn", vmin=-10.0, vmax=80.0,
                        title="Systolic Thickening", unit="%", fmt="{:.0f}%")

    ax_t = fig.add_subplot(gs[1, 2])
    ax_t.axis("off")
    lines = [
        f"Patient: {patient}",
        f"LV EDV / ESV / EF:  {biomarkers['lv_edv_ml']:.1f} / {biomarkers['lv_esv_ml']:.1f} mL  |  {biomarkers['lv_ef_pct']:.1f}%",
        f"RV EDV / ESV / EF:  {biomarkers['rv_edv_ml']:.1f} / {biomarkers['rv_esv_ml']:.1f} mL  |  {biomarkers['rv_ef_pct']:.1f}%",
        f"MYO Mass (ED):      {biomarkers['myo_mass_ed_g']:.1f} g  (CV: {biomarkers['myo_mass_cv_pct']:.1f}%)",
    ]
    if biomarkers.get("lv_edvi") is not None:
        lines.append(f"Indexed LV EDVi:    {biomarkers['lv_edvi']:.1f} mL/m2  (BSA {biomarkers['bsa_m2']:.2f} m2)")
    if np.isfinite(biomarkers.get("per_edv_per_cycle", float("nan"))):
        lines.append(f"PER / PFR:          {biomarkers['per_edv_per_cycle']:.2f} / {biomarkers['pfr_edv_per_cycle']:.2f} EDV/cyc")
    lines += [
        f"Max ED Wall Thick:  {aha['wall_thick_ed_max_mm']:.1f} mm  (mean {aha['wall_thick_ed_mean_mm']:.1f} mm)",
        f"Min Wall Thicken:   {aha['wall_thickening_min_pct']:.0f}%  (akinetic: {100*aha['akinetic_fraction']:.0f}%)",
    ]
    if diagnosis:
        lines += ["", f"Predicted Group: {diagnosis['predicted']} ({100*diagnosis['confidence']:.0f}%)"]
        if "true_group" in diagnosis:
            lines.append(f"Ground Truth:    {diagnosis['true_group']}")
    ax_t.text(0.02, 0.96, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9.2,
              bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f5", edgecolor="#cccccc"))
    ax_t.set_title("Automated Clinical Report", fontsize=10)

    fig.suptitle(f"4D Cardiac Cine-MRI Automated Clinical Report — {patient}", fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)
