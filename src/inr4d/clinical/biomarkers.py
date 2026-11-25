"""Clinical cardiac MRI biomarkers extracted from 3D/4D anatomical segmentations.

Computes metrics cardiologists actually use in clinical practice (SCMR / ACDC standards):
  1. BSA-indexed chamber volumetry (LV/RV EDV, ESV, SV, EF, EDVi, ESVi, LV/RV ratio).
  2. Myocardial mass (g, density 1.05 g/mL), remodelling ratio (Mass / EDV), and
     full-cycle myocardial mass conservation CV% (a physical self-consistency check).
  3. Full-cycle systolic & diastolic dynamics (impossible from 2-frame ED/ES labels alone):
     Peak Ejection Rate (PER), Peak Filling Rate (PFR), time-to-ES, and curve smoothness.
  4. Regional LV mechanics mapped onto the standard AHA 16-segment model (anatomically
     oriented via the LV->RV septal vector): end-diastolic & end-systolic wall thickness
     (mm), % systolic wall thickening, regional akinesia fraction, and wall asymmetry.
"""

from __future__ import annotations

import math

import numpy as np


MYO_DENSITY_G_PER_ML = 1.05

AHA16_NAMES = (
    # Basal (1-6)
    "Basal Ant", "Basal Ant-Sep", "Basal Inf-Sep", "Basal Inf", "Basal Inf-Lat", "Basal Ant-Lat",
    # Mid-cavity (7-12)
    "Mid Ant", "Mid Ant-Sep", "Mid Inf-Sep", "Mid Inf", "Mid Inf-Lat", "Mid Ant-Lat",
    # Apical (13-16)
    "Apical Ant", "Apical Sep", "Apical Inf", "Apical Lat",
)


def compute_bsa(height_cm: float | None, weight_kg: float | None) -> float | None:
    """Body Surface Area (m^2) via Mosteller formula: sqrt(H_cm * W_kg / 3600)."""
    if not height_cm or not weight_kg or height_cm <= 0 or weight_kg <= 0:
        return None
    return float(math.sqrt(float(height_cm) * float(weight_kg) / 3600.0))


def compute_cycle_volumes(
    labels_4d: np.ndarray,
    spacing: tuple[float, float, float],
    info: dict | None = None,
    ed_idx: int | None = None,
    es_idx: int | None = None,
) -> dict:
    """Compute full-cycle chamber volumes, myocardial mass conservation, and PER/PFR dynamics.

    Parameters
    ----------
    labels_4d : int array [H, W, D, T] with ACDC codes (0=BG, 1=RV, 2=MYO, 3=LV)
    spacing   : voxel size (sx, sy, sz) in mm
    info      : optional Info.cfg dict (Height, Weight) for BSA indexing
    ed_idx, es_idx : optional fixed ED/ES frame indices; if None, auto-detected from LV volume curve
    """
    lab = np.asarray(labels_4d)
    if lab.ndim != 4:
        raise ValueError(f"expected 4D labels [H, W, D, T], got {lab.shape}")
    sx, sy, sz = (float(s) for s in spacing)
    vox_ml = (sx * sy * sz) / 1000.0
    T = lab.shape[3]

    lv_ml = np.array([(lab[..., t] == 3).sum() * vox_ml for t in range(T)], dtype=np.float64)
    rv_ml = np.array([(lab[..., t] == 1).sum() * vox_ml for t in range(T)], dtype=np.float64)
    myo_ml = np.array([(lab[..., t] == 2).sum() * vox_ml for t in range(T)], dtype=np.float64)
    myo_g = myo_ml * MYO_DENSITY_G_PER_ML

    ed = int(np.argmax(lv_ml)) if ed_idx is None else int(ed_idx)
    es = int(np.argmin(lv_ml)) if es_idx is None else int(es_idx)

    lv_edv, lv_esv = float(lv_ml[ed]), float(lv_ml[es])
    rv_edv, rv_esv = float(rv_ml[ed]), float(rv_ml[es])
    lv_sv = lv_edv - lv_esv
    rv_sv = rv_edv - rv_esv
    lv_ef = 100.0 * lv_sv / max(lv_edv, 1e-6)
    rv_ef = 100.0 * rv_sv / max(rv_edv, 1e-6)

    myo_mass_ed = float(myo_g[ed])
    myo_mass_mean = float(myo_g.mean())
    myo_mass_cv_pct = 100.0 * float(myo_g.std()) / max(myo_mass_mean, 1e-6)

    # Full-cycle dynamics (cyclic central difference dV/dt in units of EDV / cardiac cycle)
    if T >= 4 and lv_edv > 1e-6:
        dt = 1.0 / float(T)
        dv_dt = (np.roll(lv_ml, -1) - np.roll(lv_ml, 1)) / (2.0 * dt)
        # Normalised by EDV -> units: EDV / cycle (standardised across heart sizes)
        norm_rate = dv_dt / lv_edv
        per = float(np.max(-norm_rate))                        # peak ejection rate (> 0)
        pfr = float(np.max(norm_rate))                         # peak filling rate (> 0)
        t_per = float(np.argmax(-norm_rate)) / float(T)
        t_pfr = float(np.argmax(norm_rate)) / float(T)
        # Second-difference roughness of normalised LV volume curve (lower = less flicker)
        d2 = (np.roll(lv_ml, -1) - 2.0 * lv_ml + np.roll(lv_ml, 1)) / lv_edv
        curve_roughness = float(np.sqrt(np.mean(d2 * d2)))
    else:
        per = pfr = t_per = t_pfr = curve_roughness = float("nan")

    # Time-to-ES as fraction of cycle (wrapped cyclically from ED)
    time_to_es_frac = float((es - ed) % T) / float(T) if T > 1 else 0.0

    info = info or {}
    bsa = compute_bsa(info.get("Height"), info.get("Weight"))

    return {
        "ed_frame": ed,
        "es_frame": es,
        "num_frames": T,
        "curves": {
            "lv_ml": lv_ml.tolist(),
            "rv_ml": rv_ml.tolist(),
            "myo_ml": myo_ml.tolist(),
            "myo_g": myo_g.tolist(),
        },
        "lv_edv_ml": lv_edv,
        "lv_esv_ml": lv_esv,
        "lv_sv_ml": lv_sv,
        "lv_ef_pct": lv_ef,
        "rv_edv_ml": rv_edv,
        "rv_esv_ml": rv_esv,
        "rv_sv_ml": rv_sv,
        "rv_ef_pct": rv_ef,
        "lv_rv_edv_ratio": lv_edv / max(rv_edv, 1e-6),
        "myo_mass_ed_g": myo_mass_ed,
        "myo_mass_mean_g": myo_mass_mean,
        "myo_mass_cv_pct": myo_mass_cv_pct,
        "myo_to_edv_ratio": myo_mass_ed / max(lv_edv, 1e-6),
        "bsa_m2": bsa,
        "lv_edvi": (lv_edv / bsa) if bsa else None,
        "lv_esvi": (lv_esv / bsa) if bsa else None,
        "rv_edvi": (rv_edv / bsa) if bsa else None,
        "rv_esvi": (rv_esv / bsa) if bsa else None,
        "myo_mass_index": (myo_mass_ed / bsa) if bsa else None,
        "per_edv_per_cycle": per,
        "pfr_edv_per_cycle": pfr,
        "pfr_per_ratio": (pfr / max(per, 1e-6)) if np.isfinite(per) and np.isfinite(pfr) else float("nan"),
        "time_to_es_frac": time_to_es_frac,
        "time_to_per_frac": t_per,
        "time_to_pfr_frac": t_pfr,
        "lv_curve_roughness": curve_roughness,
    }


def _slice_wall_thickness_profile(
    lv_2d: np.ndarray,
    myo_2d: np.ndarray,
    rv_2d: np.ndarray | None,
    sx: float,
    sy: float,
    n_rays: int = 72,
    septum_angle_ref: float | None = None,
) -> tuple[np.ndarray, float | None]:
    """Cast radial rays from the LV cavity centroid through the myocardium on one 2D slice.

    Returns
    -------
    thickness_mm : [n_rays] array of wall thickness in mm (NaN where ray misses myocardium),
                   with angle 0 aligned to the Anterior direction (90 deg CCW from septum midpoint
                   so that septum sits in [60 deg, 180 deg] = Anteroseptal + Inferoseptal).
    septum_angle : estimated angle (rad) of the LV -> RV vector in image coordinates.
    """
    if lv_2d.sum() < 5 or myo_2d.sum() < 10:
        return np.full(n_rays, np.nan, dtype=np.float64), septum_angle_ref

    H, W = lv_2d.shape
    rr, cc = np.nonzero(lv_2d)
    rc, cc_m = float(rr.mean()), float(cc.mean())

    sep_ang = septum_angle_ref
    if rv_2d is not None and rv_2d.sum() >= 5:
        rr_rv, cc_rv = np.nonzero(rv_2d)
        sep_ang = float(math.atan2(float(rr_rv.mean()) - rc, float(cc_rv.mean()) - cc_m))
    if sep_ang is None:
        sep_ang = math.pi  # default left-side septum if RV not present on this slice

    # Place septum midpoint at sector angle = 120 deg (between Ant-Sep [60..120] and Inf-Sep [120..180])
    # So ray_angle(theta) = sep_ang + (theta - 2*pi/3)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    max_r = float(math.hypot(H, W))
    steps = np.arange(0.0, max_r, 0.5, dtype=np.float64)
    thick = np.full(n_rays, np.nan, dtype=np.float64)

    for i, th in enumerate(thetas):
        ang = sep_ang + (th - 2.0 * math.pi / 3.0)
        dr, dc = math.sin(ang), math.cos(ang)
        rs = np.round(rc + steps * dr).astype(int)
        cs = np.round(cc_m + steps * dc).astype(int)
        valid = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
        if not valid.any():
            continue
        rs, cs = rs[valid], cs[valid]
        in_myo = myo_2d[rs, cs]
        idx = np.nonzero(in_myo)[0]
        if idx.size == 0:
            continue
        # Contiguous myocardium span along the ray (first to last myocardial sample)
        r0, c0 = rs[idx[0]], cs[idx[0]]
        r1, c1 = rs[idx[-1]], cs[idx[-1]]
        dist_mm = math.hypot((r1 - r0) * sx, (c1 - c0) * sy)
        # Add half-pixel thickness for single-voxel walls
        step_mm = math.hypot(dr * sx, dc * sy)
        thick[i] = max(dist_mm + 0.5 * step_mm, step_mm)

    return thick, sep_ang


def _orient_base_to_apex(myo_3d: np.ndarray, lv_3d: np.ndarray) -> np.ndarray:
    """Return slice indices ordered from BASE (larger cavity) to APEX (smaller cavity)."""
    areas = np.array([(lv_3d[:, :, z].sum() + 0.5 * myo_3d[:, :, z].sum()) for z in range(lv_3d.shape[2])], float)
    valid = np.where(lv_3d.sum(axis=(0, 1)) >= 5)[0]
    if valid.size < 2:
        return valid
    # Compare average area of first half vs second half of valid slices
    mid = valid.size // 2
    if areas[valid[:mid]].mean() < areas[valid[mid:]].mean():
        return valid[::-1]
    return valid


def compute_aha16_mechanics(
    lab_ed: np.ndarray,
    lab_es: np.ndarray,
    spacing: tuple[float, float, float],
    n_rays: int = 72,
) -> dict:
    """Compute AHA 16-segment wall thickness (ED & ES, mm) and % systolic wall thickening.

    lab_ed, lab_es: [H, W, D] integer label volumes (1=RV, 2=MYO, 3=LV).
    """
    sx, sy = float(spacing[0]), float(spacing[1])
    lv_ed, myo_ed, rv_ed = (lab_ed == 3), (lab_ed == 2), (lab_ed == 1)
    lv_es, myo_es, rv_es = (lab_es == 3), (lab_es == 2), (lab_es == 1)

    ordered_z = _orient_base_to_apex(myo_ed, lv_ed)
    if ordered_z.size == 0:
        nan16 = [float("nan")] * 16
        return {
            "segment_names": list(AHA16_NAMES),
            "thickness_ed_mm": nan16,
            "thickness_es_mm": nan16,
            "thickening_pct": nan16,
            "wall_thick_ed_max_mm": float("nan"),
            "wall_thick_ed_mean_mm": float("nan"),
            "wall_thick_ed_std_mm": float("nan"),
            "wall_thick_es_max_mm": float("nan"),
            "wall_thickening_min_pct": float("nan"),
            "wall_thickening_mean_pct": float("nan"),
            "wall_thickening_std_pct": float("nan"),
            "akinetic_fraction": float("nan"),
        }

    # Estimate global septal angle from mid-ventricular ED slices for stable orientation
    sep_angles = []
    for z in ordered_z:
        if lv_ed[:, :, z].sum() >= 5 and rv_ed[:, :, z].sum() >= 5:
            rr_l, cc_l = np.nonzero(lv_ed[:, :, z])
            rr_r, cc_r = np.nonzero(rv_ed[:, :, z])
            sep_angles.append(math.atan2(float(rr_r.mean() - rr_l.mean()), float(cc_r.mean() - cc_l.mean())))
    global_sep = float(np.arctan2(np.mean(np.sin(sep_angles)), np.mean(np.cos(sep_angles)))) if sep_angles else math.pi

    # Split ordered_z into Basal, Mid, Apical thirds
    splits = np.array_split(ordered_z, 3)
    thirds_sectors = [(splits[0], 6), (splits[1], 6), (splits[2], 4)]

    ed_segs, es_segs = [], []
    for z_list, n_sec in thirds_sectors:
        profs_ed, profs_es = [], []
        for z in z_list:
            p_ed, _ = _slice_wall_thickness_profile(lv_ed[:, :, z], myo_ed[:, :, z], None, sx, sy, n_rays, global_sep)
            p_es, _ = _slice_wall_thickness_profile(lv_es[:, :, z], myo_es[:, :, z], None, sx, sy, n_rays, global_sep)
            profs_ed.append(p_ed)
            profs_es.append(p_es)
        if not profs_ed:
            ed_segs.extend([float("nan")] * n_sec)
            es_segs.extend([float("nan")] * n_sec)
            continue
        arr_ed = np.stack(profs_ed, axis=0)                    # [nz, n_rays]
        arr_es = np.stack(profs_es, axis=0)
        # Sector bin edges on [0, 2*pi)
        # For 6 sectors: Ant [-30..30], Ant-Sep [30..90] -> shifted so Ant centred at 0
        # For 4 sectors: Ant [-45..45], Sep [45..135], Inf [135..225], Lat [225..315]
        step = n_rays // n_sec
        shift = step // 2
        arr_ed_s = np.roll(arr_ed, shift, axis=1)
        arr_es_s = np.roll(arr_es, shift, axis=1)
        for s_i in range(n_sec):
            lo, hi = s_i * step, (s_i + 1) * step if s_i < n_sec - 1 else n_rays
            v_ed = arr_ed_s[:, lo:hi]
            v_es = arr_es_s[:, lo:hi]
            ed_segs.append(float(np.nanmedian(v_ed)) if np.isfinite(v_ed).any() else float("nan"))
            es_segs.append(float(np.nanmedian(v_es)) if np.isfinite(v_es).any() else float("nan"))

    ed_arr = np.array(ed_segs, dtype=np.float64)
    es_arr = np.array(es_segs, dtype=np.float64)
    # Fill rare missing apical segments with valid median so downstream classifiers never get NaNs
    if np.isfinite(ed_arr).any():
        ed_fill = np.where(np.isfinite(ed_arr), ed_arr, float(np.nanmedian(ed_arr)))
    else:
        ed_fill = np.full(16, 8.0)
    if np.isfinite(es_arr).any():
        es_fill = np.where(np.isfinite(es_arr), es_arr, float(np.nanmedian(es_arr)))
    else:
        es_fill = ed_fill.copy()

    thickening = 100.0 * (es_fill - ed_fill) / np.maximum(ed_fill, 1.0)
    return {
        "segment_names": list(AHA16_NAMES),
        "thickness_ed_mm": ed_fill.tolist(),
        "thickness_es_mm": es_fill.tolist(),
        "thickening_pct": thickening.tolist(),
        "wall_thick_ed_max_mm": float(np.max(ed_fill)),
        "wall_thick_ed_mean_mm": float(np.mean(ed_fill)),
        "wall_thick_ed_std_mm": float(np.std(ed_fill)),
        "wall_thick_es_max_mm": float(np.max(es_fill)),
        "wall_thickening_min_pct": float(np.min(thickening)),
        "wall_thickening_mean_pct": float(np.mean(thickening)),
        "wall_thickening_std_pct": float(np.std(thickening)),
        "akinetic_fraction": float(np.mean(thickening < 15.0)),
    }


def extract_clinical_biomarkers(
    labels_ed: np.ndarray,
    labels_es: np.ndarray,
    spacing: tuple[float, float, float],
    info: dict | None = None,
    labels_4d: np.ndarray | None = None,
) -> dict:
    """Unified clinical feature extractor: works from either full 4D labels or ED+ES 3D labels."""
    if labels_4d is not None:
        vols = compute_cycle_volumes(labels_4d, spacing, info=info)
        lab_ed = labels_4d[..., vols["ed_frame"]]
        lab_es = labels_4d[..., vols["es_frame"]]
    else:
        stack2 = np.stack([labels_ed, labels_es], axis=-1)
        vols = compute_cycle_volumes(stack2, spacing, info=info, ed_idx=0, es_idx=1)
        lab_ed, lab_es = labels_ed, labels_es

    aha = compute_aha16_mechanics(lab_ed, lab_es, spacing)
    return {**vols, "aha16": aha}
