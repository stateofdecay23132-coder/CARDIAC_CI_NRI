"""Multi-Centre, Multi-Vendor Cardiac MRI Loader for M&Ms (2020) and M&Ms-2 (2021).

Automatically discovers cases under any Kaggle/official directory layout for both:
  * M&Ms (2020):   `<CODE>_sa.nii.gz` (4D cine) + `<CODE>_sa_gt.nii.gz` (4D GT with ED/ES frames)
                   + CSV metadata (`External code`, `VendorName`/`Vendor`, `Centre`, `Pathology`, `ED`, `ES`)
  * M&Ms-2 (2021): `<ID>_SA_CINE.nii.gz` (4D cine) + `<ID>_SA_ED_gt.nii.gz` + `<ID>_SA_ES_gt.nii.gz`
                   + CSV metadata (`SUBJECT_CODE`, `VENDOR`, `DISEASE`, `ED`, `ES`)

Automatically remaps M&Ms labels (1=LV, 2=MYO, 3=RV) -> ACDC convention (1=RV, 2=MYO, 3=LV)
so all downstream `inr4d` models, metrics, and clinical biomarker tools work identically.
"""

from __future__ import annotations

import csv
import glob
import os
from dataclasses import dataclass

import nibabel as nib
import numpy as np

from inr4d.data.acdc import Volume4D


@dataclass
class MnMsCase:
    case_id: str
    dataset: str                  # "mnms1" | "mnms2"
    vendor: str                   # e.g., "Siemens", "Philips", "GE", "Canon", "Unknown"
    centre: str
    pathology: str
    image_path: str               # 4D short-axis cine NIfTI
    gt_path: str | None           # 4D GT NIfTI (mnms1)
    ed_gt_path: str | None        # 3D ED GT NIfTI (mnms2)
    es_gt_path: str | None        # 3D ES GT NIfTI (mnms2)
    ed_frame: int | None          # 0-based ED frame index if known from CSV
    es_frame: int | None          # 0-based ES frame index if known from CSV


def remap_mnms_to_acdc(lab: np.ndarray) -> np.ndarray:
    """Remap M&Ms / M&Ms-2 label codes (1=LV, 2=MYO, 3=RV) -> ACDC codes (1=RV, 2=MYO, 3=LV)."""
    arr = np.asarray(lab, dtype=np.int16)
    out = arr.copy()
    out[arr == 1] = 3
    out[arr == 3] = 1
    return out


def _read_metadata_csvs(root: str) -> dict[str, dict]:
    """Parse any M&Ms / M&Ms-2 metadata CSV under `root` -> {case_id: metadata_dict}."""
    meta: dict[str, dict] = {}
    csv_files = glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
    for path in sorted(csv_files):
        try:
            with open(path, encoding="utf-8-sig", newline="") as f:
                # Sniff delimiter (some M&Ms CSVs use ';' or ',')
                sample = f.read(2048)
                f.seek(0)
                delim = ";" if sample.count(";") > sample.count(",") else ","
                reader = csv.DictReader(f, delimiter=delim)
                if not reader.fieldnames:
                    continue
                for row in reader:
                    norm_row = {str(k).strip().lower(): (str(v).strip() if v is not None else "")
                                for k, v in row.items() if k is not None}
                    cid = (
                        norm_row.get("external code")
                        or norm_row.get("subject_code")
                        or norm_row.get("code")
                        or norm_row.get("patient")
                        or norm_row.get("id")
                    )
                    if not cid:
                        continue
                    # Normalise numeric IDs (e.g. "1" -> both "1" and "001")
                    vendor = (
                        norm_row.get("vendorname")
                        or norm_row.get("vendor")
                        or norm_row.get("scanner")
                        or "Unknown"
                    )
                    centre = norm_row.get("centre") or norm_row.get("center") or "-"
                    pathol = (
                        norm_row.get("pathology")
                        or norm_row.get("disease")
                        or norm_row.get("group")
                        or "-"
                    )
                    def _to_int(val):
                        try:
                            return int(float(val))
                        except Exception:
                            return None
                    entry = {
                        "vendor": vendor,
                        "centre": centre,
                        "pathology": pathol,
                        "ed": _to_int(norm_row.get("ed")),
                        "es": _to_int(norm_row.get("es")),
                    }
                    meta[cid] = entry
                    if cid.isdigit():
                        meta[cid.zfill(3)] = entry
        except Exception:
            continue
    return meta


def find_mnms_cases(root: str, require_gt: bool = True) -> list[MnMsCase]:
    """Discover M&Ms (2020) and M&Ms-2 (2021) 4D short-axis cases under `root`."""
    meta = _read_metadata_csvs(root)
    cases: dict[str, MnMsCase] = {}

    # 1. M&Ms (2020): *_sa.nii.gz or *_sa.nii (excluding *_sa_gt.*)
    sa_files = sorted(
        glob.glob(os.path.join(root, "**", "*_sa.nii.gz"), recursive=True)
        + glob.glob(os.path.join(root, "**", "*_sa.nii"), recursive=True)
    )
    for f in sa_files:
        base = os.path.basename(f)
        if "_sa_gt." in base.lower():
            continue
        cid = base.replace("_sa.nii.gz", "").replace("_sa.nii", "")
        folder = os.path.dirname(f)
        gt = None
        for cand in (f"{cid}_sa_gt.nii.gz", f"{cid}_sa_gt.nii"):
            p = os.path.join(folder, cand)
            if os.path.exists(p):
                gt = p
                break
        if require_gt and gt is None:
            continue
        m = meta.get(cid, {})
        cases[cid] = MnMsCase(
            case_id=cid,
            dataset="mnms1",
            vendor=m.get("vendor", "Unknown"),
            centre=m.get("centre", "-"),
            pathology=m.get("pathology", "-"),
            image_path=f,
            gt_path=gt,
            ed_gt_path=None,
            es_gt_path=None,
            ed_frame=m.get("ed"),
            es_frame=m.get("es"),
        )

    # 2. M&Ms-2 (2021): *_SA_CINE.nii.gz or *_SA_CINE.nii
    cine_files = sorted(
        glob.glob(os.path.join(root, "**", "*_SA_CINE.nii.gz"), recursive=True)
        + glob.glob(os.path.join(root, "**", "*_SA_CINE.nii"), recursive=True)
    )
    for f in cine_files:
        base = os.path.basename(f)
        cid = base.replace("_SA_CINE.nii.gz", "").replace("_SA_CINE.nii", "")
        if cid in cases:
            continue
        folder = os.path.dirname(f)
        ed_gt = next((os.path.join(folder, c) for c in (f"{cid}_SA_ED_gt.nii.gz", f"{cid}_SA_ED_gt.nii")
                      if os.path.exists(os.path.join(folder, c))), None)
        es_gt = next((os.path.join(folder, c) for c in (f"{cid}_SA_ES_gt.nii.gz", f"{cid}_SA_ES_gt.nii")
                      if os.path.exists(os.path.join(folder, c))), None)
        if require_gt and (ed_gt is None or es_gt is None):
            continue
        m = meta.get(cid, meta.get(cid.lstrip("0") or "0", {}))
        cases[cid] = MnMsCase(
            case_id=cid,
            dataset="mnms2",
            vendor=m.get("vendor", "Unknown"),
            centre=m.get("centre", "-"),
            pathology=m.get("pathology", "-"),
            image_path=f,
            gt_path=None,
            ed_gt_path=ed_gt,
            es_gt_path=es_gt,
            ed_frame=m.get("ed"),
            es_frame=m.get("es"),
        )

    return [cases[k] for k in sorted(cases)]


def load_mnms_case(case: MnMsCase, remap_to_acdc: bool = True) -> tuple[Volume4D, np.ndarray, np.ndarray, int, int]:
    """Load a M&Ms / M&Ms-2 case into ACDC-compatible `(Volume4D, gt_ed, gt_es, ed_idx, es_idx)`."""
    img = nib.load(case.image_path)
    data = img.get_fdata(dtype=np.float32)
    if data.ndim != 4:
        raise ValueError(f"{case.case_id}: expected 4D cine NIfTI, got shape {data.shape}")
    # Sanitise rare NaN/Inf voxels in multi-center clinical scans
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    vol = Volume4D(data=data, spacing=spacing, affine=img.affine)
    T = data.shape[3]

    if case.dataset == "mnms1" and case.gt_path:
        gt4 = np.asarray(nib.load(case.gt_path).dataobj).astype(np.int16)
        if remap_to_acdc:
            gt4 = remap_mnms_to_acdc(gt4)
        # Detect the exact two annotated frames directly from gt4 (immune to 0/1-based CSV quirks!)
        nonzero_t = [t for t in range(gt4.shape[3]) if (gt4[..., t] > 0).any()]
        if len(nonzero_t) < 2:
            raise ValueError(f"{case.case_id}: expected >=2 annotated frames in {case.gt_path}, found {nonzero_t}")
        # Larger LV cavity (code 3 after remap) = ED, smaller = ES
        lv_counts = [(int((gt4[..., t] == 3).sum()), t) for t in nonzero_t]
        lv_counts.sort(reverse=True)
        ed_idx = lv_counts[0][1]
        es_idx = lv_counts[-1][1]
        return vol, gt4[..., ed_idx], gt4[..., es_idx], ed_idx, es_idx

    if case.dataset == "mnms2" and case.ed_gt_path and case.es_gt_path:
        gt_ed = np.asarray(nib.load(case.ed_gt_path).dataobj).astype(np.int16)
        gt_es = np.asarray(nib.load(case.es_gt_path).dataobj).astype(np.int16)
        if remap_to_acdc:
            gt_ed = remap_mnms_to_acdc(gt_ed)
            gt_es = remap_mnms_to_acdc(gt_es)
        # Match 3D ED/ES image frames to 4D CINE if ED/ES frame indices are missing or out-of-range
        ed_idx = case.ed_frame if (case.ed_frame is not None and 0 <= case.ed_frame < T) else 0
        es_idx = case.es_frame if (case.es_frame is not None and 0 <= case.es_frame < T) else (T // 3)
        # If companion 3D ED/ES NIfTIs exist, find exact frame match by minimum L1 difference!
        for tag, target_var in (("ED", "ed"), ("ES", "es")):
            p3d = case.ed_gt_path.replace("_gt.", ".") if tag == "ED" else case.es_gt_path.replace("_gt.", ".")
            if os.path.exists(p3d):
                v3 = nib.load(p3d).get_fdata(dtype=np.float32)
                if v3.shape == data.shape[:3]:
                    errs = [float(np.mean(np.abs(data[..., t] - v3))) for t in range(T)]
                    best_t = int(np.argmin(errs))
                    if target_var == "ed":
                        ed_idx = best_t
                    else:
                        es_idx = best_t
        return vol, gt_ed, gt_es, ed_idx, es_idx

    raise ValueError(f"{case.case_id}: missing ground-truth files")


def select_stratified_cases(cases: list[MnMsCase], per_vendor: int = 5, seed: int = 0) -> list[MnMsCase]:
    """Select up to `per_vendor` cases per scanner vendor (Siemens, Philips, GE, Canon, ...)."""
    rng = np.random.default_rng(seed)
    by_vendor: dict[str, list[MnMsCase]] = {}
    for c in cases:
        v = c.vendor or "Unknown"
        # Normalise vendor names
        vl = v.lower()
        if "siemens" in vl or vl == "a":
            key = "Siemens"
        elif "philips" in vl or vl == "b":
            key = "Philips"
        elif "ge" in vl or "general electric" in vl or vl == "c":
            key = "GE"
        elif "canon" in vl or "toshiba" in vl or vl == "d":
            key = "Canon"
        else:
            key = v
        by_vendor.setdefault(key, []).append(c)

    selected = []
    for v in sorted(by_vendor):
        pool = by_vendor[v]
        idx = rng.choice(len(pool), size=min(per_vendor, len(pool)), replace=False)
        for i in sorted(idx):
            selected.append(pool[int(i)])
    return selected
