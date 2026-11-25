"""Clinical Biomarker, AHA 16-Segment Bull's-Eye & Automated Pathology Diagnosis Benchmark
across ALL available ACDC patients (strict Leave-One-Patient-Out cross-validation).

Runs fast on CPU (~5-10 seconds for 37-100 patients), validates the clinical biomarker engine,
generates AHA 16-segment Bull's-Eye diagrams for representative DCM, HCM, and MINF cases,
and reports strict Leave-One-Patient-Out diagnosis accuracy, macro-F1, and confusion matrix.

Usage:
    python scripts/run_clinical_cohort_audit.py
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from inr4d.clinical import (
    CardiacDiagnosisClassifier,
    biomarkers_to_vector,
    extract_clinical_biomarkers,
    leave_one_patient_out_cv,
    plot_aha_bullseye,
)
from inr4d.data import patients as P
from inr4d.data import sampling as S
from inr4d.data.acdc import load_acdc_patient


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/acdc")
    p.add_argument("--out", default="results/clinical/cohort_audit")
    return p.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    records = []
    feats = []
    groups = []

    for pdir in P.find_patients(a.data_root):
        pname = P.patient_name(pdir)
        info = S.read_info(pdir)
        labels = S.load_labels(pdir)
        grp = info.get("Group")
        if not labels or not grp:
            continue
        ed, es = int(info.get("ED", 1)) - 1, int(info.get("ES", 1)) - 1
        if ed not in labels or es not in labels:
            continue
        vol = load_acdc_patient(pdir)
        bm = extract_clinical_biomarkers(labels[ed], labels[es], vol.spacing, info=info)
        records.append({"patient": pname, "group": grp, "biomarkers": bm})
        feats.append(biomarkers_to_vector(bm))
        groups.append(str(grp))

    X = np.stack(feats, axis=0)
    cv = leave_one_patient_out_cv(X, groups, reg=1.5)

    # Save representative AHA 16-segment Bull's-Eye plots (one per disease group)
    seen_grp = set()
    for rec in records:
        g = rec["group"]
        if g not in seen_grp:
            seen_grp.add(g)
            plot_aha_bullseye(
                os.path.join(a.out, f"aha16_bullseye_{g}_{rec['patient']}.png"),
                rec["biomarkers"]["aha16"],
                title=f"AHA 16-Segment LV Mechanics — {rec['patient']} ({g})",
            )

    # Summary table per disease group
    classes = sorted(set(groups))
    L = [f"# Clinical Biomarker & Automated Pathology Diagnosis Audit ({len(records)} ACDC Patients)", "",
         f"**Strict Leave-One-Patient-Out CV Accuracy:** **{100 * cv['accuracy']:.1f}%** "
         f"({int(round(cv['accuracy'] * len(records)))}/{len(records)}), **Macro-F1:** **{cv['macro_f1']:.3f}**.", "",
         "## Per-Class Biomarker Profile (Mean ± Std)", "",
         "| group | n | LV EF (%) | LV EDVi (mL/m2) | MYO Mass (g) | Max ED Wall (mm) | Mean Thickening (%) | Akinetic Segs (%) | F1 (LOPO) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in classes:
        sub = [r["biomarkers"] for r in records if r["group"] == c]
        def ms(fn):
            v = [fn(b) for b in sub if fn(b) is not None and np.isfinite(fn(b))]
            return f"{np.mean(v):.1f} ± {np.std(v):.1f}" if v else "-"
        L.append(
            f"| {c} | {len(sub)} | {ms(lambda b: b['lv_ef_pct'])} | {ms(lambda b: b['lv_edvi'])} | "
            f"{ms(lambda b: b['myo_mass_ed_g'])} | {ms(lambda b: b['aha16']['wall_thick_ed_max_mm'])} | "
            f"{ms(lambda b: b['aha16']['wall_thickening_mean_pct'])} | "
            f"{ms(lambda b: 100 * b['aha16']['akinetic_fraction'])} | **{cv['per_class_f1'][c]:.3f}** |"
        )

    L += ["", "## Confusion Matrix (Rows = Ground Truth, Cols = Predicted)", "",
          "| true \\ pred | " + " | ".join(classes) + " |",
          "|---|" + "---|" * len(classes)]
    for c in classes:
        L.append(f"| **{c}** | " + " | ".join(str(cv["confusion_matrix"][c][c2]) for c2 in classes) + " |")

    md = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "CLINICAL_AUDIT.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(a.out, "clinical_audit.json"), "w", encoding="utf-8") as f:
        json.dump({"cv": cv, "patients": [{"patient": r["patient"], "group": r["group"],
                                           "lv_ef": r["biomarkers"]["lv_ef_pct"],
                                           "max_wall_mm": r["biomarkers"]["aha16"]["wall_thick_ed_max_mm"],
                                           "akinetic_frac": r["biomarkers"]["aha16"]["akinetic_fraction"]}
                                          for r in records]}, f, indent=2)
    print(md)
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
