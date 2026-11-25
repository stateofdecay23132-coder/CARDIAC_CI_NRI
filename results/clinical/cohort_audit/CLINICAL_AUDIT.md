# Clinical Biomarker & Automated Pathology Diagnosis Audit (37 ACDC Patients)

**Strict Leave-One-Patient-Out CV Accuracy:** **94.6%** (35/37), **Macro-F1:** **0.914**.

## Per-Class Biomarker Profile (Mean ± Std)

| group | n | LV EF (%) | LV EDVi (mL/m2) | MYO Mass (g) | Max ED Wall (mm) | Mean Thickening (%) | Akinetic Segs (%) | F1 (LOPO) |
|---|---|---|---|---|---|---|---|---|
| DCM | 6 | 19.6 ± 6.2 | 145.2 ± 46.1 | 141.1 ± 31.0 | 8.0 ± 0.6 | 22.4 ± 10.5 | 42.7 ± 17.8 | **0.833** |
| HCM | 20 | 67.4 ± 8.7 | 67.2 ± 17.2 | 177.0 ± 53.7 | 15.7 ± 2.4 | 76.6 ± 22.3 | 7.2 ± 7.2 | **1.000** |
| MINF | 11 | 31.2 ± 9.1 | 95.5 ± 28.8 | 122.4 ± 23.6 | 9.6 ± 1.1 | 34.3 ± 9.3 | 35.8 ± 10.7 | **0.909** |

## Confusion Matrix (Rows = Ground Truth, Cols = Predicted)

| true \ pred | DCM | HCM | MINF |
|---|---|---|---|
| **DCM** | 5 | 0 | 1 |
| **HCM** | 0 | 20 | 0 |
| **MINF** | 1 | 0 | 10 |
