# Clinical Biomarker & Automated Pathology Diagnosis Audit (100 ACDC Patients)

**Strict Leave-One-Patient-Out CV Accuracy:** **96.0%** (96/100), **Macro-F1:** **0.960**.

## Per-Class Biomarker Profile (Mean ± Std)

| group | n | LV EF (%) | LV EDVi (mL/m2) | MYO Mass (g) | Max ED Wall (mm) | Mean Thickening (%) | Akinetic Segs (%) | F1 (LOPO) |
|---|---|---|---|---|---|---|---|---|
| DCM | 20 | 18.4 ± 6.5 | 153.3 ± 30.8 | 170.2 ± 31.4 | 9.0 ± 1.2 | 19.7 ± 11.6 | 47.2 ± 22.4 | **0.923** |
| HCM | 20 | 67.4 ± 8.7 | 67.2 ± 17.2 | 177.0 ± 53.7 | 15.7 ± 2.4 | 76.6 ± 22.3 | 7.2 ± 7.2 | **1.000** |
| MINF | 20 | 31.0 ± 7.9 | 92.4 ± 25.0 | 123.0 ± 18.2 | 10.3 ± 1.6 | 32.2 ± 10.0 | 36.6 ± 12.7 | **0.927** |
| NOR | 20 | 60.3 ± 5.0 | 67.8 ± 12.7 | 102.4 ± 25.2 | 8.8 ± 1.2 | 75.5 ± 13.0 | 2.5 ± 5.0 | **0.976** |
| RV | 20 | 54.7 ± 5.9 | 60.2 ± 18.1 | 77.2 ± 24.8 | 8.3 ± 1.6 | 64.3 ± 20.0 | 7.2 ± 8.9 | **0.974** |

## Confusion Matrix (Rows = Ground Truth, Cols = Predicted)

| true \ pred | DCM | HCM | MINF | NOR | RV |
|---|---|---|---|---|---|
| **DCM** | 18 | 0 | 2 | 0 | 0 |
| **HCM** | 0 | 20 | 0 | 0 | 0 |
| **MINF** | 1 | 0 | 19 | 0 | 0 |
| **NOR** | 0 | 0 | 0 | 20 | 0 |
| **RV** | 0 | 0 | 0 | 1 | 19 |
