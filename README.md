# cardiac-inr4d — Accelerated 4D Cardiac Cine-MRI: Matrix Theory, Meta-INR & Zero-Label Clinical Biomarkers

An end-to-end 4D cardiac cine-MRI reconstruction, continuous neural representation, and zero-label clinical analysis framework validated on the **100-patient ACDC MICCAI 2017** benchmark (all 5 pathology groups: `NOR`, `MINF`, `DCM`, `HCM`, `RV`).

Originally started as a Beihang University Group 4 course project (`v1.0`: per-patient SIREN on ACDC), the repository has evolved (`v2.0`) into a modular research pipeline combining:

1. **Numerical Linear Algebra & Matrix Theory (Golub & Van Loan):** Casorati SVD, exact Marchenko–Pastur / Gavish–Donoho optimal singular value shrinkage (zero-hyperparameter Rician denoising & **4× k-t undersampled MRI POCS reconstruction**), MP-PCA, Otazo `L + S` (RPCA), 4D HOSVD/Tucker, and image-space `k-t PCA` / SVT matrix completion.
2. **Upgraded 4D Implicit Neural Representations (INRs):** bandwidth-matched periodic SIREN (`periodic_matched`, `z_scale=0.5`), Golub–Pereyra **Variable Projection (VarPro)**, interior $\partial_t^2 / \partial_z^2$ smoothness regularisation, motion-weighted importance sampling, `LowRankSIREN` (continuous SVD + monotone PCHIP spline basis), `WIRE` (real Gabor wavelets), `K-Planes` (4D 6-plane tensor factorisation), `DiffeomorphicMotionField` ($\det J > 0$), and **Reptile Meta-Learning** across ACDC cohorts.
3. **Zero-Label Clinical 4D Pipeline:** cross-patient 2D `CardiacUNet2D` (1.5 mm canonical resampling, **zero manual labels at test time**) fused into an isotropic 4D `MultiHeadCardiacField` with a **physical myocardial mass conservation constraint** ($\mathrm{Var}_t(\mathbb{E}_x[p^{\mathrm{MYO}}(x,t)]) \to 0$), producing full-cycle volumetry (`EDVi, ESVi, EF, PER, PFR`), **AHA 16-segment Bull's-Eye** wall-thickness & systolic-thickening maps, automated **5-class pathology diagnosis**, and an offline WebGL beating 4D heart viewer.

---

## Headline Results (Real ACDC Benchmarks)

### 1. End-to-End 4× Accelerated & Zero-Label Clinical Pipeline (15 Strictly Held-Out Patients — 3 per Disease)

Zero manual labels at inference (`auto-crop`, `auto-segmentation`, `auto-ED/ES`, `auto-diagnosis`), evaluated on 15 unseen patients across all 5 ACDC classes (`models/unet/cardiac_unet2d.pt` trained on the other 85 patients):

| Pipeline (**0 manual labels at test time**) | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ | 5-Class Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_unet2d` (1× full scan) | 0.963 | 0.879 | 0.930 | 3.06 | 5.31% | 0.0420 | 13/15 (87%) |
| `full_4d_fusion` (+4D Meta-INR Fusion) | 0.963 | 0.877 | 0.927 | **3.06** | **4.82% (−9%)** | **0.0320 (−24%)** | 12/15 (80%) |
| `kt4x_zerofilled_unet2d` (naive 4× scan) | 0.919 | 0.777 | 0.787 | 4.34 | 8.90% | 0.0906 | 13/15 (87%) |
| `kt4x_gd_pocs_unet2d` (+Gavish–Donoho POCS) | **0.959** | **0.869** | **0.923** | **3.60** | 4.75% | 0.0473 | **13/15 (87%)** |
| **`kt4x_gd_pocs_4d_fusion` (FULL 4× SYSTEM)** | **0.959** | **0.868** | **0.921** | 3.92 | **4.41% (best)** | **0.0397 (smoother than 1×)** | **13/15 (87%, matches 1×)** |

Details & 15 1-page cardiology dashboards: [`results/clinical/e2e_4x_100patients/CLINICAL_E2E.md`](results/clinical/e2e_4x_100patients/CLINICAL_E2E.md).

<p align="center">
  <img src="results/clinical/e2e_4x_100patients/clinical_dashboard_4x_patient051.png" width="92%" alt="4x Accelerated Zero-Label Clinical Dashboard (patient051 MINF)"/>
</p>

### 2. External Zero-Shot Cross-Vendor Validation (M&Ms 2020 + M&Ms-2 2021, 32 External Patients, 4 MRI Vendors)

Evaluated **strictly zero-shot** (model trained **only on ACDC Siemens Dijon** — zero fine-tuning, zero manual labels) across **32 unseen patients** from **Canon, GE, Philips, and external Siemens** scanners at `1×` and `4×` k-t acceleration:

| Pipeline (**strictly zero-shot, n = 32 external**) | LV Dice ED | MYO Dice ED | RV Dice ED | MYO Mass CV (%) ↓ | LV Roughness ↓ |
|---|---:|---:|---:|---:|---:|
| `full_unet2d` (1× full scan) | 0.929 | 0.802 | 0.875 | 5.64% | 0.0444 |
| `full_4d_fusion` (1× + 4D Meta-INR Fusion) | **0.929** | **0.802** | **0.876** | **5.25%** ($p=4.9\times 10^{-5}$) | **0.0347** ($p=6.5\times 10^{-9}$) |
| `kt4x_zerofilled_unet2d` (naive 4× scan) | 0.907 | 0.747 | 0.796 | 7.99% | 0.0681 |
| **`kt4x_gd_pocs_4d_fusion` (FULL 4× SYSTEM)** | **0.915** | **0.780** ($p=2.8\times 10^{-5}$) | **0.862** ($p=5.4\times 10^{-5}$) | **5.77%** ($p=7.7\times 10^{-4}$) | **0.0374** ($p=9.6\times 10^{-8}$) |

- **Unseen vendors excel at 4×:** on **Canon** (M&Ms-1), the 4× system beats even 1× full-scan U-Net (`RV 0.873 vs 0.849`, `|EF err| 3.52 vs 3.74 pp`, `MYO CV 3.17%`); on **Philips** (M&Ms-2), it hits **`LV 0.950`** (`MYO 0.840`, `RV 0.898`, `MYO CV 3.17%`).
- **Label-free Physics Quality Control (QC) flag:** external scans passing `MYO Mass CV <= 10%` (29/32) have mean `|EF err| = 5.37 pp` (median `5.05 pp`), while the 3/32 scans flagged by `MYO Mass CV > 10%` have mean `|EF err| = 21.41 pp` — catching severe domain-shift failures automatically without clinician labels.
- Per-vendor tables & dashboards: [`results/clinical/cross_vendor_mnms1/CROSS_VENDOR_MNMS.md`](results/clinical/cross_vendor_mnms1/CROSS_VENDOR_MNMS.md) · [`results/clinical/cross_vendor_mnms2/CROSS_VENDOR_MNMS.md`](results/clinical/cross_vendor_mnms2/CROSS_VENDOR_MNMS.md).

<p align="center">
  <img src="results/clinical/cross_vendor_mnms1/dashboard_4x_Canon_C0L7V1.png" width="92%" alt="Zero-shot 4x accelerated Canon HCM clinical dashboard"/>
</p>

### 3. Automated 5-Class Pathology Diagnosis (All 100 ACDC Patients, Strict LOPO CV)

Using interpretable biomarkers extracted from anatomical segmentations (BSA-indexed volumes, myocardial mass, AHA 16-segment wall thickness & systolic thickening, akinetic segment fraction):
- **Overall Leave-One-Patient-Out Accuracy:** **96.0% (96/100)**, **Macro-F1: 0.960** (`HCM` 20/20 F1 `1.000`, `NOR` 20/20 F1 `0.976`, `RV` 19/20 F1 `0.974`, `MINF` 19/20 F1 `0.927`, `DCM` 18/20 F1 `0.923`).
- Full cohort audit & AHA 16-segment Bull's-Eye maps for all 5 groups: [`results/clinical/cohort_audit_100/CLINICAL_AUDIT.md`](results/clinical/cohort_audit_100/CLINICAL_AUDIT.md).

### 4. Retrospective k-t Undersampled MRI (`R = 4×`), Noise Rejection & 20k-Step Neural Fields (`patient051`)

- **4× k-t k-space reconstruction:** `Gavish–Donoho POCS` achieves **`31.68 dB`** heart PSNR (**`+5.26 dB`** vs zero-filled `26.42 dB`, **`+1.70 dB`** vs linear k-t `29.98 dB`, SSIM `0.947`, 26 s); residual `kspace_kplanes_inr` reaches **`30.45 dB`** (`+4.03 dB`), beating both linear k-t and `Otazo L+S` (`30.04 dB`). ([`kspace_benchmark.md`](results/patient051/kspace_benchmark_gpu/kspace_benchmark.md))
- **Controlled Rician denoising:** `Gavish–Donoho Optimal Shrinkage` gains **`+2.42 dB`** at $\sigma=0.04$ (`27.96 → 30.38 dB`, SSIM `0.916`) and **`+4.42 dB`** at $\sigma=0.08$ (`22.03 → 26.45 dB`, SSIM `0.834`) in 0.5 s with zero hand-tuned parameters.
- **Hidden-frame E2 (`stride=4`, 20k GPU steps):** `siren_periodic_varpro_reg` improves solo SIREN from `28.88` to **`29.19 dB`** (matching linear interpolation `29.23 dB` at 16× crop compression); **`blend_wire_gabor`** sets the project best at **`29.83 dB`** heart / `34.02 dB` crop / `t_err = 3.16`. ([`matrix_benchmark.md`](results/patient051/matrix_upgrade_20k_gpu/matrix_benchmark.md))
- **Reptile Meta-Learning (33 train / 4 held-out patients):** **3–4× faster adaptation** (`+2.13` to `+4.32 dB` at step 100 on 4/4 unseen patients), beats linear interpolation **alone** on `patient022` (`25.90` vs `25.34 dB`), prevents late overfitting on `patient041` (`+1.90 dB` with VarPro + $\partial_t^2$), and improves 20 mm hidden-slice E1 by up to **`+1.80 dB`**. ([`META_BENCHMARK.md`](results/meta_learning/META_BENCHMARK.md))
- **Adaptive 3D geometry (37 ACDC patients):** replacing the legacy global threshold with slice-adaptive GMM + LV papillary inclusion lifts LV Dice ED from `0.859 → 0.942` (37/37 patients), cuts LV HD95 `6.93 → 2.64 mm`, and reduces RV |EF err| `22.78 → 15.49 pp`. ([`ADAPTIVE_GEOMETRY.md`](results/multi_patient/adaptive_geometry/ADAPTIVE_GEOMETRY.md))

Full technical summary of all experiments: **[`docs/UPGRADE_REPORT.md`](docs/UPGRADE_REPORT.md)** · Design log (D-001…D-025): **[`docs/DECISIONS.md`](docs/DECISIONS.md)**.

---

## Repository Structure

```text
CARDIAC_CI_NRI/
├── src/inr4d/
│   ├── data/          # ACDC & M&Ms/M&Ms-2 loaders, CoordinateDataset, robust Normaliser, k-t k-space simulator & POCS/L+S
│   ├── matrix/        # Golub & Van Loan: Casorati SVD, Gavish-Donoho, MP-PCA, RPCA L+S, 4D HOSVD, weight SVD
│   ├── models/        # SIREN, FourierMLP, WIRE, LowRankSIREN (Fourier/PCHIP), K-Planes, DiffeomorphicMotion, MultiHead, CardiacUNet2D
│   ├── training/      # Device-resident TensorSampler, VarPro, d2/dt2 reg, Reptile meta-learning, 4D mass-conserving Fusion
│   ├── clinical/      # BSA volumetry, PER/PFR, AHA 16-segment mechanics & Bull's-Eye plots, LOPO diagnosis classifier
│   ├── evaluation/    # PSNR/SSIM/temporal error, Dice/HD95/ASSD, linear / k-t PCA / SVT baselines
│   └── viz/           # Figures, marching cubes + Taubin smoothing, adaptive GMM segmentation, offline WebGL 4D viewer
├── scripts/           # Reproducible CLI runners for every benchmark and 4D heart rendering
├── notebooks/         # 01 exploration, 02/03 Colab GPU, 04 Kaggle ACDC E2E, 05 Kaggle M&Ms/M&Ms-2 Cross-Vendor GPU
├── models/            # Pre-trained checkpoints: patient051(_z05)/field.pt, meta/reptile_siren.pt, unet/cardiac_unet2d.pt
├── results/           # Tables, JSON logs, PNG figures, AHA Bull's-Eye maps, 15 dashboards, interactive heart_4d.html
├── tests/             # 48 unit & integration tests (pytest -q)
└── docs/              # UPGRADE_REPORT.md, DECISIONS.md, PROJECT_PLAN.md, CONTRIBUTIONS.md, REFERENCES.md
```

---

## Quick Start

### 1. Clone & Install

Python 3.10–3.14 (CPU works everywhere; CUDA/XPU auto-detected via `--device auto`).

```bash
git clone https://github.com/stateofdecay23132-coder/CARDIAC_CI_NRI.git
cd CARDIAC_CI_NRI
```

- **Windows:** double-click `setup.bat` (or `powershell -ExecutionPolicy Bypass -File setup.ps1`)
- **Linux / macOS:** `bash setup.sh`
- **Manual:**
  ```bash
  python -m venv .venv
  # activate .venv, then:
  pip install -r requirements.txt
  pip install -e . --no-deps
  pytest -q   # should report 48 passed
  ```

### 2. Dataset (ACDC, MICCAI 2017)

Data are never committed to git (per ACDC terms). Mandatory citation: O. Bernard et al., *IEEE Trans. Med. Imag.* 37(11), 2018.

- **Full 100-patient ACDC dataset (recommended for clinical / Kaggle runs):**
  <https://www.kaggle.com/datasets/samdazel/automated-cardiac-diagnosis-challenge-miccai17>
  Unzip patient folders into `data/acdc/patient001/` … `data/acdc/patient100/` (`.nii` and `.nii.gz` both work).
- **Subset downloader:** `.venv\Scripts\python scripts\download_data.py` (or `python scripts/download_data.py`).

### 3. Cloud GPU Notebooks (Zero Local GPU Needed)

- **Kaggle GPU (Free 30 hrs/wk T4 x2, built-in 100-patient ACDC):** [`notebooks/04_kaggle_clinical_e2e.ipynb`](notebooks/04_kaggle_clinical_e2e.ipynb)
- **Kaggle GPU (External Zero-Shot Cross-Vendor M&Ms / M&Ms-2 — Philips, GE, Canon, Siemens):** [`notebooks/05_kaggle_mnms_cross_vendor.ipynb`](notebooks/05_kaggle_mnms_cross_vendor.ipynb)
- **Google Colab GPU (T4, 20k-step Matrix/INR/k-space/Reptile/4D Heart):** [`notebooks/03_colab_gpu_upgrade.ipynb`](notebooks/03_colab_gpu_upgrade.ipynb)

### 4. CLI Scripts

Every training/evaluation script accepts `--device auto|cpu|cuda|xpu`.

```bash
# End-to-end zero-label clinical pipeline (Full & 4x k-t accelerated MRI)
python scripts/run_clinical_cohort_audit.py          # 5-class LOPO diagnosis + AHA 16-segment Bull's-Eye
python scripts/train_unet.py --device cuda           # train zero-label 2D Cardiac U-Net (strict patient split)
python scripts/run_clinical_e2e.py --device cuda     # 4x k-t -> GD-POCS -> U-Net -> 4D Meta-INR Fusion + dashboards
python scripts/run_cross_vendor_mnms.py --mnms-root <dir> --device cuda  # external zero-shot M&Ms / M&Ms-2 validation

# Matrix theory, k-space, meta-learning, and upgraded INRs
python scripts/run_matrix_benchmark.py               # Outlier audit, Rician denoising, E2 (VarPro/WIRE/LowRank/KPlanes/Motion), Weight SVD
python scripts/run_kspace_benchmark.py               # Retrospective k-t MRI (R=4x, 8x: GD-POCS, Otazo L+S, residual k-space INR)
python scripts/run_meta_benchmark.py --device cuda   # Reptile meta-learning across ACDC cohorts
python scripts/run_adaptive_geometry_benchmark.py    # Slice-adaptive GMM + papillary inclusion & MultiHead 4D field

# 4D interactive WebGL beating heart & legacy v1.0 baseline pipeline
python scripts/render_4d.py --train --z-scale 0.5    # produces results/<patient>/final/heart4d/heart_4d.html + .obj + GIFs
python scripts/pipeline.py --patient data/acdc/patient051 --preset quick
python scripts/run_experiments.py --help
pytest -q
```

---

## Interactive 4D Heart & Legacy Course Archive

- **Upgraded 4D beating heart (`z_scale=0.5`, 20k GPU steps):** open [`results/patient051/final/heart4d_z05/heart_4d.html`](results/patient051/final/heart4d_z05/heart_4d.html) locally in any browser (offline WebGL, no server needed).
- **Legacy v1.0 course submission archive:** [`submission/`](submission/) (original Beihang Group 4 presentation & guides) and [`results/patient051/SUMMARY.md`](results/patient051/SUMMARY.md) / [`results/multi_patient/MULTI_PATIENT.md`](results/multi_patient/MULTI_PATIENT.md).

Project plan: [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) · Decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md) · Upgrade report: [`docs/UPGRADE_REPORT.md`](docs/UPGRADE_REPORT.md) · Contributions: [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md) · References: [`docs/REFERENCES.md`](docs/REFERENCES.md)
