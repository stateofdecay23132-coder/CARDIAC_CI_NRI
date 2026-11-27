# Upgrade Report: Matrix Theory (Golub & Van Loan), Upgraded INR, Adaptive 3D Geometry & k-t MRI

This report summarises every architectural, mathematical, and diagnostic upgrade added on top of the baseline `cardiac-inr4d` pipeline, with real experimental evidence on the ACDC dataset.

---

## 1. Core Bug Fixes & Infrastructure

| Fix / Upgrade | File | Impact |
|---|---|---|
| Persist & pass `--z-scale` in 4D heart rendering | `scripts/render_4d.py`, `scripts/validate_geometry.py` | Prevents inter-slice ringing (D-011) on the dense 61-slice 4D heart while keeping legacy checkpoints backward compatible (`z_scale=1.0` fallback). |
| Bandwidth-matched periodic time encoding (`periodic_matched`) | `src/inr4d/models/temporal.py` | Fixes the $\pi\times$ speed mismatch between `periodic` and `scaled` modes so cyclic smoothness is compared fairly. |
| Robust percentile normalisation (`percentiles=(0.0, 99.5)`) | `src/inr4d/data/sampling.py` | Eliminates intensity compression caused by single-voxel bright outliers (`vmax / p99.5` up to **7.62×** on ACDC). |
| Device-resident `TensorSampler` + motion-weighted importance sampling | `src/inr4d/training/trainer.py` | Avoids per-step CPU→GPU transfers and focuses sampling on moving myocardial walls (`compute_motion_weights`). |

### Intensity Outlier Audit (37 ACDC Patients)
Full table: `results/patient051/matrix_upgrade/matrix_benchmark.md` (Section A).

Global `min/max` normalisation compresses the entire heart into a small fraction of `[-1, 1]` on scans with bright fat/flow spikes:
- `patient021`: `vmax = 4055`, `p99.5 = 656` (**6.18×**), heart sits in **7.4%** of `[0, vmax]`.
- `patient042`: `vmax = 3191`, `p99.5 = 419` (**7.62×**), heart sits in **12.5%** of `[0, vmax]`.
- `patient030`: `vmax = 1438`, `p99.5 = 332` (**4.33×**), heart sits in **22.9%** of `[0, vmax]` — explaining why `patient030` had an inflated `40.95 dB` PSNR in `MULTI_PATIENT.md` while `patient041` (`67.1%` heart range) had `26.10 dB`.

---

## 2. Golub & Van Loan Matrix Theory & Noise Rejection (`src/inr4d/matrix/`)

Implemented in `src/inr4d/matrix/decompositions.py` and `src/inr4d/matrix/weights.py`:
- **Casorati Matrix SVD & Spectral Diagnostics** (Shannon effective rank on `patient051` = **6.73 / 30**).
- **Gavish–Donoho Optimal Hard Threshold & Frobenius-Optimal Shrinkage** (exact Marchenko–Pastur median $\mu_\beta$, zero hand-tuned hyperparameters).
- **MP-PCA (Marchenko–Pastur PCA)** automatic rank & noise-variance estimator.
- **L + S (RPCA / Otazo et al.)** via IALM / Singular Value Thresholding.
- **4D HOSVD / Tucker Decomposition** (Golub & Van Loan 4th ed., Ch. 12.5).
- **Matrix-Theoretic Temporal Baselines** in `src/inr4d/evaluation/baselines.py`: `svd_spline_frames` (image-space `k-t PCA`) and `svt_complete_frames` (convex nuclear-norm + periodic temporal Laplacian FISTA).

### Controlled Rician Noise Rejection on `patient051`

| Noise Level | Method | PSNR Heart (dB) | PSNR Crop (dB) | SSIM | Kept Rank | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| $\sigma = 0.04$ | Noisy input | 27.96 | 27.83 | 0.764 | 30 | — |
| $\sigma = 0.04$ | **Gavish–Donoho Optimal Shrink** | **30.38 (+2.42)** | **32.23** | **0.916** | 12 | 0.63 |
| $\sigma = 0.04$ | MP-PCA Shrink | 30.31 (+2.35) | 31.68 | 0.897 | 22 | 0.65 |
| $\sigma = 0.04$ | Gavish–Donoho Hard | 29.86 (+1.90) | 31.53 | 0.895 | 5 | 0.63 |
| $\sigma = 0.04$ | 4D HOSVD (spatial GD) | 22.02 | 22.30 | 0.512 | `[33,33,3,5]` | 1.48 |
| $\sigma = 0.08$ | Noisy input | 22.03 | 21.90 | 0.515 | 30 | — |
| $\sigma = 0.08$ | **Gavish–Donoho Optimal Shrink** | **26.45 (+4.42)** | **27.05** | **0.834** | 10 | 0.53 |
| $\sigma = 0.08$ | MP-PCA Shrink | 26.20 (+4.17) | 26.70 | 0.808 | 15 | 0.48 |

**Key takeaway:** Temporal Casorati Gavish–Donoho optimal shrinkage delivers **+2.4 to +4.4 dB** denoising in **0.5 s** with zero tuning, whereas blind spatial mode truncation in 4D HOSVD over-truncates the thin 10-slice $z$-axis (10 → 3 slices).

---

## 3. Upgraded INR Architectures, VarPro & Weight-Matrix SVD

Implemented:
- **Golub–Pereyra Variable Projection (`varpro_step`)** + interior $\partial_t^2, \partial_z^2$ derivative regularisation + Charbonnier/L1 losses in `src/inr4d/training/trainer.py`.
- **`LowRankSIREN`** (`src/inr4d/models/lowrank_siren.py`): continuous SVD field $u_0(x,y,z) + \sum_{k=1}^R u_k(x,y,z) v_k(t)$ with both Fourier and monotone PCHIP `spline` temporal bases initialised from SVD.
- **`KPlanesField`** (`src/inr4d/models/kplanes.py`): 6-plane 4D tensor factorisation (`xy, xz, yz, xt, yt, zt`) with periodic temporal smoothness.
- **`WIRE`** (`src/inr4d/models/wire.py`): localised real Gabor wavelet INR.

### Hidden-Frame E2 (`stride=4`, `patient051`, Full 20,000 steps on Colab T4 GPU)

Full report & figures: `results/patient051/matrix_upgrade_20k_gpu/matrix_benchmark.md`.

| Method | PSNR Heart (dB) | PSNR Crop (dB) | SSIM | Temp. Err ($\times 10^{-3}$) | Train PSNR | Params | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear interpolation | 29.23 | 33.74 | 0.941 | 3.41 | — | — | 0.1 |
| k-t PCA (SVD + PCHIP spline) | 29.13 | 33.61 | 0.940 | — | — | — | 0.2 |
| k-t PCA (SVD + periodic cubic) | 29.02 | 33.39 | 0.937 | 3.45 | — | — | 0.2 |
| SVT Matrix Completion | 28.00 | 32.69 | 0.928 | 3.74 | — | — | 40.1 |
| SIREN baseline (`scaled 0.1`) | 28.88 | 32.85 | 0.920 | 3.65 | 36.35 | 198,913 | 184.1 |
| **SIREN + `periodic_matched` + VarPro + $\partial_t^2$ + motion sampling** | **29.19 (+0.31)** | 32.74 | 0.916 | **3.47** | 35.85 | 199,169 | 274.8 |
| WIRE (Gabor wavelet, `periodic_matched` + $\partial_t^2$) | 28.84 | 32.68 | 0.917 | 3.71 | 36.37 | 199,169 | 546.2 |
| **Blend (`wire_gabor` + interp) — BEST OVERALL** | **29.83 (+0.60)** | **34.02** | **0.941** | **3.16** | — | — | — |
| LowRankSIREN (`basis="spline"`, `r=6`, SVD-init) | 28.68 | 32.42 | 0.912 | 3.66 | 36.12 | 200,967 | 202.2 |
| K-Planes 4D (6k steps) | 26.72 | 29.31 | 0.818 | 4.10 | 30.03 | 191,553 | 96.0 |
| Diffeomorphic Motion-INR ($\det J > 0$) | 25.37 | 29.71 | 0.872 | 5.92 | 33.48 | 218,245 | 488.3 |

### SIREN Weight-Matrix SVD Analysis (`models/patient051/field.pt`)
Hidden $256 \times 256$ layers have **high-entropy, full-rank spectra** (`shannon_effective_rank ≈ 109–120`, `rank_95pct = 136–139 > 128`, condition numbers `1312–2694`). Post-hoc SVD truncation to `rank=96` drops PSNR by `-12.82 dB` because $\omega_0 = 30$ amplifies weight perturbations across layers. Conclusion: low-rank compression must operate on the **spatiotemporal signal** (effective rank 6.73/30), not post-hoc on trained SIREN weights.

---

## 4. Upgraded 3D/4D Heart Segmentation (All 37 ACDC Patients)

Full table: `results/multi_patient/adaptive_geometry/ADAPTIVE_GEOMETRY.md`.

Replacing the single global ED scalar threshold (`segment`) with slice-adaptive 2-component GMM + Empirical-Bayes shrinkage + LV papillary-muscle convex-hull inclusion (`segment_adaptive` in `src/inr4d/viz/heart3d.py`) improved **every metric across all 37 ACDC patients**:

| Chamber | Metric | Old Global Threshold | New Adaptive GMM | Improvement |
|---|---|---:|---:|---:|
| **LV** | Dice ED | 0.859 | **0.942** | **+0.083** (37/37 patients) |
| **LV** | Dice ES | 0.722 | **0.788** | **+0.067** |
| **LV** | HD95 ED | 6.93 mm | **2.64 mm** | **−4.29 mm** |
| **LV** | EDV relative bias | −21.7% | **−5.4%** | **4× smaller bias** |
| **LV** | Mean \|EF error\| | 5.88 pp | **5.05 pp** | **−0.83 pp** |
| **RV** | Dice ED | 0.779 | **0.867** | **+0.087** |
| **RV** | Dice ES | 0.516 | **0.611** | **+0.095** |
| **RV** | HD95 ED | 8.24 mm | **5.84 mm** | **−2.40 mm** |
| **RV** | Mean \|EF error\| | 22.78 pp | **15.49 pp** | **−7.29 pp** |

Additionally, **`MultiHeadCardiacField`** (`src/inr4d/models/multihead.py`, 8,000 steps on T4 GPU, 77 s, trained jointly on all frames' intensities + ED/ES labels, requiring **no GT ROI mask at inference**) achieved on `patient051`:
- **LV:** Dice ED `0.997`, ES `0.996`, HD95 `0.00 mm`, EF `43.4% vs 43.6%` (`−0.2 pp` error)
- **RV:** Dice ED `0.989`, ES `0.984`, HD95 `0.00 mm`, EF `52.3% vs 52.9%` (`−0.6 pp` error)
- **MYO:** Dice ED `0.975`, ES `0.979`, HD95 `0.00 mm`
*(Note: ED/ES labels supervise the segmentation head during training, so these metrics measure continuous 4D representation fidelity rather than held-out segmentation generalisation.)*

---

## 5. Retrospective k-t Undersampled Cine-MRI (`src/inr4d/data/kspace.py`)

Full report & aliasing visualisations: `results/patient051/kspace_benchmark_gpu/kspace_benchmark.md`.

Under realistic **4× variable-density Cartesian k-t undersampling** on `patient051` (25% of k-space lines, 1,500 GPU steps for residual k-space K-Planes):

| Method | PSNR Heart (dB) | PSNR Crop (dB) | SSIM | Temp. Err ($\times 10^{-3}$) | Gain vs Zero-Filled | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Zero-filled IFFT | 26.42 | 26.29 | 0.722 | 4.19 | +0.00 dB | 0.1 |
| Linear k-t interpolation | 29.98 | 33.63 | 0.932 | 2.64 | +3.56 dB | 0.2 |
| Otazo L + S (SVT + $\mathcal{F}_t$) | 30.04 | 33.87 | 0.937 | 2.56 | +3.62 dB | 65.1 |
| **Residual k-space K-Planes INR (1.5k steps)** | **30.45** | **34.02** | **0.937** | **2.47** | **+4.03 dB** | 163.0 |
| **Gavish–Donoho POCS (SVD Shrinkage)** | **31.68** | **35.02** | **0.947** | **2.24** | **+5.26 dB** | **26.3** |

At **8× (effective 6.5×)** acceleration, Gavish–Donoho POCS again ranks #1 (`25.75 dB` heart, `27.19 dB` crop, SSIM `0.743`), with Otazo L+S and Residual k-space K-Planes tied at `25.66 dB`.

## 6. Upgraded 4D Beating Heart (`z_scale=0.5`, 20k GPU steps)

Saved to `results/patient051/final/heart4d_z05/` and `models/patient051_z05/field.pt`:
- Interactive WebGL viewer: `results/patient051/final/heart4d_z05/heart_4d.html`
- Animations & meshes: `heart_3d.gif`, `planes_4d.gif`, `{LV,MYO,RV}_{ED,ES}.obj`, `volume_curve.png`
- Volumes: LV EF `48%` (scanner `47%`, expert `44%`), RV EF `51%` (scanner `53%`, expert `53%`).

---

## 7. Reptile Meta-Learning Across 33 ACDC Patients (`src/inr4d/training/meta.py`)

Full report & convergence curves: `results/meta_learning/META_BENCHMARK.md`, `models/meta/reptile_siren.pt`.

Meta-trained for 180 Reptile iterations (`inner_steps=200`) across **33 ACDC patients** using heart-centred canonical coordinates, ED phase alignment, and `[0, 99.5]` percentile normalisation; evaluated on **4 strictly held-out patients** spanning DCM, HCM, and MINF:

### E2: Hidden Frames (`stride=4`) — Adaptation Speed & Final Quality

| Patient | Group | Interp. | Random @100 | Meta+VarPro @100 | Random @500 | Meta+VarPro @500 | Random @10k | Meta @10k | Meta+VarPro @10k | Blend |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `patient016` | DCM | 32.77 | 22.68 | **26.36 (+3.68)** | 26.74 | **29.01 (+2.27)** | 32.14 | 31.55 | 31.91 | **32.81** |
| `patient022` | HCM | 25.34 | 19.19 | **23.51 (+4.32)** | 22.79 | **25.05 (+2.26)** | 25.76 | **25.90 (+0.56 vs interp)** | 25.50 | **25.69** |
| `patient041` | MINF | 25.02 | 21.85 | **23.98 (+2.13)** | 24.43 | 23.73 | 22.66 | 22.43 | **24.56 (+1.90 vs rand)** | **25.10** |
| `patient051` | MINF | 26.05 | 20.60 | **23.19 (+2.59)** | 23.35 | **24.81 (+1.46)** | 26.07 | 25.86 | 25.97 | **26.34** |

### E1: Hidden Slices (20 mm gap, ED frame)

| Patient | Interp. | Random SIREN | Reptile Meta-SIREN | Gain (Meta − Random) |
|---|---:|---:|---:|---:|
| `patient016` | 17.97 | 17.95 | 17.69 | −0.26 dB |
| `patient022` | 15.14 | 13.35 | **14.35** | **+1.00 dB** |
| `patient041` | 19.02 | 15.25 | **17.05** | **+1.80 dB** |
| `patient051` | 16.66 | 16.04 | 15.81 | −0.23 dB |

**Key takeaways:**
1. **3×–4× faster adaptation:** at 100 steps Meta+VarPro leads random init by **`+2.1 to +4.3 dB`** on every held-out patient; at 500 steps it already beats 1,000–1,500 steps of random init.
2. **Beats linear interpolation alone on `patient022` (HCM):** `reptile_meta_siren` reaches **`25.90 dB`** vs `25.34 dB` linear interpolation (`+0.56 dB`, no blend).
3. **Anti-overfitting synergy with VarPro + $\partial_t^2$:** on noisy `patient041`, unregularised SIREN collapses from `24.43` to `22.66 dB` by 10k steps, while `reptile_meta_varpro_reg` holds **`24.56 dB` (`+1.90 dB`)**.
4. **E1 hidden slices:** mean gain **`+0.58 dB`** across 4 held-out patients (up to **`+1.80 dB`** on `patient041`).

---

## 8. Clinical Biomarkers, AHA 16-Segment Bull's-Eye & Zero-Label 4D Fusion (`src/inr4d/clinical/`)

Full cohort report & AHA Bull's-Eye diagrams: `results/clinical/cohort_audit/CLINICAL_AUDIT.md`.

Implemented a complete clinical translation stack targeting cardiologist-actionable metrics without test-time manual labels:
- **Clinical Biomarker Engine** (`src/inr4d/clinical/biomarkers.py`): BSA-indexed volumetry (`LV/RV EDVi, ESVi, EF`), myocardial mass & physical conservation (`CV%`), full-cycle dynamics (**PER / PFR**), and anatomically oriented **AHA 16-segment** wall thickness (mm) + % systolic wall thickening + regional akinesia fraction.
- **Cardiology Visualisation** (`src/inr4d/clinical/bullseye.py`): 2-panel AHA 16-segment Bull's-Eye plots + 1-page clinical dashboards.
- **Zero-Label 2D Cardiac U-Net + 4D Meta-INR Fusion** (`src/inr4d/models/unet2d.py`, `src/inr4d/training/fusion4d.py`, `scripts/run_clinical_e2e.py`): fuses Gavish–Donoho POCS 4× accelerated MRI + zero-label U-Net probabilities into an isotropic cyclic 4D field with an explicit **myocardial mass conservation regulariser** ($\mathrm{Var}_t(\mathbb{E}_x[p^{\mathrm{MYO}}(x,t)])$).
- **Turnkey Kaggle GPU Notebook** (`notebooks/04_kaggle_clinical_e2e.ipynb`): runs the full 100-patient 5-class ACDC benchmark (`NOR, MINF, DCM, HCM, RV`) on Kaggle's free T4/P100 GPU.

### Strict Leave-One-Patient-Out Automated Pathology Diagnosis (Full 100-Patient ACDC Cohort, All 5 Classes)

Full report & AHA Bull's-Eye diagrams for all 5 classes: `results/clinical/cohort_audit_100/CLINICAL_AUDIT.md`.

**Overall 5-Class LOPO Accuracy: 96.0% (96/100), Macro-F1: 0.960**

| Group | n | LV EF (%) | LV EDVi (mL/m²) | MYO Mass (g) | Max ED Wall (mm) | Mean Thickening (%) | Akinetic Segs (%) | LOPO F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DCM** | 20 | 18.4 ± 6.5 | 153.3 ± 30.8 | 170.2 ± 31.4 | 9.0 ± 1.2 | 19.7 ± 11.6 | 47.2 ± 22.4 | **0.923** |
| **HCM** | 20 | 67.4 ± 8.7 | 67.2 ± 17.2 | 177.0 ± 53.7 | 15.7 ± 2.4 | 76.6 ± 22.3 | 7.2 ± 7.2 | **1.000 (20/20)** |
| **MINF** | 20 | 31.0 ± 7.9 | 92.4 ± 25.0 | 123.0 ± 18.2 | 10.3 ± 1.6 | 32.2 ± 10.0 | 36.6 ± 12.7 | **0.927** |
| **NOR** | 20 | 60.3 ± 5.0 | 67.8 ± 12.7 | 102.4 ± 25.2 | 8.8 ± 1.2 | 75.5 ± 13.0 | 2.5 ± 5.0 | **0.976 (20/20)** |
| **RV** | 20 | 54.7 ± 5.9 | 60.2 ± 18.1 | 77.2 ± 24.8 | 8.3 ± 1.6 | 64.3 ± 20.0 | 7.2 ± 8.9 | **0.974 (19/20)** |

### End-to-End 4× Accelerated & Zero-Label Clinical Pipeline (15 Strictly Held-Out Patients — 3 per Disease, Kaggle T4 GPU)

Full report & 15 1-page cardiology dashboards: `results/clinical/e2e_4x_100patients/CLINICAL_E2E.md`.

Zero-Label `CardiacUNet2D` trained on 85 ACDC patients, evaluated with **ZERO manual labels at inference** (auto-crop, auto-segmentation, auto-ED/ES, auto-diagnosis) on 15 strictly unseen patients across all 5 disease groups:

| Pipeline (ZERO manual labels at test time) | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ | 5-Class Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_unet2d` (1× full scan) | 0.963 | 0.879 | 0.930 | 3.06 | 5.31% | 0.0420 | 13/15 (87%) |
| `full_4d_fusion` (+4D Meta-INR Fusion) | 0.963 | 0.877 | 0.927 | **3.06** | **4.82% (−9%)** | **0.0320 (−24%)** | 12/15 (80%) |
| `kt4x_zerofilled_unet2d` (naive 4× scan) | 0.919 | 0.777 | 0.787 | 4.34 | 8.90% | 0.0906 | 13/15 (87%) |
| `kt4x_gd_pocs_unet2d` (+Gavish–Donoho POCS) | **0.959** | **0.869** | **0.923** | **3.60** | 4.75% | 0.0473 | **13/15 (87%)** |
| **`kt4x_gd_pocs_4d_fusion` (FULL SYSTEM)** | **0.959** | **0.868** | **0.921** | 3.92 | **4.41% (best)** | **0.0397 (smoother than 1×!)** | **13/15 (87%, matches 1×!)** |

**Clinical proof:**
1. Naive 4× acceleration severely corrupts anatomy (MYO Dice `−0.102`, RV Dice `−0.143`, MYO mass error `8.90%`, curve flicker `2.2×` worse).
2. **Gavish–Donoho POCS** restores LV/MYO/RV Dice to within `0.004–0.010` of a full 1× slow MRI scan (`+0.136` on RV!).
3. **4D Meta-INR Fusion with Myocardial Mass Conservation** achieves the **lowest myocardial mass variation (`4.41%`)** and **smoother volume curves (`0.0397`) than even the full 1× 2D U-Net (`0.0420`)**, while matching the full-scan **5-class diagnosis accuracy (`87%`, 13/15)** at **4× scanner speed and zero manual contouring**.

---

## 9. External Zero-Shot Cross-Vendor Validation on M&Ms (2020) & M&Ms-2 (2021)

To prove multi-centre, multi-vendor generalisation without single-dataset overfitting, the **exact ACDC-trained pipeline** (`models/unet/cardiac_unet2d.pt` + `models/meta/reptile_siren.pt` — trained **exclusively on Siemens scans from Dijon, France**) was evaluated **strictly zero-shot** (no fine-tuning, no vendor adaptation, zero manual labels at inference) across **32 external patients** from two independent multi-centre challenges spanning **4 MRI vendors (Canon, GE, Philips, Siemens)** and unseen pathologies (`ARR`, `ARV`, `CIA`, `TRI`, `Other`) at both `1×` and `4×` k-t acceleration (`notebooks/05_kaggle_mnms_cross_vendor.ipynb`).

### 9.1 Combined External Cohort (`n = 32`: 20 M&Ms-1 + 12 M&Ms-2)

| Pipeline (**strictly zero-shot, trained ONLY on ACDC**) | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| mean / med (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `full_unet2d` (1× full scan) | 0.929 | 0.802 | 0.875 | 6.14 / 4.98 | 5.64% | 0.0444 |
| `full_4d_fusion` (1× + 4D Meta-INR Fusion) | **0.929** | **0.802** | **0.876** | **5.88** / 5.25 | **5.25%** ($p=4.9\times 10^{-5}$) | **0.0347** ($p=6.5\times 10^{-9}$) |
| `kt4x_zerofilled_unet2d` (naive 4× scan) | 0.907 | 0.747 | 0.796 | 6.67 / 4.64 | 7.99% | 0.0681 |
| `kt4x_gd_pocs_unet2d` (+Gavish–Donoho POCS) | **0.917** | **0.782** | **0.865** | 6.72 / 5.34 | 6.27% | 0.0448 |
| **`kt4x_gd_pocs_4d_fusion` (FULL 4× SYSTEM)** | 0.915 | **0.780** ($p=2.8\times 10^{-5}$) | **0.862** ($p=5.4\times 10^{-5}$) | 6.87 / 5.21 | **5.77%** ($p=7.7\times 10^{-4}$) | **0.0374** ($p=9.6\times 10^{-8}$) |

*(All $p$-values are paired two-sided Wilcoxon signed-rank tests across $n=32$ external patients: `kt4x_gd_pocs_4d_fusion` vs `kt4x_zerofilled_unet2d`, and `full_4d_fusion` vs `full_unet2d`. Adding 4D Meta-INR Fusion onto `kt4x_gd_pocs_unet2d` also significantly reduces MYO Mass CV $p=7.4\times 10^{-5}$ and LV Roughness $p=3.6\times 10^{-7}$.)*

### 9.2 Per-Vendor Zero-Shot Generalisation (Unseen Canon / GE / Philips / External Siemens)

- **M&Ms-1 (`n = 20`, 5 per vendor, [`results/clinical/cross_vendor_mnms1/CROSS_VENDOR_MNMS.md`](../results/clinical/cross_vendor_mnms1/CROSS_VENDOR_MNMS.md)):**
  - **Canon (100% unseen vendor):** Full 4× system **beats even 1× full scan** on every metric — LV `0.912` (vs `0.910`), RV `0.873` (`+0.084` vs naive 4× `0.789`, beating 1× `0.849`), LV `|EF err|` `3.52 pp` (vs `3.74 pp`), MYO CV `3.17%` (vs `3.67%`), LV roughness `0.0306` (vs `0.0466`).
  - **GE (100% unseen vendor):** 4× Full System hits LV `0.941`, MYO `0.828`, RV `0.842` (`+0.061` vs naive 4×), MYO CV `3.67%` (better than 1× `3.88%`).
  - **Philips (100% unseen vendor):** 4× Full System hits LV `0.931`, MYO `0.795`, RV `0.896` (`+0.046` vs naive 4×), MYO CV `4.90%` (better than 1× `5.11%`), roughness `0.0442` (smoother than 1× `0.0469`).
- **M&Ms-2 (`n = 12`, 4 per vendor, unseen RV/congenital pathologies, [`results/clinical/cross_vendor_mnms2/CROSS_VENDOR_MNMS.md`](../results/clinical/cross_vendor_mnms2/CROSS_VENDOR_MNMS.md)):**
  - **Philips (`n = 4`):** 4× Full System reaches LV **`0.950`** (beating 1× `0.947`), MYO `0.840`, RV `0.898`, MYO CV `3.17%`, roughness `0.0332`.
  - **GE (`n = 4`):** 4× Full System reaches LV `0.937`, RV **`0.892`** (beating 1× `0.884`), MYO CV `7.07%` (better than 1× `7.78%`).

### 9.3 Label-Free Physics Quality Control (QC) Discovery

Crucially, the myocardial mass conservation metric (`MYO Mass CV`) acts as a **zero-label automatic failure detector** under domain shift:
- **QC-Pass (`MYO Mass CV <= 10%`, 29/32 external scans):** mean LV `|EF err|` = **`5.37 pp`** (median **`5.05 pp`**).
- **QC-Flag (`MYO Mass CV > 10%`, 3/32 scans — `B0I2Z0` 17.9%, `L1Q9V8` 24.0%, `192` 16.3%):** mean LV `|EF err|` = **`21.41 pp`** (4× larger error — flagging all three severe out-of-distribution failures automatically without ground truth).
