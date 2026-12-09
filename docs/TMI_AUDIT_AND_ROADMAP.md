# IEEE TMI Pivot: Adversarial Audit, Mathematical Formulation & Execution Roadmap

> **Purpose:** Permanent source of truth across `/compact` and sessions. Consolidates our internal forensic code audit, two independent adversarial reviews (Senior Area Chair / Applied Mathematician audits), empirical pre-flight sanity checks, prior-art positioning, and the phased roadmap to an **IEEE Transactions on Medical Imaging (TMI)** submission.

---

## 1. Consolidated Forensic Audit (What Was Broken in v2.0 & Why)

### Self-Identified & Externally Confirmed Fatal Blockers
1. **Hermitian Conjugate-Symmetry Inverse Crime (`src/inr4d/data/kspace.py`) — FATAL DESK-REJECT:**
   - ACDC/M&Ms NIfTIs are real-valued magnitude images ($\mathrm{Im}(x)=0$) with Hermitian-symmetric 2D FFTs.
   - Asymmetric outer k-t masks + `np.real(ifft2c(k_dc))` recover conjugate $-k_y$ lines for free: nominal `R = 4.00x` (`25.0%` lines) had a Hermitian union of **`34.6%` (`R_eff = 2.89x`)**, with zero spatially/temporally varying phase $\phi(x,y,t)$, zero multi-coil sensitivity maps $S_c(x,y)$, and **`noise_std = 0.0`** in clinical E2E runs (Shimron et al., *PNAS* 2022).
2. **Scope Fragmentation ("Kitchen Sink") — FATAL:**
   - v2.0 mixed 5 disconnected stories: standalone hidden-frame SIREN/WIRE/K-Planes, Reptile meta-learning, Rician denoising, k-t MRI reconstruction, 4D INR segmentation fusion, AHA-16/LDA diagnosis, and cross-vendor QC.
3. **Silent No-Op Bug in Clinical 4D Fusion (`src/inr4d/training/fusion4d.py`) — FATAL FOR FUSION CLAIMS:**
   - `models/meta/reptile_siren.pt` had `hidden_features=256`, while `fuse_4d_neural_field` instantiated `hidden_features=192`. Shape-matching silently loaded **1 scalar** (`backbone.head.bias`) and ran random SIREN init. Additionally, `patient021, 025, 045` overlapped between `meta_ckpt` training patients and the 15 ACDC test patients.
4. **4D INR Fusion Hurt Primary Clinical Endpoint (`|LV EF err|`) & Had Circular QC:**
   - On `ACDC (n=15)`, `M&Ms-1 (n=20)`, and `M&Ms-2 (n=12)`, adding 4D INR Fusion onto `kt4x_gd_pocs_unet2d` degraded `|LV EF err|` (`3.60 -> 3.92`, `6.68 -> 6.87`, `6.79 -> 6.87 pp`) and dropped ACDC 1x diagnosis `13/15 -> 12/15`, while only improving `MYO Mass CV` and roughness—the exact metrics explicitly optimized by its own loss (Goodhart circularity).
5. **RMT-on-Aliasing Fallacy in Iterative POCS:**
   - Inside `GD-POCS`, the iterate error $E^{(k)} = X^{(k)} - X^\star$ is **structured, correlated k-t aliasing**, not i.i.d. Gaussian noise. Thus the Marchenko–Pastur (MP) law and Gavish–Donoho optimal shrinkage are mathematically violated inside POCS (working only empirically as an accidental median-based homotopy schedule).
6. **Multi-Slice 2D Breath-Hold Physics Violation:**
   - Short-axis cine CMR is a stack of **independent 2D+t slices acquired across separate breath-holds** (different RR intervals, trigger delays, and coil SNR). Concatenating slices into a global `(HWD) x T` Casorati matrix couples asynchronous breath-holds and invents an artificial tall-skinny SVD bottleneck.
7. **Biophysical Ground-Truth Finding (Verified Locally on 37 ACDC Patients, 2026-12-08):**
   - Direct measurement on all `n = 37` local ACDC expert GT masks (`data/acdc`, DCM/HCM/MINF):
     - `|M_ES - M_ED| / mean`: **mean `14.47%`**, median **`13.92%`**, p90 `23.37%`, max `38.21%` (DCM `9.46%`, HCM `15.68%`, MINF `15.00%`).
     - Signed `(M_ES - M_ED) / mean`: **mean `+14.41% ± 8.07%`** — expert-annotated ES myocardial mass is **systematically ~14.4% larger than ED** due to longitudinal mitral valve-plane descent, systolic wall thickening, and partial-volume/papillary inclusion.
     - Equivalent 2-point GT MYO CV: **mean `7.24%`**, median `6.96%`, p90 `11.69%`.
   - **Consequence:** Forcing `Var_t(MYO Mass) -> 0` fights clinical ground truth by ~14.4% (explaining why 4D Fusion hurt EF!). Only **high-frequency frame-to-frame mass jitter** (or slack-constrained bands calibrated to GT $\epsilon$) is unphysical—NOT low-frequency ED↔ES physiological variation.
8. **Missing Strong Baselines, `patient051` Leakage, and Statistical Power:**
   - Missing `BART LLR`, `Otazo L+S` (cohort-wide), `SURE-LLR`, `k-t linear` (cohort-wide), a supervised unrolled baseline (`E2E-VarNet` / `PromptMR` for in-distribution vs. OOD comparison), and `nnU-Net` (vs. 1.1M custom U-Net).
   - `patient051` must be excluded from any held-out test set since it was used for development/tuning.
   - All p-values require **Holm–Bonferroni correction**, **bootstrap 95% CIs**, **effect sizes**, and **nested CV** for QC thresholds (on `n >= 150` external M&Ms scans, never `n=32`).

---

## 2. Chosen Single Razor-Sharp Thesis (IEEE TMI Target)

> **Working Title:** *Parameter-Free Complex Multi-Coil Dynamic MRI Reconstruction via Locally Low-Rank VAMP with Exact Stein-Divergence Optimal Shrinkage: Zero-Shot Generalization and Label-Free Clinical Reliability*

### What We KEEP & UPGRADE
1. **Core Algorithmic Contribution:** **Complex Multi-Coil g-Factor-Normalized `LLR-GD-VAMP`** (per-slice 2D+t multi-coil solver, strictly training-free and hyperparameter-free).
2. **Real Raw Multi-Coil k-Space Validation (Zero Inverse Crime):**
   - **OCMR** public AWS S3 bucket (`s3://ocmr`, verified reachable anonymously via `https://ocmr.s3.amazonaws.com/data/fs_XXXX_{1_5T,3T}.h5`, both 1.5T and 3T Siemens multi-coil ISMRMRD HDF5, fully sampled + prospectively undersampled).
   - **CMRxRecon** (Hugging Face `CMRxRecon/MMCMR-427K` / Synapse `syn52958271`) for large multi-vendor / multi-pathology raw multi-coil cine k-space.
3. **Downstream Zero-Label Clinical Translation & OOD Reliability:**
   - **ACDC** (disjoint held-out split, excluding `patient051`) + **M&Ms-1 & M&Ms-2** (`n >= 150` external scans across Siemens, Philips, GE, Canon) using physically realistic complex multi-coil noisy simulations (smooth spatial + flow-coupled phase $\phi(x,y,t)$, 8–12 Biot–Savart coil maps $S_c$, circular complex Gaussian noise $\mathcal{CN}(0,\sigma^2)$ at SNR 20 & 30 dB, true $R_{\text{eff}} = 4\times, 8\times, 12\times$).
   - Evaluated with **frozen strong segmentation (`nnU-Net` + `CardiacUNet2D` stress test)** — zero mass-conservation circularity!
4. **Label-Free Multi-Invariant Physics QC (Secondary Contribution, Non-Circular):**
   - Computed strictly on **unmodified** reconstructions/segmentations (no mass penalty in optimization):
     - High-frequency frame-to-frame myocardial mass jitter (2nd-difference roughness, respecting the verified `+14.4%` physiological ED→ES shift!) + **Slack-Constrained KL Mass-Projection Cost** $\mathcal{C}_{\text{phys}}$ calibrated to training GT $\epsilon$.
     - LV–RV stroke volume consistency $|SV_{\text{LV}} - SV_{\text{RV}}| / \overline{SV}$ (explicitly analyzing congenital/valvular exceptions in M&Ms-2).
     - k-space data-consistency residual + voxelwise predictive entropy + 3D Betti topology violations.

### What We CUT RUTHLESSLY From the Manuscript
- Standalone hidden-frame/slice `SIREN`, `WIRE`, `LowRankSIREN`, `K-Planes`, `DiffeomorphicMotionField`, SIREN weight-matrix SVD pruning.
- `Reptile` meta-learning.
- `4D INR Fusion` (`MultiHeadCardiacField`) — replace with a 1-table negative/ablation check vs. 10-ms periodic temporal Fourier filter if needed, otherwise drop completely.
- Standalone magnitude Rician denoising benchmark.
- AHA-16 wall thickening & 5-class LDA/Logistic pathology classification.

---

## 3. Exact Mathematical Formulation of `Complex Multi-Coil LLR-GD-VAMP`

### 3.1 Prior-Art Positioning (Verified 2026-12-08)
- **DD-VAMP / DD-VAMP++** (Sarkar, Ahmad, Schniter): VAMP for static 2D MRI (fastMRI) with CNN/DnCNN denoisers — not parameter-free RMT/LLR dynamic cine.
- **OptShrink L+S** (Moore, Nadakuditi & Fessler, *ISMRM* 2014): Optimal shrinkage inside proximal `L+S`, NOT VAMP (lacks Onsager decorrelation of aliasing; no g-factor LLR).
- **NORDIC** (Moeller et al., *NeuroImage* 2021): g-factor-normalized complex LLR MP/GD thresholding used as a *post-hoc image denoiser*, not inside iterative VAMP multi-coil k-space reconstruction.
- **SURE-SVT** (Candès, Singlong & Trzasko, *IEEE TSP* 2013): Closed-form SURE/Stein divergence for *soft singular value thresholding*, not for the nonlinear Gavish–Donoho optimal Frobenius shrinker $\eta_{\text{GD}}^*$ inside complex multi-coil VAMP.
- **Our Gap:** Unifying **coil pre-whitening ($\Psi^{-1/2}$) + spatially normalized g-factor LLR patches + Complex Gavish–Donoho Optimal Frobenius Shrinker $\eta_{\text{GD}}^*$ + Exact Closed-Form Complex Stein-Divergence Onsager Correction inside Damped VAMP** gives a strictly training-free, hyperparameter-free multi-coil dynamic MRI solver where VAMP's Onsager term makes the denoiser error asymptotically $\mathcal{CN}(0, v_k I)$ so GD optimality actually holds!

### 3.2 Forward Model & Coil Pre-Whitening
For a single 2D+t short-axis cine slice $x \in \mathbb{C}^{H \times W \times T}$ acquired with $C$ receiver coils:
1. **Coil Noise Pre-Whitening:** Estimate noise covariance $\Psi \in \mathbb{C}^{C \times C}$ from noise-only prescan / outer k-space corners; transform $y \leftarrow \Psi^{-1/2} y$ and $S \leftarrow \Psi^{-1/2} S$ so coil noise is i.i.d. $\mathcal{CN}(0, \sigma_w^2 I)$.
2. **Forward Operator:** $y_t = M_t \mathcal{F}_{2\text{D}}(S x_t) + w_t$, where $S = [S_1, \dots, S_C]^\top$ are ESPIRiT / coil sensitivity maps (normalized to $\sum_c |S_c|^2 = 1$ inside support, with coil-combination sensitivity / g-factor normalization $g(x,y)$).

### 3.3 Complex Gavish–Donoho Optimal Frobenius Shrinker & Exact Derivative
For an LLR spatiotemporal patch matrix $Y \in \mathbb{C}^{m \times n}$ ($m = P^2 \ge n = T$, e.g., $P \in \{12, 16\}$ so $\beta = n/m \in [0.1, 0.25]$ avoids small-$m$ MP bias, with random cycle-spinning shifts per iteration) perturbed by $\mathcal{CN}(0, v I)$ where $v$ is **tracked by VAMP** (eliminating median spike bias!):
Let $\tau = \sqrt{m v}$, $y_i = \sigma_i / \tau$, and bulk edge $y_+ = 1 + \sqrt{\beta}$. The complex Frobenius-optimal singular value shrinker is:
$$\eta_{\text{GD}}^*(\sigma_i; \tau, \beta) = \begin{cases} \dfrac{\tau}{y_i}\sqrt{(y_i^2 - 1 - \beta)^2 - 4\beta}, & y_i > 1 + \sqrt{\beta}, \\ 0, & \text{otherwise.} \end{cases}$$
Its exact closed-form derivative for $y_i > 1 + \sqrt{\beta}$ is:
$$(\eta_{\text{GD}}^*)'(\sigma_i) = \frac{y_i^4 - (1 - \beta)^2}{y_i^2 \sqrt{(y_i^2 - 1 - \beta)^2 - 4\beta}}.$$
*(Note: Because $(\eta_{\text{GD}}^*)'(\sigma_i) \to +\infty$ as $y_i \downarrow 1+\sqrt{\beta}$, we smooth/clip $y_i$ at $(1+\sqrt{\beta})(1+\varepsilon_{\text{edge}})$ with $\varepsilon_{\text{edge}} \approx 10^{-3}$ and apply VAMP damping $\rho \in (0, 1]$, verifying stability analytically and empirically.)*

### 3.4 Exact Complex Stein Divergence (Onsager Term) — MUST BE NUMERICALLY VERIFIED TO `<1e-6`
For a real-equivalent spectral denoiser $f(Y) = U\,\mathrm{diag}(\eta(\sigma_i))\,V^H$ on $Y \in \mathbb{C}^{m \times n}$ (dimension $2mn$ real DOFs), the normalized divergence $\alpha = \frac{1}{2mn}\mathrm{div}_{\mathbb{R}}(f)(Y)$ has a closed-form expression depending solely on $\{\sigma_i, \eta(\sigma_i), \eta'(\sigma_i)\}$:
$$\mathrm{div}_{\mathbb{R}}(f)(Y) = \sum_{i=1}^{n} \eta'(\sigma_i) + (2m - 2n + 1)\sum_{i=1}^{n} \frac{\eta(\sigma_i)}{\sigma_i} + 4\sum_{1 \le i < j \le n} \frac{\sigma_i \eta(\sigma_i) - \sigma_j \eta(\sigma_j)}{\sigma_i^2 - \sigma_j^2}$$
**MANDATORY UNIT TEST BEFORE ANY EXPERIMENT:** Verify this formula against Monte Carlo Hutchinson / central finite-difference Jacobian trace on random complex $m \times n$ matrices ($m > n$ and $m = n$) to `<1e-6` relative error!

### 3.5 Damped VAMP Outer Loop (Linear LMMSE Step + Denoiser Step)
At iteration $k = 1, \dots, K$:
1. **Denoising Step (LLR-GD + g-factor norm + cycle-spinning):**
   - Normalize $r_{1k}$ by local g-factor/noise scale; apply complex LLR-GD $\hat{x}_{1k} = \mathcal{D}_{\text{LLR-GD}}(r_{1k}; \gamma_{1k}^{-1})$.
   - Compute exact mean divergence $\alpha_{1k} = \frac{1}{2N}\mathrm{div}_{\mathbb{R}}\mathcal{D}_{\text{LLR-GD}}(r_{1k}; \gamma_{1k}^{-1})$ (averaged over patches).
   - **Onsager precision & message update (with damping $\rho$):**
     $$\eta_{1k} = \frac{\gamma_{1k}}{\alpha_{1k}}, \quad \gamma_{2k} = \eta_{1k} - \gamma_{1k}, \quad r_{2k} = \frac{\eta_{1k}\hat{x}_{1k} - \gamma_{1k} r_{1k}}{\gamma_{2k}}.$$
2. **Linear LMMSE Data-Consistency Step (Multi-Coil SENSE + Exact FFT):**
   - Solve $\hat{x}_{2k} = \arg\min_x \frac{\gamma_w}{2}\|A x - y\|_2^2 + \frac{\gamma_{2k}}{2}\|x - r_{2k}\|_2^2$ via warm-started Conjugate Gradient (3–5 iterations per VAMP step, fast on GPU; exact closed-form for single-coil Cartesian).
   - Estimate linear-step divergence $\alpha_{2k} = \frac{1}{N}\mathrm{tr}\bigl(\gamma_{2k}(\gamma_w A^H A + \gamma_{2k} I)^{-1}\bigr)$ via 1–2 Rademacher Hutchinson probes (or exact diagonal in Fourier/SENSE basis).
   - **Onsager update back to denoiser:**
     $$\eta_{2k} = \frac{\gamma_{2k}}{\alpha_{2k}}, \quad \gamma_{1,k+1} = \eta_{2k} - \gamma_{2k}, \quad r_{1,k+1} = \frac{\eta_{2k}\hat{x}_{2k} - \gamma_{2k} r_{2k}}{\gamma_{1,k+1}}.$$

---

## 4. Phased Execution Roadmap (1-Week+ Sprint Plan)

### Phase 1: Mathematical Verification & Raw OCMR Proof-of-Concept (COMPLETED 2026-12-08 — GO GATE PASSED!)
- [x] **1.1 Unit-test exact complex Stein divergence** for $\eta_{\text{GD}}^*$ on $\mathbb{C}^{m\times n}$ (`tests/test_complex_vamp.py`: `3.6e-11` to `4.3e-10` relative error vs. exact finite-diff Jacobian trace; 4/4 tests passing).
- [x] **1.2 Downloaded 4 raw multi-field multi-coil OCMR cine scans** (`0.55T Free.Max`, `1.5T Avanto`, `1.5T Sola`, `3.0T Prisma`) + pure-`h5py` ISMRMRD loader (`src/inr4d/data/ocmr.py`) + coil pre-whitening with outer-corner scalar variance calibration (caught & fixed a `12.7x` Siemens noise-prescan ADC gain mismatch on `1.5T Sola`!) + Walsh sensitivity maps + g-factor estimator (`src/inr4d/recon/multicoil.py`).
- [x] **1.3 Implemented Complex Multi-Coil `LLR-GD-FISTA` & `LLR-GD-VAMP`** (with Proposition 1 closed-form SENSE trace $\alpha_2 = 1 - \frac{1}{R_{\text{eff}}}\frac{\gamma_w}{\gamma_w+\gamma_2}$) + complex multi-coil baselines (`Zero-Filled`, `k-t Linear`, `Otazo L+S`, `LLR-FISTA` at 3 $\lambda$s, `SURE-LLR FISTA`).
- [x] **1.4 GO / NO-GO GATE #1 PASSED (4 real multi-field OCMR scanners, true $R_{\text{eff}} = 4.0\times, 8.0\times$, VISTA mask):**
  - **4-Field Mean at $R=4.0\times$:** Zero-Filled `25.95 dB` | Otazo L+S `38.84 dB` | k-t Linear `39.44 dB` | SURE-LLR `40.45 dB` | Oracle BART `LLR-FISTA` (`lam=0.005`) `40.49 dB` | **Proposed `LLR-GD-FISTA` (0 tuning): `40.90 dB` (`+0.41 dB` vs oracle BART, `+0.45 dB` vs SURE-LLR, `+2.06 dB` vs Otazo L+S, `8.2s` CPU / `<0.15s` GPU)**.
  - **4-Field Mean at $R=8.0\times$:** Zero-Filled `22.47 dB` | Otazo L+S `33.40 dB` | k-t Linear `35.88 dB` | SURE-LLR `36.75 dB` | Oracle BART `LLR-FISTA` `36.98 dB` | **Proposed `LLR-GD-FISTA` (0 tuning): `38.19 dB` (WINS 4/4 SCANNERS: `37.68 / 39.17 / 39.87 / 36.03 dB`; `+1.21 dB` vs oracle BART, `+1.44 dB` vs SURE-LLR, `+4.79 dB` vs Otazo L+S, HFEN `0.139` vs `0.174`)**.
  - **Honest VAMP vs FISTA Finding:** `LLR-GD-VAMP` adds up to `+0.52 dB` over FISTA at $R=4\times$ (`41.22` vs `40.70 dB` on `1.5T Avanto`), but at $R=8\times$ structured non-Gaussian aliasing breaks VAMP's Gaussianity assumption and causes instability on high-SNR `1.5T Sola` / `3.0T Prisma`, whereas **Complex Pre-Whitened g-Factor `LLR-GD-FISTA`** is unconditionally stable (0/8 divergences), 2× faster, and dominates all 4 field strengths!
- [x] **1.5 Sanity Check #2 COMPLETED:** 10-ms periodic FFT filter (`|LV EF| 2.48 pp`, `LV_rough 0.0326`) nearly matches 2,500-step 4D INR Fusion (`2.35 pp`, `0.0316`) on 6 local held-out ACDC scans — confirming we drop 4D INR Fusion from the TMI manuscript.

### Phase 2: Full Raw Multi-Coil Multi-Field Siemens OCMR Benchmark (Upgraded Post-External-Audit — Ready for Publication-Locked Kaggle Run)
- [x] **2.1 External Adversarial Audit of Phase 2 (ChatGPT + NVIDIA, 2026-12-09) — ALL 8 Fixes Verified Locally:**
  1. **Fixed Broken Single-Coil "Proposition 1" in `LLR-GD-VAMP` (Flaw A — Game Changer!):** Replaced binary single-coil trace formula with exact batched **2-probe Rademacher Hutchinson trace** $\alpha_2 = \frac{\gamma_2}{PN}\sum_j \mathrm{Re}\langle b_j, q_j\rangle$ for multi-coil $(\gamma_w A^H A + \gamma_2 I)^{-1}$. Eliminates all high-SNR `R=8x/12x` blowups, eliminates heuristic $v_{\text{eff}} = \sigma_w^2/\sqrt{R_{\text{eff}}}$, and makes `use_g_map=True` physically exact!
     - **Local 3-Field Verified Proof (Tight Dynamic Heart ROI, Multi-Coil RSS, 9/9 wins over fair `SURE-LLR`):**
       - `0.55T Free.Max`: `35.57 / 34.44 / 33.03 dB` (`+1.29 / +1.49 / +1.30 dB` vs fair `SURE-LLR` at `R=4x/8x/12x`).
       - `1.5T Sola`: `41.04 / 38.10 / 35.39 dB` (`+0.77 / +1.66 / +1.52 dB` vs fair `SURE-LLR`).
       - `3.0T Prisma`: `36.56 / 32.28 / 29.43 dB` (`+1.00 / +1.28 / +0.22 dB` vs fair `SURE-LLR`; 3/3 `#1` over `GD-FISTA`!).
  2. **Outer Readout `|k_x|` Noise Calibration (Flaw E):** Uses outer 10% readout `|k_x|` across ALL acquired `k_y` lines (`5,130–10,032` samples even at `R=12x`, vs `414` in 4 corners).
  3. **100% Fair Classical Parity (Flaw C):** Identical `kt_linear` warm-start, `max_iter=30`, identical cycle-spin seed; fixed Otazo L+S Alg. 1 (unit composite step instead of double subtraction); fair `SURE-LLR` (`30 it, use_g_map=False`); noise-calibrated `LLR-FISTA` (`default c=0.45` + per-$R$ val-tuned `oracle c*(R)` on disjoint 4-scan SAX val split); density-compensated `Zero-Filled`.
  4. **Non-Strawman DL Comparators:** Fixed canonical VBC SVD global phase (`0.0001 rad` diff, `13.4x` lower loss) + scaled `UnrolledVarNet2Dt` training to up to **28 high-field LAX scans** (`15sola + 30pris`, zero overlap with SAX test!) + added scan-specific unsupervised **`ZS-SSL`** (Yaman et al. *MRM* 2022) on stratified subset (`3/field`).
  5. **Gauge-Invariant Metrics & Honest Scope (Flaw D):** Multi-coil RSS in **Tight Dynamic-Energy Heart ROI (36%×36%)** + Full-FOV PSNR + SSIM + $x$-$t$ temporal SSIM + HFEN + Phase MAE; separate primary tables for `High-Field (1.5T/3.0T)` vs `Low-Field (0.55T)`; honest **single-vendor multi-field Siemens** framing with `6 fov=ali` scans explicitly documented as excluded from single-map SENSE primary analysis.
- [x] **2.2 Publication-Locked Kaggle GPU Run COMPLETED (`n = 36` Strictly Held-Out `fov=noa` SAX Scans, `118.7 min` on T4 GPU, extracted to `results/phase2_ocmr_multifield/`):**
  - **Cohort:** `36` strictly held-out `fov=noa` SAX scans (`21` High-Field `1.5T/3.0T` + `15` Low-Field `0.55T Free.Max`; `8` `fov=ali` scans explicitly excluded for single-map SENSE scope). Supervised `UnrolledVarNet2Dt` trained to convergence on **`28` high-field LAX scans** (final loss **`0.0339`**). Oracle BART LLR val-tuned per $R$ on disjoint 4-scan SAX val split (`c* = 0.25` for `4x, 8x, 12x`). Scan-specific **`ZS-SSL`** evaluated on stratified `n = 9` subset (`3/field`).
  - **Verified Headline Results (`all_test`, `n = 36`, Tight Dynamic Heart ROI 36%×36%, Gauge-Invariant Multi-Coil RSS, Holm–Bonferroni vs Flagship `LLR-GD-VAMP`):**
    - **`R4x_vista`:** **`LLR-GD-VAMP` `32.50 dB` (`#1`)** vs `UnrolledVarNet2Dt` `32.47` (`p=0.74`) | `LLR-GD-FISTA` `32.45` (`25/36, p=0.020`) | `LLR-GD-VAMP (no g-map)` `32.46` (`29/36, p=1.34e-3`) | `Oracle BART LLR` `32.43` (`26/36, p=1.75e-3`) | `CS k-t` `31.95` (`+0.55 dB, 33/36, p=1.22e-8`) | **Fair `SURE-LLR` `31.63` (`+0.88 dB, 35/36=97%, p=6.98e-10, d=+2.59`)** | Fixed `Otazo L+S` `31.15` (`+1.35 dB, 36/36=100%, p=2.91e-10`).
    - **`R8x_vista` (OOD):** **`LLR-GD-VAMP` `30.81 dB` (`#1` PSNR, `#1` SSIM `0.883`, `#1` x-t SSIM `0.860`, `#1` HFEN `0.199`)** vs `LLR-GD-FISTA` `30.48` (`+0.32 dB, p=0.044`) | **`UnrolledVarNet2Dt` `30.34` (`+0.47 dB, 28/36=78%, p=2.61e-3, d=+0.54`)** | `Oracle BART LLR` `30.25` (`+0.56 dB, 34/36=94%, p=1.33e-7, d=+1.36`) | **Fair `SURE-LLR` `29.56` (`+1.25 dB, 35/36=97%, p=1.30e-7, d=+1.91`)** | Fixed `Otazo L+S` `29.35` (`+1.46 dB, 34/36, p=2.62e-9`).
    - **`R12x_vista` (Extreme OOD):** `LLR-GD-FISTA` `29.45 dB` | **`LLR-GD-VAMP` `29.34 dB` (`#1` x-t SSIM `0.811`)** vs **`UnrolledVarNet2Dt` `28.55` (`+0.79 dB, 33/36=92%, p=1.74e-6, d=+1.19`)** | `Oracle BART LLR` `28.87` (`+0.47 dB, 33/36=92%, p=1.03e-5`) | **Fair `SURE-LLR` `28.08` (`+1.27 dB, 33/36=92%, p=5.89e-8, d=+1.45`)**.
    - **`R4x_vd` (OOD Trajectory):** **`LLR-GD-VAMP` `32.07 dB` (`#1` PSNR, `#1` SSIM `0.903`, `#1` HFEN `0.148`)** vs `LLR-GD-FISTA` `31.92` (`+0.16 dB, p=1.85e-3`) | `Oracle BART LLR` `31.85` (`+0.23 dB, 36/36=100%, p=2.91e-10`) | **`UnrolledVarNet2Dt` `31.80` (`+0.28 dB, 29/36=81%, p=3.19e-4`)** | **Fair `SURE-LLR` `31.20` (`+0.88 dB, 34/36=94%, p=7.80e-8`)**.
    - **`zs_ssl_subset` (`n = 9`, 3/field):** `LLR-GD-VAMP` beats scan-specific **`ZS-SSL` on `9/9 (100%)` scans in ALL 4 REGIMES** (`+1.24 / +2.71 / +2.10 / +1.65 dB`, all Holm `p = 0.043`) while running `2.7×` faster (`8.5 s` vs `23.0 s`)!

### Phase 3: Large-Scale Downstream Clinical & Non-Circular Physics QC (Days 5–6, Kaggle GPU)
- [ ] **3.1 Physically realistic complex multi-coil ACDC (`n=50` disjoint test, excluding `patient051`) + M&Ms-1 & M&Ms-2 (`n >= 150`, per-vendor `n >= 15`)** with synthetic smooth + flow phase, 8–12 Biot–Savart coils, circular complex Gaussian noise (SNR 20 & 30 dB), true $R_{\text{eff}} = 4\times, 8\times$.
- [ ] **3.2 Strong Segmentation Backbone (`nnU-Net` + `CardiacUNet2D`):** Evaluate LV/MYO/RV ED & ES Dice, HD95, `|LV EF err|`, `|RV EF err|`, Bland–Altman LoA.
- [ ] **3.3 Non-Circular Physics QC Audit (`n >= 150`):** Compute high-frequency MYO mass roughness, slack-constrained KL mass-projection cost ($\epsilon$ calibrated on training GT), LV–RV stroke volume mismatch, entropy, and k-space residual on **unmodified** segmentations. Report **AUROC, AUPRC, Sensitivity @ 95% Spec** with **nested CV** and **DeLong tests**.

### Phase 4: Publication-Grade Figures & IEEE TMI Manuscript (Day 7+)
- [ ] Pre-registered primary endpoints (`cross-vendor |LV EF err|` & `MYO Dice` at `R=4x`), paired Wilcoxon + **Holm–Bonferroni**, 1,000× bootstrap 95% CIs, Cohen's $d$.
- [ ] Visually verified 300-DPI IEEE TMI vector figures + STE80-polished LaTeX manuscript.

---

## 5. Hard Stop Rules (Non-Negotiable)
- **NO** `noise_std = 0` in any clinical/recon table.
- **NO** Hermitian magnitude-only k-t presented as $R=4\times$.
- **NO** `patient051` in any held-out test set.
- **NO** cross-vendor generalization claim with per-vendor $n < 15$.
- **NO** p-value without 95% bootstrap CI and Holm–Bonferroni correction.
- **NO** QC metric evaluated on outputs that explicitly optimized that QC metric.
- **NO** claiming "exact MP optimality" without Onsager decorrelation + noise pre-whitening + g-factor normalization + numerical verification of the Stein divergence.
