# Matrix Theory & Upgraded INR Benchmark: patient051

## A. Intensity Outlier & Normalisation Audit (ACDC)

| patient | vmax | p99.5 | heart p99 | vmax / p99.5 | heart dynamic range fraction |
|---|---|---|---|---|---|
| patient015 | 255 | 153 | 150 | 1.67x | 58.8% |
| patient016 | 255 | 240 | 236 | 1.06x | 92.5% |
| patient017 | 255 | 149 | 122 | 1.71x | 47.8% |
| patient018 | 255 | 175 | 162 | 1.46x | 63.5% |
| patient019 | 255 | 166 | 170 | 1.54x | 66.7% |
| patient020 | 255 | 255 | 117 | 1.00x | 45.9% |
| patient021 | 4055 | 656 | 300 | 6.18x | 7.4% |
| patient022 | 2040 | 695 | 752 | 2.94x | 36.9% |
| patient023 | 864 | 360 | 368 | 2.40x | 42.6% |
| patient024 | 2198 | 825 | 799 | 2.66x | 36.4% |
| patient025 | 1703 | 330 | 319 | 5.16x | 18.7% |
| patient026 | 711 | 286 | 303 | 2.49x | 42.6% |
| patient027 | 819 | 334 | 322 | 2.45x | 39.3% |
| patient028 | 867 | 277 | 230 | 3.13x | 26.5% |
| patient029 | 2062 | 362 | 322 | 5.70x | 15.6% |
| patient030 | 1438 | 332 | 330 | 4.33x | 22.9% |
| patient031 | 604 | 254 | 238 | 2.38x | 39.4% |
| patient032 | 1295 | 340 | 320 | 3.81x | 24.7% |
| patient033 | 559 | 358 | 339 | 1.56x | 60.6% |
| patient034 | 255 | 177 | 146 | 1.44x | 57.3% |
| patient035 | 255 | 216 | 182 | 1.18x | 71.4% |
| patient036 | 255 | 146 | 154 | 1.75x | 60.4% |
| patient037 | 255 | 154 | 124 | 1.66x | 48.6% |
| patient038 | 255 | 255 | 244 | 1.00x | 95.7% |
| patient039 | 255 | 233 | 144 | 1.09x | 56.5% |
| patient040 | 255 | 249 | 170 | 1.02x | 66.7% |
| patient041 | 255 | 225 | 171 | 1.13x | 67.1% |
| patient042 | 3191 | 419 | 398 | 7.62x | 12.5% |
| patient043 | 255 | 255 | 141 | 1.00x | 55.3% |
| patient044 | 2256 | 377 | 320 | 5.98x | 14.2% |
| patient045 | 255 | 255 | 206 | 1.00x | 80.8% |
| patient046 | 255 | 227 | 184 | 1.12x | 72.2% |
| patient047 | 255 | 255 | 213 | 1.00x | 83.5% |
| patient048 | 255 | 216 | 134 | 1.18x | 52.5% |
| patient049 | 1514 | 393 | 404 | 3.85x | 26.7% |
| patient050 | 858 | 322 | 327 | 2.66x | 38.1% |
| patient051 | 255 | 173 | 160 | 1.47x | 62.7% |

## B. Controlled Rician Noise Rejection (Golub & Van Loan Methods)

Clean scan Casorati spectrum: Shannon effective rank = **6.73**, 95% energy rank = **12**, 99% energy rank = **22**, Gavish-Donoho rank = **14**, MP-PCA rank = **29**.

### rician_sigma_0.04

| method | PSNR heart (dB) | PSNR crop (dB) | SSIM | rank / ranks | time (s) |
|---|---|---|---|---|---|
| noisy_input | 27.96 | 27.83 | 0.764 | 30 | 0.00 |
| gavish_donoho_hard | 29.86 | 31.53 | 0.895 | 5 | 0.63 |
| gavish_donoho_shrink | 30.38 | 32.23 | 0.916 | 12 | 0.63 |
| mppca_shrink | 30.31 | 31.68 | 0.897 | 22 | 0.65 |
| rpca_L_only | 24.94 | 28.54 | 0.869 | 9 | 11.80 |
| hosvd_tucker_gd | 22.02 | 22.30 | 0.512 | [33, 33, 3, 5] | 1.48 |

### rician_sigma_0.08

| method | PSNR heart (dB) | PSNR crop (dB) | SSIM | rank / ranks | time (s) |
|---|---|---|---|---|---|
| noisy_input | 22.03 | 21.90 | 0.515 | 30 | 0.00 |
| gavish_donoho_hard | 25.74 | 26.62 | 0.804 | 2 | 0.50 |
| gavish_donoho_shrink | 26.45 | 27.05 | 0.834 | 10 | 0.53 |
| mppca_shrink | 26.20 | 26.70 | 0.808 | 15 | 0.48 |
| rpca_L_only | 23.27 | 24.68 | 0.788 | 9 | 12.69 |
| hosvd_tucker_gd | 21.42 | 21.47 | 0.464 | [21, 20, 3, 3] | 1.43 |

## C. Hidden-Frame E2 (stride=4): Matrix Baselines vs Upgraded Neural Fields

| method | PSNR heart (dB) | PSNR crop (dB) | SSIM | temp. err x1e3 | train PSNR | params | time (s) |
|---|---|---|---|---|---|---|---|
| linear_interp | 29.23 | 33.74 | 0.941 | 3.41 | - | - | 0.1 |
| kt_pca_svd_periodic_spline | 29.02 | 33.39 | 0.937 | 3.45 | - | - | 0.5 |
| kt_pca_gavish_donoho | 27.42 | 32.18 | 0.920 | 4.24 | - | - | 0.1 |
| svt_matrix_completion | 28.00 | 32.69 | 0.928 | 3.74 | - | - | 25.2 |
| siren_baseline | 27.97 | 31.02 | 0.877 | 3.92 | 31.87 | 198,913 | 157.1 |
| blend_siren_baseline | 29.27 | 33.19 | 0.929 | 3.42 | - | - | 0.0 |
| siren_periodic_varpro_reg | 28.43 | 30.83 | 0.867 | 3.68 | 31.86 | 199,169 | 234.2 |
| blend_siren_periodic_varpro_reg | 29.49 | 33.18 | 0.927 | 3.33 | - | - | 0.0 |
| lowrank_siren_r8 | 27.22 | 29.60 | 0.852 | 4.49 | 33.09 | 200,785 | 160.0 |
| blend_lowrank_siren_r8 | 28.85 | 32.47 | 0.920 | 3.61 | - | - | 0.0 |
| kplanes_4d | 25.63 | 27.69 | 0.755 | 4.32 | 28.10 | 191,553 | 78.1 |
| blend_kplanes_4d | 28.17 | 31.42 | 0.893 | 3.58 | - | - | 0.0 |
| wire_gabor | 27.32 | 29.48 | 0.820 | 3.93 | 30.00 | 199,169 | 411.1 |
| blend_wire_gabor | 29.06 | 32.52 | 0.914 | 3.42 | - | - | 0.0 |

## D. SIREN Weight-Matrix SVD Compression (models/patient051/field.pt)

| setting | params | compression | PSNR heart (dB) | delta heart (dB) |
|---|---|---|---|---|
| full (uncompressed) | 198,913 | 1.00x | 32.37 | +0.00 |
| SVD energy 99.5% | 198,913 | 1.00x | 32.37 | +0.00 |
| SVD energy 99% | 198,913 | 1.00x | 32.37 | +0.00 |
| SVD energy 95% | 198,913 | 1.00x | 32.37 | +0.00 |
| SVD rank 96 | 149,761 | 1.33x | 19.55 | -12.82 |
| SVD rank 64 | 100,609 | 1.98x | 16.78 | -15.59 |
| SVD rank 32 | 51,457 | 3.87x | 13.58 | -18.79 |
