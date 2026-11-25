# Retrospective k-t Undersampled Cine-MRI Benchmark: patient051

## Acceleration R = 4x (effective 4.00x)

| method | PSNR heart (dB) | PSNR crop (dB) | SSIM | temp. err x1e3 | gain vs zero-filled | time (s) |
|---|---|---|---|---|---|---|
| zero_filled_ifft | 26.42 | 26.29 | 0.722 | 4.19 | +0.00 dB | 0.1 |
| kt_linear_interp | 29.98 | 33.63 | 0.932 | 2.64 | +3.56 dB | 0.3 |
| gavish_donoho_pocs | 31.68 | 35.02 | 0.947 | 2.24 | +5.26 dB | 20.3 |
| otazo_L_plus_S | 30.04 | 33.87 | 0.937 | 2.56 | +3.62 dB | 46.1 |
| kspace_kplanes_inr | 26.31 | 26.56 | 0.717 | 4.08 | -0.12 dB | 803.5 |

## Acceleration R = 8x (effective 6.50x)

| method | PSNR heart (dB) | PSNR crop (dB) | SSIM | temp. err x1e3 | gain vs zero-filled | time (s) |
|---|---|---|---|---|---|---|
| zero_filled_ifft | 25.24 | 25.04 | 0.651 | 3.40 | +0.00 dB | 0.1 |
| kt_linear_interp | 25.64 | 26.93 | 0.736 | 3.28 | +0.40 dB | 0.2 |
| gavish_donoho_pocs | 25.75 | 27.19 | 0.743 | 3.23 | +0.51 dB | 22.2 |
| otazo_L_plus_S | 25.66 | 27.16 | 0.743 | 3.27 | +0.42 dB | 47.3 |
| kspace_kplanes_inr | 24.35 | 24.59 | 0.604 | 3.43 | -0.89 dB | 770.4 |

