# End-to-End Zero-Label Clinical Pipeline (15 Strictly Held-Out Patients, R=4x)

All metrics computed with **ZERO manual labels at inference** (auto-crop, auto-segmentation, auto-ED/ES, auto-diagnosis).

## Cohort Mean Comparison (2D U-Net vs 4D Meta-INR Fusion on Full & 4x k-t MRI)

| pipeline | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ | Diagnosis Acc |
|---|---|---|---|---|---|---|---|
| `full_unet2d` | 0.963 | 0.879 | 0.930 | 3.06 | 5.31% | 0.0420 | 13/15 (87%) |
| `full_4d_fusion` | 0.963 | 0.877 | 0.927 | 3.06 | 4.82% | 0.0320 | 12/15 (80%) |
| `kt4x_zerofilled_unet2d` | 0.919 | 0.777 | 0.787 | 4.34 | 8.90% | 0.0906 | 13/15 (87%) |
| `kt4x_gd_pocs_unet2d` | 0.959 | 0.869 | 0.923 | 3.60 | 4.75% | 0.0473 | 13/15 (87%) |
| `kt4x_gd_pocs_4d_fusion` | 0.959 | 0.868 | 0.921 | 3.92 | 4.41% | 0.0397 | 13/15 (87%) |
