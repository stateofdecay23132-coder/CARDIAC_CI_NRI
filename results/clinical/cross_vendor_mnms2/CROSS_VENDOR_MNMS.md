# External Zero-Shot Cross-Vendor Validation on M&Ms (12 Patients, R=4x)

**Model trained ONLY on ACDC (Siemens, Dijon) -> tested ZERO-SHOT (no fine-tuning, zero manual labels)** on unseen hospitals and MRI vendors.

## 1. Overall External Cohort (All Unseen Vendors Combined)

| pipeline | n | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ |
|---|---|---|---|---|---|---|---|
| `full_unet2d` | 12 | 0.934 | 0.811 | 0.889 | 6.81 | 6.01% | 0.0410 |
| `full_4d_fusion` | 12 | 0.934 | 0.808 | 0.890 | 5.97 | 5.70% | 0.0331 |
| `kt4x_zerofilled_unet2d` | 12 | 0.911 | 0.740 | 0.829 | 6.41 | 7.71% | 0.0610 |
| `kt4x_gd_pocs_unet2d` | 12 | 0.925 | 0.775 | 0.876 | 6.79 | 5.86% | 0.0373 |
| `kt4x_gd_pocs_4d_fusion` | 12 | 0.923 | 0.773 | 0.879 | 6.87 | 5.46% | 0.0329 |

## 2. Per-Vendor Generalisation Breakdown (Full 1x vs Naive 4x vs Full 4x System)

| vendor | pipeline | n | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ |
|---|---|---|---|---|---|---|---|---|
| **GE** | `full_unet2d` | 4 | 0.946 | 0.784 | 0.884 | 7.22 | 7.78% | 0.0451 |
| **GE** | `kt4x_zerofilled_unet2d` | 4 | 0.931 | 0.772 | 0.864 | 3.49 | 7.57% | 0.0548 |
| **GE** | `kt4x_gd_pocs_4d_fusion` | 4 | 0.937 | 0.782 | 0.892 | 7.19 | 7.07% | 0.0381 |
| **Philips** | `full_unet2d` | 4 | 0.947 | 0.849 | 0.909 | 7.43 | 3.57% | 0.0432 |
| **Philips** | `kt4x_zerofilled_unet2d` | 4 | 0.933 | 0.820 | 0.878 | 8.22 | 4.67% | 0.0699 |
| **Philips** | `kt4x_gd_pocs_4d_fusion` | 4 | 0.950 | 0.840 | 0.898 | 6.95 | 3.17% | 0.0332 |
| **Siemens** | `full_unet2d` | 4 | 0.910 | 0.799 | 0.875 | 5.79 | 6.67% | 0.0348 |
| **Siemens** | `kt4x_zerofilled_unet2d` | 4 | 0.869 | 0.628 | 0.746 | 7.52 | 10.88% | 0.0583 |
| **Siemens** | `kt4x_gd_pocs_4d_fusion` | 4 | 0.883 | 0.699 | 0.847 | 6.48 | 6.14% | 0.0275 |
