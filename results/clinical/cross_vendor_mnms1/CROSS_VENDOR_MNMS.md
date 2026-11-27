# External Zero-Shot Cross-Vendor Validation on M&Ms (20 Patients, R=4x)

**Model trained ONLY on ACDC (Siemens, Dijon) -> tested ZERO-SHOT (no fine-tuning, zero manual labels)** on unseen hospitals and MRI vendors.

## 1. Overall External Cohort (All Unseen Vendors Combined)

| pipeline | n | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ |
|---|---|---|---|---|---|---|---|
| `full_unet2d` | 20 | 0.925 | 0.797 | 0.866 | 5.73 | 5.42% | 0.0464 |
| `full_4d_fusion` | 20 | 0.925 | 0.798 | 0.868 | 5.82 | 4.97% | 0.0356 |
| `kt4x_zerofilled_unet2d` | 20 | 0.904 | 0.752 | 0.776 | 6.82 | 8.16% | 0.0724 |
| `kt4x_gd_pocs_unet2d` | 20 | 0.912 | 0.786 | 0.858 | 6.68 | 6.51% | 0.0493 |
| `kt4x_gd_pocs_4d_fusion` | 20 | 0.909 | 0.785 | 0.852 | 6.87 | 5.96% | 0.0401 |

## 2. Per-Vendor Generalisation Breakdown (Full 1x vs Naive 4x vs Full 4x System)

| vendor | pipeline | n | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ |
|---|---|---|---|---|---|---|---|---|
| **Canon** | `full_unet2d` | 5 | 0.910 | 0.804 | 0.849 | 3.74 | 3.67% | 0.0466 |
| **Canon** | `kt4x_zerofilled_unet2d` | 5 | 0.910 | 0.793 | 0.789 | 5.76 | 4.02% | 0.0680 |
| **Canon** | `kt4x_gd_pocs_4d_fusion` | 5 | 0.912 | 0.795 | 0.873 | 3.52 | 3.17% | 0.0306 |
| **GE** | `full_unet2d` | 5 | 0.946 | 0.832 | 0.864 | 4.46 | 3.88% | 0.0365 |
| **GE** | `kt4x_zerofilled_unet2d` | 5 | 0.932 | 0.788 | 0.781 | 3.97 | 6.12% | 0.0870 |
| **GE** | `kt4x_gd_pocs_4d_fusion` | 5 | 0.941 | 0.828 | 0.842 | 6.03 | 3.67% | 0.0377 |
| **Philips** | `full_unet2d` | 5 | 0.948 | 0.805 | 0.909 | 3.23 | 5.11% | 0.0469 |
| **Philips** | `kt4x_zerofilled_unet2d` | 5 | 0.942 | 0.775 | 0.850 | 1.95 | 6.76% | 0.0699 |
| **Philips** | `kt4x_gd_pocs_4d_fusion` | 5 | 0.931 | 0.795 | 0.896 | 5.42 | 4.90% | 0.0442 |
| **Siemens** | `full_unet2d` | 5 | 0.899 | 0.747 | 0.841 | 11.50 | 9.02% | 0.0556 |
| **Siemens** | `kt4x_zerofilled_unet2d` | 5 | 0.833 | 0.651 | 0.683 | 15.60 | 15.73% | 0.0645 |
| **Siemens** | `kt4x_gd_pocs_4d_fusion` | 5 | 0.852 | 0.721 | 0.798 | 12.51 | 12.11% | 0.0480 |
