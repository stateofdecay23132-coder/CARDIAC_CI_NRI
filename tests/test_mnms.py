"""Unit tests for M&Ms / M&Ms-2 multi-vendor loader and label remapping."""

import os

import nibabel as nib
import numpy as np

from inr4d.data.mnms import find_mnms_cases, load_mnms_case, remap_mnms_to_acdc, select_stratified_cases


def test_mnms_label_remap():
    # M&Ms: 1=LV, 2=MYO, 3=RV -> ACDC: 1=RV, 2=MYO, 3=LV
    x = np.array([0, 1, 2, 3], dtype=np.int16)
    y = remap_mnms_to_acdc(x)
    np.testing.assert_array_equal(y, np.array([0, 3, 2, 1], dtype=np.int16))


def test_find_and_load_mnms1_and_mnms2(tmp_path):
    # Create synthetic M&Ms (2020) case
    d1 = tmp_path / "mnms1" / "A0S9V9"
    d1.mkdir(parents=True)
    vol = np.random.default_rng(0).uniform(0, 200, (16, 16, 4, 10)).astype(np.float32)
    gt4 = np.zeros((16, 16, 4, 10), dtype=np.int16)
    gt4[4:12, 4:12, :, 0] = 1   # LV (larger -> ED = 0)
    gt4[6:10, 6:10, :, 4] = 1   # LV (smaller -> ES = 4)
    gt4[2:4, 2:4, :, 0] = 3     # RV in M&Ms -> becomes 1 in ACDC
    gt4[2:4, 2:4, :, 4] = 3
    aff = np.diag([1.5, 1.5, 10.0, 1.0])
    nib.save(nib.Nifti1Image(vol, aff), str(d1 / "A0S9V9_sa.nii.gz"))
    nib.save(nib.Nifti1Image(gt4, aff), str(d1 / "A0S9V9_sa_gt.nii.gz"))
    (tmp_path / "mnms1" / "info.csv").write_text(
        "External code,VendorName,Centre,Pathology,ED,ES\nA0S9V9,Philips,2,HCM,0,4\n",
        encoding="utf-8",
    )

    # Create synthetic M&Ms-2 (2021) case
    d2 = tmp_path / "mnms2" / "001"
    d2.mkdir(parents=True)
    nib.save(nib.Nifti1Image(vol, aff), str(d2 / "001_SA_CINE.nii.gz"))
    nib.save(nib.Nifti1Image(vol[..., 0], aff), str(d2 / "001_SA_ED.nii.gz"))
    nib.save(nib.Nifti1Image(vol[..., 4], aff), str(d2 / "001_SA_ES.nii.gz"))
    nib.save(nib.Nifti1Image(gt4[..., 0], aff), str(d2 / "001_SA_ED_gt.nii.gz"))
    nib.save(nib.Nifti1Image(gt4[..., 4], aff), str(d2 / "001_SA_ES_gt.nii.gz"))
    (tmp_path / "mnms2" / "dataset_information.csv").write_text(
        "SUBJECT_CODE,VENDOR,DISEASE,ED,ES\n001,GE,DCM,0,4\n",
        encoding="utf-8",
    )

    cases = find_mnms_cases(str(tmp_path), require_gt=True)
    assert len(cases) == 2
    sel = select_stratified_cases(cases, per_vendor=1)
    assert len(sel) == 2

    for c in cases:
        v4, g_ed, g_es, ed, es = load_mnms_case(c, remap_to_acdc=True)
        assert v4.data.shape == (16, 16, 4, 10)
        assert ed == 0 and es == 4
        assert (g_ed == 3).sum() > (g_es == 3).sum()  # remapped LV=3
        assert (g_ed == 1).sum() > 0                  # remapped RV=1
