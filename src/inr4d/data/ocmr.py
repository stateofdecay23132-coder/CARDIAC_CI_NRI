"""Pure-h5py loader for OCMR (Open-Access Multi-Coil k-Space Cardiac Cine MRI) ISMRMRD .h5 files.

Reads raw multi-coil complex k-space [C, Ky, Kx, T] and scanner noise-prescan lines
(ISMRMRD_ACQ_IS_NOISE_MEASUREMENT, bit 18) directly via `h5py` + `xml.etree.ElementTree`,
without requiring the C++ `ismrmrd` extension. Automatically removes 2x readout oversampling
in image space (matching standard clinical Siemens reconstruction) while preserving exact
complex phase, multi-coil geometry, and thermal noise statistics.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import h5py
import numpy as np


ISMRMRD_ACQ_IS_NOISE_MEASUREMENT = 1 << 18


@dataclass
class OCMRSlice:
    kspace: np.ndarray                 # [C, Ky, Kx, T] complex64 (pe_axis = 0 is Ky!)
    noise_samples: np.ndarray | None   # [C, N_noise] complex64 (if scanner noise prescan present)
    meta: dict                         # scanner, field_T, coils, raw_shape, rel_noise_bw, etc.


def _xml_text(root: ET.Element, tag_suffix: str, default: str = "") -> str:
    for el in root.iter():
        if el.tag.endswith(tag_suffix) and el.text:
            return el.text.strip()
    return default


def load_ocmr_h5(
    path: str,
    slice_idx: int = 0,
    rep_idx: int = 0,
    set_idx: int = 0,
    crop_readout_oversampling: bool = True,
) -> OCMRSlice:
    """Load one 2D+t multi-coil cardiac cine slice from an OCMR ISMRMRD HDF5 file.

    Returns k-space ordered as `[C, Ky, Kx, T]` (`complex64`), where axis 1 (`Ky`) is the
    phase-encoding axis (so 1D Cartesian undersampling masks along axis 0 of `[H, W, T]`
    sample complete readout lines cleanly!).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as f:
        xml_raw = f["dataset"]["xml"][0]
        xml_str = xml_raw.decode("utf-8", errors="replace") if isinstance(xml_raw, bytes) else str(xml_raw)
        root = ET.fromstring(xml_str)

        scanner = _xml_text(root, "systemModel", "Unknown")
        vendor = _xml_text(root, "systemVendor", "Siemens")
        field_t = float(_xml_text(root, "systemFieldStrength_T", "0.0") or 0.0)
        rel_bw = float(_xml_text(root, "relativeReceiverNoiseBandwidth", "0.793") or 0.793)

        dset = f["dataset"]["data"]
        heads = dset["head"]
        flags = heads["flags"]
        is_noise = (flags & ISMRMRD_ACQ_IS_NOISE_MEASUREMENT) != 0

        # Extract noise prescan lines if present
        noise_rows = np.where(is_noise)[0]
        noise_samples = None
        if len(noise_rows) > 0:
            chunks = []
            for r in noise_rows:
                nc = int(heads["active_channels"][r])
                ns = int(heads["number_of_samples"][r])
                arr = dset[r]["data"].view(np.complex64).reshape(nc, ns)
                chunks.append(arr)
            noise_samples = np.concatenate(chunks, axis=1).astype(np.complex64)

        # Extract image acquisition lines for target slice / repetition / set
        img_rows = np.where(~is_noise)[0]
        idx = heads["idx"]
        sel = [
            int(r) for r in img_rows
            if int(idx["slice"][r]) == slice_idx
            and int(idx["repetition"][r]) == rep_idx
            and int(idx["set"][r]) == set_idx
        ]
        if not sel:
            raise ValueError(f"No acquisition lines found for slice={slice_idx}, rep={rep_idx}, set={set_idx} in {path}")

        n_coils = int(heads["active_channels"][sel[0]])
        n_kx = int(heads["number_of_samples"][sel[0]])
        kys = np.array([int(idx["kspace_encode_step_1"][r]) for r in sel], dtype=int)
        phs = np.array([int(idx["phase"][r]) for r in sel], dtype=int)
        n_ky = int(kys.max()) + 1
        n_ph = int(phs.max()) + 1

        # Accumulate & average across averages (if multiple averages exist, e.g. avg=2 in 3T Prisma)
        k_acc = np.zeros((n_coils, n_ky, n_kx, n_ph), dtype=np.complex128)
        counts = np.zeros((n_ky, n_ph), dtype=np.int32)
        for r, ky, ph in zip(sel, kys, phs):
            nc_r = int(heads["active_channels"][r])
            ns_r = int(heads["number_of_samples"][r])
            if nc_r != n_coils or ns_r != n_kx:
                continue
            line = dset[r]["data"].view(np.complex64).reshape(nc_r, ns_r)
            k_acc[:, ky, :, ph] += line
            counts[ky, ph] += 1

        k_raw = (k_acc / np.maximum(counts[None, :, None, :], 1)).astype(np.complex64)
        # Note: if noise prescan exists and multiple averages were averaged, noise variance scales by 1/avg_count
        avg_factor = float(np.median(counts[counts > 0])) if np.any(counts > 0) else 1.0

    # Remove standard 2x Siemens readout oversampling (in readout image space, then back to k-space)
    # Preserves ortho FFT scaling and exact complex multi-coil k-space statistics along Kx!
    raw_shape = tuple(k_raw.shape)
    if crop_readout_oversampling and n_kx >= 256 and (n_kx % 2 == 0):
        # 1D centered ortho IFFT along readout axis (axis=2 = Kx)
        x_ro = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(k_raw, axes=2), axis=2, norm="ortho"), axes=2)
        c0 = n_kx // 4
        c1 = c0 + n_kx // 2
        x_crop = x_ro[:, :, c0:c1, :]
        # Back to centered ortho k-space along readout (preserve noise variance scale)
        k_out = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x_crop, axes=2), axis=2, norm="ortho"), axes=2).astype(np.complex64)
        if noise_samples is not None:
            # Noise variance in cropped readout k-space matches original per-sample variance (up to 1/avg_factor)
            noise_samples = (noise_samples / np.sqrt(max(avg_factor, 1.0))).astype(np.complex64)
    else:
        k_out = k_raw
        if noise_samples is not None and avg_factor > 1.0:
            noise_samples = (noise_samples / np.sqrt(avg_factor)).astype(np.complex64)

    # Also account for relativeReceiverNoiseBandwidth (Kellman & McVeigh, MRM 2005):
    # Noise prescan samples have effective variance scaled by 1/rel_bw relative to imaging dwell
    if noise_samples is not None and 0.1 < rel_bw < 1.5:
        noise_samples = (noise_samples * np.sqrt(rel_bw)).astype(np.complex64)

    return OCMRSlice(
        kspace=k_out,
        noise_samples=noise_samples,
        meta={
            "file": os.path.basename(path),
            "vendor": vendor,
            "scanner": scanner,
            "field_T": field_t,
            "coils": n_coils,
            "raw_shape": raw_shape,
            "shape": tuple(k_out.shape),
            "avg_factor": avg_factor,
            "rel_noise_bw": rel_bw,
            "has_noise_prescan": noise_samples is not None,
        },
    )
