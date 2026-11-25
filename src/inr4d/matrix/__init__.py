"""Matrix and tensor decomposition tools inspired by Golub & Van Loan (Matrix Computations)."""

from inr4d.matrix.decompositions import (
    HOSVDResult,
    LSResult,
    SVDTruncateResult,
    fold,
    from_casorati,
    gavish_donoho_denoise,
    gavish_donoho_hard_coeff,
    hosvd_denoise,
    marchenko_pastur_median,
    mode_product,
    mppca_denoise,
    rpcal_plus_s,
    spectral_profile,
    svt_temporal_completion,
    to_casorati,
    unfold,
)
from inr4d.matrix.weights import LowRankLinear, analyse_siren_weights, compress_siren_svd

__all__ = [
    "SVDTruncateResult",
    "LSResult",
    "HOSVDResult",
    "LowRankLinear",
    "to_casorati",
    "from_casorati",
    "marchenko_pastur_median",
    "gavish_donoho_hard_coeff",
    "gavish_donoho_denoise",
    "mppca_denoise",
    "rpcal_plus_s",
    "unfold",
    "fold",
    "mode_product",
    "hosvd_denoise",
    "svt_temporal_completion",
    "spectral_profile",
    "analyse_siren_weights",
    "compress_siren_svd",
]
