"""Compressione di immagini tramite la DCT2.

Progetto 2 - Metodi del Calcolo Scientifico, AA 2025-2026.

Moduli:
    dct_naive   - DCT2 "fatta in casa" tramite matrice D (costo O(N^3))
    dct_fast    - DCT2 della libreria (scipy.fft, basata su FFT, O(N^2 log N))
    compression - compressione a blocchi tipo JPEG (senza quantizzazione)
"""

from .dct_naive import compute_D, dct1_naive, dct2_naive, idct2_naive
from .dct_fast import dct2_fast, idct2_fast
from .compression import compress_image, compress_block

__all__ = [
    "compute_D",
    "dct1_naive",
    "dct2_naive",
    "idct2_naive",
    "dct2_fast",
    "idct2_fast",
    "compress_image",
    "compress_block",
]
