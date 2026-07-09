"""DCT2 della libreria (versione fast, basata su FFT).

Si usa scipy.fft con type=2 e norm='ortho': con questa normalizzazione SciPy
applica internamente l'ortogonalizzazione (orthogonalize=True di default per
norm='ortho'), ottenendo esattamente la stessa DCT-II ortonormale della
versione fatta in casa (matrice D). Cosi' i due metodi sono confrontabili.

Costo: O(N^2 log N) per un blocco N x N (FFT), contro O(N^3) della naive.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn, dct


def dct2_fast(f: np.ndarray) -> np.ndarray:
    """DCT2 (bidimensionale) tramite scipy.fft.dctn, ortonormale."""
    return dctn(np.asarray(f, dtype=float), type=2, norm="ortho")


def idct2_fast(c: np.ndarray) -> np.ndarray:
    """IDCT2 (bidimensionale) tramite scipy.fft.idctn, ortonormale."""
    return idctn(np.asarray(c, dtype=float), type=2, norm="ortho")


def dct1_fast(x: np.ndarray) -> np.ndarray:
    """DCT-II monodimensionale ortonormale (per il caso test della relazione)."""
    return dct(np.asarray(x, dtype=float), type=2, norm="ortho")
