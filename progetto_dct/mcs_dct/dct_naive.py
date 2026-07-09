"""DCT2 "fatta in casa" (come spiegata a lezione), basata sulla matrice DCT.

Si usa la DCT-II ortonormale: la matrice D di dimensione N x N ha elementi

    D[k, n] = alpha_k * cos( pi * k * (2n + 1) / (2N) ),    k, n = 0, ..., N-1

con  alpha_0 = sqrt(1/N)  e  alpha_k = sqrt(2/N)  per k >= 1.

Con questo scaling D e' ortogonale (D D^T = I), quindi:
    DCT2(f)  = D f D^T          (trasformata diretta)
    IDCT2(c) = D^T c D          (trasformata inversa)

La costruzione esplicita del prodotto matrice-matrice ha costo O(N^3): e'
proprio la versione "lenta" che il progetto chiede di confrontare con la
versione fast (FFT) della libreria.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def compute_D(N: int) -> np.ndarray:
    """Matrice della DCT-II ortonormale di dimensione N x N.

    Il risultato e' messo in cache: per uno stesso N (es. molti blocchi F x F)
    la matrice viene costruita una sola volta.
    """
    n = np.arange(N)
    k = n.reshape(-1, 1)
    D = np.cos(np.pi * k * (2 * n + 1) / (2 * N))
    alpha = np.full(N, np.sqrt(2.0 / N))
    alpha[0] = np.sqrt(1.0 / N)
    D *= alpha.reshape(-1, 1)
    return D


def dct1_naive(x: np.ndarray) -> np.ndarray:
    """DCT-II monodimensionale (per vettori o per colonne di una matrice)."""
    x = np.asarray(x, dtype=float)
    D = compute_D(x.shape[0])
    return D @ x


def dct2_naive(f: np.ndarray) -> np.ndarray:
    """DCT2 fatta in casa:  c = D f D^T  (equivale a DCT1 per colonne e righe)."""
    f = np.asarray(f, dtype=float)
    N = f.shape[0]
    if f.shape[1] != N:
        raise ValueError("dct2_naive: ci si aspetta un blocco quadrato")
    D = compute_D(N)
    return D @ f @ D.T


def idct2_naive(c: np.ndarray) -> np.ndarray:
    """IDCT2 fatta in casa:  f = D^T c D."""
    c = np.asarray(c, dtype=float)
    N = c.shape[0]
    if c.shape[1] != N:
        raise ValueError("idct2_naive: ci si aspetta un blocco quadrato")
    D = compute_D(N)
    return D.T @ c @ D
