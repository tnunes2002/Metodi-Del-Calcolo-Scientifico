"""Lettura matrici Matrix Market (.mtx) e utilita' per la validazione.

Procedura standard di validazione (dal progetto):
  step 1) x_e = [1, 1, ..., 1]      (soluzione esatta)
  step 2) b   = A x_e               (termine noto)
  step 3) risolvere A x = b con i metodi iterativi
  step 4) confrontare x con x_e (errore relativo), iterazioni, tempo.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_array, sparray


@dataclass
class MatrixInfo:
    """Diagnostica strutturale di una matrice (utile per la relazione)."""

    name: str
    n: int
    nnz: int
    symmetric: bool
    diag_positive: bool
    diag_dominant: bool          # dominanza diagonale (debole) per righe
    min_diag: float
    max_diag: float

    def describe(self) -> str:
        return (
            f"{self.name}: n={self.n}, nnz={self.nnz}, "
            f"simmetrica={self.symmetric}, diag>0={self.diag_positive}, "
            f"dom.diag={self.diag_dominant}, "
            f"diag in [{self.min_diag:.3g}, {self.max_diag:.3g}]"
        )


def load_matrix(path: str) -> csr_array:
    """Carica un file .mtx e restituisce una csr_array in doppia precisione.

    Robusto rispetto al banner non standard ``%MatrixMarket`` (un solo '%')
    presente nei file forniti: lo standard richiede ``%%MatrixMarket`` e il
    parser di SciPy rifiuta la variante con un solo '%'. In tal caso il banner
    viene corretto al volo, senza modificare il file su disco.
    """
    with open(path, "r") as f:
        first = f.readline()
        rest = f.read()

    stripped = first.lstrip()
    if stripped.startswith("%%"):
        fixed_first = first                      # gia' conforme
    elif stripped.startswith("%MatrixMarket"):
        fixed_first = "%" + first                # aggiunge il secondo '%'
    else:
        raise ValueError(f"{path}: banner Matrix Market non riconosciuto")

    source = io.StringIO(fixed_first + rest)
    A = mmread(source)               # COO sparse (numerazione 1-based gestita)
    A = csr_array(A, dtype=float)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"La matrice non e' quadrata: shape={A.shape}")
    return A


def exact_solution(n: int) -> np.ndarray:
    """x_e = [1, 1, ..., 1]^T."""
    return np.ones(n, dtype=float)


def build_rhs(A: sparray, xe: np.ndarray) -> np.ndarray:
    """b = A x_e."""
    return csr_array(A) @ xe


def relative_error(x: np.ndarray, xe: np.ndarray) -> float:
    """||x - xe||_2 / ||xe||_2."""
    return float(np.linalg.norm(x - xe) / np.linalg.norm(xe))


def inspect_matrix(A: sparray, name: str = "A") -> MatrixInfo:
    """Calcola la diagnostica strutturale (test economici, niente autovalori)."""
    A = csr_array(A)
    n = A.shape[0]
    d = A.diagonal()

    # simmetria: confronto strutturale+numerico tollerante
    diff = (A - A.T)
    sym = float(abs(diff).max()) <= 1e-10 if diff.nnz else True

    # dominanza diagonale (debole) per righe: |a_ii| >= sum_{j!=i} |a_ij|
    abs_row_sum = np.asarray(abs(A).sum(axis=1)).ravel()
    off_diag_sum = abs_row_sum - np.abs(d)
    diag_dominant = bool(np.all(np.abs(d) >= off_diag_sum - 1e-12))

    return MatrixInfo(
        name=name,
        n=n,
        nnz=A.nnz,
        symmetric=bool(sym),
        diag_positive=bool(np.all(d > 0)),
        diag_dominant=diag_dominant,
        min_diag=float(d.min()),
        max_diag=float(d.max()),
    )
