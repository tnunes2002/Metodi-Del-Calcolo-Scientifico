"""Ispezione preliminare delle matrici di test (diagnostica strutturale + SPD)."""

import os
import numpy as np
from scipy.sparse.linalg import eigsh

from mcs_iterative.io_utils import load_matrix, inspect_matrix

DATA = os.path.join(os.path.dirname(__file__), "..", "tracce teoria", "dati")
MATRICES = ["spa1.mtx", "spa2.mtx", "vem1.mtx", "vem2.mtx"]


def main():
    for fname in MATRICES:
        path = os.path.join(DATA, fname)
        A = load_matrix(path)
        info = inspect_matrix(A, name=fname)
        print(info.describe())
        if info.symmetric:
            try:
                lmin = float(eigsh(A, k=1, which="SA",
                                   return_eigenvectors=False, maxiter=5000)[0])
                lmax = float(eigsh(A, k=1, which="LA",
                                   return_eigenvectors=False, maxiter=5000)[0])
                spd = lmin > 0
                cond = lmax / lmin if lmin > 0 else float("inf")
                print(f"    autovalori: min={lmin:.4g}, max={lmax:.4g}, "
                      f"SPD={spd}, cond_2~={cond:.4g}")
            except Exception as e:  # eigsh puo' non convergere
                print(f"    autovalori: stima fallita ({e})")
        print()


if __name__ == "__main__":
    main()
