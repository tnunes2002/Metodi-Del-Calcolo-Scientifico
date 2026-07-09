"""Mini-libreria di solutori iterativi per sistemi lineari con matrici SPD.

Progetto 1 alternativo - Metodi del Calcolo Scientifico, AA 2025-2026.

Metodi implementati (tutti scritti a mano, senza usare i solutori di SciPy):
    - Jacobi
    - Gauss-Seidel
    - Gradiente
    - Gradiente coniugato

scipy.sparse e' usata SOLO come struttura dati per matrici e vettori.
"""

from .solvers import (
    IterativeSolver,
    Jacobi,
    GaussSeidel,
    Gradient,
    ConjugateGradient,
    Result,
    SOLVERS,
)
from .io_utils import load_matrix, build_rhs, exact_solution, MatrixInfo

__all__ = [
    "IterativeSolver",
    "Jacobi",
    "GaussSeidel",
    "Gradient",
    "ConjugateGradient",
    "Result",
    "SOLVERS",
    "load_matrix",
    "build_rhs",
    "exact_solution",
    "MatrixInfo",
]
