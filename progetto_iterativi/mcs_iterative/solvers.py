"""Solutori iterativi per sistemi lineari A x = b con A simmetrica definita positiva.

Tutti i metodi:
  * partono dal vettore nullo x0 = 0  (requisito (b) del progetto);
  * si arrestano quando il residuo relativo  ||A x_k - b|| / ||b|| < tol;
  * si arrestano comunque (segnalando non-convergenza) se  k > max_iter.

NOTA: e' vietato usare i solutori gia' pronti di SciPy. Qui usiamo le sole
strutture dati di scipy.sparse (prodotto matrice-vettore, diagonale, ecc.):
ogni iterazione e' implementata esplicitamente.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.linalg import LinAlgError
from scipy.sparse import csr_array, sparray

# Forward-substitution accelerata con Numba se disponibile (resta un kernel
# scritto a mano: NON usa solutori di libreria). Fallback in puro Python.
try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):      # uso: @njit
            return args[0]

        def deco(f):                        # uso: @njit(cache=True)
            return f
        return deco


@njit(cache=True)
def _forward_substitution_csr(indptr, indices, data, rhs, n):
    """Risolve (D+L) y = rhs con L = tril(A) in formato CSR (riga per riga).

    Nelle righe CSR ordinate per colonna l'elemento diagonale (j == i) e' il
    piu' grande, quindi l'ultimo della riga.
    """
    y = np.empty(n)
    for i in range(n):
        s = rhs[i]
        diag = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            if j < i:
                s -= data[k] * y[j]
            else:
                diag = data[k]
        y[i] = s / diag
    return y


def require_spd(A: sparray) -> None:
    """Verifica di ammissibilita': la libreria e' limitata alle matrici SPD.

    Come farebbe una libreria (es. il Cholesky di SciPy), alza LinAlgError
    sulle violazioni verificabili a costo basso PRIMA di iterare:
      * matrice quadrata;
      * simmetria:      max|A - A^T| <= 1e-10 * max|A|;
      * diagonale > 0   (condizione necessaria per la definita positivita').

    La definita positivita' piena non viene verificata a priori (calcolare
    lambda_min costerebbe piu' che risolvere il sistema): Gradiente e CG la
    controllano in corso d'opera, alzando LinAlgError se incontrano una
    curvatura non positiva (r^T A r <= 0 oppure p^T A p <= 0).
    """
    if A.shape[0] != A.shape[1]:
        raise LinAlgError(f"la matrice non e' quadrata: shape={A.shape}")

    diff = abs(A - A.T)
    if diff.nnz:
        scale = float(abs(A).max()) if A.nnz else 1.0
        if float(diff.max()) > 1e-10 * max(scale, 1.0):
            raise LinAlgError("la matrice non e' simmetrica: impossibile "
                              "applicare i metodi per matrici SPD")

    if np.any(A.diagonal() <= 0.0):
        raise LinAlgError("la matrice ha elementi diagonali non positivi: "
                          "non e' definita positiva")


@dataclass
class Result:
    """Esito di una risoluzione iterativa."""

    method: str
    x: np.ndarray            # soluzione approssimata x_k
    iterations: int          # numero di iterazioni effettuate
    elapsed: float           # tempo di calcolo [s]
    residual: float          # residuo relativo finale ||A x_k - b|| / ||b||
    converged: bool          # True se raggiunta la tolleranza entro max_iter
    rel_error: float | None = None   # errore relativo ||x_k - x_e|| / ||x_e||

    def as_row(self) -> dict:
        """Riga pronta per tabelle/CSV."""
        return {
            "method": self.method,
            "iterations": self.iterations,
            "time_s": self.elapsed,
            "rel_residual": self.residual,
            "rel_error": self.rel_error,
            "converged": self.converged,
        }


class IterativeSolver(ABC):
    """Classe base astratta: implementa il ciclo iterativo comune.

    Le sottoclassi definiscono solo:
      * ``name``        : nome leggibile del metodo;
      * ``_prepare``    : pre-calcoli dipendenti dalla sola matrice A;
      * ``_step``       : un singolo aggiornamento dell'iterata.

    Il template method ``solve`` si occupa di criterio d'arresto, conteggio
    iterazioni e cronometro, in modo uniforme per tutti i metodi.
    """

    name: str = "iterative"

    def __init__(self, tol: float = 1e-8, max_iter: int = 20000):
        if tol <= 0:
            raise ValueError("tol deve essere positiva")
        if max_iter < 20000:
            # il progetto richiede max_iter non inferiore a 20000
            max_iter = 20000

        self.tol = float(tol)
        self.max_iter = int(max_iter)

    # --- da specializzare nelle sottoclassi -----------------------------
    def _prepare(self, A: sparray) -> None:
        """Pre-calcoli che dipendono solo da A (es. estrazione diagonale)."""

    @abstractmethod
    def _step(self, A: sparray, b: np.ndarray, x: np.ndarray,
              r: np.ndarray, state: dict) -> np.ndarray:
        """Restituisce la nuova iterata x_{k+1}.

        ``r = b - A x`` (residuo corrente) e ``state`` (dizionario di lavoro,
        utile p.es. al gradiente coniugato per conservare la direzione) sono
        forniti per evitare ricalcoli.
        """

    # --- ciclo comune ----------------------------------------------------
    def solve(self, A: sparray, b: np.ndarray) -> Result:
        A = csr_array(A)              # formato ottimale per A @ x
        require_spd(A)                # la libreria accetta solo matrici SPD
        b = np.asarray(b, dtype=float).ravel()
        n = b.shape[0]

        bnorm = np.linalg.norm(b)
        if bnorm == 0.0:
            # sistema banale: soluzione nulla
            return Result(self.name, np.zeros(n), 0, 0.0, 0.0, True)

        t0 = perf_counter()           # include _prepare (es. tril di Gauss-Seidel)
        self._prepare(A)
        state: dict = {}

        x = np.zeros(n)               # x0 = 0  (requisito del progetto)
        r = b - A @ x                 # = b
        nit = 0
        rel_res = np.linalg.norm(r) / bnorm

        while rel_res >= self.tol and nit < self.max_iter:
            x = self._step(A, b, x, r, state)
            r = b - A @ x
            rel_res = np.linalg.norm(r) / bnorm
            nit += 1
        elapsed = perf_counter() - t0

        converged = rel_res < self.tol
        return Result(self.name, x, nit, elapsed, float(rel_res), converged)


class Jacobi(IterativeSolver):
    """Metodo di Jacobi:  x_{k+1} = x_k + D^{-1} (b - A x_k)."""

    name = "Jacobi"

    def _prepare(self, A: sparray) -> None:
        # diagonale > 0 gia' garantita da require_spd nel ciclo base
        self._inv_diag = 1.0 / A.diagonal()

    def _step(self, A, b, x, r, state):
        return x + self._inv_diag * r


class GaussSeidel(IterativeSolver):
    """Metodo di Gauss-Seidel:  x_{k+1} = x_k + (D+L)^{-1} (b - A x_k).

    Il sistema triangolare (D+L) y = r e' risolto con forward substitution
    scritta a mano sulla struttura CSR (non si usa spsolve di SciPy).
    """

    name = "Gauss-Seidel"

    def _prepare(self, A: sparray) -> None:
        # parte triangolare inferiore (diagonale inclusa), in righe CSR;
        # diagonale > 0 gia' garantita da require_spd nel ciclo base
        from scipy.sparse import tril

        L = csr_array(tril(A, k=0))
        L.sort_indices()             # colonne ordinate: diagonale = ultimo elem.
        self._indptr = L.indptr.astype(np.int64)
        self._indices = L.indices.astype(np.int64)
        self._data = np.ascontiguousarray(L.data, dtype=float)
        self._n = L.shape[0]

    def _step(self, A, b, x, r, state):
        # x_{k+1} = x_k + (D+L)^{-1} r,   con r = b - A x_k
        y = _forward_substitution_csr(
            self._indptr, self._indices, self._data, r, self._n
        )
        return x + y


class Gradient(IterativeSolver):
    """Metodo del Gradiente (steepest descent) per A SPD.

    alpha_k = (r_k^T r_k) / (r_k^T A r_k),   x_{k+1} = x_k + alpha_k r_k.
    """

    name = "Gradiente"

    def _step(self, A, b, x, r, state):
        Ar = A @ r
        denom = r @ Ar
        if denom <= 0.0:
            # per A SPD vale r^T A r > 0 per ogni r != 0
            raise LinAlgError("Gradiente: curvatura non positiva "
                              "(r^T A r <= 0): la matrice non e' definita "
                              "positiva")
        alpha = (r @ r) / denom
        return x + alpha * r


class ConjugateGradient(IterativeSolver):
    """Metodo del Gradiente Coniugato per A SPD.

    Implementazione classica; le direzioni p_k sono A-coniugate. Lo stato
    (direzione p e valore r^T r) e' conservato in ``state`` tra le iterazioni.

    NOTA sui costi: ogni iterazione esegue DUE prodotti matrice-vettore,
    uno qui (A p) e uno nel ciclo base di ``solve``, che ricalcola il residuo
    vero r = b - A x per il criterio d'arresto ||A x - b|| / ||b|| richiesto
    dalla traccia (lo stesso vale per ``Gradient``: A r + A x).
    """

    name = "Gradiente coniugato"

    def _step(self, A, b, x, r, state):
        if "p" not in state:
            # prima iterazione: direzione = residuo
            state["p"] = r.copy()
            state["rs_old"] = r @ r

        p = state["p"]
        rs_old = state["rs_old"]

        Ap = A @ p
        curv = p @ Ap
        if curv <= 0.0:
            # per A SPD vale p^T A p > 0 per ogni p != 0
            raise LinAlgError("Gradiente coniugato: curvatura non positiva "
                              "(p^T A p <= 0): la matrice non e' definita "
                              "positiva")
        alpha = rs_old / curv
        x_new = x + alpha * p

        # residuo aggiornato in forma ricorsiva (coerente col ciclo base,
        # che comunque ricalcola r = b - A x per il criterio d'arresto)
        r_new = r - alpha * Ap
        rs_new = r_new @ r_new
        beta = rs_new / rs_old

        state["p"] = r_new + beta * p
        state["rs_old"] = rs_new
        return x_new


def warmup_numba() -> None:
    """Forza la compilazione JIT di Gauss-Seidel su un sistema minuscolo,
    cosi' da non contaminare la misura dei tempi del primo caso reale."""
    A = csr_array(np.array([[2.0, 1.0], [1.0, 2.0]]))   # SPD (autovalori 1, 3)
    GaussSeidel(tol=1e-8).solve(A, np.array([3.0, 3.0]))


# registro dei metodi nell'ordine richiesto dal progetto (1)-(4)
SOLVERS = {
    "jacobi": Jacobi,
    "gauss_seidel": GaussSeidel,
    "gradient": Gradient,
    "conjugate_gradient": ConjugateGradient,
}
