"""Eseguibile della mini-libreria (requisito (c) del progetto).

Input:
    - una matrice A simmetrica e definita positiva in formato .mtx
    - una tolleranza tol

Applica tutti e quattro i metodi iterativi (Jacobi, Gauss-Seidel, Gradiente,
Gradiente coniugato) al sistema A x = b con b = A x_e e x_e = [1, ..., 1], e
riporta a schermo per ciascun metodo: errore relativo rispetto a x_e, numero
di iterazioni e tempo di calcolo.

Uso:
    python main.py <matrice.mtx> <tol> [--maxiter N]

Esempio:
    python main.py ../dati/vem1.mtx 1e-8
"""

import argparse
import sys

from numpy.linalg import LinAlgError

from mcs_iterative.io_utils import (
    load_matrix, exact_solution, build_rhs, relative_error, inspect_matrix,
)
from mcs_iterative.solvers import SOLVERS, _HAS_NUMBA, require_spd, warmup_numba


def run(matrix_path: str, tol: float, max_iter: int = 20000,
        verbose: bool = True):
    if not _HAS_NUMBA:
        print("ATTENZIONE: Numba non disponibile: Gauss-Seidel usa il "
              "fallback in puro Python (~100 volte piu' lento).")
    warmup_numba()   # evita di misurare la compilazione JIT nel primo run
    A = load_matrix(matrix_path)
    require_spd(A)   # fail-fast: la libreria e' limitata alle matrici SPD
    n = A.shape[0]
    xe = exact_solution(n)
    b = build_rhs(A, xe)

    info = inspect_matrix(A, name=matrix_path)

    if verbose:
        print(info.describe())
        
        print(f"  tol = {tol:g}, max_iter = {max_iter}\n")
        header = f"{'Metodo':<22}{'iter':>8}{'tempo [s]':>14}" \
                 f"{'err. relativo':>16}{'res. relativo':>16}{'conv.':>8}"
        print(header)
        print("-" * len(header))

    results = []
    for solver_cls in SOLVERS.values():
        solver = solver_cls(tol=tol, max_iter=max_iter)
        try:
            res = solver.solve(A, b)
            res.rel_error = relative_error(res.x, xe)
        except (LinAlgError, ZeroDivisionError, FloatingPointError) as e:
            if verbose:
                print(f"{solver.name:<22}  --- fallito: {e}")
            continue
        results.append(res)
        if verbose:
            conv = "si" if res.converged else "NO"
            print(f"{res.method:<22}{res.iterations:>8}"
                  f"{res.elapsed:>14.4f}{res.rel_error:>16.3e}"
                  f"{res.residual:>16.3e}{conv:>8}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Solutori iterativi per matrici SPD sparse (.mtx)."
    )
    parser.add_argument("matrix", help="percorso del file .mtx")
    parser.add_argument("tol", type=float, help="tolleranza (es. 1e-8)")
    parser.add_argument("--maxiter", type=int, default=20000,
                        help="numero massimo di iterazioni (default 20000)")
    args = parser.parse_args(argv)

    try:
        run(args.matrix, args.tol, max_iter=args.maxiter)
    except (LinAlgError, FileNotFoundError, ValueError) as e:
        print(f"ERRORE: {args.matrix}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
