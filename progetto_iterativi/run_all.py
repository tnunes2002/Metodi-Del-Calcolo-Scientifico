"""Batteria completa di validazione (procedura standard del progetto).

Esegue i quattro metodi iterativi su spa1, spa2, vem1, vem2 per le tolleranze
tol = [1e-4, 1e-6, 1e-8, 1e-10], raccoglie iterazioni / tempo / errore relativo
e produce:
  * una tabella riassuntiva su schermo;
  * un file CSV con tutti i risultati  (risultati/risultati.csv);
  * i grafici per la relazione           (risultati/figure/).
"""

import csv
import os

import numpy as np
from numpy.linalg import LinAlgError
from scipy.sparse.linalg import eigsh

from mcs_iterative.io_utils import (
    load_matrix, exact_solution, build_rhs, relative_error, inspect_matrix,
)
from mcs_iterative.solvers import SOLVERS, warmup_numba
from mcs_iterative import plotting

HERE = os.path.dirname(__file__)
# i dati (spa*.mtx, vem*.mtx) sono in MCS/tracce teoria/dati
DATA = os.path.join(HERE, "..", "tracce teoria", "dati")
OUTDIR = os.path.join(HERE, "risultati")
FIGDIR = os.path.join(OUTDIR, "figure")

MATRICES = ["spa1.mtx", "spa2.mtx", "vem1.mtx", "vem2.mtx"]
TOLS = [1e-4, 1e-6, 1e-8, 1e-10]
MAX_ITER = 20000


def estimate_cond(A):
    """Stima il numero di condizionamento k(A) = lambda_max / lambda_min per A
    SPD, calcolando gli autovalori estremi con eigsh (metodo di Krylov, parente
    industriale del metodo delle potenze/inverse della teoria - Parte 7).

    Serve a stimare il limite teorico sull'errore (Parte 2):
        ||x - x_e|| / ||x_e||  <=  k(A) * residuo relativo.
    """
    try:
        lmax = float(eigsh(A, k=1, which="LA", return_eigenvectors=False,
                           maxiter=5000)[0])
        lmin = float(eigsh(A, k=1, which="SA", return_eigenvectors=False,
                           maxiter=5000)[0])
        if lmin <= 0:
            return float("nan")
        return lmax / lmin
    except Exception:
        return float("nan")


def timed_solve(solver_cls, tol, A, b, max_iter, fast_repeats=5):
    """Risolve piu' volte e restituisce il tempo MEDIANO, piu' robusto al
    rumore di misura (jitter dello scheduler del SO, boost/throttling della
    CPU) rispetto a una singola chiamata con perf_counter: sulle combinazioni
    piu' veloci (pochi millisecondi, es. Gradiente coniugato sulle vem) quel
    rumore e' una frazione consistente del tempo totale e puo' rendere il
    tempo non monotono rispetto alle iterazioni.

    Iterazioni, residuo ed errore sono deterministici (stesso input, stesso
    algoritmo): si prendono dalla prima esecuzione. Solo il tempo viene
    ricalcolato come mediana.

    Il numero di ripetizioni si adatta al costo della prima misura, come nel
    benchmark della DCT (mcs_dct/benchmark.py): poche ripetizioni bastano
    quando il tempo e' gia' lungo (bassa varianza relativa), ne servono di
    piu' quando e' cortissimo.
    """
    solver = solver_cls(tol=tol, max_iter=max_iter)
    res = solver.solve(A, b)
    if res.elapsed > 2.0:
        repeats = 1
    elif res.elapsed > 0.2:
        repeats = 3
    else:
        repeats = fast_repeats
    times = [res.elapsed]
    for _ in range(repeats - 1):
        times.append(solver.solve(A, b).elapsed)
    res.elapsed = float(np.median(times))
    return res


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    warmup_numba()

    rows = []
    infos = {}
    for fname in MATRICES:
        name = os.path.splitext(fname)[0]
        A = load_matrix(os.path.join(DATA, fname))
        infos[name] = inspect_matrix(A, name=name)
        cond = estimate_cond(A)
        n = A.shape[0]
        xe = exact_solution(n)
        b = build_rhs(A, xe)
        print(f"\n=== {infos[name].describe()} ===")
        print(f"    cond(A) ~ {cond:.3e}  (errore atteso <= cond * residuo)")

        for tol in TOLS:
            for key, solver_cls in SOLVERS.items():
                try:
                    res = timed_solve(solver_cls, tol, A, b, MAX_ITER)
                    res.rel_error = relative_error(res.x, xe)
                    # limite teorico sull'errore (Parte 2): k(A) * residuo rel.
                    err_bound = cond * res.residual
                    row = {"matrix": name, "tol": tol, **res.as_row(),
                           "cond": cond, "err_bound": err_bound}
                except (LinAlgError, ZeroDivisionError, FloatingPointError) as e:
                    row = {"matrix": name, "tol": tol, "method": solver_cls.name,
                           "iterations": None, "time_s": None,
                           "rel_residual": None, "rel_error": None,
                           "converged": False, "cond": cond, "err_bound": None}
                    print(f"  [tol={tol:g}] {solver_cls.name}: fallito ({e})")
                rows.append(row)
                conv = "si" if row["converged"] else "NO"
                it = row["iterations"]
                tm = row["time_s"]
                err = row["rel_error"]
                eb = row["err_bound"]
                print(f"  [tol={tol:.0e}] {row['method']:<22} "
                      f"iter={str(it):>6}  t={tm if tm is None else f'{tm:8.3f}'}s  "
                      f"err={err if err is None else f'{err:.3e}'}  "
                      f"bound={eb if eb is None else f'{eb:.3e}'}  conv={conv}")

    # --- salvataggio CSV ---
    csv_path = os.path.join(OUTDIR, "risultati.csv")
    fields = ["matrix", "tol", "method", "iterations", "time_s",
              "rel_residual", "rel_error", "converged", "cond", "err_bound"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV salvato in: {csv_path}")

    # --- grafici ---
    names = [os.path.splitext(m)[0] for m in MATRICES]
    saved = plotting.plot_all(rows, names, FIGDIR)
    print(f"Generati {len(saved)} grafici in: {FIGDIR}")


if __name__ == "__main__":
    main()
