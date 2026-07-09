"""Grafici riassuntivi per la relazione.

Per ogni matrice si producono tre grafici (scala logaritmica sull'asse y)
con in ascissa la tolleranza richiesta e una curva per ciascun metodo:
  * numero di iterazioni;
  * tempo di calcolo;
  * errore relativo.
"""

from __future__ import annotations

import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # backend non interattivo (salvataggio su file)
import matplotlib.pyplot as plt

_MARKERS = {"Jacobi": "o", "Gauss-Seidel": "s",
            "Gradiente": "^", "Gradiente coniugato": "d"}


def _series_by_method(rows, matrix):
    """Raggruppa i risultati di una matrice per metodo: tol -> valore."""
    data = defaultdict(lambda: {"tol": [], "iterations": [],
                                "time_s": [], "rel_error": []})
    for r in rows:
        if r["matrix"] != matrix:
            continue
        d = data[r["method"]]
        d["tol"].append(r["tol"])
        d["iterations"].append(r["iterations"])
        d["time_s"].append(r["time_s"])
        d["rel_error"].append(r["rel_error"])
    return data


def plot_matrix(rows, matrix, outdir):
    """Genera i tre grafici per una singola matrice e li salva in outdir."""
    os.makedirs(outdir, exist_ok=True)
    data = _series_by_method(rows, matrix)

    panels = [
        ("iterations", "numero di iterazioni", "iterazioni"),
        ("time_s", "tempo di calcolo [s]", "tempo"),
        ("rel_error", "errore relativo", "errore"),
    ]
    saved = []
    for key, ylabel, tag in panels:
        fig, ax = plt.subplots(figsize=(6, 4))
        for method, d in data.items():
            # ordina per tolleranza decrescente (1e-4 -> 1e-10)
            pts = sorted(zip(d["tol"], d[key]), key=lambda t: -t[0])
            # scarta i punti None (solver fallito, vedi run_all.py)
            pts = [p for p in pts if p[1] is not None]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.semilogy(xs, ys, marker=_MARKERS.get(method, "o"),
                        label=method)
        ax.set_xscale("log")
        ax.invert_xaxis()           # da tolleranza grande a piccola
        ax.set_xlabel("tolleranza")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{matrix} - {ylabel}")
        ax.grid(True, which="both", color="0.9")
        ax.legend()
        fig.tight_layout()
        path = os.path.join(outdir, f"{matrix}_{tag}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        saved.append(path)
    return saved


def plot_all(rows, matrices, outdir):
    saved = []
    for m in matrices:
        saved += plot_matrix(rows, m, outdir)
    return saved
