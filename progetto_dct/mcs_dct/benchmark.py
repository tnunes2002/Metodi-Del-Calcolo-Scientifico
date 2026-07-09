"""Parte 1: confronto dei tempi di esecuzione DCT2 fatta in casa vs libreria.

Si misurano i tempi di calcolo della DCT2 al crescere di N (matrici quadrate
N x N con elementi casuali) per:
  * la versione fatta in casa (matrice D, costo atteso ~ N^3);
  * la versione fast della libreria scipy.fft (FFT, costo atteso ~ N^2 log N).

I risultati sono riportati su un grafico in scala semilogaritmica sulle sole
ordinate (asse y), come richiesto dal progetto.
"""

from __future__ import annotations

import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dct_naive import dct2_naive, compute_D
from .dct_fast import dct2_fast


def _time_call(func, arg, repeats: int) -> float:
    """Tempo MEDIANO (s) su 'repeats' ripetizioni: piu' robusto del minimo
    rispetto agli outlier (es. interruzioni del SO, garbage collector)."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(arg)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def loglog_slopes(sizes, times):
    """Pendenze locali della curva in scala bi-logaritmica fra punti consecutivi:
    slope_i = log(t_{i+1}/t_i) / log(N_{i+1}/N_i)."""
    sizes = np.asarray(sizes, dtype=float)
    times = np.asarray(times, dtype=float)
    return np.diff(np.log(times)) / np.diff(np.log(sizes))


def fitted_exponent(sizes, times, n_min=256):
    """Esponente p del costo ~ N^p stimato con un fit ai minimi quadrati di
    log(t) vs log(N) sul tratto N >= n_min (dove l'asintotica e' piu' pulita e
    l'overhead a N piccolo non falsa la stima).

    Teoria: per un costo ~ N^p, log(t) = p*log(N) + cost, quindi la pendenza
    della retta di regressione e' p. Atteso ~3 per la DCT2 naive (O(N^3)) e ~2
    per la versione fast (O(N^2 log N))."""
    sizes = np.asarray(sizes, dtype=float)
    times = np.asarray(times, dtype=float)
    sel = sizes >= n_min
    if np.count_nonzero(sel) < 2:
        sel = slice(None)
    p, _ = np.polyfit(np.log(sizes[sel]), np.log(times[sel]), 1)
    return float(p)


# potenze di due: a N = 2^k la FFT usa il radix-2 puro e BLAS lavora su
# blocchi allineati, quindi i rapporti naive/fast oscillano meno
SIZES = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]


def run_single(kind: str, sizes=None, repeats: int = 5, seed: int = 0,
               time_limit: float | None = None, max_n: int | None = None):
    """Misura una sola implementazione ('naive' o 'fast') e restituisce
    (sizes, times). Default: le taglie di SIZES, tagliate a 'max_n'.

    Se una misura raggiunge 'time_limit' secondi il run si ferma li'
    (il punto oltre soglia viene comunque incluso)."""
    if kind == "naive":
        func = dct2_naive
    elif kind == "fast":
        func = dct2_fast
    else:
        raise ValueError(f"run_single: kind sconosciuto {kind!r}")
    if sizes is None:
        sizes = SIZES
    if max_n is not None:
        sizes = [n for n in sizes if n <= max_n]
    rng = np.random.default_rng(seed)

    done, times = [], []
    for N in sizes:
        A = rng.random((N, N))
        if kind == "naive":
            compute_D(N)                  # pre-costruisce/cache la matrice D
        # sulle taglie grandi una singola chiamata dura secondi: la varianza
        # relativa e' bassa e bastano meno ripetizioni
        if times and times[-1] > 10.0:
            r = 1
        elif N >= 3072:
            r = min(repeats, 3)
        else:
            r = repeats
        t = _time_call(func, A, r)
        done.append(N)
        times.append(t)
        print(f"[{kind:5s}] N={N:6d}  t={t:10.6f}s")
        if kind == "naive":
            # a N grande le matrici D in cache pesano gigabyte: si libera la
            # memoria fra una taglia e l'altra (dentro una taglia serve)
            compute_D.cache_clear()
        if time_limit is not None and t >= time_limit:
            print(f"\nStop: la DCT2 {kind} ha superato {time_limit:g}s "
                  f"(N={N}, {t:.1f}s)")
            break

    return done, np.array(times)


def print_comparison(sizes_naive, t_naive, sizes_fast, t_fast):
    """Rapporti naive/fast sulle N comuni ed esponenti del costo fittati."""
    sizes_naive = np.asarray(sizes_naive)
    sizes_fast = np.asarray(sizes_fast)
    common, i_n, i_f = np.intersect1d(sizes_naive, sizes_fast,
                                      return_indices=True)
    print("\n--- confronto sulle N comuni ---")
    for N, tn, tf in zip(common, np.asarray(t_naive)[i_n],
                         np.asarray(t_fast)[i_f]):
        print(f"N={N:6d}  naive={tn:10.6f}s   fast={tf:10.6f}s   "
              f"rapporto={tn / tf:8.1f}x")

    # esponente del costo ~ N^p stimato con fit ai minimi quadrati (N >= 256)
    p_naive = fitted_exponent(sizes_naive, t_naive)
    p_fast = fitted_exponent(sizes_fast, t_fast)
    print("\n--- esponente del costo ~ N^p (fit log-log su N >= 256) ---")
    print(f"naive: p ~ {p_naive:.2f}  (atteso 3; con BLAS la costante e' piccola")
    print(f"       e a N grande il calcolo diventa memory-bound)")
    print(f"fast : p ~ {p_fast:.2f}  (atteso 2, piu' precisamente N^2 log N)")


def run_benchmark(sizes=None, repeats: int = 5, seed: int = 0,
                  time_limit: float | None = None, max_n: int | None = None):
    """Benchmark combinato: naive (con stop a 'time_limit') e poi fast sulle
    stesse taglie. Restituisce (sizes, t_naive, t_fast)."""
    sizes, t_naive = run_single("naive", sizes=sizes, repeats=repeats,
                                seed=seed, time_limit=time_limit, max_n=max_n)
    _, t_fast = run_single("fast", sizes=sizes, repeats=repeats, seed=seed)
    print_comparison(sizes, t_naive, sizes, t_fast)
    return sizes, t_naive, t_fast


def save_times(path, sizes, times):
    """Salva (N, tempo) in un CSV a due colonne."""
    data = np.column_stack([np.asarray(sizes, dtype=float),
                            np.asarray(times, dtype=float)])
    np.savetxt(path, data, fmt=["%d", "%.9e"], delimiter=",",
               header="N,time_s", comments="")
    return path


def load_times(path):
    """Carica un CSV scritto da save_times -> (sizes, times)."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return data[:, 0].astype(int), data[:, 1]


def plot_benchmark(sizes_naive, t_naive, sizes_fast, t_fast, outpath):
    """Le due curve possono coprire taglie diverse (run separati)."""
    sizes_naive = np.asarray(sizes_naive, dtype=float)
    sizes_fast = np.asarray(sizes_fast, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))

    p_naive = fitted_exponent(sizes_naive, t_naive)
    p_fast = fitted_exponent(sizes_fast, t_fast)
    ax.semilogy(sizes_naive, t_naive, "o-",
                label=f"DCT2 fatta in casa (D f Dᵀ) — N^{p_naive:.1f}")
    ax.semilogy(sizes_fast, t_fast, "s-",
                label=f"DCT2 libreria (scipy.fft, FFT) — N^{p_fast:.1f}")

    # curve di riferimento, riscalate sull'ultimo punto per il confronto visivo
    ref_n3 = sizes_naive ** 3
    ref_n2logn = sizes_fast ** 2 * np.log2(sizes_fast)
    ax.semilogy(sizes_naive, ref_n3 / ref_n3[-1] * t_naive[-1], "k--",
                alpha=0.6, label=r"$\propto N^3$ (rif.)")
    ax.semilogy(sizes_fast, ref_n2logn / ref_n2logn[-1] * t_fast[-1], "k:",
                alpha=0.6, label=r"$\propto N^2 \log N$ (rif.)")

    ax.set_xlabel("N (dimensione del blocco N x N)")
    ax.set_ylabel("tempo [s] (scala log)")
    ax.set_title("Parte 1 - tempi DCT2: fatta in casa vs libreria")
    ax.grid(True, which="both", color="0.9")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath
