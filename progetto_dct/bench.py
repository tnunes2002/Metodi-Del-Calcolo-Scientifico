"""Entry point della Parte 1: benchmark DCT2 naive vs fast.

Le taglie N sono le potenze di due da 8 a 32768 (vedi SIZES in benchmark.py);
ci si ferma prima con --maxN (tetto su N) o --time-limit (stop appena una
misura supera i secondi indicati).

Uso:
    python bench.py [all] [--time-limit 120] [--maxN ...] [--repeats 5]
    python bench.py naive [...]      # solo naive -> risultati/times_naive.csv
    python bench.py fast  [...]      # solo fast  -> risultati/times_fast.csv
    python bench.py plot             # unisce i due CSV: confronto + grafico

I run 'naive' e 'fast' sono indipendenti (limiti diversi, momenti diversi):
'plot' confronta i CSV salvati, anche se coprono taglie diverse.

Attenzione: la naive a N=32768 richiede ~20 minuti e ~32 GB di RAM.
Su una macchina normale conviene 'naive --maxN 16384' (comunque ~2-3 min
per l'ultimo punto) e lasciare 32768 alla sola fast.
"""

import argparse
import os
import sys

from mcs_dct.benchmark import (run_single, run_benchmark, print_comparison,
                               save_times, load_times, plot_benchmark)

HERE = os.path.dirname(__file__)
OUTDIR = os.path.join(HERE, "risultati")
CSV = {"naive": os.path.join(OUTDIR, "times_naive.csv"),
       "fast": os.path.join(OUTDIR, "times_fast.csv")}
PNG = os.path.join(OUTDIR, "benchmark_dct2.png")


def _add_run_args(p):
    p.add_argument("--time-limit", type=float, default=None,
                   help="ferma il run quando una misura supera questo tempo "
                        "in secondi (default: nessun limite)")
    p.add_argument("--maxN", type=int, default=None,
                   help="tetto opzionale sulla dimensione N")
    p.add_argument("--repeats", type=int, default=5,
                   help="ripetizioni per misura (default 5)")


def main():
    parser = argparse.ArgumentParser(description="Benchmark DCT2 naive vs fast.")
    sub = parser.add_subparsers(dest="cmd")
    for name in ("all", "naive", "fast"):
        _add_run_args(sub.add_parser(name))
    sub.add_parser("plot")

    # senza sottocomando (o con soli flag) il default e' 'all'
    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-"):
        argv = ["all"] + argv
    args = parser.parse_args(argv)

    os.makedirs(OUTDIR, exist_ok=True)

    if args.cmd in ("naive", "fast"):
        print(f"=== Parte 1: benchmark DCT2 ({args.cmd}) ===")
        sizes, times = run_single(args.cmd, repeats=args.repeats,
                                  time_limit=args.time_limit, max_n=args.maxN)
        out = save_times(CSV[args.cmd], sizes, times)
        print(f"\nTempi salvati in: {out}")
    elif args.cmd == "plot":
        for kind, path in CSV.items():
            if not os.path.exists(path):
                sys.exit(f"Manca {path}: esegui prima 'python bench.py {kind}'")
        sizes_n, t_naive = load_times(CSV["naive"])
        sizes_f, t_fast = load_times(CSV["fast"])
        print_comparison(sizes_n, t_naive, sizes_f, t_fast)
        out = plot_benchmark(sizes_n, t_naive, sizes_f, t_fast, PNG)
        print(f"\nGrafico salvato in: {out}")
    else:  # all
        print("=== Parte 1: benchmark DCT2 ===")
        sizes, t_naive, t_fast = run_benchmark(repeats=args.repeats,
                                               time_limit=args.time_limit,
                                               max_n=args.maxN)
        save_times(CSV["naive"], sizes, t_naive)
        save_times(CSV["fast"], sizes, t_fast)
        out = plot_benchmark(sizes, t_naive, sizes, t_fast, PNG)
        print(f"\nGrafico salvato in: {out}")


if __name__ == "__main__":
    main()
