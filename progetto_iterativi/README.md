# Mini-libreria di solutori iterativi per sistemi lineari SPD

Progetto 1 (alternativo) — Metodi del Calcolo Scientifico, AA 2025/2026.

Claudio Marenghi (886178), Youness Karzal (879430).

Implementa, **scritti a mano**, quattro solutori iterativi per sistemi lineari
`A x = b` con `A` simmetrica e definita positiva (SPD):

1. metodo di **Jacobi**;
2. metodo di **Gauss-Seidel**;
3. metodo del **Gradiente**;
4. metodo del **Gradiente coniugato**.

`scipy.sparse` è usata **solo** come struttura dati per matrici e vettori
(prodotto matrice-vettore, estrazione diagonale, parte triangolare). Nessun
solutore di libreria (`spsolve`, `cg`, ecc.) è impiegato: ogni iterazione è
implementata esplicitamente. La sola forward-substitution di Gauss-Seidel è,
opzionalmente, accelerata con un kernel Numba scritto a mano (con fallback in
puro Python se Numba non è installato).

## Struttura

```
progetto_iterativi/
  mcs_iterative/
    __init__.py
    solvers.py        # IterativeSolver (base) + Jacobi/GaussSeidel/Gradient/ConjugateGradient
    io_utils.py       # lettura .mtx, controlli SPD, costruzione di b
    plotting.py       # grafici semilogaritmici per la relazione
  main.py             # eseguibile: applica i 4 metodi a (A, tol)
  run_all.py          # batteria completa: 4 matrici x 4 tolleranze
  inspect_matrices.py # diagnostica strutturale (simmetria, SPD, cond.)
  requirements.txt
  risultati/          # CSV + figure generati da run_all.py
```

Le matrici di test (`spa1.mtx`, `spa2.mtx`, `vem1.mtx`, `vem2.mtx`) sono nella
cartella `../tracce teoria/dati`.

## Requisiti implementati (dal testo del progetto)

- Tutti i metodi partono da `x0 = 0`.
- Criterio d'arresto: `||A x_k - b|| / ||b|| < tol`.
- Arresto di sicurezza e segnalazione di non-convergenza se `k > maxIter`
  (`maxIter = 20000`, non inferiore al minimo richiesto).
- **Limitazione alle matrici SPD** (come da traccia): `solve` valida la
  matrice in ingresso e alza `numpy.linalg.LinAlgError` — come farebbe una
  libreria (es. il Cholesky di SciPy) — se la matrice non è quadrata, non è
  simmetrica o ha elementi diagonali non positivi (`require_spd` in
  `solvers.py`). La definita positività piena non si verifica a priori
  (costerebbe più che risolvere il sistema): Gradiente e Gradiente coniugato
  la controllano in corso d'opera e alzano `LinAlgError` se incontrano una
  curvatura non positiva (`r^T A r <= 0` / `p^T A p <= 0`, impossibile per
  A SPD).
- Procedura di validazione: `x_e = [1, ..., 1]`, `b = A x_e`, calcolo di
  errore relativo `||x_k - x_e|| / ||x_e||`, numero di iterazioni e tempo.
- Tolleranze testate: `1e-4, 1e-6, 1e-8, 1e-10`.

## Uso

Creare l'ambiente e installare le dipendenze:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Eseguire i 4 metodi su una singola matrice e tolleranza:

```powershell
.\.venv\Scripts\python main.py "..\tracce teoria\dati\vem1.mtx" 1e-8
```

Eseguire l'intera batteria e generare CSV + grafici:

```powershell
.\.venv\Scripts\python run_all.py
```

Il tempo di ciascuna combinazione è la mediana di più ripetizioni (5 sotto
0.2s, 3 fra 0.2 e 2s, 1 oltre i 2s): sulle combinazioni più rapide una
singola misura è troppo soggetta al rumore del sistema operativo per essere
affidabile. Iterazioni ed errore relativo sono invece deterministici e
provengono da un'unica esecuzione.

## Nota sul formato .mtx

I file forniti usano un banner non standard `%MatrixMarket` (un solo `%`)
invece di `%%MatrixMarket`. Il loader (`io_utils.load_matrix`) corregge il
banner al volo, senza modificare i file su disco.
