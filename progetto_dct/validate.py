"""Verifica dello scaling della DCT2 contro i casi test del progetto.

Il PDF richiede esplicitamente di controllare che:
  1) la DCT2 del blocco 8x8 di test produca la matrice attesa;
  2) la DCT 1D della prima riga produca il vettore atteso.

Si verificano sia la versione fatta in casa (matrice D) sia quella della
libreria (scipy.fft), e che le due coincidano.
"""

import numpy as np

from mcs_dct.dct_naive import dct1_naive, dct2_naive
from mcs_dct.dct_fast import dct1_fast, dct2_fast

# blocco 8x8 di test (dal PDF)
BLOCK = np.array([
    [231,  32, 233, 161,  24,  71, 140, 245],
    [247,  40, 248, 245, 124, 204,  36, 107],
    [234, 202, 245, 167,   9, 217, 239, 173],
    [193, 190, 100, 167,  43, 180,   8,  70],
    [ 11,  24, 210, 177,  81, 243,   8, 112],
    [ 97, 195, 203,  47, 125, 114, 165, 181],
    [193,  70, 174, 167,  41,  30, 127, 245],
    [ 87, 149,  57, 192,  65, 129, 178, 228],
], dtype=float)

# DCT2 attesa (dal PDF), valori a 3 cifre significative
EXPECTED_DCT2 = np.array([
    [1.11e+03, 4.40e+01, 7.59e+01, -1.38e+02, 3.50e+00, 1.22e+02, 1.95e+02, -1.01e+02],
    [7.71e+01, 1.14e+02, -2.18e+01, 4.13e+01, 8.77e+00, 9.90e+01, 1.38e+02, 1.09e+01],
    [4.48e+01, -6.27e+01, 1.11e+02, -7.63e+01, 1.24e+02, 9.55e+01, -3.98e+01, 5.85e+01],
    [-6.99e+01, -4.02e+01, -2.34e+01, -7.67e+01, 2.66e+01, -3.68e+01, 6.61e+01, 1.25e+02],
    [-1.09e+02, -4.33e+01, -5.55e+01, 8.17e+00, 3.02e+01, -2.86e+01, 2.44e+00, -9.41e+01],
    [-5.38e+00, 5.66e+01, 1.73e+02, -3.54e+01, 3.23e+01, 3.34e+01, -5.81e+01, 1.90e+01],
    [7.88e+01, -6.45e+01, 1.18e+02, -1.50e+01, -1.37e+02, -3.06e+01, -1.05e+02, 3.98e+01],
    [1.97e+01, -7.81e+01, 9.72e-01, -7.23e+01, -2.15e+01, 8.13e+01, 6.37e+01, 5.90e+00],
])

# DCT 1D attesa della prima riga (dal PDF)
EXPECTED_DCT1_ROW0 = np.array([
    4.01e+02, 6.60e+00, 1.09e+02, -1.12e+02, 6.54e+01, 1.21e+02, 1.16e+02, 2.88e+01
])


def _report_sigfig(name, got, expected):
    """Confronto coerente col fatto che il PDF riporta i valori TRONCATI a 3
    cifre significative: l'errore ammesso e' fino a ~1 unita' nella terza cifra
    significativa, cioe' una tolleranza relativa di ~1e-2 (con un minimo
    assoluto per i coefficienti prossimi a zero)."""
    tol = 1.5e-2 * np.abs(expected) + 1e-2
    err = np.abs(got - expected)
    ok = bool(np.all(err <= tol))
    max_rel = np.max(err / (np.abs(expected) + 1e-12))
    print(f"[{'OK ' if ok else 'NO '}] {name}: err.rel.max = {max_rel:.2e} "
          f"(atteso < ~1.5e-2 per troncamento a 3 cifre)")
    return ok


def _report_abs(name, got, expected, atol):
    err = np.max(np.abs(got - expected))
    ok = err <= atol
    print(f"[{'OK ' if ok else 'NO '}] {name}: errore max = {err:.3g} "
          f"(tolleranza {atol:g})")
    return ok


def main():
    print("=== Verifica scaling DCT2 (casi test del progetto) ===")
    print("(il PDF riporta i valori troncati a 3 cifre significative)\n")

    c_naive = dct2_naive(BLOCK)
    c_fast = dct2_fast(BLOCK)
    r0_naive = dct1_naive(BLOCK[0])
    r0_fast = dct1_fast(BLOCK[0])

    results = []
    results.append(_report_sigfig("DCT2 naive vs attesa", c_naive, EXPECTED_DCT2))
    results.append(_report_sigfig("DCT2 fast  vs attesa", c_fast, EXPECTED_DCT2))
    results.append(_report_sigfig("DCT1 riga0 naive vs attesa",
                                  r0_naive, EXPECTED_DCT1_ROW0))
    results.append(_report_sigfig("DCT1 riga0 fast  vs attesa",
                                  r0_fast, EXPECTED_DCT1_ROW0))

    # coerenza naive vs fast (devono coincidere a meno di errori di macchina)
    results.append(_report_abs("DCT2 naive vs fast", c_naive, c_fast, 1e-9))
    results.append(_report_abs("DCT1 riga0 naive vs fast", r0_naive, r0_fast, 1e-9))

    print()
    if all(results):
        print("TUTTI I TEST SUPERATI: lo scaling DCT2 e' corretto.")
        return 0
    print("ATTENZIONE: alcuni test non superati, controllare lo scaling.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
