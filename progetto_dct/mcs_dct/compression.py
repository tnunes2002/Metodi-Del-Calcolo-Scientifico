"""Compressione di immagini in toni di grigio tramite DCT2 a blocchi.

Schema (tipo JPEG, ma SENZA matrice di quantizzazione):
  1. l'immagine viene suddivisa in blocchi quadrati F x F, partendo in alto a
     sinistra e scartando gli avanzi a destra e in basso;
  2. ad ogni blocco f si applica la DCT2 (della libreria):  c = DCT2(f);
  3. si azzerano i coefficienti c[k, l] con  k + l >= d  (frequenze alte);
  4. si applica la IDCT2:  ff = IDCT2(c);
  5. ff viene arrotondato all'intero piu' vicino e troncato in [0, 255].
Infine i blocchi vengono ricomposti nell'immagine compressa.

L'intero d e' compreso tra 0 e 2F-2:
  * d = 0      -> si azzerano tutti i coefficienti (immagine quasi nera/uniforme);
  * d = 2F-2   -> si azzera solo il coefficiente di frequenza massima (k=l=F-1).
"""

from __future__ import annotations

import numpy as np

from .dct_fast import dct2_fast, idct2_fast


def _as_int(value, name: str) -> int:
    """Valida che ``value`` sia un intero (e' ammesso un float a valore intero,
    es. 8.0) e lo restituisce come int. La traccia richiede F e d interi:
    accettare in silenzio valori non interi produrrebbe tagli diversi da
    quelli specificati (o errori criptici nel ciclo sui blocchi)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} deve essere un intero, non un booleano")
    try:
        ivalue = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} deve essere un intero (ricevuto {value!r})")
    if ivalue != value:
        raise ValueError(f"{name} deve essere un intero (ricevuto {value!r})")
    return ivalue


def cut_frequencies(c: np.ndarray, d: int) -> np.ndarray:
    """Azzera i coefficienti c[k, l] con k + l >= d. Restituisce una copia."""
    d = _as_int(d, "d")
    F = c.shape[0]
    k = np.arange(F).reshape(-1, 1)
    l = np.arange(F).reshape(1, -1)
    mask = (k + l) >= d            # True dove va azzerato
    out = c.copy()
    out[mask] = 0.0
    return out


def _compress_block_energy(f: np.ndarray, d: int):
    """Comprime un blocco e restituisce (blocco_ricostruito, energia_tagliata,
    energia_totale).

    Energie nel dominio della DCT: poiche' la DCT2 e' ortonormale, per
    l'identita' di Parseval ||f||^2 = ||c||^2; l'energia "tagliata" e' la somma
    dei quadrati dei coefficienti azzerati (k+l >= d). Questo permette di
    PREVEDERE l'errore L2 della compressione senza ricostruire l'immagine."""
    c = dct2_fast(f)
    c_cut = cut_frequencies(c, d)
    total_energy = float(np.sum(c ** 2))
    cut_energy = total_energy - float(np.sum(c_cut ** 2))
    return idct2_fast(c_cut), cut_energy, total_energy


def compress_block(f: np.ndarray, d: int) -> np.ndarray:
    """Comprime un singolo blocco F x F e restituisce il blocco ricostruito
    (valori float non ancora arrotondati/troncati)."""
    block, _, _ = _compress_block_energy(f, d)
    return block


def _clamp_to_byte(a: np.ndarray) -> np.ndarray:
    """Arrotonda all'intero, mette a 0 i negativi e a 255 i valori > 255."""
    a = np.rint(a)
    a = np.clip(a, 0, 255)
    return a.astype(np.uint8)


def compress_image(image: np.ndarray, F: int, d: int) -> dict:
    """Comprime un'immagine in toni di grigio.

    Parametri
    ---------
    image : ndarray 2D (toni di grigio, valori 0..255)
    F     : ampiezza dei blocchi quadrati (F >= 1)
    d     : soglia di taglio delle frequenze (0 <= d <= 2F-2)

    Restituisce un dizionario con:
      'original'   : immagine ritagliata ai multipli di F (uint8)
      'compressed' : immagine ricostruita dopo il taglio delle frequenze (uint8)
      'shape'      : (righe, colonne) usate
      'n_blocks'   : numero di blocchi elaborati
      'retained_energy_pct' : % di energia (norma^2) conservata dopo il taglio
      'rmse_parseval'       : RMSE PREVISTO dall'identita' di Parseval
                              = sqrt(energia_tagliata / n_pixel) (prima di
                              arrotondamento/troncamento)
      'rmse_actual'         : RMSE EFFETTIVO fra immagine ritagliata e
                              ricostruita (prima di arrotondamento/troncamento)
      'rmse_clipped'        : RMSE fra immagine ritagliata e compressa finale
                              (dopo arrotondamento e clip in [0,255])

    Auto-verifica (teoria): essendo la DCT2 ortonormale, 'rmse_parseval' e
    'rmse_actual' devono coincidere a meno dell'errore di macchina.
    """
    F = _as_int(F, "F")
    d = _as_int(d, "d")
    if F < 1:
        raise ValueError("F deve essere >= 1")
    if not (0 <= d <= 2 * F - 2):
        raise ValueError(f"d deve essere compreso tra 0 e {2 * F - 2}")

    img = np.asarray(image, dtype=float)
    if img.ndim != 2:
        raise ValueError("L'immagine deve essere in toni di grigio (2D)")
    # validazione da libreria: l'input dichiarato dalla traccia e' un'immagine
    # in toni di grigio a 8 bit; input fuori specifica producono risultati
    # silenziosamente privi di senso (NaN si propaga a tutto il blocco)
    if not np.all(np.isfinite(img)):
        raise ValueError("L'immagine contiene valori non finiti (NaN/inf)")
    if img.size and (img.min() < 0.0 or img.max() > 255.0):
        raise ValueError(
            f"Valori dei pixel fuori dall'intervallo [0, 255] "
            f"(trovati [{img.min():g}, {img.max():g}]): non e' un'immagine "
            f"in toni di grigio a 8 bit"
        )

    rows = (img.shape[0] // F) * F        # scarto gli avanzi
    cols = (img.shape[1] // F) * F
    if rows == 0 or cols == 0:
        raise ValueError(f"Immagine troppo piccola per blocchi {F}x{F}")

    cropped = img[:rows, :cols]
    out = np.empty_like(cropped)

    n_blocks = 0
    cut_energy = 0.0
    total_energy = 0.0
    for i in range(0, rows, F):
        for j in range(0, cols, F):
            block = cropped[i:i + F, j:j + F]
            rec, cut_e, tot_e = _compress_block_energy(block, d)
            out[i:i + F, j:j + F] = rec
            cut_energy += cut_e
            total_energy += tot_e
            n_blocks += 1

    n_pixels = rows * cols
    retained_pct = 100.0 * (1.0 - cut_energy / total_energy) if total_energy else 100.0
    rmse_parseval = float(np.sqrt(cut_energy / n_pixels))
    rmse_actual = float(np.sqrt(np.mean((cropped - out) ** 2)))
    compressed = _clamp_to_byte(out)
    rmse_clipped = float(np.sqrt(np.mean((cropped - compressed.astype(float)) ** 2)))

    return {
        "original": _clamp_to_byte(cropped),
        "compressed": compressed,
        "shape": (rows, cols),
        "n_blocks": n_blocks,
        "retained_energy_pct": retained_pct,
        "rmse_parseval": rmse_parseval,
        "rmse_actual": rmse_actual,
        "rmse_clipped": rmse_clipped,
    }
