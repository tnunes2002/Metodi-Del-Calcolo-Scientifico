# Compressione di immagini tramite DCT2

Progetto 2 — Metodi del Calcolo Scientifico, AA 2025/2026. Linguaggio: **Python**
(open source; MATLAB escluso come da consegna).

Claudio Marenghi (886178), Youness Karzal (879430).

## Contenuto

- **Parte 1**: implementazione della DCT2 "fatta in casa" (tramite matrice DCT,
  costo O(N³)) e confronto dei tempi con la DCT2 della libreria `scipy.fft`
  (basata su FFT, O(N²·logN)). Grafico in scala semilogaritmica.
- **Parte 2**: software con interfaccia grafica (Tkinter) che applica una
  compressione tipo JPEG **senza matrice di quantizzazione**: l'immagine in toni
  di grigio è suddivisa in blocchi F×F, ad ogni blocco si applica la DCT2, si
  azzerano i coefficienti con `k+ℓ ≥ d`, si antitrasforma e si ricompone.

## Struttura

```
progetto_dct/
  mcs_dct/
    dct_naive.py    # compute_D(N), dct2_naive = D·f·Dᵀ  (O(N³))
    dct_fast.py     # dct2_fast/idct2_fast via scipy.fft (norm='ortho', type=2)
    compression.py  # compressione a blocchi (split, taglio k+ℓ≥d, IDCT2, clip)
    benchmark.py    # Parte 1: misura tempi + grafico
  validate.py       # verifica scaling DCT2/DCT1 sui casi test del PDF
  bench.py          # entry point Parte 1
  app.py            # entry point Parte 2 (GUI Tkinter)
  test_pipeline.py  # test end-to-end headless (genera/usa .bmp, salva confronti)
  immagini/         # qui vanno le immagini .bmp di test
  risultati/        # grafici e confronti generati
  requirements.txt
```

## Scaling della DCT2 (nota importante)

Si usa la **DCT-II ortonormale** (`α₀=√(1/N)`, `αₖ=√(2/N)`), per cui la matrice
`D` è ortogonale e `DCT2(f)=D·f·Dᵀ`. In `scipy.fft` corrisponde a
`type=2, norm='ortho'` (con `orthogonalize=True`, default per `norm='ortho'`).
Questo scaling riproduce i casi test del PDF (verificati da `validate.py`).
Nota: i valori nelle tabelle del PDF sono **troncati a 3 cifre significative**,
quindi il confronto usa una tolleranza relativa di ~1e-2.

## Uso

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

# verifica correttezza DCT2 (casi test del PDF)
.\.venv\Scripts\python validate.py

# Parte 1: benchmark naive vs libreria (CSV + grafico in risultati/)
# run separati: la naive si ferma quando una misura supera i 120s,
# la fast arriva fino a N=16384 (oltre servono >16 GB di RAM)
.\.venv\Scripts\python bench.py naive --time-limit 120
.\.venv\Scripts\python bench.py fast --maxN 16384
.\.venv\Scripts\python bench.py plot

# oppure tutto in uno (fast vincolata alle taglie della naive)
.\.venv\Scripts\python bench.py --time-limit 120

# Parte 2: interfaccia grafica
.\.venv\Scripts\python app.py

# test end-to-end senza GUI (usa le immagini in immagini/ o ne genera una)
.\.venv\Scripts\python test_pipeline.py
```

Nella GUI: *Scegli immagine .bmp* → imposta **F** e **d** (il limite di `d`,
`0…2F−2`, si aggiorna automaticamente con F) → *Comprimi*. Vengono mostrate
affiancate l'immagine originale (ritagliata ai multipli di F) e la compressa.
