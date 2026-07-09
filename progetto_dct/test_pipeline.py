"""Test end-to-end della pipeline di compressione (senza GUI).

  * genera un'immagine .bmp sintetica in toni di grigio (se non gia' presente);
  * esegue la compressione per diverse coppie (F, d);
  * salva i confronti affiancati originale/compressa in risultati/;
  * stampa l'errore quadratico medio (per dare un'idea dell'effetto del taglio).

Serve a validare il flusso e a fornire materiale per la relazione anche prima
di disporre delle immagini definitive.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from mcs_dct.compression import compress_image

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "immagini")
OUTDIR = os.path.join(HERE, "risultati")

# elenco fisso: la sintetica 160x160 (riferimento per la tabella RMSE della
# relazione) piu' alcune foto reali, dove ringing e blocchettatura sono piu'
# evidenti. Niente ordine alfabetico implicito della cartella.
IMAGES = ["160x160.bmp", "bridge.bmp", "cathedral.bmp", "deer.bmp"]


def make_synthetic_bmp(path, size=256):
    """Crea un'immagine di prova con dettagli a varie frequenze."""
    x = np.linspace(0, 1, size)
    X, Y = np.meshgrid(x, x)
    img = (
        128
        + 60 * np.sin(2 * np.pi * 3 * X)            # basse frequenze
        + 40 * np.cos(2 * np.pi * 12 * Y)           # medie frequenze
        + 30 * np.sin(2 * np.pi * 40 * X * Y)       # alte frequenze
    )
    # un paio di bordi netti (alte frequenze localizzate)
    img[size // 4: size // 4 + 3, :] = 255
    img[:, 3 * size // 5: 3 * size // 5 + 3] = 0
    img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    Image.fromarray(img, mode="L").save(path)
    return path


def save_comparison(original, compressed, title, outpath):
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    axes[0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Originale")
    axes[1].imshow(compressed, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(title)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(outpath, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)

    paths = [os.path.join(IMG_DIR, f) for f in IMAGES
             if os.path.exists(os.path.join(IMG_DIR, f))]
    for f in IMAGES:
        if not os.path.exists(os.path.join(IMG_DIR, f)):
            print(f"ATTENZIONE: {f} non trovata in {IMG_DIR}, la salto.")
    if not paths:
        paths = [make_synthetic_bmp(os.path.join(IMG_DIR, "test_sintetica.bmp"))]
        print(f"Generata immagine sintetica: {os.path.basename(paths[0])}")

    cases = [(8, 14), (8, 7), (8, 2), (16, 4), (32, 8)]
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        img = np.asarray(Image.open(path).convert("L"), dtype=float)
        print(f"\n=== {os.path.basename(path)} "
              f"({img.shape[1]}x{img.shape[0]} px) ===")
        print(f"{'caso':<12}{'blocchi':>8}{'RMSE':>8}{'RMSE_Parseval':>15}"
              f"{'energia%':>10}  (auto-verifica)")
        print("-" * 70)
        for F, d in cases:
            res = compress_image(img, F, d)
            tag = f"F={F}, d={d}"
            out = os.path.join(OUTDIR, f"confronto_{stem}_F{F}_d{d}.png")
            save_comparison(res["original"], res["compressed"],
                            f"Compressa ({tag})", out)
            # sulle foto grandi il confronto a figura intera nasconde gli
            # artefatti: salva anche un dettaglio 320x320 del centro
            h, w = res["original"].shape
            if min(h, w) >= 640:
                r0, c0 = (h - 320) // 2, (w - 320) // 2
                zoom = (slice(r0, r0 + 320), slice(c0, c0 + 320))
                save_comparison(
                    res["original"][zoom], res["compressed"][zoom],
                    f"Compressa ({tag}), dettaglio",
                    os.path.join(OUTDIR,
                                 f"confronto_{stem}_F{F}_d{d}_zoom.png"))
            # verifica di Parseval: RMSE effettivo (pre-clip) == RMSE previsto
            match = "OK" if abs(res["rmse_actual"] - res["rmse_parseval"]) < 1e-6 else "DIFF"
            print(f"{tag:<12}{res['n_blocks']:>8}{res['rmse_clipped']:>8.2f}"
                  f"{res['rmse_parseval']:>15.4f}{res['retained_energy_pct']:>9.2f}%"
                  f"  Parseval:{match}")

    print("\nNota: 'RMSE' e' quello finale (dopo arrotondamento+clip);")
    print("'RMSE_Parseval' = sqrt(energia tagliata / n_pixel) e deve coincidere")
    print("con l'RMSE pre-clip (identita' di Parseval, DCT ortonormale).")
    print("Confronti salvati in:", OUTDIR)


if __name__ == "__main__":
    main()
