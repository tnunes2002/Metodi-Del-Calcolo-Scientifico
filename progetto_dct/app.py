"""Parte 2: interfaccia grafica per la compressione di immagini con la DCT2.

L'utente puo':
  * scegliere dal filesystem un'immagine (.bmp) in toni di grigio;
  * impostare F (ampiezza dei blocchi quadrati) e d (soglia di taglio delle
    frequenze, 0 <= d <= 2F-2);
  * avviare la compressione e visualizzare affiancate l'immagine originale
    (ritagliata ai multipli di F) e quella ricostruita.

Uso:
    python app.py
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk,
)

from mcs_dct.compression import compress_image

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "immagini")


class DCTApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Compressione immagini con DCT2 - Progetto 2 MCS")
        self.geometry("1000x680")

        self.image = None          # immagine originale (ndarray 2D, grayscale)
        self.image_path = None

        self._build_controls()
        self._build_canvas()
        self._update_d_range()

    # ------------------------------------------------------------------ UI
    def _build_controls(self):
        bar = ttk.Frame(self, padding=8)
        bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(bar, text="Scegli immagine .bmp",
                   command=self.on_open).pack(side=tk.LEFT)

        self.lbl_file = ttk.Label(bar, text="(nessuna immagine)")
        self.lbl_file.pack(side=tk.LEFT, padx=10)

        ttk.Label(bar, text="F:").pack(side=tk.LEFT, padx=(20, 2))
        self.var_F = tk.IntVar(value=8)
        self.spin_F = ttk.Spinbox(bar, from_=1, to=512, width=6,
                                  textvariable=self.var_F,
                                  command=self._update_d_range)
        self.spin_F.pack(side=tk.LEFT)
        self.var_F.trace_add("write", lambda *_: self._update_d_range())

        ttk.Label(bar, text="d:").pack(side=tk.LEFT, padx=(20, 2))
        self.var_d = tk.IntVar(value=7)
        self.spin_d = ttk.Spinbox(bar, from_=0, to=14, width=6,
                                  textvariable=self.var_d)
        self.spin_d.pack(side=tk.LEFT)
        self.lbl_drange = ttk.Label(bar, text="(0..14)")
        self.lbl_drange.pack(side=tk.LEFT, padx=6)

        ttk.Button(bar, text="Comprimi",
                   command=self.on_compress).pack(side=tk.LEFT, padx=20)

        self.lbl_status = ttk.Label(self, text="", padding=(8, 0))
        self.lbl_status.pack(side=tk.TOP, fill=tk.X)

    def _build_canvas(self):
        self.fig = Figure(figsize=(9, 5))
        self.ax_orig = self.fig.add_subplot(1, 2, 1)
        self.ax_comp = self.fig.add_subplot(1, 2, 2)
        for ax, title in ((self.ax_orig, "Originale"),
                          (self.ax_comp, "Compressa")):
            ax.set_title(title)
            ax.axis("off")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas, self).update()

    # -------------------------------------------------------------- logica
    def _update_d_range(self):
        """Aggiorna il limite di d in base a F: 0 <= d <= 2F-2."""
        try:
            F = int(self.var_F.get())
        except (tk.TclError, ValueError):
            return
        if F < 1:
            return
        dmax = 2 * F - 2
        self.spin_d.configure(to=dmax)
        self.lbl_drange.configure(text=f"(0..{dmax})")
        try:
            if int(self.var_d.get()) > dmax:
                self.var_d.set(dmax)
        except (tk.TclError, ValueError):
            pass    # campo d vuoto o non numerico: niente da riallineare

    def on_open(self):
        initial = IMG_DIR if os.path.isdir(IMG_DIR) else HERE
        path = filedialog.askopenfilename(
            title="Scegli un'immagine in toni di grigio",
            initialdir=initial,
            filetypes=[("Immagini BMP", "*.bmp"),
                       ("Tutte le immagini", "*.bmp *.png *.jpg *.jpeg *.tif"),
                       ("Tutti i file", "*.*")],
        )
        if not path:
            return
        try:
            img_pil = Image.open(path)
            original_mode = img_pil.mode
            img = img_pil.convert("L")            # toni di grigio
        except Exception as e:
            messagebox.showerror("Errore", f"Impossibile aprire l'immagine:\n{e}")
            return
        self.image = np.asarray(img, dtype=float)
        self.image_path = path
        self.lbl_file.configure(text=os.path.basename(path))
        h, w = self.image.shape

        # la traccia prevede un .bmp in toni di grigio: input diversi sono
        # accettati (utile per la demo) ma segnalati esplicitamente
        warnings = []
        if original_mode != "L":
            warnings.append(f"non era in toni di grigio (modo '{original_mode}'):"
                            f" convertita automaticamente")
        if os.path.splitext(path)[1].lower() != ".bmp":
            warnings.append("estensione diversa da .bmp")
        note = ("  |  ATTENZIONE: " + "; ".join(warnings)) if warnings else ""
        self.lbl_status.configure(
            text=f"Immagine {w}x{h} px caricata.{note}  "
                 f"Imposta F e d, poi 'Comprimi'.")
        self._show(self.image.astype(np.uint8), None)

    def on_compress(self):
        if self.image is None:
            messagebox.showwarning("Attenzione", "Carica prima un'immagine.")
            return
        try:
            F = int(self.var_F.get())
            d = int(self.var_d.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Errore", "F e d devono essere interi.")
            return
        try:
            res = compress_image(self.image, F, d)
        except ValueError as e:
            messagebox.showerror("Parametri non validi", str(e))
            return

        self._show(res["original"], res["compressed"])
        rows, cols = res["shape"]
        self.lbl_status.configure(
            text=f"F={F}, d={d}  |  area usata {cols}x{rows} px  |  "
                 f"{res['n_blocks']} blocchi  |  taglio: azzerati i coeff. "
                 f"con k+l>={d}")

    def _show(self, original, compressed):
        self.ax_orig.clear()
        self.ax_comp.clear()
        self.ax_orig.imshow(original, cmap="gray", vmin=0, vmax=255)
        self.ax_orig.set_title("Originale")
        self.ax_orig.axis("off")
        if compressed is not None:
            self.ax_comp.imshow(compressed, cmap="gray", vmin=0, vmax=255)
            self.ax_comp.set_title("Compressa")
        else:
            self.ax_comp.set_title("Compressa (premi 'Comprimi')")
        self.ax_comp.axis("off")
        self.fig.tight_layout()
        self.canvas.draw()


def main():
    app = DCTApp()
    app.mainloop()


if __name__ == "__main__":
    main()
