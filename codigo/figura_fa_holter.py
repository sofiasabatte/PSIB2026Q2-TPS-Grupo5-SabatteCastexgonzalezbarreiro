# Figura para la presentacion: como se ve la FA en un Holter de SHDB-AF, de las 24 h al ECG.
#
# Que hace: (1) serie RR de las 24 h de un registro, coloreada segun la anotacion del
# cardiologo (FA / no-FA); (2) zoom de 6 min alrededor del inicio del episodio de FA, donde
# se ve el paso de RR regulares a irregulares; (3) 6 s de ECG2 (derivacion NASA, donde la
# actividad auricular se ve mejor; ver 01_EDA.ipynb) antes y despues del inicio: ondas P
# en ritmo sinusal y ondas f sin P en FA.
#
# Que entra: resultados/rr/<reg>.csv y data/shdb-af/<reg>.dat/.hea.
# Que sale: resultados/final/figuras/fa_holter_<reg>.png
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/figura_fa_holter.py        # registro 004 (un episodio de FA paroxistica de unas 2 h)
#   python codigo/figura_fa_holter.py 134

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

sys.path.insert(0, os.path.dirname(__file__))
import config
import comun

COLOR = {"FA": "#C0392B", "noFA": "#2E6DA4"}
CANAL_NASA = 1          # ECG2 (01_EDA.ipynb)
ZOOM_MIN = 3            # minutos a cada lado del inicio de la FA
ECG_S = 6               # segundos de ECG por panel
SEP_MIN = 5             # minutos antes y despues del inicio para tomar el ECG


def ecg(reg, t0):
    """ECG2 filtrado (pasabanda de config, fase cero) desde t0 durante ECG_S segundos."""
    pad = 2 * config.FS
    a = int(t0 * config.FS)
    viejo, config.CANAL = config.CANAL, CANAL_NASA
    try:
        x = comun.leer_tramo(reg, a - pad, a + ECG_S * config.FS + pad)
    finally:
        config.CANAL = viejo
    b, c = butter(2, [f / (config.FS / 2) for f in config.PASABANDA_HZ], btype="bandpass")
    return filtfilt(b, c, x)[pad:-pad]


def main():
    reg = sys.argv[1] if len(sys.argv) > 1 else "004"
    d = pd.read_csv(os.path.join(config.RES, "rr", f"{reg}.csv"))
    d = d[(d.valido == 1) & d.etiqueta.isin(["FA", "noFA"])]
    t_ini = d.t_s[d.etiqueta == "FA"].iloc[0]          # inicio del primer episodio de FA

    plt.rcParams.update({"font.size": 15})
    fig = plt.figure(figsize=(16, 9))
    g = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.85, wspace=0.08)

    ax = fig.add_subplot(g[0, :])
    for e, nombre in [("noFA", "no-FA"), ("FA", "FA")]:
        s = d[d.etiqueta == e]
        ax.plot(s.t_s / 3600, s.rr_s, ".", ms=1, color=COLOR[e], label=nombre, rasterized=True)
    z0, z1 = (t_ini - ZOOM_MIN * 60) / 3600, (t_ini + ZOOM_MIN * 60) / 3600
    ax.axvspan(z0, z1, color="gray", alpha=0.3)
    ax.set(xlim=(0, 24), ylim=(0.2, 2), xlabel="tiempo desde el inicio (h)", ylabel="RR (s)",
           title=f"Registro {reg}: las 24 h del Holter")
    ax.legend(loc="upper left", markerscale=12, frameon=False, ncol=2)

    ax = fig.add_subplot(g[1, :])
    s = d[(d.t_s > t_ini - ZOOM_MIN * 60) & (d.t_s < t_ini + ZOOM_MIN * 60)]
    for e in ["noFA", "FA"]:
        q = s[s.etiqueta == e]
        ax.plot((q.t_s - t_ini) / 60, q.rr_s, "o-", ms=3, lw=0.8, color=COLOR[e])
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set(xlim=(-ZOOM_MIN, ZOOM_MIN), ylim=(0.2, 1.4), xlabel="minutos desde el inicio de la FA",
           ylabel="RR (s)", title=f"Zoom de {2 * ZOOM_MIN} min: de RR regulares a irregulares")

    t = np.arange(ECG_S * config.FS) / config.FS
    for j, (dt, e, tit) in enumerate([(-SEP_MIN, "noFA", "Ritmo sinusal: onda P antes de cada QRS"),
                                      (SEP_MIN, "FA", "FA: sin onda P, ondas f y RR irregulares")]):
        ax = fig.add_subplot(g[2, j])
        ax.plot(t, ecg(reg, t_ini + dt * 60), lw=1, color=COLOR[e])
        ax.set(xlabel="tiempo (s)", title=f"{tit}\n({'−' if dt < 0 else '+'}{abs(dt)} min, ECG2)")
        ax.set_yticks([])
        if j == 0:
            ax.set_ylabel("ECG2")
    salida = os.path.join(config.RES, "final", "figuras", f"fa_holter_{reg}.png")
    fig.savefig(salida, dpi=150, bbox_inches="tight")
    print(salida)


if __name__ == "__main__":
    main()
