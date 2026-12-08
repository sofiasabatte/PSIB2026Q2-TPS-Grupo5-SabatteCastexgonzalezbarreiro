"""EDA: ¿cuál canal (ECG1 o ECG2) muestra mejor la onda P? Sirve para elegir el canal de la wavelet.

La derivación NASA realza la actividad auricular. Para cada registro tomamos un tramo de 5 min
en ritmo sinusal ((N) y, con los mismos latidos, promediamos (mediana) el latido de cada canal.
Después medimos la onda P (ventana de -240 a -100 ms antes del R) contra el QRS y contra el ruido.

Uso (desde la raíz del repo):  python codigo/eda_canal_nasa.py [registro ...]
Salida: resultados/eda_canal_nasa.csv y resultados/figuras/eda_canal_nasa.png
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import comun
import config

FS = config.FS
N_MIN = 5                       # minutos de ritmo sinusal por registro
PRE, POST = int(0.4 * FS), int(0.5 * FS)       # latido: -400 ms a +500 ms alrededor del R
REGISTROS_DEFECTO = ["001", "002", "003", "004", "005", "006", "007", "008", "009", "010"]
DIR_RES = "resultados"
DIR_FIG = os.path.join(DIR_RES, "figuras")


def tramo_sinusal(reg, minutos=N_MIN):
    """Primer intervalo (N) de al menos `minutos`. Devuelve (inicio, fin) en muestras o None.

    El .atr tiene una anotación por latido; solo las de cambio de ritmo traen texto en aux_note.
    """
    ann = comun.leer_anotaciones(reg, "atr")
    ritmos = [(int(m), nota.strip("\x00 ").strip())
              for m, nota in zip(ann.sample, ann.aux_note) if nota.strip("\x00 ").strip()]
    n = comun.largo_registro(reg)
    L = minutos * 60 * FS
    for i, (ini, nota) in enumerate(ritmos):
        if nota == "(N":
            fin = ritmos[i + 1][0] if i + 1 < len(ritmos) else n
            if fin - ini >= L:
                return ini, ini + L
    return None


def leer_canal(reg, canal, a, b):
    viejo = config.CANAL
    config.CANAL = canal
    try:
        return comun.filtrar_ecg(comun.leer_tramo(reg, a, b))
    finally:
        config.CANAL = viejo


def latido_mediano(x, r):
    """Matriz de latidos alineados en el R y su mediana."""
    r = r[(r > PRE) & (r < len(x) - POST)]
    lat = np.array([x[i - PRE:i + POST] for i in r])
    return lat, np.median(lat, axis=0)


def ptp_sin_tendencia(seg):
    t = np.arange(len(seg))
    seg = seg - np.polyval(np.polyfit(t, seg, 1), t)   # saca una recta
    return np.ptp(seg)


def medir(lat, med):
    p0, p1 = PRE - int(0.24 * FS), PRE - int(0.10 * FS)    # ventana de la onda P
    q0, q1 = PRE - int(0.08 * FS), PRE + int(0.08 * FS)    # QRS
    p = ptp_sin_tendencia(med[p0:p1])
    qrs = np.ptp(med[q0:q1])
    ruido = np.std(lat[:, p0:p1] - med[p0:p1])
    return p, qrs, ruido


def analizar(reg):
    tr = tramo_sinusal(reg)
    if tr is None:
        print(f"{reg}: sin 5 min seguidos de (N), se saltea")
        return None, None
    a, b = tr
    x0 = leer_canal(reg, 0, a, b)
    x1 = leer_canal(reg, 1, a, b)
    r = comun.pan_tompkins(x0)          # mismos latidos para los dos canales
    filas, meds = [], {}
    for nombre, x in (("ECG1", x0), ("ECG2", x1)):
        lat, med = latido_mediano(x, r)
        p, qrs, ruido = medir(lat, med)
        meds[nombre] = med
        filas.append(dict(registro=reg, canal=nombre, latidos=len(lat), P_mV=p, QRS_mV=qrs,
                          ruido_mV=ruido, P_sobre_QRS=p / qrs, SNR_P=p / ruido))
    return filas, meds


def main():
    regs = sys.argv[1:] or REGISTROS_DEFECTO
    os.makedirs(DIR_FIG, exist_ok=True)
    filas, todas = [], {}
    for reg in regs:
        f, m = analizar(reg)
        if f:
            filas += f
            todas[reg] = m
    if not filas:
        print("No se pudo analizar ningún registro")
        return
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(DIR_RES, "eda_canal_nasa.csv"), index=False)
    print(df.round(3).to_string(index=False))
    print("\nMediana entre registros:")
    print(df.groupby("canal")[["P_sobre_QRS", "SNR_P"]].median().round(3))
    ganador = df.groupby("canal")["SNR_P"].median().idxmax()
    n_gana = (df.pivot(index="registro", columns="canal", values="SNR_P").idxmax(axis=1) == ganador).sum()
    print(f"\nMayor relación señal-ruido de la P: {ganador} (en {n_gana} de {len(todas)} registros)")

    t = (np.arange(PRE + POST) - PRE) / FS * 1000
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, canal in zip(ejes, ("ECG1", "ECG2")):
        for reg, m in todas.items():
            ax.plot(t, m[canal], lw=0.8, label=reg)
        ax.axvspan(-240, -100, color="orange", alpha=0.15)    # ventana de la P
        ax.set_title(f"{canal}: latido mediano por registro")
        ax.set_xlabel("ms respecto del R")
        ax.set_ylabel("mV")
    ejes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    ruta = os.path.join(DIR_FIG, "eda_canal_nasa.png")
    fig.savefig(ruta, dpi=150)
    print("Figura:", ruta)
    if sys.platform == "darwin":
        os.system(f'open "{ruta}"')


if __name__ == "__main__":
    main()
