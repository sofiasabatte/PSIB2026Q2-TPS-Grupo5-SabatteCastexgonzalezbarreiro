"""
RESPONSABLE: Sofi

Qué hace: figura de la línea de base (regla de Dash). Panel izquierdo: cada
ventana según nrmssd y shannon, por clase, con los umbrales publicados (línea
punteada) y los recalibrados (línea llena, mediana de los 5 folds). El tercer
criterio de la regla (tpr) no se ve en este plano. Panel derecho: Se, Esp, VPP y
F1 globales de la regla publicada y de la recalibrada.

Qué entra: resultados/final/ventanas.csv, features_hrv.csv, dash_umbrales.csv y
dash_metricas.csv (los genera codigo/dash_baseline.py).

Qué sale: resultados/final/figuras/dash_umbrales.png

Cómo correrlo (desde la raíz del repo): python codigo/figura_dash.py
"""
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DIR = os.path.join("resultados", "final")
SALIDA = os.path.join(DIR, "figuras", "dash_umbrales.png")
PUBLICADA = dict(nrmssd=0.1, shannon=0.7)
N_PUNTOS = 15000        # muestra aleatoria de ventanas, solo para que el gráfico sea legible
SEMILLA = 0


def main():
    vent = pd.read_csv(os.path.join(DIR, "ventanas.csv"), usecols=["id_ventana", "etiqueta"])
    feat = pd.read_csv(os.path.join(DIR, "features_hrv.csv"),
                       usecols=["id_ventana", "nrmssd", "shannon"])
    df = vent.merge(feat, on="id_ventana").dropna()
    um = pd.read_csv(os.path.join(DIR, "dash_umbrales.csv"))
    met = pd.read_csv(os.path.join(DIR, "dash_metricas.csv"), dtype={"fold": str}).set_index("fold")
    recal = dict(nrmssd=um["nrmssd"].median(), shannon=um["shannon"].median())

    muestra = df.sample(min(N_PUNTOS, len(df)), random_state=SEMILLA)
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})

    a = ax[0]
    for etiq, color, nombre in (("noFA", "#4c78a8", "no-FA"), ("FA", "#e45756", "FA")):
        m = muestra[muestra["etiqueta"] == etiq]
        a.scatter(m["nrmssd"], m["shannon"], s=5, alpha=0.25, color=color, label=nombre,
                  rasterized=True)
    for nombre, u, est in (("publicada", PUBLICADA, ":"), ("recalibrada", recal, "-")):
        a.axvline(u["nrmssd"], color="k", ls=est, lw=1.8)
        a.axhline(u["shannon"], color="k", ls=est, lw=1.8,
                  label=f"{nombre}: nrmssd>{u['nrmssd']:.2f}, shannon>{u['shannon']:.2f}")
    a.set_xlabel("nrmssd")
    a.set_ylabel("entropía de Shannon")
    a.set_title(f"Ventanas ({len(muestra)} al azar) y umbrales")
    a.legend(fontsize=11, markerscale=3, loc="lower right")

    b = ax[1]
    cols = ["Se", "Esp", "VPP", "F1"]
    x = np.arange(len(cols))
    pub, rec = met.loc["publicada", cols].astype(float), met.loc["global", cols].astype(float)
    b.bar(x - 0.2, pub, 0.4, color="#9d9d9d", label="publicada")
    b.bar(x + 0.2, rec, 0.4, color="#54a24b", label="recalibrada")
    for xi, v in zip(x - 0.2, pub):
        b.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=11)
    for xi, v in zip(x + 0.2, rec):
        b.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=11)
    b.set_xticks(x)
    b.set_xticklabels(cols)
    b.set_ylim(0, 1.08)
    b.set_title("Regla de Dash (validación por sujeto)")
    b.legend(fontsize=11, loc="lower right")

    fig.tight_layout()
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    fig.savefig(SALIDA, dpi=200)
    print("guardada", SALIDA)
    if sys.platform == "darwin":
        subprocess.run(["open", SALIDA])


if __name__ == "__main__":
    main()
