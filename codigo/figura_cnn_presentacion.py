# Figuras de la CNN-LSTM para la presentacion (diapositivas de entrenamiento y resultados).
#
# Que hace: rehace las dos figuras con las salidas actuales de la CNN-LSTM
# (umbral de Youden sobre la validacion, 11 sujetos de validacion por fold):
#   - cnn_perdida_presentacion.png: perdida de entrenamiento y de validacion por epoca y
#     fold, marcando la epoca elegida por la parada anticipada.
#   - cnn_folds_presentacion.png: Se, Esp, VPP, F1 y AUC por fold y tabla resumen
#     (global, media +- DE y rango), sobre las mismas ventanas que los demas modelos.
#
# Entra:  resultados/final/cnn_lstm_historial.csv
#         resultados/final/evaluacion/metricas.csv (de evaluar.py)
# Sale:   resultados/final/figuras/cnn_perdida_presentacion.png y cnn_folds_presentacion.png
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/figura_cnn_presentacion.py

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FINAL = os.path.join("resultados", "final")
FIG = os.path.join(FINAL, "figuras")
MODELO = "CNN-LSTM (hp de Andersen)"
COLORES = plt.get_cmap("Dark2").colors


def coma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def perdida():
    h = pd.read_csv(os.path.join(FINAL, "cnn_lstm_historial.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.2))
    for k, g in h.groupby("fold"):
        c = COLORES[int(k)]
        axs[0].plot(g.epoca, g.loss_train, color=c, lw=2, label=f"fold {k}")
        axs[1].plot(g.epoca, g.loss_val, color=c, lw=2, label=f"fold {k}")
        b = g.loc[g.loss_val.idxmin()]
        axs[1].plot(b.epoca, b.loss_val, "o", color=c, mec="black", ms=9)
    axs[0].set(title="Pérdida de entrenamiento", xlabel="época", ylabel="BCE ponderada")
    axs[1].set(title="Pérdida de validación (● = época elegida)", xlabel="época")
    axs[1].legend()
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cnn_perdida_presentacion.png"), dpi=150)
    plt.close(fig)


def folds():
    m = pd.read_csv(os.path.join(FINAL, "evaluacion", "metricas.csv"))
    m = m[m.modelo == MODELO]
    f = m[m.fold != "global"].sort_values("fold")
    g = m[m.fold == "global"].iloc[0]
    metr = ["Se", "Esp", "VPP", "F1", "AUC"]
    fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(metr)); w = 0.16
    for i, (_, r) in enumerate(f.iterrows()):
        axs[0].bar(x + (i - 2) * w, [r[c] for c in metr], w, color=COLORES[i], label=f"fold {r.fold}")
    axs[0].set(xticks=x, xticklabels=metr, ylim=(0.5, 1.0), title="Desempeño por fold")
    axs[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=9)
    axs[0].grid(axis="y", alpha=0.3)
    filas = [[c, coma(g[c]), f"{coma(f[c].mean())} ± {coma(f[c].std(ddof=1))}", f"{coma(f[c].min())}–{coma(f[c].max())}"] for c in metr]
    axs[1].axis("off")
    t = axs[1].table(cellText=filas, colLabels=["", "global", "media ± DE\npor fold", "rango"], loc="center", cellLoc="center")
    t.scale(1, 2.4); t.set_fontsize(11)
    for (i, j), cell in t.get_celld().items():
        if i == 0:
            cell.set_facecolor("#F4C2C2"); cell.set_text_props(weight="bold")
    axs[1].set_title("Resumen")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cnn_folds_presentacion.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    perdida()
    folds()
    print("listo: cnn_perdida_presentacion.png y cnn_folds_presentacion.png")
