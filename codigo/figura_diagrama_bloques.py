# Diagrama de bloques del algoritmo, para la seccion de diseno del informe.
#
# Que hace: dibuja el recorrido completo, del Holter a la evaluacion, con las tres
# ramas de clasificacion (regla de Dash, SVM y CNN-LSTM). No calcula nada.
#
# Sale:   resultados/final/figuras/diagrama_bloques.png
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/figura_diagrama_bloques.py

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = os.path.join("resultados", "final", "figuras")
GRIS, ROJO, AZUL, VERDE = "#E8E8E8", "#F4C2C2", "#CFE2F3", "#D9EAD3"


def caja(ax, x, y, texto, color, w=1.55, h=0.62):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03",
                                fc=color, ec="black", lw=0.8))
    ax.text(x, y, texto, ha="center", va="center", fontsize=8)


def flecha(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9))


def main():
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    ax.set_xlim(0, 10.4); ax.set_ylim(-0.2, 3.75); ax.axis("off")
    # fila superior: de la senal a las ventanas
    fila = [(0.9, "Holter ECG\n(SHDB-AF)"), (2.75, "Acondicionamiento"), (4.6, "Detección\nde QRS"),
            (6.45, "Serie RR\n(sin ectópicos)"), (8.3, "Ventanas de\n60 latidos")]
    for x, t in fila:
        caja(ax, x, 3.35, t, GRIS)
    for (x0, _), (x1, _) in zip(fila[:-1], fila[1:]):
        flecha(ax, x0 + 0.78, 3.35, x1 - 0.78, 3.35)
    # caracteristicas
    caja(ax, 2.75, 2.05, "24 características\nwavelet (ECG2)", AZUL)
    caja(ax, 6.45, 2.05, "13 características\nde la serie RR", AZUL)
    caja(ax, 9.45, 2.05, "Secuencia\nde 60 RR", AZUL, w=1.4)
    flecha(ax, 2.75, 3.04, 2.75, 2.36)          # ECG filtrado -> wavelet
    flecha(ax, 8.3, 3.04, 6.45, 2.36)           # ventanas -> RR
    flecha(ax, 8.3, 3.04, 9.45, 2.36)           # ventanas -> secuencia
    flecha(ax, 8.3, 3.04, 3.3, 2.36)            # ventanas definen el tramo de ECG
    # modelos
    caja(ax, 4.6, 1.0, "SVM", ROJO, w=1.4)
    caja(ax, 7.0, 1.0, "Regla de Dash", ROJO, w=1.4)
    caja(ax, 9.45, 1.0, "CNN-LSTM", ROJO, w=1.4)
    flecha(ax, 2.75, 1.74, 4.3, 1.31)
    flecha(ax, 6.45, 1.74, 4.9, 1.31)
    flecha(ax, 6.45, 1.74, 7.0, 1.31)
    flecha(ax, 9.45, 1.74, 9.45, 1.31)
    # evaluacion: los tres modelos sobre las mismas ventanas y folds
    caja(ax, 7.0, 0.1, "Evaluación por sujeto (5 folds, mismas ventanas para todos)", VERDE, w=5.9, h=0.42)
    for x in (4.6, 7.0, 9.45):
        flecha(ax, x, 0.69, x, 0.31)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(FIG, "diagrama_bloques.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
    print("listo: diagrama_bloques.png")
