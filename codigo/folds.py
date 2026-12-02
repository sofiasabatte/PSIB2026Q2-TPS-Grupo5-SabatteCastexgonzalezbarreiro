# =============================================================================
# RESPONSABLE: Juani
# =============================================================================
# ETAPA 3 DEL FINAL: folds por sujeto
#
# Que hace: reparte los sujetos en 5 folds (0-4). Todas las ventanas de un
# sujeto quedan en el mismo fold, asi ningun modelo se evalua sobre una
# persona que vio al entrenar: validar mezclando ventanas del mismo sujeto
# en train y test sobreestima el rendimiento (Saeb et al. 2017). Agrupa por
# SUJETO y no por registro, porque algunos sujetos tienen mas de un Holter.
#
# Reparto: el mismo algoritmo greedy que usa GroupKFold de scikit-learn
# (los grupos mas grandes primero, cada uno al fold mas liviano), pero
# pesando cada sujeto por sus ventanas de FA, que es la clase minoritaria:
#   1) sujetos con FA, de mas a menos ventanas de FA -> fold con menos FA
#      (empate: el de menos ventanas totales)
#   2) sujetos sin FA, de mas a menos ventanas -> fold con menos ventanas
# Asi cada fold tiene una cantidad parecida de ventanas de FA y su
# sensibilidad no depende de que haya caido mucha o poca FA en el. Se probo
# StratifiedGroupKFold (shuffle, semilla 42) y dejaba folds entre 12 % y
# 35 % de FA, porque unos pocos sujetos concentran mucha FA. El reparto es
# determinista: no necesita semilla.
#
# Los 5 folds los usan los tres modelos (Dash, SVM y CNN-LSTM), asi las
# metricas por fold se pueden comparar de a pares (Wilcoxon).
#
# Entra:  resultados/final/ventanas.csv
# Sale:   resultados/final/folds.csv  (sujeto, fold)
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/folds.py

import csv
import os
import sys

from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

N_FOLDS = 5
FINAL = os.path.join(config.RES, "final")


def main():
    with open(os.path.join(FINAL, "ventanas.csv"), newline="") as f:
        filas = list(csv.DictReader(f))
    sujeto = np.array([r["sujeto"] for r in filas])
    y = np.array([r["etiqueta"] == "FA" for r in filas], dtype=int)

    fa_por_sujeto = Counter(sujeto[y == 1])
    tot_por_sujeto = Counter(sujeto)
    fa_fold = np.zeros(N_FOLDS, dtype=int)
    tot_fold = np.zeros(N_FOLDS, dtype=int)
    fold_de = {}
    con_fa = sorted(fa_por_sujeto, key=lambda s: (-fa_por_sujeto[s], s))
    sin_fa = sorted((s for s in tot_por_sujeto if s not in fa_por_sujeto),
                    key=lambda s: (-tot_por_sujeto[s], s))
    for s in con_fa:
        k = min(range(N_FOLDS), key=lambda k: (fa_fold[k], tot_fold[k]))
        fold_de[s] = k
        fa_fold[k] += fa_por_sujeto[s]
        tot_fold[k] += tot_por_sujeto[s]
    for s in sin_fa:
        k = int(np.argmin(tot_fold))
        fold_de[s] = k
        tot_fold[k] += tot_por_sujeto[s]

    with open(os.path.join(FINAL, "folds.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sujeto", "fold"])
        for s in sorted(fold_de):
            w.writerow([s, fold_de[s]])

    fold = np.array([fold_de[s] for s in sujeto])
    print(f"{len(fold_de)} sujetos, {len(y)} ventanas ({100 * y.mean():.1f} % FA)\n")
    print("fold  sujetos  sujetos_con_FA  ventanas  ventanas_FA   % FA")
    for k in range(N_FOLDS):
        m = fold == k
        sujetos_k = np.unique(sujeto[m])
        con_fa = np.unique(sujeto[m & (y == 1)])
        print(f"{k:4d}  {len(sujetos_k):7d}  {len(con_fa):14d}  {m.sum():8d}  {y[m].sum():11d}  {100 * y[m].mean():5.1f}")


if __name__ == "__main__":
    main()
