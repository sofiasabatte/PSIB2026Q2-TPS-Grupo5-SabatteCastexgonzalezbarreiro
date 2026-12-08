# Primera etapa del procedimiento de Hsu, Chang y Lin (2003, sec. 3.2) para conjuntos grandes:
# busqueda en la grilla gruesa completa (C = 2^-5, 2^-3, ..., 2^15; gamma = 2^-15, 2^-13, ..., 2^3)
# sobre un subconjunto al azar del entrenamiento de cada fold. La segunda etapa, la busqueda en la
# mejor region con todo el entrenamiento, es la de modelo_svm.py --completo.
# Subconjunto de 20 000 ventanas: la curva de aprendizaje no mejora el F1 por encima de ese tamano.
#
# Correr desde la carpeta del repo:
#   python3 codigo/grilla_hsu_subconjunto.py --fold 0     # un fold, para medir el tiempo
#   python3 codigo/grilla_hsu_subconjunto.py              # los 5 folds
# Sale: resultados/final/svm/grilla_hsu_subconjunto.csv (AUC de validacion de cada combinacion)
import os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import GridSearchCV, GroupKFold
import modelo_svm as ms

HSU = {"svc__C": [2.0 ** k for k in range(-5, 16, 2)],
       "svc__gamma": [2.0 ** k for k in range(-15, 4, 2)]}
REGION = {"C": (2.0 ** -1, 2.0 ** 7), "gamma": (2.0 ** -9, 2.0 ** -1)}   # grilla de modelo_svm.py
N = 20000

folds = [int(sys.argv[sys.argv.index("--fold") + 1])] if "--fold" in sys.argv else range(5)
d = ms.cargar()
print(f"{ms.N_JOBS} procesos; grilla de Hsu: {len(HSU['svc__C'])} x {len(HSU['svc__gamma'])} = "
      f"{len(HSU['svc__C']) * len(HSU['svc__gamma'])} combinaciones; subconjunto de {N} ventanas", flush=True)
filas, t0 = [], time.time()
for k in folds:
    sub = d.loc[ms.submuestra(d[d["fold"] != k], N, ms.SEMILLA + k)]
    for m in ("svm", "svm_sin_wavelet"):
        t = time.time()
        b = GridSearchCV(ms.pipeline(), HSU, scoring="roc_auc", cv=GroupKFold(3), n_jobs=ms.N_JOBS)
        b.fit(sub[ms.MODELOS[m]].values, sub["y"].values, groups=sub["sujeto"].values)
        C, g = b.best_params_["svc__C"], b.best_params_["svc__gamma"]
        dentro = REGION["C"][0] <= C <= REGION["C"][1] and REGION["gamma"][0] <= g <= REGION["gamma"][1]
        r = pd.DataFrame(b.cv_results_)
        en_region = r[r.param_svc__C.between(*REGION["C"]) & r.param_svc__gamma.between(*REGION["gamma"])]
        print(f"fold {k} {m:16s} mejor C=2^{int(round(__import__('math').log2(C)))} gamma=2^{int(round(__import__('math').log2(g)))} "
              f"AUC={b.best_score_:.4f} | mejor dentro de la region de modelo_svm: AUC={en_region.mean_test_score.max():.4f} | "
              f"{'DENTRO' if dentro else 'FUERA'} de la region ({time.time() - t:.0f} s)", flush=True)
        filas.append(pd.DataFrame({"fold": k, "modelo": m, "C": r.param_svc__C, "gamma": r.param_svc__gamma,
                                   "auc_validacion": r.mean_test_score, "auc_de": r.std_test_score}))
out = os.path.join(ms.SAL, "grilla_hsu_subconjunto.csv" if len(folds) > 1 else f"grilla_hsu_subconjunto_fold{folds[0]}.csv")
pd.concat(filas).to_csv(out, index=False)
print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Tabla en {out}")
