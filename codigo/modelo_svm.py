# MODELO 1 DEL FINAL: SVM con kernel RBF sobre features de la serie RR y wavelet del ECG
#
# Que hace:
#   1. Une ventanas.csv, folds.csv, las 9 features de la serie RR de features_hrv.csv
#      (media_rr, sdnn, rmssd, nrmssd, tpr, shannon, cv, mad, cosen: las que quedan en
#      la diapositiva "Las features que quedan"; SampEn y LF/HF salen) y las 24 de
#      features_wavelet.csv. Las ventanas sin features RR (sin RR validos suficientes)
#      no se clasifican: se informan aparte como no analizables, como en dash_baseline.py.
#   2. Para cada fold de test (folds.csv, por sujeto; Saeb et al. 2017):
#      - submuestra de los 4 folds de train: la misma cantidad de ventanas por sujeto
#        (N_SUBMUESTRA en total), conservando la proporcion de FA de cada sujeto. SVC
#        escala al menos de forma cuadratica con las muestras (documentacion de
#        scikit-learn); el tamano se justifica con la curva de aprendizaje (punto 4).
#      - Pipeline(StandardScaler, SVC(kernel="rbf", class_weight="balanced")): kernel
#        RBF como Asgari et al. (2015); estandarizacion y grilla exponencial de C y gamma
#        como Hsu, Chang y Lin (2003); clases ponderadas por el desbalance (He y Garcia 2009).
#      - C y gamma con validacion interna agrupada por sujeto (GroupKFold de 3) sobre la
#        submuestra, maximizando el AUC.
#      - umbral sobre el puntaje (decision_function): Youden sobre los puntajes de esa
#        misma validacion interna, o sea con datos que el modelo no vio y solo de train
#        (el mismo criterio que la regla de Dash y el umbral del CoSEn).
#      - prediccion sobre TODAS las ventanas analizables del fold de test.
#   3. Ablacion: el mismo esquema solo con las 9 features RR (sin las 24 wavelet), con
#      la misma submuestra y los mismos folds. La diferencia de F1 por fold dice si la
#      wavelet aporta; la comparacion por sujeto (Wilcoxon + Holm) la hace evaluar.py.
#   4. Curva de aprendizaje: F1 en validacion con 5 000, 10 000, 20 000 y 40 000 ventanas
#      de train, sin tocar ningun fold de test (dentro de los folds de train del fold 0).
#   5. Importancia por permutacion (Breiman 2001) en el fold de test 0: de cada feature
#      y de cada grupo (las 9 RR juntas, las 24 wavelet juntas).
#   6. Analisis de errores segun el ritmo anotado, las ventanas de transicion y la
#      fraccion de RR validos, y en que ventanas cambia la prediccion al sacar la wavelet.
#   Las interpretaciones se calculan e imprimen al final de cada parte.
#
# Entra:  resultados/final/ventanas.csv, folds.csv, features_hrv.csv, features_wavelet.csv
# Sale:   resultados/final/predicciones/svm.csv, svm_sin_wavelet.csv
#           (id_ventana, fold, y_true, score, y_pred; score = decision_function)
#         resultados/final/svm/  hiperparametros.csv, metricas_por_fold.csv,
#           no_analizables.csv, curva_aprendizaje.csv, importancia_permutacion.csv,
#           errores_*.csv
#         resultados/final/figuras/svm_*.png
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/modelo_svm.py            # todo (~20-40 min segun la compu)
#   python codigo/modelo_svm.py --prueba   # 2 folds, submuestra y grilla chicas, para probar
#   python codigo/modelo_svm.py --completo --hsu   # final: todo el train, etapa 2 de Hsu (antes: grilla_hsu_subconjunto.py)

import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

FINAL = os.path.join(config.RES, "final")
PRED = os.path.join(FINAL, "predicciones")
SAL = os.path.join(FINAL, "svm")
FIG = os.path.join(FINAL, "figuras")

SEMILLA = 42                                   # plan del grupo: solo reproducibilidad
PRUEBA = "--prueba" in sys.argv
COMPLETO = "--completo" in sys.argv          # sin submuestra: todas las ventanas de train de cada fold
HSU = "--hsu" in sys.argv                    # etapa 2 de Hsu: region de 3 x 3 alrededor del optimo de la grilla completa
N_SUBMUESTRA = 5000 if PRUEBA else 20000       # ventanas de train por fold (ver curva de aprendizaje)
TAMANOS_CURVA = [2000, 5000] if PRUEBA else [5000, 10000, 20000, 40000]
# Grilla exponencial (Hsu, Chang y Lin 2003, sec. 3.2), acotada alrededor de gamma = 1/n_features
GRILLA = ({"svc__C": [1, 8], "svc__gamma": [2.0 ** -5]} if PRUEBA else
          {"svc__C": [2.0 ** k for k in (-1, 1, 3, 5, 7)],
           "svc__gamma": [2.0 ** k for k in (-9, -7, -5, -3, -1)]})
N_JOBS = config.N_PROCESOS or max((os.cpu_count() or 2) - 1, 1)

RR = ["media_rr", "sdnn", "rmssd", "nrmssd", "tpr", "shannon", "cv", "mad", "cosen"]
WAV = ([f"ppr_d{l}" for l in range(1, 7)] + [f"ppr_a{l}" for l in range(1, 7)]
       + [f"lee_d{l}" for l in range(1, 7)] + [f"lee_a{l}" for l in range(1, 7)])
MODELOS = {"svm": RR + WAV, "svm_sin_wavelet": RR}
NOMBRE = {"svm": "SVM (RR + wavelet)", "svm_sin_wavelet": "SVM (solo RR)"}
COLOR = {"svm": "#c0392b", "svm_sin_wavelet": "#7f8c8d"}


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

def cargar():
    v = pd.read_csv(os.path.join(FINAL, "ventanas.csv"), dtype={"registro": str})
    folds = pd.read_csv(os.path.join(FINAL, "folds.csv"))
    h = pd.read_csv(os.path.join(FINAL, "features_hrv.csv"), usecols=["id_ventana"] + RR)
    w = pd.read_csv(os.path.join(FINAL, "features_wavelet.csv"))
    d = v.merge(folds, on="sujeto", how="left").merge(h, on="id_ventana", how="left").merge(w, on="id_ventana", how="left")
    if d["fold"].isna().any():
        raise SystemExit("hay sujetos sin fold en folds.csv")
    d["fold"] = d["fold"].astype(int)
    d["y"] = d["etiqueta"].eq("FA")
    d["dur_s"] = d["t_fin_s"] - d["t_ini_s"]
    falta = d[RR + WAV].isna().any(axis=1)
    os.makedirs(SAL, exist_ok=True)
    d.loc[falta, ["id_ventana", "registro", "sujeto", "fold", "etiqueta"]].to_csv(
        os.path.join(SAL, "no_analizables.csv"), index=False)
    print(f"{len(d)} ventanas; {int(falta.sum())} no analizables (sin features RR), se informan aparte; "
          f"quedan {int((~falta).sum())}")
    return d[~falta].reset_index(drop=True)


def submuestra(tr, n_total, semilla):
    """Misma cantidad de ventanas por sujeto, conservando la proporcion de FA de cada uno."""
    rng = np.random.default_rng(semilla)
    por_sujeto = n_total // tr["sujeto"].nunique()
    elegidos = []
    for _, g in tr.groupby("sujeto"):
        n = min(por_sujeto, len(g))
        n_fa = int(round(n * g["y"].mean()))
        fa, no = g.index[g["y"]], g.index[~g["y"]]
        n_fa = min(n_fa, len(fa)); n_no = min(n - n_fa, len(no))
        elegidos += list(rng.choice(fa, n_fa, replace=False)) + list(rng.choice(no, n_no, replace=False))
    return np.array(sorted(elegidos))


def grilla_hsu(k, m):
    """Etapa 2 del procedimiento de Hsu, Chang y Lin (2003, sec. 3.2) para conjuntos grandes: busqueda
    solo en la mejor region con todo el entrenamiento. La region es de 3 x 3 alrededor del mejor (C, gamma)
    de la grilla completa sobre un subconjunto al azar (etapa 1, grilla_hsu_subconjunto.py), con el mismo
    paso de 2^2 de esa grilla."""
    g = pd.read_csv(os.path.join(SAL, "grilla_hsu_subconjunto.csv"))
    f = g[(g["fold"] == k) & (g["modelo"] == m)]
    if f.empty:
        raise SystemExit("falta grilla_hsu_subconjunto.csv: correr antes codigo/grilla_hsu_subconjunto.py")
    mejor = f.loc[f["auc_validacion"].idxmax()]
    return {"svc__C": [mejor["C"] * 4.0 ** j for j in (-1, 0, 1)],
            "svc__gamma": [mejor["gamma"] * 4.0 ** j for j in (-1, 0, 1)]}


def pipeline(C=1.0, gamma="scale"):
    return Pipeline([("escala", StandardScaler()),
                     ("svc", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced", cache_size=1000))])


def youden(y, s):
    fpr, tpr, u = roc_curve(y, s)
    return float(u[np.argmax(tpr - fpr)])


def metricas(y, p, s=None):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    se = tp / (tp + fn) if tp + fn else np.nan
    esp = tn / (tn + fp) if tn + fp else np.nan
    vpp = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * vpp * se / (vpp + se) if (vpp + se) > 0 else np.nan
    out = dict(Se=se, Esp=esp, VPP=vpp, F1=f1)
    if s is not None:
        out["AUC"] = roc_auc_score(y, s) if 0 < y.mean() < 1 else np.nan
    return out


# ---------------------------------------------------------------------------
# 2 y 3. Entrenamiento por fold, con y sin wavelet
# ---------------------------------------------------------------------------

def entrenar_fold(d, k, cols, idx_sub, grilla=None):
    """Elige C y gamma y el umbral en train (validacion interna por sujeto), entrena y
    predice el fold de test k."""
    sub = d.loc[idx_sub]
    X, y, g = sub[cols].values, sub["y"].values, sub["sujeto"].values
    interna = GroupKFold(n_splits=3)
    busq = GridSearchCV(pipeline(), grilla or GRILLA, scoring="roc_auc", cv=interna, n_jobs=N_JOBS)
    busq.fit(X, y, groups=g)
    C, gamma = busq.best_params_["svc__C"], busq.best_params_["svc__gamma"]
    s_val = cross_val_predict(pipeline(C, gamma), X, y, groups=g, cv=interna,
                              method="decision_function", n_jobs=N_JOBS)
    umbral = youden(y, s_val)
    modelo = pipeline(C, gamma).fit(X, y)
    te = d[d["fold"] == k]
    s = modelo.decision_function(te[cols].values)
    pred = pd.DataFrame({"id_ventana": te["id_ventana"].values, "fold": k,
                         "y_true": te["y"].astype(int).values, "score": s,
                         "y_pred": (s >= umbral).astype(int)})
    hp = dict(fold=k, C=C, gamma=gamma, umbral=umbral, auc_validacion=busq.best_score_,
              n_vectores_soporte=int(modelo.named_steps["svc"].n_support_.sum()), n_train=len(sub))
    return pred, hp, modelo


def entrenar_todo(d):
    folds = sorted(d["fold"].unique())[:2] if PRUEBA else sorted(d["fold"].unique())
    preds = {m: [] for m in MODELOS}
    hps, mods = [], {}
    for k in folds:
        idx_sub = (d.index[d["fold"] != k] if COMPLETO
                   else submuestra(d[d["fold"] != k], N_SUBMUESTRA, SEMILLA + k))
        for m, cols in MODELOS.items():
            t0 = time.time()
            pred, hp, modelo = entrenar_fold(d, k, cols, idx_sub, grilla_hsu(k, m) if HSU else None)
            preds[m].append(pred); hps.append(dict(modelo=m, **hp)); mods[(m, k)] = modelo
            met = metricas(pred.y_true, pred.y_pred, pred.score)
            print(f"  fold {k} {m:16s} C={hp['C']:g} gamma={hp['gamma']:.4g} umbral={hp['umbral']:+.3f} "
                  f"AUC val={hp['auc_validacion']:.3f} | test: Se={met['Se']:.3f} Esp={met['Esp']:.3f} "
                  f"F1={met['F1']:.3f} AUC={met['AUC']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(PRED, exist_ok=True)
    salida = {}
    for m in MODELOS:
        p = pd.concat(preds[m], ignore_index=True)
        nombre = f"{m}_prueba.csv" if PRUEBA else f"{m}.csv"
        p.to_csv(os.path.join(PRED, nombre), index=False, float_format="%.6g")
        salida[m] = p
    pd.DataFrame(hps).to_csv(os.path.join(SAL, "hiperparametros.csv"), index=False)
    return salida, pd.DataFrame(hps), mods


def resumen_ablacion(preds):
    filas = []
    for m, p in preds.items():
        for k, g in p.groupby("fold"):
            filas.append(dict(modelo=m, fold=k, **metricas(g.y_true, g.y_pred, g.score)))
        filas.append(dict(modelo=m, fold="global", **metricas(p.y_true, p.y_pred, p.score)))
    t = pd.DataFrame(filas)
    t.to_csv(os.path.join(SAL, "metricas_por_fold.csv"), index=False, float_format="%.4f")

    print("\n--- Metricas (media +- DE de los folds; global con todas las ventanas) ---")
    for m in MODELOS:
        f = t[(t.modelo == m) & (t.fold != "global")]
        gl = t[(t.modelo == m) & (t.fold == "global")].iloc[0]
        print(f"  {NOMBRE[m]:20s} " + "  ".join(
            f"{c} {f[c].mean():.3f}+-{f[c].std():.3f} (global {gl[c]:.3f})" for c in ("Se", "Esp", "VPP", "F1", "AUC")))

    a = t[(t.modelo == "svm") & (t.fold != "global")].set_index("fold")
    b = t[(t.modelo == "svm_sin_wavelet") & (t.fold != "global")].set_index("fold")
    dif = (a["F1"] - b["F1"]).astype(float)
    print("\n--- Ablacion: F1 con wavelet menos F1 sin wavelet, por fold ---")
    print("  " + "  ".join(f"fold {k}: {v:+.3f}" for k, v in dif.items()))
    dauc = (a["AUC"] - b["AUC"]).astype(float)
    mejora = int((dif > 0).sum())
    texto = (f"La wavelet mejora el F1 en {mejora} de {len(dif)} folds (diferencia media {dif.mean():+.3f}; "
             f"AUC {dauc.mean():+.3f}).")
    if len(dif) >= 5 and dif.abs().sum() > 0:
        p = wilcoxon(dif).pvalue
        texto += (f" Wilcoxon pareado por fold: p = {p:.3f}. Con 5 folds el menor p posible es 0,0625, "
                  f"asi que por fold no puede salir significativo; la comparacion con potencia es la "
                  f"por sujeto de evaluar.py (Wilcoxon + Holm).")
    print("  " + texto)
    return t, dif


# ---------------------------------------------------------------------------
# 4. Curva de aprendizaje
# ---------------------------------------------------------------------------

def curva_aprendizaje(d, hps):
    """Dentro de los folds de train del fold de test 0: cada uno de ellos hace de
    validacion y se entrena con los otros 3. C y gamma, los elegidos para el fold 0."""
    hp = hps[(hps.modelo == "svm") & (hps.fold == 0)].iloc[0]
    tr = d[d["fold"] != 0]
    filas = []
    for v in sorted(tr["fold"].unique()):
        ent, val = tr[tr["fold"] != v], tr[tr["fold"] == v]
        for n in TAMANOS_CURVA:
            idx = submuestra(ent, n, SEMILLA + 100 + v)
            sub = d.loc[idx]
            t0 = time.time()
            mod = pipeline(hp.C, hp.gamma).fit(sub[MODELOS["svm"]].values, sub["y"].values)
            t_fit = time.time() - t0
            # umbral: Youden en el propio train (solo para comparar tamanos entre si)
            u = youden(sub["y"].values, mod.decision_function(sub[MODELOS["svm"]].values))
            s = mod.decision_function(val[MODELOS["svm"]].values)
            met = metricas(val["y"].values, s >= u, s)
            filas.append(dict(fold_validacion=v, n_pedido=n, n_train=len(idx), t_ajuste_s=t_fit, **met))
            print(f"  validacion fold {v}, n = {len(idx):6d}: F1 = {met['F1']:.3f}, AUC = {met['AUC']:.3f}, "
                  f"ajuste {t_fit:.0f} s", flush=True)
    c = pd.DataFrame(filas)
    c.to_csv(os.path.join(SAL, "curva_aprendizaje.csv"), index=False, float_format="%.4f")
    r = c.groupby("n_pedido").agg(F1=("F1", "mean"), F1_de=("F1", "std"), AUC=("AUC", "mean"),
                                 AUC_de=("AUC", "std"), t=("t_ajuste_s", "mean")).reset_index()
    r = r.rename(columns={"n_pedido": "n_train"})

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.errorbar(r.n_train / 1000, r.F1, yerr=r.F1_de, marker="o", ms=10, lw=3, capsize=8, color="#c0392b")
    ax.set_xlabel("Ventanas de entrenamiento (miles)", fontsize=20)
    ax.set_ylabel("F1 en validación", fontsize=20)
    ax.set_xticks(r.n_train / 1000)
    ax.tick_params(labelsize=18)
    for _, f in r.iterrows():
        ax.annotate(f"{f.t:.1f} s".replace(".", ","), (f.n_train / 1000, f.F1), textcoords="offset points", xytext=(0, 16),
                    ha="center", fontsize=15, color="#555555")
    ax.grid(alpha=0.3)
    ax.set_title("Curva de aprendizaje del SVM (media ± DE de 4 validaciones; tiempo de ajuste)", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "svm_curva_aprendizaje.png"), dpi=150)
    plt.close(fig)

    print("\n--- Interpretacion de la curva de aprendizaje ---")
    for _, f in r.iterrows():
        print(f"  n = {int(f.n_train):6d}: F1 {f.F1:.3f} +- {f.F1_de:.3f}, AUC {f.AUC:.3f} +- {f.AUC_de:.3f}, ajuste {f.t:.0f} s")
    if len(r) >= 3:
        i20 = int(np.argmin(np.abs(r.n_train - 20000)))
        mejora = r.F1.iloc[-1] - r.F1.iloc[i20]
        print(f"  Pasar de {int(r.n_train.iloc[i20])} a {int(r.n_train.iloc[-1])} ventanas cambia el F1 en {mejora:+.3f} "
              f"(DE entre validaciones {r.F1_de.iloc[i20]:.3f}) y multiplica el tiempo de ajuste por "
              f"{r.t.iloc[-1] / max(r.t.iloc[i20], 1e-9):.1f}.")
    return c


# ---------------------------------------------------------------------------
# 5. Importancia por permutacion
# ---------------------------------------------------------------------------

def importancia(d, mods):
    k = 0
    te = d[d["fold"] == k].sample(min(6000, int((d["fold"] == k).sum())), random_state=SEMILLA)
    mod = mods[("svm", k)]
    X, y = te[MODELOS["svm"]].values, te["y"].values
    r = permutation_importance(mod, X, y, scoring="roc_auc", n_repeats=5, random_state=SEMILLA, n_jobs=N_JOBS)
    imp = pd.DataFrame({"feature": MODELOS["svm"], "caida_auc": r.importances_mean, "de": r.importances_std})
    imp["grupo"] = np.where(imp.feature.isin(RR), "RR", "wavelet")
    # por grupo: se permutan juntas todas las columnas del grupo (misma permutacion de filas)
    rng = np.random.default_rng(SEMILLA)
    base = roc_auc_score(y, mod.decision_function(X))
    grupos = []
    for nombre, cols in (("RR (9 juntas)", RR), ("wavelet (24 juntas)", WAV)):
        caidas = []
        for _ in range(5):
            Xp = X.copy()
            pos = [MODELOS["svm"].index(c) for c in cols]
            Xp[:, pos] = Xp[rng.permutation(len(Xp))][:, pos]
            caidas.append(base - roc_auc_score(y, mod.decision_function(Xp)))
        grupos.append(dict(feature=nombre, caida_auc=np.mean(caidas), de=np.std(caidas), grupo="grupo"))
    imp = pd.concat([imp.sort_values("caida_auc", ascending=False), pd.DataFrame(grupos)], ignore_index=True)
    imp.to_csv(os.path.join(SAL, "importancia_permutacion.csv"), index=False, float_format="%.5f")

    top = imp[imp.grupo != "grupo"].head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top.feature, top.caida_auc, xerr=top.de, color=[COLOR["svm"] if g == "wavelet" else "#2c3e50" for g in top.grupo])
    ax.set_xlabel("Caída del AUC al permutar la feature", fontsize=18)
    ax.tick_params(labelsize=16)
    ax.grid(alpha=0.3, axis="x")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2c3e50", label="serie RR"), Patch(color=COLOR["svm"], label="wavelet")],
              fontsize=16, loc="lower right")
    ax.set_title(f"Importancia por permutación (fold de test {k}, AUC base {base:.3f})".replace(".", ","), fontsize=16)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "svm_importancia_permutacion.png"), dpi=150)
    plt.close(fig)

    print("\n--- Interpretacion de la importancia por permutacion (fold de test 0) ---")
    print(f"  AUC sin permutar: {base:.3f}")
    for _, f in imp[imp.grupo != "grupo"].head(6).iterrows():
        print(f"  {f.feature:9s} ({f.grupo:7s}): el AUC cae {f.caida_auc:.4f} +- {f.de:.4f}")
    for g in grupos:
        print(f"  {g['feature']:20s}: el AUC cae {g['caida_auc']:.4f} +- {g['de']:.4f}")
    print("  Las features muy correlacionadas (ppr_a1, ppr_a2 y ppr_a3 son casi iguales; rmssd, nrmssd y sdnn "
          "tambien se parecen) se reparten la importancia: permutar una sola deja a la otra, por eso se "
          "informa tambien la caida al permutar cada grupo entero.")
    return imp


# ---------------------------------------------------------------------------
# 6. Analisis de errores
# ---------------------------------------------------------------------------

def errores(d, preds):
    e = d[["id_ventana", "sujeto", "y", "ritmo_mayoritario", "frac_fa", "frac_valido", "dur_s"]].copy()
    for m, p in preds.items():
        q = p.set_index("id_ventana").loc[e["id_ventana"]]
        e[f"pred_{m}"] = q["y_pred"].values.astype(bool)
        e[f"error_{m}"] = e[f"pred_{m}"] != e["y"]
    e["transicion"] = pd.cut(e["frac_fa"], [-0.01, 0.0, 0.5, 0.999, 1.0],
                             labels=["sin FA (0)", "poca FA (0-50 %)", "mucha FA (50-99 %)", "toda FA (100 %)"])
    e["rr_validos"] = pd.cut(e["frac_valido"], [-0.01, 0.9, 0.999, 1.0], labels=["< 90 %", "90-99 %", "100 %"])
    tablas = {}
    for col in ("ritmo_mayoritario", "transicion", "rr_validos"):
        t = e.groupby(col, observed=True).agg(n=("y", "size"), frac_fa=("y", "mean"),
                                               **{f"error_{m}": (f"error_{m}", "mean") for m in MODELOS})
        t.to_csv(os.path.join(SAL, f"errores_por_{col}.csv"), float_format="%.4f")
        tablas[col] = t

    # donde cambia la prediccion al sacar la wavelet
    arregla = e["error_svm_sin_wavelet"] & ~e["error_svm"]
    rompe = ~e["error_svm_sin_wavelet"] & e["error_svm"]
    cambio = e.assign(arregla=arregla, rompe=rompe).groupby("ritmo_mayoritario").agg(
        n=("y", "size"), corrige_wavelet=("arregla", "sum"), empeora_wavelet=("rompe", "sum"))
    cambio["neto"] = cambio.corrige_wavelet - cambio.empeora_wavelet
    cambio.to_csv(os.path.join(SAL, "errores_cambio_por_wavelet.csv"))

    # figura: tasa de error por ritmo, con y sin wavelet
    t = tablas["ritmo_mayoritario"]
    t = t[t.n >= 50].sort_values("error_svm", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(t)); ancho = 0.38
    for i, m in enumerate(("svm_sin_wavelet", "svm")):
        ax.bar(x + (i - 0.5) * ancho, 100 * t[f"error_{m}"], ancho, color=COLOR[m], label=NOMBRE[m])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}\n(n = {int(n)})" for r, n in zip(t.index, t.n)], fontsize=15)
    ax.set_ylabel("Ventanas mal clasificadas (%)", fontsize=18)
    ax.tick_params(axis="y", labelsize=16)
    ax.legend(fontsize=16)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("Errores del SVM según el ritmo anotado de la ventana", fontsize=17)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "svm_errores_por_ritmo.png"), dpi=150)
    plt.close(fig)

    print("\n--- Interpretacion del analisis de errores ---")
    tot = {m: e[f"error_{m}"].mean() for m in MODELOS}
    print(f"  Error global: {100 * tot['svm']:.1f} % con wavelet, {100 * tot['svm_sin_wavelet']:.1f} % sin wavelet.")
    for col, t in tablas.items():
        peor = t["error_svm"].idxmax()
        print(f"  Por {col}: el mayor error con wavelet es en '{peor}' ({100 * t.loc[peor, 'error_svm']:.1f} %, "
              f"n = {int(t.loc[peor, 'n'])}); " + "; ".join(
                  f"{i}: {100 * r.error_svm:.1f} % (sin wavelet {100 * r.error_svm_sin_wavelet:.1f} %)"
                  for i, r in t.iterrows()))
    print(f"  Al agregar la wavelet se corrigen {int(arregla.sum())} ventanas y se rompen {int(rompe.sum())} "
          f"(neto {int(arregla.sum() - rompe.sum()):+d}). Por ritmo: " + "; ".join(
              f"{i}: {int(r.corrige_wavelet)} corregidas / {int(r.empeora_wavelet)} empeoradas"
              for i, r in cambio.sort_values("neto", ascending=False).iterrows()))
    fp = e[(~e["y"]) & e["pred_svm"]]
    if len(fp):
        rit = fp["ritmo_mayoritario"].value_counts(normalize=True)
        print(f"  Falsos positivos ({len(fp)}): " + ", ".join(f"{i} {100 * v:.0f} %" for i, v in rit.head(4).items()))
        conc = fp["sujeto"].value_counts()
        print(f"  Los 3 sujetos con mas falsos positivos juntan el {100 * conc.head(3).sum() / len(fp):.0f} % "
              f"de los falsos positivos.")
    return tablas, cambio


# ---------------------------------------------------------------------------

def figura_ablacion(t):
    f = t[t.fold != "global"].copy()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for m in ("svm_sin_wavelet", "svm"):
        g = f[f.modelo == m]
        ax.plot(g.fold.astype(int), g.F1.astype(float), "o-", ms=12, lw=3, color=COLOR[m], label=NOMBRE[m])
    ax.set_xticks(sorted(f.fold.astype(int).unique()))
    ax.set_xlabel("Fold de test (sujetos distintos)", fontsize=18)
    ax.set_ylabel("F1", fontsize=18)
    ax.tick_params(labelsize=16)
    ax.legend(fontsize=16)
    ax.grid(alpha=0.3)
    ax.set_title("Ablación: el mismo SVM con y sin las 24 features wavelet", fontsize=17)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "svm_ablacion_f1_por_fold.png"), dpi=150)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    os.makedirs(SAL, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    d = cargar()
    datos = "todas las ventanas de train" if COMPLETO else f"submuestra de {N_SUBMUESTRA} ventanas de train"
    grilla_txt = ("region de 3 x 3 alrededor del optimo de la grilla de Hsu de cada fold" if HSU else
                  f"grilla de {len(GRILLA['svc__C']) * len(GRILLA['svc__gamma'])} combinaciones")
    print(f"\n1-3. SVM por fold ({datos}, {grilla_txt}, {N_JOBS} procesos)")
    preds, hps, mods = entrenar_todo(d)
    t, _ = resumen_ablacion(preds)
    figura_ablacion(t)
    print("\n4. Curva de aprendizaje")
    curva_aprendizaje(d, hps)
    print("\n5. Importancia por permutacion")
    importancia(d, mods)
    if not PRUEBA:
        print("\n6. Analisis de errores")
        errores(d, preds)
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Predicciones en {PRED}, tablas en {SAL}, figuras svm_*.png")


if __name__ == "__main__":
    main()
