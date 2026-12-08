# Evaluacion conjunta de los modelos: metricas, curvas ROC, comparacion por sujeto
# y analisis de errores (matrices de confusion y donde se equivoca cada modelo).
#
# Que hace, sobre las MISMAS ventanas para todos los modelos (se sacan las no
# analizables, sin CoSEn ni features de Dash, y las que falten en alguna prediccion):
#   1. Enfoque del avance: umbral unico sobre el CoSEn, la mejor feature sola, elegido
#      con Youden en los 4 folds de train y aplicado al fold de test (roc_umbral.py).
#   2. Metricas globales y por fold de cada modelo: matriz de confusion, exactitud,
#      sensibilidad, especificidad, VPP, VPN y F1; AUC solo para los que dan un puntaje.
#      La CNN-LSTM va dos veces: con los hiperparametros de Andersen et al. (2019) y con
#      los de la busqueda de Sofi (elegidos en validacion); se informan las dos.
#      Dash es binaria: en la ROC va, como en la Fig. 3a de Dash et al. (2009), la curva
#      que sale de variar solo el umbral de Shannon con los umbrales de nRMSSD y TPR fijos
#      (curva parcial, sin AUC comparable).
#   3. Comparacion por sujeto (Saeb et al., 2017): F1 por sujeto (sujetos con FA) y
#      especificidad por sujeto (sujetos con no-FA), Wilcoxon pareado entre cada par de
#      modelos y correccion de Holm (estadistica.py).
#   4. Errores: segun el ritmo anotado (ritmo_mayoritario), en ventanas de transicion,
#      segun la frecuencia cardiaca y su concentracion en pocos sujetos.
#   5. Tabla con lo que reporta cada paper, con su base y su validacion.
#
# Que entra: resultados/final/ventanas.csv, features_hrv.csv, folds.csv y
#            predicciones/<modelo>.csv (id_ventana, fold, y_true, score, y_pred)
# Que sale:  resultados/final/evaluacion/*.csv y resultados/final/figuras/evaluacion_*.png
#            (las *_presentacion.png son versiones con letra grande para las diapositivas)
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/evaluar.py
# Los modelos cuyas predicciones todavia no existen se saltean con un aviso.

import os
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import roc_umbral as ru
from estadistica import holm

FINAL = os.path.join(config.RES, "final")
PRED = os.path.join(FINAL, "predicciones")
SALIDA = os.path.join(FINAL, "evaluacion")
FIG = os.path.join(FINAL, "figuras")

# nombre en tablas y figuras -> archivo de predicciones
MODELOS = {
    "Dash publicada": os.path.join(PRED, "dash_publicada.csv"),
    "Dash recalibrada": os.path.join(PRED, "dash.csv"),
    "SVM": os.path.join(PRED, "svm.csv"),
    "SVM sin wavelet": os.path.join(PRED, "svm_sin_wavelet.csv"),
    "CNN-LSTM (hp de Andersen)": os.path.join(PRED, "cnn_lstm.csv"),
    "CNN-LSTM (búsqueda de hp)": os.path.join(FINAL, "cnn_lstm_busqueda_hp", "cnn_lstm.csv"),
}
BINARIOS = {"Dash publicada", "Dash recalibrada"}     # sin puntaje continuo: sin AUC
AVANCE = "Umbral CoSEn (avance)"

# Lo que reporta cada paper (verificado en los PDF de la carpeta Papers del Drive)
PAPERS = [
    dict(trabajo="Dash et al. (2009)", metodo="regla de 3 umbrales sobre RR", base="MIT-BIH AF (ajuste); MIT-BIH Arritmias (prueba)",
         validacion="umbrales ajustados en una base y probados en otra", Se=0.944, Esp=0.951, VPP=np.nan, F1=np.nan, AUC=np.nan,
         nota="Se/Esp en MIT-BIH AF; en Arritmias 0,902 / 0,912"),
    dict(trabajo="Asgari et al. (2015)", metodo="SWT + SVM sobre ECG", base="MIT-BIH AF",
         validacion="2 folds estratificados", Se=0.970, Esp=0.971, VPP=np.nan, F1=np.nan, AUC=0.995, nota=""),
    dict(trabajo="Kennedy et al. (2016)", metodo="Random Forest con CoSEn, CV, RMSSD y MAD", base="bases MIT-BIH de PhysioNet combinadas",
         validacion="entrenamiento y prueba en bases separadas", Se=0.928, Esp=0.983, VPP=0.921, F1=np.nan, AUC=np.nan, nota=""),
    dict(trabajo="Andersen et al. (2019)", metodo="CNN-LSTM sobre RR", base="MIT-BIH AF y otras de PhysioNet (89 sujetos)",
         validacion="5 folds", Se=0.9898, Esp=0.9695, VPP=np.nan, F1=np.nan, AUC=np.nan, nota=""),
    dict(trabajo="ArNet2 (Tsutsui et al., 2025)", metodo="red profunda sobre RR", base="SHDB-AF (nuestra base)",
         validacion="entrenada con otras bases, probada en SHDB-AF", Se=np.nan, Esp=np.nan, VPP=np.nan, F1=0.92, AUC=np.nan, nota=""),
]


def metricas(y, p):
    tp = int(np.sum(y & p)); fp = int(np.sum(~y & p)); fn = int(np.sum(y & ~p)); tn = int(np.sum(~y & ~p))
    div = lambda a, b: a / b if b else np.nan
    se, esp, vpp, vpn = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp), div(tn, tn + fn)
    f1 = div(2 * vpp * se, vpp + se) if not (np.isnan(vpp) or np.isnan(se)) else np.nan
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, Exactitud=div(tp + tn, len(y)),
                Se=se, Esp=esp, VPP=vpp, VPN=vpn, F1=f1)


def cargar():
    v = pd.read_csv(os.path.join(FINAL, "ventanas.csv"), dtype={"registro": str}, low_memory=False)
    f = pd.read_csv(os.path.join(FINAL, "features_hrv.csv"),
                    usecols=["id_ventana", "media_rr", "cosen", "nrmssd", "tpr", "shannon"])
    folds = pd.read_csv(os.path.join(FINAL, "folds.csv"))
    d = v.merge(f, on="id_ventana").merge(folds, on="sujeto")
    preds = {}
    for nombre, ruta in MODELOS.items():
        if os.path.exists(ruta):
            preds[nombre] = pd.read_csv(ruta).set_index("id_ventana")
        else:
            print(f"aviso: no está {ruta}; se saltea {nombre}")
    ok = d[["cosen", "nrmssd", "tpr", "shannon"]].notna().all(axis=1)
    for p in preds.values():
        ok &= d["id_ventana"].isin(p.index)
    print(f"ventanas: {len(d)}; se sacan {int((~ok).sum())} no analizables o faltantes; quedan {int(ok.sum())}")
    d = d[ok].reset_index(drop=True)
    d["y"] = d["etiqueta"].eq("FA").values
    pred, score = {}, {}
    for nombre, p in preds.items():
        q = p.loc[d["id_ventana"]]
        if not (q["fold"].values == d["fold"].values).all():
            raise SystemExit(f"{nombre}: los folds no coinciden con folds.csv")
        pred[nombre] = q["y_pred"].values.astype(bool)
        score[nombre] = q["score"].values.astype(float)
    return d, pred, score


def puntaje_dash(d):
    """Puntaje de Dash para la ROC, como en Dash et al. (2009, p. 1705, Fig. 3a): Shannon
    cuando la ventana cumple las condiciones de nRMSSD y TPR, y -1 si no las cumple.
    Variar el umbral sobre este puntaje es variar solo SeThresh con los otros dos fijos."""
    u = pd.read_csv(os.path.join(FINAL, "dash_umbrales.csv")).set_index("fold")
    rec = np.full(len(d), -1.0)
    for k in sorted(d["fold"].unique()):
        sel = (d["fold"] == k).values
        r = u.loc[k]
        ok = (d["nrmssd"].values > r.nrmssd) & (d["tpr"].values >= r.tpr_min) & (d["tpr"].values <= r.tpr_max)
        rec[sel & ok] = d["shannon"].values[sel & ok]
    # publicada: nRMSSD > 0,1 y TPR entre 0,54 y 0,77 (Dash et al. 2009, Tabla 1)
    ok = (d["nrmssd"].values > 0.1) & (d["tpr"].values >= 0.54) & (d["tpr"].values <= 0.77)
    pub = np.where(ok, d["shannon"].values, -1.0)
    return {"Dash recalibrada": rec, "Dash publicada": pub}


def umbral_cosen(d):
    """Enfoque del avance: FA si CoSEn >= u, con u de Youden en train (curva_roc de roc_umbral)."""
    pred = np.zeros(len(d), dtype=bool)
    umbrales = []
    for k in sorted(d["fold"].unique()):
        tr, te = d["fold"] != k, d["fold"] == k
        u, se, esp = ru.curva_roc(d.loc[tr, "cosen"].values, d.loc[tr, "y"].values)
        mejor = u[np.argmax(se + esp - 1)]
        pred[te.values] = d.loc[te, "cosen"].values >= mejor
        umbrales.append(dict(fold=k, umbral_cosen=float(mejor)))
    return pred, d["cosen"].values, pd.DataFrame(umbrales)


def por_sujeto(d, pred, nombres):
    """F1 por sujeto (los que tienen FA) y especificidad por sujeto (los que tienen no-FA)."""
    filas = []
    for s, g in d.groupby("sujeto"):
        y = g["y"].values
        for m in nombres:
            r = metricas(y, pred[m][g.index])
            filas.append(dict(sujeto=s, modelo=m, n_FA=int(y.sum()), n_noFA=int((~y).sum()),
                              F1=r["F1"] if y.any() else np.nan, Esp=r["Esp"] if (~y).any() else np.nan))
    return pd.DataFrame(filas)


def wilcoxon_pares(ps, nombres):
    filas = []
    for metrica in ["F1", "Esp"]:
        t = ps.pivot(index="sujeto", columns="modelo", values=metrica)
        bloque = []
        for a, b in combinations(nombres, 2):
            x = t[[a, b]].dropna()
            dif = x[a] - x[b]
            p = stats.wilcoxon(dif).pvalue if (dif != 0).any() else 1.0
            bloque.append(dict(metrica=metrica, modelo_a=a, modelo_b=b, n_sujetos=len(x),
                               mediana_a=x[a].median(), mediana_b=x[b].median(),
                               mediana_dif=dif.median(), p=float(p)))
        for f, aj in zip(bloque, holm([f["p"] for f in bloque])):
            f["p_holm"] = float(aj)
        filas += bloque
    return pd.DataFrame(filas)


def figura_confusion(conf, nombres):
    ncol = min(3, len(nombres))                 # en filas de a 3 para que se lea a ancho de página
    nfil = int(np.ceil(len(nombres) / ncol))
    fig, ax = plt.subplots(nfil, ncol, figsize=(4.2 * ncol, 4.3 * nfil), squeeze=False)
    for a in ax.flat[len(nombres):]:
        a.axis("off")
    for a, m in zip(ax.flat, nombres):
        r = conf[(conf.modelo == m) & (conf.fold == "global")].iloc[0]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        pct = cm / cm.sum(axis=1, keepdims=True)
        a.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cm[i, j]:,}".replace(",", ".") + f"\n({pct[i, j]:.0%})", ha="center", va="center",
                       color="white" if pct[i, j] > 0.5 else "black", fontsize=13)
        a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["no-FA", "FA"], yticklabels=["no-FA", "FA"],
              xlabel="predicho", ylabel="real", title=f"{m}\nF1 {r.F1:.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "evaluacion_matrices_confusion.png"), dpi=150)
    plt.close(fig)


def figura_roc(d, pred, score, nombres, score_dash):
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    y = d["y"].values
    for ax in axs:
        for m in nombres:
            if m in BINARIOS:
                s = score_dash[m]
                u = np.unique(np.quantile(s[s > -1], np.linspace(0, 1, 201)))
                se = np.array([(s[y] >= v).mean() for v in u])
                fpr = np.array([(s[~y] >= v).mean() for v in u])
                ax.plot(fpr, se, "--", lw=2.5, label=f"{m} (variando solo Shannon)")
            else:
                u, se, esp = ru.curva_roc(score[m], y)
                ax.plot(1 - esp, se, lw=2, label=f"{m} (AUC {ru.auc(score[m], y):.3f})")
    axs[0].plot([0, 1], [0, 1], ":", color="gray")
    axs[0].set(xlabel="1 − especificidad", ylabel="sensibilidad", title="Curvas ROC (todas las ventanas de test)")
    axs[0].legend(loc="lower right", fontsize=9)
    axs[1].set(xlim=(0, 0.3), ylim=(0.6, 1.0), xlabel="1 − especificidad", ylabel="sensibilidad",
               title="Zoom: zona de alta sensibilidad y especificidad")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "evaluacion_roc.png"), dpi=150)
    plt.close(fig)


def errores(d, pred, nombres):
    filas = []
    for m in nombres:
        p = pred[m]
        fp_total = int((~d["y"] & p).sum())
        for ritmo, g in d.groupby("ritmo_mayoritario"):
            pg = p[g.index]
            fp = int((~g["y"].values & pg).sum()); fn = int((g["y"].values & ~pg).sum())
            filas.append(dict(modelo=m, ritmo=ritmo, n=len(g), pred_FA=pg.mean(), FP=fp, FN=fn,
                              frac_de_los_FP=fp / fp_total if fp_total else np.nan))
    por_ritmo = pd.DataFrame(filas)

    tipo = np.select([d.frac_fa == 0, d.frac_fa == 1, d.frac_fa > 0.5],
                     ["pura no-FA", "pura FA", "mixta, etiqueta FA"], "mixta, etiqueta no-FA")
    trans = pd.DataFrame([dict(modelo=m, tipo=t, n=int((tipo == t).sum()),
                               error=(d["y"].values[tipo == t] != pred[m][tipo == t]).mean())
                          for m in nombres for t in np.unique(tipo)])

    banda = pd.cut(60 / d["media_rr"], [0, 60, 80, 100, 120, 1000], labels=["<60", "60-80", "80-100", "100-120", ">120"])
    fc = pd.DataFrame([dict(modelo=m, clase=c, banda_fc=b, n=int(sel.sum()),
                            error=(d["y"].values[sel] != pred[m][sel]).mean() if sel.any() else np.nan)
                       for m in nombres for c in ["FA", "noFA"] for b in banda.cat.categories
                       for sel in [((d["etiqueta"] == c) & (banda == b)).values]])

    filas = []
    for m in nombres:
        g = pd.DataFrame({"sujeto": d["sujeto"], "FP": ~d["y"].values & pred[m], "FN": d["y"].values & ~pred[m]})
        g = g.groupby("sujeto")[["FP", "FN"]].sum()
        for t in ["FP", "FN"]:
            s = g[t].sort_values(ascending=False)
            filas.append(dict(modelo=m, error=t, total=int(s.sum()),
                              frac_top5_sujetos=s.head(5).sum() / s.sum() if s.sum() else np.nan,
                              top5=", ".join(f"{i} ({v})" for i, v in s.head(5).items())))
    return por_ritmo, trans, fc, pd.DataFrame(filas)


def figura_errores(por_ritmo, trans, fc, nombres):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ritmos = [r for r in ["sinusal", "aleteo", "taquicardia_auricular", "bigeminia_auricular", "FA"]
              if r in set(por_ritmo.ritmo)]
    pr = por_ritmo.pivot(index="ritmo", columns="modelo", values="pred_FA").loc[ritmos, nombres]
    pr.plot.bar(ax=ax[0], width=0.8, rot=20)
    ax[0].set(ylabel="fracción predicha como FA", title="Predicho FA según el ritmo anotado", ylim=(0, 1), xlabel="")
    ax[0].legend(fontsize=8)
    orden = ["pura no-FA", "mixta, etiqueta no-FA", "mixta, etiqueta FA", "pura FA"]
    tr = trans.pivot(index="tipo", columns="modelo", values="error").loc[orden, nombres]
    tr.plot.bar(ax=ax[1], width=0.8, rot=15, legend=False)
    ax[1].set(ylabel="tasa de error", title="Ventanas puras y de transición", xlabel="")
    for m in nombres:
        q = fc[(fc.modelo == m) & (fc.clase == "noFA")]
        ax[2].plot(q.banda_fc.astype(str), q.error, "o-", label=m)
    ax[2].set(xlabel="frecuencia cardíaca (lpm)", ylabel="tasa de falsos positivos",
              title="Ventanas no-FA: falsos positivos según la frecuencia")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "evaluacion_errores.png"), dpi=150)
    plt.close(fig)


GRUPOS_MATRICES = {"dash": ["Dash publicada", "Dash recalibrada"],
                   "svm": ["SVM", "SVM sin wavelet"],
                   "cnn": ["CNN-LSTM (hp de Andersen)", "CNN-LSTM (búsqueda de hp)"],
                   "cosen": ["Umbral CoSEn (avance)"],
                   "todas": ["Umbral CoSEn (avance)", "Dash publicada", "Dash recalibrada", "SVM", "SVM sin wavelet",
                             "CNN-LSTM (hp de Andersen)", "CNN-LSTM (búsqueda de hp)"]}


def matrices_presentacion(conf):
    """Matrices de confusión globales con letra grande, una figura por parte de la presentación."""
    plt.rcParams.update({"font.size": 22})
    for clave, nombres in GRUPOS_MATRICES.items():
        nombres = [m for m in nombres if m in set(conf.modelo)]
        if not nombres:
            continue
        ncol = min(4, len(nombres)); nfil = int(np.ceil(len(nombres) / ncol))
        fig, ax = plt.subplots(nfil, ncol, figsize=(7.5 * ncol, 7 * nfil), squeeze=False)
        for a in ax.flat[len(nombres):]:
            a.axis("off")
        for a, m in zip(ax.flat, nombres):
            r = conf[(conf.modelo == m) & (conf.fold == "global")].iloc[0]
            cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
            pct = cm / cm.sum(axis=1, keepdims=True)
            a.imshow(pct, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    a.text(j, i, f"{cm[i, j]:,}".replace(",", ".") + f"\n({pct[i, j]:.0%})", ha="center", va="center",
                           color="white" if pct[i, j] > 0.5 else "black", fontsize=26)
            a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["no-FA", "FA"], yticklabels=["no-FA", "FA"],
                  xlabel="predicho", ylabel="real", title=f"{m}\nF1 {r.F1:.2f}")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"evaluacion_matrices_{clave}_presentacion.png"), dpi=120)
        plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def figuras_presentacion(conf, por_ritmo, fc, d, pred, score, nombres, score_dash):
    """Versiones con letra grande para las diapositivas 24 a 26 (se leen desde el fondo del aula)."""
    plt.rcParams.update({"font.size": 20})
    sin_pub = [m for m in nombres if m != "Dash publicada"]
    g = conf[conf.fold == "global"].set_index("modelo").loc[sin_pub]
    corto = {m: m.replace("Umbral CoSEn (avance)", "Umbral CoSEn").replace("Dash recalibrada", "Dash")
             .replace("CNN-LSTM (hp de Andersen)", "CNN-LSTM").replace("CNN-LSTM (búsqueda de hp)", "CNN-LSTM\n(búsqueda)")
             .replace("SVM sin wavelet", "SVM\nsin wavelet") for m in nombres}
    fig, ax = plt.subplots(figsize=(16, 6.5))
    metr = ["Se", "Esp", "VPP", "F1"]
    x = np.arange(len(sin_pub)); w = 0.2
    for i, mt in enumerate(metr):
        b = ax.bar(x + (i - 1.5) * w, g[mt].values, w, label=mt)
        ax.bar_label(b, fmt="%.2f", fontsize=13, padding=2)
    ax.set_xticks(x, [corto[m] for m in sin_pub]); ax.set_ylim(0.6, 1.0); ax.set_ylabel("valor")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "evaluacion_metricas_presentacion.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 7.5))
    y = d["y"].values
    for m in sin_pub:
        if m in BINARIOS:
            s = score_dash[m]
            u = np.unique(np.quantile(s[s > -1], np.linspace(0, 1, 201)))
            ax.plot([(s[~y] >= v).mean() for v in u], [(s[y] >= v).mean() for v in u], "--", lw=4, label=f"{corto[m]} (sin AUC)")
        else:
            u, se, esp = ru.curva_roc(score[m], y)
            ax.plot(1 - esp, se, lw=4, label=f"{corto[m]} (AUC {ru.auc(score[m], y):.2f})".replace("\n", " "))
    ax.set(xlim=(0, 0.3), ylim=(0.6, 1.0), xlabel="1 − especificidad", ylabel="sensibilidad")
    ax.legend(loc="lower right", fontsize=17)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "evaluacion_roc_presentacion.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(17, 6.5))
    ritmos = [r for r in ["sinusal", "aleteo", "taquicardia_auricular", "FA"] if r in set(por_ritmo.ritmo)]
    pr = por_ritmo.pivot(index="ritmo", columns="modelo", values="pred_FA").loc[ritmos, sin_pub]
    pr.index = [r.replace("taquicardia_auricular", "taquicardia\nauricular") for r in pr.index]
    pr.columns = [corto[c].replace("\n", " ") for c in pr.columns]
    pr.plot.bar(ax=ax[0], width=0.8, rot=0, legend=False)
    ax[0].set(ylabel="predicho como FA", ylim=(0, 1), title="Según el ritmo anotado", xlabel="")
    for m in sin_pub:
        q = fc[(fc.modelo == m) & (fc.clase == "noFA")]
        ax[1].plot(q.banda_fc.astype(str), q.error, "o-", lw=3, ms=9, label=corto[m].replace("\n", " "))
    ax[1].set(xlabel="frecuencia cardíaca (lpm)", ylabel="falsos positivos", title="Ventanas sin FA, según la frecuencia")
    ax[1].legend(fontsize=15)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "evaluacion_errores_presentacion.png"), dpi=150); plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def main():
    os.makedirs(SALIDA, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    d, pred, score = cargar()
    pred[AVANCE], score[AVANCE], umbrales = umbral_cosen(d)
    umbrales.to_csv(os.path.join(SALIDA, "umbral_cosen_avance.csv"), index=False)
    nombres = [AVANCE] + [m for m in MODELOS if m in pred]
    y = d["y"].values
    print(f"{len(d)} ventanas comunes ({y.mean():.1%} FA)")

    # 2. metricas globales y por fold (+ AUC de los modelos con puntaje)
    filas = []
    for m in nombres:
        auc = np.nan if m in BINARIOS else ru.auc(score[m], y)
        filas.append(dict(modelo=m, fold="global", **metricas(y, pred[m]), AUC=auc))
        for k in sorted(d["fold"].unique()):
            sel = (d["fold"] == k).values
            auc_k = np.nan if m in BINARIOS else ru.auc(score[m][sel], y[sel])
            filas.append(dict(modelo=m, fold=int(k), **metricas(y[sel], pred[m][sel]), AUC=auc_k))
    conf = pd.DataFrame(filas)
    conf.to_csv(os.path.join(SALIDA, "metricas.csv"), index=False)
    glob = conf[conf.fold == "global"].drop(columns="fold")
    print("\nMétricas globales:\n" + glob.round(3).to_string(index=False))
    rango = conf[conf.fold != "global"].groupby("modelo")[["F1", "Se", "Esp"]].agg(["min", "max"]).round(3)
    print("\nRango entre folds:\n" + rango.to_string())

    figura_confusion(conf, nombres)
    figura_roc(d, pred, score, nombres, puntaje_dash(d))

    # 3. por sujeto
    ps = por_sujeto(d, pred, nombres)
    ps.to_csv(os.path.join(SALIDA, "metricas_por_sujeto.csv"), index=False)
    principales = [m for m in nombres if m not in ("Dash publicada",)]
    wil = wilcoxon_pares(ps, principales)
    wil.to_csv(os.path.join(SALIDA, "wilcoxon_por_sujeto.csv"), index=False)
    print("\nWilcoxon pareado por sujeto (Holm):\n" + wil.round(4).to_string(index=False))

    # 4. errores
    por_ritmo, trans, fc, suj = errores(d, pred, nombres)
    por_ritmo.to_csv(os.path.join(SALIDA, "errores_por_ritmo.csv"), index=False)
    trans.to_csv(os.path.join(SALIDA, "errores_por_transicion.csv"), index=False)
    fc.to_csv(os.path.join(SALIDA, "errores_por_frecuencia.csv"), index=False)
    suj.to_csv(os.path.join(SALIDA, "errores_por_sujeto.csv"), index=False)
    figura_errores(por_ritmo, trans, fc, nombres)
    figuras_presentacion(conf, por_ritmo, fc, d, pred, score, nombres, puntaje_dash(d))
    matrices_presentacion(conf)
    print("\nPredicho FA por ritmo:\n" + por_ritmo.pivot(index="ritmo", columns="modelo", values="pred_FA")[nombres].round(3).to_string())
    print("\nFracción de los FP por ritmo:\n" + por_ritmo.pivot(index="ritmo", columns="modelo", values="frac_de_los_FP")[nombres].round(3).to_string())
    print("\nError por tipo de ventana:\n" + trans.pivot(index="tipo", columns="modelo", values="error")[nombres].round(3).to_string())
    print("\nn por tipo:", trans.drop_duplicates("tipo").set_index("tipo")["n"].to_dict())
    for c, t in [("noFA", "Falsos positivos"), ("FA", "Falsos negativos")]:
        q = fc[fc.clase == c]
        print(f"\n{t} por frecuencia:\n" + q.pivot(index="banda_fc", columns="modelo", values="error")[nombres].round(3).to_string()
              + "\n n: " + str(q.drop_duplicates("banda_fc").set_index("banda_fc")["n"].to_dict()))
    print("\nConcentración por sujeto:\n" + suj.to_string(index=False))

    # 5. papers
    pd.DataFrame(PAPERS).to_csv(os.path.join(SALIDA, "papers.csv"), index=False)


if __name__ == "__main__":
    main()
