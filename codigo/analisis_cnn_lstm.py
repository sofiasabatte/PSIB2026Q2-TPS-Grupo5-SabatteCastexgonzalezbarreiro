"""
RESPONSABLE: Sofi

Qué hace: análisis de los resultados de la CNN-LSTM para poder explicarlos.
  1. matriz de confusión global
  2. curva ROC (global y por fold) y punto de operación real (umbral por fold)
  3. distribución del score para cada clase
  4. errores según el tipo de ritmo de la ventana (ritmo_mayoritario)
  5. errores según cuánto de la ventana es FA (frac_fa): las ventanas de transición
  6. desempeño por sujeto
  7. qué pasa al mover el umbral (Se, Esp, VPP, F1)
  8. (opcional) comparación con Dash en las ventanas que ambos clasifican

Qué entra: resultados/final/predicciones/cnn_lstm.csv y ventanas.csv (y dash.csv si se pide).
Qué sale: resultados/final/figuras/cnn_*.png y resultados/final/tablas_cnn/*.csv

Cómo correrlo (desde la raíz del repo):
  python codigo/analisis_cnn_lstm.py
  python codigo/analisis_cnn_lstm.py --comparar-dash
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DIR = os.path.join("resultados", "final")
FIG = os.path.join(DIR, "figuras")
TAB = os.path.join(DIR, "tablas_cnn")
COLORES = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]


def coma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def conteos(y, pred):
    y, pred = y.astype(bool), pred.astype(bool)
    return dict(VP=int((y & pred).sum()), FN=int((y & ~pred).sum()), FP=int((~y & pred).sum()), VN=int((~y & ~pred).sum()))


def metricas(y, pred):
    c = conteos(y, pred)
    se = c["VP"] / (c["VP"] + c["FN"]) if c["VP"] + c["FN"] else np.nan
    esp = c["VN"] / (c["VN"] + c["FP"]) if c["VN"] + c["FP"] else np.nan
    vpp = c["VP"] / (c["VP"] + c["FP"]) if c["VP"] + c["FP"] else np.nan
    f1 = 2 * vpp * se / (vpp + se) if vpp == vpp and se == se and (vpp + se) else np.nan
    return dict(Se=se, Esp=esp, VPP=vpp, F1=f1, **c)


def roc(y, s):
    o = np.argsort(-s, kind="stable")
    y = y[o].astype(bool)
    tp, fp = np.cumsum(y), np.cumsum(~y)
    tpr, fpr = tp / max(tp[-1], 1), fp / max(fp[-1], 1)
    fpr, tpr = np.r_[0, fpr], np.r_[0, tpr]
    return fpr, tpr, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparar-dash", action="store_true")
    ap.add_argument("--pred", default=os.path.join(DIR, "predicciones", "cnn_lstm.csv"))
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)

    P = pd.read_csv(a.pred, dtype={"id_ventana": str})
    V = pd.read_csv(os.path.join(DIR, "ventanas.csv"), dtype={"id_ventana": str})
    D = P.merge(V[["id_ventana", "registro", "sujeto", "frac_fa", "ritmo_mayoritario"]], on="id_ventana", how="left")
    y, s, pred = D["y_true"].values, D["score"].values, D["y_pred"].values
    print(f"ventanas: {len(D)} | FA: {int(y.sum())} ({y.mean():.1%})")

    # 1. matriz de confusión
    c = conteos(y, pred)
    M = np.array([[c["VN"], c["FP"]], [c["FN"], c["VP"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(M / M.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]:,}".replace(",", ".") + f"\n({coma(100 * M[i, j] / M[i].sum(), 1)} % de la fila)",
                    ha="center", va="center", fontsize=10, color="white" if M[i, j] / M[i].sum() > .5 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred. no FA", "pred. FA"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["real no FA", "real FA"])
    ax.set_title("Matriz de confusión (todas las ventanas)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cnn_matriz_confusion.png"), dpi=200, facecolor="white"); plt.close(fig)
    m = metricas(y, pred)
    print("\n1. Matriz de confusión:", c)
    print("   Se {Se:.3f}  Esp {Esp:.3f}  VPP {VPP:.3f}  F1 {F1:.3f}".format(**m))
    print(f"   De cada 100 ventanas FA, la red detecta {100 * m['Se']:.0f}; de cada 100 que marca como FA, {100 * m['VPP']:.0f} lo son.")

    # 2. ROC
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for k, g in D.groupby("fold"):
        f, t, au = roc(g["y_true"].values, g["score"].values)
        ax.plot(f, t, lw=1.2, color=COLORES[int(k) % 5], alpha=.8, label=f"fold {k} (AUC {coma(au, 3)})")
    f, t, au = roc(y, s)
    ax.plot(f, t, "k", lw=2.2, label=f"global (AUC {coma(au, 3)})")
    ax.plot(1 - m["Esp"], m["Se"], "o", ms=9, color="#710000", label="punto de operación (umbral de Youden por fold)")
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set_xlabel("1 − especificidad (falsos positivos)"); ax.set_ylabel("sensibilidad"); ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.3)
    ax.set_title("Curva ROC de la CNN-LSTM")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cnn_roc.png"), dpi=200, facecolor="white"); plt.close(fig)
    print(f"\n2. AUC global {au:.3f}")

    # 3. distribución del score
    fig, ax = plt.subplots(figsize=(6.2, 4))
    b = np.linspace(0, 1, 41)
    ax.hist(s[y == 0], b, alpha=.65, color="#4C72B0", label="no FA", density=True)
    ax.hist(s[y == 1], b, alpha=.65, color="#C44E52", label="FA", density=True)
    ax.axvline(.5, color="k", ls="--", lw=1); ax.set_yscale("log")
    ax.set_xlabel("score de la red (probabilidad de FA)"); ax.set_ylabel("densidad (escala log)"); ax.legend(); ax.set_title("Distribución del score por clase")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cnn_scores.png"), dpi=200, facecolor="white"); plt.close(fig)
    zona = ((s > .2) & (s < .8)).mean()
    print(f"\n3. Ventanas con score entre 0,2 y 0,8 (dudosas para la red): {100 * zona:.1f} %")

    # 4. por tipo de ritmo
    filas = []
    for r, g in D.groupby("ritmo_mayoritario"):
        yy, pp = g["y_true"].values.astype(bool), g["y_pred"].values.astype(bool)
        filas.append(dict(ritmo=r, ventanas=len(g), pct_marcadas_FA=100 * pp.mean(), errores=int((yy != pp).sum()),
                          pct_error=100 * (yy != pp).mean(), FA_reales=int(yy.sum())))
    T = pd.DataFrame(filas).sort_values("ventanas", ascending=False)
    T.to_csv(os.path.join(TAB, "por_ritmo.csv"), index=False)
    print("\n4. Por ritmo mayoritario de la ventana:\n", T.round(1).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(T["ritmo"], T["pct_marcadas_FA"], color="#8172B3")
    for i, (v, n) in enumerate(zip(T["pct_marcadas_FA"], T["ventanas"])):
        ax.text(i, v + 1, f"{coma(v, 1)} %\n(n={format(n, ',').replace(',', '.')})", ha="center", fontsize=8)
    ax.set_ylabel("% de ventanas marcadas como FA"); ax.set_ylim(0, 115); ax.set_title("Qué marca la red como FA, según el ritmo real de la ventana")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cnn_por_ritmo.png"), dpi=200, facecolor="white"); plt.close(fig)

    # 5. por fracción de FA en la ventana
    D["bin_fa"] = pd.cut(D["frac_fa"], [-.001, 0, .1, .3, .5, .7, .9, .999, 1.0],
                         labels=["0", "0–0,1", "0,1–0,3", "0,3–0,5", "0,5–0,7", "0,7–0,9", "0,9–1", "1"])
    g = D.groupby("bin_fa", observed=True).agg(ventanas=("y_true", "size"), pct_marcadas_FA=("y_pred", lambda v: 100 * v.mean()))
    g.to_csv(os.path.join(TAB, "por_frac_fa.csv"))
    print("\n5. Por fracción de latidos FA dentro de la ventana:\n", g.round(1).to_string())
    fp = ((D["y_true"] == 0) & (D["y_pred"] == 1)); fn = ((D["y_true"] == 1) & (D["y_pred"] == 0))
    print(f"   Falsos positivos en ventanas sin latidos FA: {100 * (fp & (D['frac_fa'] == 0)).sum() / fp.sum():.0f} %; "
          f"falsos negativos en ventanas 100 % FA: {100 * (fn & (D['frac_fa'] == 1)).sum() / fn.sum():.0f} %; "
          f"ventanas mixtas (0 < frac < 1): {100 * ((D['frac_fa'] > 0) & (D['frac_fa'] < 1)).mean():.1f} % del total")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(g.index.astype(str), g["pct_marcadas_FA"], color="#CCB974")
    ax.axvline(3.5, color="k", ls="--", lw=1)
    ax.set_xlabel("fracción de latidos en FA en la ventana (la etiqueta es FA si > 0,5)"); ax.set_ylabel("% marcadas como FA")
    ax.set_title("% marcado como FA según la fracción de latidos en FA")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cnn_por_frac_fa.png"), dpi=200, facecolor="white"); plt.close(fig)

    # 6. por sujeto
    filas = []
    for sj, gg in D.groupby("sujeto"):
        yy, pp = gg["y_true"].values, gg["y_pred"].values
        mm = metricas(yy, pp)
        filas.append(dict(sujeto=sj, fold=int(gg["fold"].iloc[0]), ventanas=len(gg), FA=int(yy.sum()), FP=mm["FP"], FN=mm["FN"],
                          Se=mm["Se"], Esp=mm["Esp"]))
    S = pd.DataFrame(filas)
    S.to_csv(os.path.join(TAB, "por_sujeto.csv"), index=False)
    print("\n6. Sujetos con más errores (FP + FN):\n", S.assign(err=S.FP + S.FN).sort_values("err", ascending=False).head(8).round(3).to_string(index=False))
    tot = (S.FP + S.FN).sum()
    top = (S.FP + S.FN).sort_values(ascending=False).head(5).sum()
    print(f"   Los 5 sujetos con más errores concentran el {100 * top / tot:.0f} % de todos los errores.")

    # 7. umbral
    umb = np.linspace(.05, .95, 19)
    U = pd.DataFrame([dict(umbral=u, **{k: v for k, v in metricas(y, (s >= u).astype(int)).items() if k in ("Se", "Esp", "VPP", "F1")}) for u in umb])
    U.to_csv(os.path.join(TAB, "umbral.csv"), index=False)
    m5 = metricas(y, (s >= .5).astype(int))
    print(f"   Con umbral fijo 0,5 sobre todos los scores: Se {m5['Se']:.3f} Esp {m5['Esp']:.3f} VPP {m5['VPP']:.3f} F1 {m5['F1']:.3f} (umbral por fold: F1 {m['F1']:.3f})")
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for col, lab in [("Se", "sensibilidad"), ("Esp", "especificidad"), ("VPP", "VPP"), ("F1", "F1")]:
        ax.plot(U["umbral"], U[col], lw=2, label=lab)
    ax.axvline(.5, color="k", ls="--", lw=1); ax.set_xlabel("umbral sobre el score"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("Qué pasa al mover el umbral")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cnn_umbral.png"), dpi=200, facecolor="white"); plt.close(fig)
    mejor = U.loc[U["F1"].idxmax()]
    print(f"\n7. Umbral con mejor F1: {mejor['umbral']:.2f} (F1 {mejor['F1']:.3f}, Se {mejor['Se']:.3f}, Esp {mejor['Esp']:.3f}, VPP {mejor['VPP']:.3f})")

    # 8. comparación con Dash
    if a.comparar_dash:
        Dd = pd.read_csv(os.path.join(DIR, "predicciones", "dash.csv"), dtype={"id_ventana": str})
        C = D.merge(Dd[["id_ventana", "y_pred"]].rename(columns={"y_pred": "dash"}), on="id_ventana", how="inner")
        print(f"\n8. Comparación en las {len(C)} ventanas que clasifican ambos modelos:")
        for nom, col in [("CNN-LSTM", "y_pred"), ("Dash", "dash")]:
            mm = metricas(C["y_true"].values, C[col].values)
            print("   {:9s} Se {Se:.3f}  Esp {Esp:.3f}  VPP {VPP:.3f}  F1 {F1:.3f}".format(nom, **mm))
        fa = C["y_true"] == 1
        print(f"   FA que Dash pierde y la red detecta: {int(((C.dash == 0) & (C.y_pred == 1) & fa).sum())}; "
              f"al revés: {int(((C.dash == 1) & (C.y_pred == 0) & fa).sum())}")
        print(f"   Falsos positivos de Dash que la red evita: {int(((C.dash == 1) & (C.y_pred == 0) & ~fa).sum())}; "
              f"al revés: {int(((C.dash == 0) & (C.y_pred == 1) & ~fa).sum())}")
    print("\nfiguras en", FIG, "| tablas en", TAB)


if __name__ == "__main__":
    main()
