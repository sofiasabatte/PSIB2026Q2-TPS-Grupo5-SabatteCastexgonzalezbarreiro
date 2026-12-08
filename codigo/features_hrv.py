# ETAPA 4 DEL FINAL: caracteristicas HRV por ventana
#
# Que hace: para cada ventana de 60 RR de resultados/final/ventanas.csv calcula,
# sobre sus RR VALIDOS (sin ectopicos ni fuera de 0,25-2,5 s, criterio de la
# serie RR del avance), 13 caracteristicas de la serie RR:
#   - las 10 del TP de avance, importadas de caracteristicas.py (no copiadas):
#       media_rr, sdnn, rmssd (Task Force 1996); nrmssd, tpr, shannon
#       (Dash et al. 2009); sampen (Richman y Moorman 2000); lf, hf, lf_hf
#       (Lomb, Laguna et al. 1998; con ~1 min LF no es confiable, Task Force)
#   - cv = desvio / media del RR (Kennedy et al. 2016, ec. 2)
#   - mad = mediana(|RR - mediana(RR)|) (Kennedy et al. 2016, ec. 6)
#   - cosen = SampEn + ln(2r) - ln(media RR), con m = 1 y r = 30 ms, RR y r en
#     segundos (Lake y Moorman 2011; Kennedy et al. 2016, ec. 5). Como en Lake y
#     Moorman, r se agranda hasta que haya al menos 5 coincidencias de largo m+1,
#     para que la estimacion sea confiable con pocos latidos; el paso es 1/fs
#     (5 ms) y el minimo de 5 coincidencias es el de la implementacion de
#     PhysioNet (Cardiovascular Signal Toolbox, COSEn.m).
# No se aplica el filtro de mediana de 3 puntos de Kennedy: los ectopicos ya se
# marcan como invalidos con el criterio de Dash 2009 en la serie RR.
#
# Entra:  resultados/final/ventanas.csv, resultados/rr/<reg>.csv
# Sale:   resultados/final/features_hrv.csv (id_ventana, n_validos + 13 features)
#         resultados/final/figuras/boxplots_features_hrv.png
#         resultados/final/figuras/features_hrv_top4.png (las 4 que mas separan, para la presentacion)
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/features_hrv.py             # todas las ventanas
#   python codigo/features_hrv.py 001 002     # para probar

import csv
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from caracteristicas import caracteristicas, NOMBRES

FINAL = os.path.join(config.RES, "final")
COSEN_M = 1                    # Lake y Moorman 2011
COSEN_R_S = 0.030              # 30 ms (Lake y Moorman 2011)
COSEN_MIN_COINCIDENCIAS = 5    # PhysioNet Cardiovascular Signal Toolbox, COSEn.m
COLUMNAS = NOMBRES + ["cv", "mad", "cosen"]


def cv(rr):
    """Coeficiente de variacion (Kennedy et al. 2016, ec. 2)."""
    return rr.std(ddof=1) / rr.mean()


def mad(rr):
    """Desvio absoluto mediano (Kennedy et al. 2016, ec. 6)."""
    return np.median(np.abs(rr - np.median(rr)))


def _coincidencias(rr, m, r):
    """Pares de plantillas (sin contar cada una consigo misma) que coinciden
    dentro de r, para largo m y m+1 (Richman y Moorman 2000)."""
    n = len(rr) - m
    e_m = np.lib.stride_tricks.sliding_window_view(rr, m)[:n]
    e_m1 = np.lib.stride_tricks.sliding_window_view(rr, m + 1)[:n]
    d_m = np.max(np.abs(e_m[:, None, :] - e_m[None, :, :]), axis=2)
    d_m1 = np.max(np.abs(e_m1[:, None, :] - e_m1[None, :, :]), axis=2)
    b = (np.sum(d_m <= r) - n) / 2
    a = (np.sum(d_m1 <= r) - n) / 2
    return a, b


def cosen(rr, m=COSEN_M, r=COSEN_R_S, paso=1 / config.FS):
    """Coeficiente de entropia muestral (Lake y Moorman 2011; Kennedy 2016, ec. 5)."""
    if len(rr) < m + 3:
        return np.nan
    a, b = _coincidencias(rr, m, r)
    while a < COSEN_MIN_COINCIDENCIAS and r < 1.0:
        r += paso
        a, b = _coincidencias(rr, m, r)
    if a == 0 or b == 0:
        return np.nan
    return -np.log(a / b) + np.log(2 * r) - np.log(rr.mean())


def procesar_registro(args):
    # Ventanas con 0 o 1 RR validos dan NaN (se informan al final); se silencian sus avisos de numpy
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    reg, ventanas = args
    with open(os.path.join(config.RES, "rr", f"{reg}.csv"), newline="") as f:
        filas = list(csv.DictReader(f))
    t = np.array([float(x["t_s"]) for x in filas])
    rr = np.array([float(x["rr_s"]) for x in filas])
    ok = np.array([x["valido"] == "1" for x in filas])
    salida = []
    for v in ventanas:
        i, j = int(v["i_ini"]), int(v["i_fin"]) + 1
        m = ok[i:j]
        tv, rv = t[i:j][m], rr[i:j][m]
        fila = {"id_ventana": v["id_ventana"], "n_validos": int(m.sum())}
        try:
            fila.update(caracteristicas(tv, rv))
        except Exception:
            fila.update({k: np.nan for k in NOMBRES})
        fila["cv"] = cv(rv) if len(rv) > 1 else np.nan
        fila["mad"] = mad(rv) if len(rv) else np.nan
        fila["cosen"] = cosen(rv)
        salida.append(fila)
    return salida


def boxplots(filas):
    etiqueta = np.array([f["etiqueta"] for f in filas])
    fig, axs = plt.subplots(3, 5, figsize=(18, 10))
    for ax, col in zip(axs.flat, COLUMNAS):
        x = np.array([f[col] for f in filas], dtype=float)
        datos = [x[(etiqueta == k) & np.isfinite(x)] for k in ("FA", "noFA")]
        ax.boxplot(datos, tick_labels=["FA", "no-FA"], showfliers=False)
        ax.set_title(col, fontsize=14)
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.3)
    for ax in list(axs.flat)[len(COLUMNAS):]:
        ax.axis("off")
    fig.suptitle("Caracteristicas de la serie RR por clase (ventanas de 60 latidos, sin outliers)", fontsize=15)
    fig.tight_layout()
    os.makedirs(os.path.join(FINAL, "figuras"), exist_ok=True)
    ruta = os.path.join(FINAL, "figuras", "boxplots_features_hrv.png")
    fig.savefig(ruta, dpi=150)
    print("Figura:", ruta)


def figura_presentacion(filas, aucs):
    """Las 4 caracteristicas que mas separan, con letra grande, para la presentacion."""
    etiqueta = np.array([f["etiqueta"] for f in filas])
    top = sorted(aucs, key=aucs.get, reverse=True)[:4]
    fig, axs = plt.subplots(1, 4, figsize=(16, 5.2))
    for ax, col in zip(axs, top):
        x = np.array([f[col] for f in filas], dtype=float)
        datos = [x[(etiqueta == k) & np.isfinite(x)] for k in ("FA", "noFA")]
        b = ax.boxplot(datos, tick_labels=["FA", "no-FA"], showfliers=False, widths=0.6, patch_artist=True)
        for caja, color in zip(b["boxes"], ["#c0392b", "#7f8c8d"]):
            caja.set_facecolor(color)
            caja.set_alpha(0.6)
        for m in b["medians"]:
            m.set_color("k")
            m.set_linewidth(2)
        ax.set_title(f"{col} (AUC {aucs[col]:.2f})".replace(".", ","), fontsize=22)
        ax.tick_params(labelsize=18)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    ruta = os.path.join(FINAL, "figuras", "features_hrv_top4.png")
    fig.savefig(ruta, dpi=150)
    print("Figura:", ruta)


def auc_por_caracteristica(filas):
    """AUC de cada caracteristica sola (ventanas), orientada para que sea >= 0,5."""
    from sklearn.metrics import roc_auc_score
    y = np.array([f["etiqueta"] == "FA" for f in filas])
    aucs = {}
    for col in COLUMNAS:
        x = np.array([f[col] for f in filas], dtype=float)
        m = np.isfinite(x)
        a = roc_auc_score(y[m], x[m])
        aucs[col] = max(a, 1 - a)
    return aucs


def main():
    with open(os.path.join(FINAL, "ventanas.csv"), newline="") as f:
        ventanas = list(csv.DictReader(f))
    pedidos = sys.argv[1:]
    if pedidos:
        ventanas = [v for v in ventanas if v["registro"] in pedidos]
    por_reg = {}
    for v in ventanas:
        por_reg.setdefault(v["registro"], []).append(v)

    n_proc = config.N_PROCESOS or max(os.cpu_count() - 1, 1)
    with Pool(n_proc) as pool:
        partes = pool.map(procesar_registro, sorted(por_reg.items()))
    filas = [f for p in partes for f in p]

    salida = os.path.join(FINAL, "features_hrv.csv" if not pedidos else "features_hrv_prueba.csv")
    with open(salida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id_ventana", "n_validos"] + COLUMNAS)
        w.writeheader()
        for fila in filas:
            w.writerow({k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
                        for k, v in fila.items()})
    print(f"{len(filas)} ventanas -> {salida}")

    etiq = {v["id_ventana"]: v["etiqueta"] for v in ventanas}
    for fila in filas:
        fila["etiqueta"] = etiq[fila["id_ventana"]]
    print("\nMediana por clase (FA / no-FA) y ventanas con NaN:")
    for col in COLUMNAS:
        x = np.array([fl[col] for fl in filas], dtype=float)
        e = np.array([fl["etiqueta"] for fl in filas])
        print(f"  {col:9s} {np.nanmedian(x[e == 'FA']):10.4f} {np.nanmedian(x[e == 'noFA']):10.4f}   NaN: {np.isnan(x).sum()}")
    if not pedidos:
        aucs = auc_por_caracteristica(filas)
        print("\nAUC de cada caracteristica sola:")
        for col in sorted(aucs, key=aucs.get, reverse=True):
            print(f"  {col:9s} {aucs[col]:.3f}")
        boxplots(filas)
        figura_presentacion(filas, aucs)


if __name__ == "__main__":
    main()
