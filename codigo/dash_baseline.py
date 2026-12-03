"""
RESPONSABLE: Sofi

Qué hace: línea de base del trabajo final, la regla de Dash et al. (2009).
La regla es binaria (se cumplen o no tres umbrales a la vez), así que se
reporta un único punto de operación, sin AUC. Por cada fold de test se
recalibran los umbrales (nrmssd, shannon, tpr mínimo y máximo) con los otros 4
folds, usando ajustar_dash de roc_umbral.py (maximiza Youden en train), y se
aplican al fold de test. Como referencia se guarda también la regla con los
umbrales publicados (regla_dash).

Las ventanas sin nrmssd, tpr o shannon (sin RR válidos suficientes) no se
clasifican: se informan aparte como no analizables, no se imputan.

Qué entra: resultados/final/ventanas.csv, folds.csv y features_hrv.csv
(columnas nrmssd, tpr, shannon).

Qué sale:
  resultados/final/predicciones/dash.csv        id_ventana, fold, y_true, score, y_pred
  resultados/final/predicciones/dash_publicada.csv   igual, con umbrales publicados
  resultados/final/dash_no_analizables.csv      ventanas sin features, que la regla no clasifica
  resultados/final/dash_umbrales.csv            umbrales elegidos en cada fold
  resultados/final/dash_metricas.csv            Se, Esp, VPP, F1 y exactitud por fold y global

Cómo correrlo (desde la raíz del repo): python codigo/dash_baseline.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roc_umbral as ru

DIR = os.path.join("resultados", "final")
DIR_PRED = os.path.join(DIR, "predicciones")
COLUMNAS = ["nrmssd", "tpr", "shannon"]


def cargar():
    """Une ventanas, folds y features. etiqueta queda como 'FA' / 'noFA'."""
    vent = pd.read_csv(os.path.join(DIR, "ventanas.csv"), dtype={"registro": str})
    folds = pd.read_csv(os.path.join(DIR, "folds.csv"))
    feat = pd.read_csv(os.path.join(DIR, "features_hrv.csv"))
    df = vent[["id_ventana", "registro", "sujeto", "etiqueta"]].merge(
        folds, on="sujeto", how="left")
    df = df.merge(feat[["id_ventana"] + COLUMNAS], on="id_ventana", how="left")
    if df["fold"].isna().any():
        raise SystemExit("hay sujetos sin fold en folds.csv")
    df["fold"] = df["fold"].astype(int)
    return df


def filas(df):
    """roc_umbral trabaja con una lista de diccionarios."""
    return df[["registro", "sujeto", "etiqueta"] + COLUMNAS].to_dict("records")


def tabla_pred(df, pred, y):
    return pd.DataFrame({"id_ventana": df["id_ventana"].values,
                         "fold": df["fold"].values,
                         "y_true": y.astype(int),
                         "score": pred.astype(int),   # binario: el score es la propia predicción
                         "y_pred": pred.astype(int)})


def main():
    todo = cargar()
    ok = todo[COLUMNAS].notna().all(axis=1)
    no = todo[~ok]
    df = todo[ok].reset_index(drop=True)
    print(f"{len(todo)} ventanas; {len(no)} no analizables (sin nrmssd, tpr o shannon): "
          f"{(no['etiqueta'] == 'FA').sum()} FA y {(no['etiqueta'] != 'FA').sum()} noFA; "
          f"se evalúan {len(df)}")
    pred = np.zeros(len(df), dtype=bool)
    y = (df["etiqueta"] == "FA").values
    umbrales, metr = [], []
    for k in sorted(df["fold"].unique()):
        tr, te = df["fold"] != k, df["fold"] == k
        u = ru.ajustar_dash(filas(df[tr]))
        p, yk = ru.aplicar_dash(filas(df[te]), u)
        pred[te.values] = p
        umbrales.append(dict(fold=k, nrmssd=u[0], shannon=u[1], tpr_min=u[2], tpr_max=u[3]))
        metr.append(dict(fold=k, **ru.metricas(p, yk)))
        print(f"fold {k}: {ru.texto_dash(u)}  Se={metr[-1]['Se']:.3f} Esp={metr[-1]['Esp']:.3f}")
    metr.append(dict(fold="global", **ru.metricas(pred, y)))

    pub, _ = ru.regla_dash(filas(df))
    mp = ru.metricas(pub, y)
    print("global recalibrada:", {a: round(float(b), 3) for a, b in metr[-1].items() if a != "fold"})
    print("global publicada  :", {a: round(float(b), 3) for a, b in mp.items()})

    os.makedirs(DIR_PRED, exist_ok=True)
    tabla_pred(df, pred, y).to_csv(os.path.join(DIR_PRED, "dash.csv"), index=False)
    tabla_pred(df, pub, y).to_csv(os.path.join(DIR_PRED, "dash_publicada.csv"), index=False)
    no[["id_ventana", "registro", "sujeto", "fold", "etiqueta"]].to_csv(
        os.path.join(DIR, "dash_no_analizables.csv"), index=False)
    pd.DataFrame(umbrales).to_csv(os.path.join(DIR, "dash_umbrales.csv"), index=False)
    pd.DataFrame(metr + [dict(fold="publicada", **mp)]).to_csv(
        os.path.join(DIR, "dash_metricas.csv"), index=False)


if __name__ == "__main__":
    main()
