# =============================================================================
# RESPONSABLE: Juani
# =============================================================================
# ETAPA 2 DEL FINAL: ventanas de 60 RR "como vienen"
#
# Que hace: corta la serie RR de cada registro en ventanas de 60 intervalos
# consecutivos, sin solape, usando TODOS los intervalos (tambien los invalidos,
# las transiciones y los ritmos que no son FA ni sinusal). Es el esquema del
# benchmark de SHDB-AF (Tsutsui et al. 2025): ventanas de 60 latidos.
#   - etiqueta = FA si mas del 50 % de los 60 latidos son FA, si no noFA
#     (criterio de mayoria, como Dash et al. 2009 con sus 128 latidos).
#   - Solo se descartan las ventanas con mas del 50 % de latidos sin etiqueta
#     (antes de la primera anotacion de ritmo: no se sabe que ritmo es) y los
#     registros de config.REGISTROS_EXCLUIDOS (020, duplicado de 005).
#   - Los ultimos RR que no completan 60 se descartan.
#   - ritmo_mayoritario: el ritmo anotado mas frecuente en la ventana, con el
#     nombre real de la anotacion (sinusal, FA, aleteo, nodal, ...), para
#     analizar despues los errores por tipo de ritmo. La serie RR solo guarda
#     FA / noFA / otro, por eso se relee el .atr.
#   - frac_valido: fraccion de RR validos (sin ectopicos ni fuera de rango).
#     No se usa para descartar: queda para el analisis de errores.
#
# Entra:  resultados/rr/<reg>.csv, data/shdb-af/<reg>.atr,
#         resultados/registros_anotados.csv
# Sale:   resultados/final/ventanas.csv
#           id_ventana (<registro>_<i_ini con 6 digitos>), registro, sujeto,
#           i_ini, i_fin (indices de la fila de la serie RR, inclusive),
#           t_ini_s, t_fin_s (del R que abre el primer RR al que cierra el
#           ultimo), frac_fa, frac_valido, ritmo_mayoritario, etiqueta
#         resultados/final/secuencias_rr.npz
#           X (n x 60, float32, RR en segundos) e ids, en el mismo orden
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/ventanas.py              # todos los registros
#   python codigo/ventanas.py 001 002      # para probar

import csv
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import comun

N_RR = 60                      # Tsutsui et al. 2025 (benchmark de SHDB-AF)
UMBRAL_MAYORIA = 0.5           # FA si > 50 % de los latidos (Dash et al. 2009)
MAX_SIN_ETIQUETA = 0.5         # se descarta si > 50 % sin etiqueta
SALIDA = os.path.join(config.RES, "final")

# Nombres de las anotaciones de ritmo de la base (formato MIT-BIH).
NOMBRE_RITMO = {
    "(N": "sinusal",
    "(AFIB": "FA",
    "(AFL": "aleteo",
    "(NOD": "nodal",
    "(AT": "taquicardia_auricular",
    "(AB": "bigeminia_auricular",
    "(B": "bigeminia_ventricular",
    "(T": "trigeminia_ventricular",
    "(SVTA": "taquicardia_supraventricular",
    "(VT": "taquicardia_ventricular",
    "(SBR": "bradicardia_sinusal",
    "(PREX": "preexcitacion",
    "(PAT": "taquicardia_auricular_paroxistica",
}


def leer_rr(reg):
    """Serie RR de la etapa 6: t_s, rr_s, etiqueta y valido."""
    with open(os.path.join(config.RES, "rr", f"{reg}.csv"), newline="") as f:
        filas = list(csv.DictReader(f))
    t = np.array([float(r["t_s"]) for r in filas])
    rr = np.array([float(r["rr_s"]) for r in filas])
    etiqueta = np.array([r["etiqueta"] for r in filas], dtype=object)
    valido = np.array([int(r["valido"]) for r in filas])
    return t, rr, etiqueta, valido


def ritmo_por_latido(reg, t):
    """Ritmo anotado vigente en cada latido (R que cierra cada RR), con el
    nombre real de la anotacion. Antes de la primera anotacion: sin_etiqueta."""
    atr = comun.leer_anotaciones(reg, "atr")
    inicios, nombres = [], []
    for s, nota in zip(atr.sample, atr.aux_note):
        nota = nota.strip().strip("\x00")
        if nota.startswith("("):
            inicios.append(s)
            nombres.append(NOMBRE_RITMO.get(nota, nota.lstrip("(")))
    muestras = np.round(t * config.FS).astype(int)
    return comun.etiqueta_en(muestras, np.array(inicios), nombres)


def ventanas_registro(reg, sujeto):
    t, rr, etiqueta, valido = leer_rr(reg)
    ritmo = ritmo_por_latido(reg, t)
    filas, secuencias = [], []
    descartadas = 0
    for i in range(0, len(rr) - N_RR + 1, N_RR):
        j = i + N_RR
        frac_sin = np.mean(etiqueta[i:j] == "sin_etiqueta")
        if frac_sin > MAX_SIN_ETIQUETA:
            descartadas += 1
            continue
        frac_fa = np.mean(etiqueta[i:j] == "FA")
        filas.append({
            "id_ventana": f"{reg}_{i:06d}",
            "registro": reg,
            "sujeto": sujeto,
            "i_ini": i,
            "i_fin": j - 1,
            "t_ini_s": round(t[i] - rr[i], 3),
            "t_fin_s": round(t[j - 1], 3),
            "frac_fa": round(frac_fa, 4),
            "frac_valido": round(np.mean(valido[i:j]), 4),
            "ritmo_mayoritario": Counter(ritmo[i:j]).most_common(1)[0][0],
            "etiqueta": "FA" if frac_fa > UMBRAL_MAYORIA else "noFA",
        })
        secuencias.append(rr[i:j])
    return filas, secuencias, descartadas


def main():
    regs = [r for r in comun.registros_a_procesar() if r not in config.REGISTROS_EXCLUIDOS]
    sujetos = comun.subject_ids()
    os.makedirs(SALIDA, exist_ok=True)

    todas, X = [], []
    for reg in regs:
        filas, secuencias, descartadas = ventanas_registro(reg, sujetos[reg])
        todas += filas
        X += secuencias
        n_fa = sum(f["etiqueta"] == "FA" for f in filas)
        print(f"{reg}: {len(filas)} ventanas ({n_fa} FA), {descartadas} descartadas por sin_etiqueta")

    with open(os.path.join(SALIDA, "ventanas.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(todas[0].keys()))
        w.writeheader()
        w.writerows(todas)
    np.savez_compressed(os.path.join(SALIDA, "secuencias_rr.npz"),
                        X=np.array(X, dtype=np.float32),
                        ids=np.array([f["id_ventana"] for f in todas]))

    etiquetas = Counter(f["etiqueta"] for f in todas)
    print(f"\n{len(regs)} registros, {len(todas)} ventanas")
    for k, v in etiquetas.most_common():
        print(f"  {k:5s} {v:7d} ({100 * v / len(todas):.1f} %)")
    print("\nPor ritmo_mayoritario (etiqueta FA / noFA):")
    por_ritmo = Counter((f["ritmo_mayoritario"], f["etiqueta"]) for f in todas)
    for ritmo in sorted({r for r, _ in por_ritmo}, key=lambda r: -sum(v for (q, _), v in por_ritmo.items() if q == r)):
        print(f"  {ritmo:30s} FA {por_ritmo[(ritmo, 'FA')]:7d}   noFA {por_ritmo[(ritmo, 'noFA')]:7d}")


if __name__ == "__main__":
    main()
