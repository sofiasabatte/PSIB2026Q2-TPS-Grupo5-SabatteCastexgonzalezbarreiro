# ETAPA 5 DEL FINAL: caracteristicas wavelet del ECG (SWT, Asgari et al. 2015)
#
# Que hace: para cada ventana de 60 RR de resultados/final/ventanas.csv toma el
# ECG de la derivacion NASA entre t_ini_s y t_fin_s y calcula 24 caracteristicas
# con la transformada wavelet estacionaria (SWT), como Asgari et al. (2015):
#   - filtro pasabanda config.PASABANDA_WAVELET_HZ (0,5-50 Hz) con fase cero
#     (Asgari 2015, sec. 2.1.1). Butterworth de orden 2 con sosfiltfilt, como
#     comun.filtrar_ecg: el paper usa un eliptico pero no da su rizado ni su
#     atenuacion, asi que no se puede reproducir exacto.
#   - SWT db5 de 6 niveles, con relleno de ceros hasta multiplo de 64
#     (Asgari 2015, sec. 2.1.1 y 2.3). A 200 Hz la banda de 4-9 Hz cae en d4
#     (6,25-12,5 Hz) y d5 (3,1-6,25 Hz).
#   - de cada uno de los 12 coeficientes (d1..d6, a1..a6):
#       ppr = maximo / promedio del periodograma (ventana de Hamming) en 4-9 Hz
#             (Asgari 2015, ec. 3)
#       lee = entropia de log-energia, suma de log(c^2) (Asgari 2015, ec. 4),
#             DIVIDIDA por la cantidad de muestras. Adaptacion: Asgari usa
#             segmentos de duracion fija; nuestras ventanas de 60 latidos duran
#             distinto (mas cortas en FA) y la suma crece con la duracion
#             (notebooks/02_wavelet.ipynb, seccion 4).
# Las funciones son las de notebooks/02_wavelet.ipynb, sin cambios.
#
# Lectura: cada registro se lee una sola vez y se filtra entero; despues se
# cortan las ventanas. Si el registro no esta en data/shdb-af, wfdb lo baja de
# PhysioNet; si la descarga se corta, se reintenta (REINTENTOS). Cada registro
# terminado se guarda en data/cache_wavelet/<reg>.csv (data/ no va a git), asi
# que si la corrida se interrumpe, al volver a correrla solo se calculan los que
# faltan. Si un registro falla igual, se informa al final y no se escribe el CSV
# completo hasta que esten todos. Es equivalente a leer cada ventana con un margen y
# filtrarla (lo que hace el notebook): el transitorio del filtro solo queda en
# los bordes del registro, no en cada ventana. Los registros se procesan en
# paralelo (config.N_PROCESOS), como features_hrv.py.
#
# Canal: ECG2 = derivacion NASA (EDA de Sofi, notebooks/01_EDA.ipynb; Herzog et
# al. 1992; Waktare et al. 1998). config.CANAL sigue en 0 para el pipeline de RR,
# por eso el canal se fija aca y no se usa comun.leer_tramo.
#
# Entra:  resultados/final/ventanas.csv, data/shdb-af/<reg>.dat/.hea (o PhysioNet)
# Sale:   resultados/final/features_wavelet.csv (id_ventana + 24 columnas:
#           ppr_d1..d6, ppr_a1..a6, lee_d1..d6, lee_a1..a6)
#         resultados/final/figuras/boxplots_features_wavelet.png
#         resultados/final/figuras/features_wavelet_top4.png (las 4 que mas separan, para la presentacion)
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/wavelet_ecg.py             # todas las ventanas
#   python codigo/wavelet_ecg.py 001 002     # para probar -> features_wavelet_prueba.csv

import csv
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pywt
import wfdb
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import comun

FINAL = os.path.join(config.RES, "final")
CACHE = os.path.join("data", "cache_wavelet")   # resultados por registro (data/ esta en el .gitignore)
REINTENTOS = 4                 # intentos de lectura por registro si la descarga de PhysioNet se corta
ESPERA_S = 20                  # espera entre intentos (se duplica en cada uno)
FS = config.FS
CANAL_WAVELET = 1              # ECG2 = derivacion NASA (EDA de Sofi)
WAVELET = "db5"                # Asgari 2015, sec. 2.3
NIVELES = 6                    # Asgari 2015, sec. 2.3
BANDA_F_HZ = (4.0, 9.0)        # banda de las ondas f (Asgari 2015, sec. 2.1.2.1)
COLUMNAS = ([f"ppr_d{l}" for l in range(1, NIVELES + 1)] + [f"ppr_a{l}" for l in range(1, NIVELES + 1)]
            + [f"lee_d{l}" for l in range(1, NIVELES + 1)] + [f"lee_a{l}" for l in range(1, NIVELES + 1)])


# ---------------------------------------------------------------------------
# Funciones de notebooks/02_wavelet.ipynb
# ---------------------------------------------------------------------------

def filtrar_wavelet(x, fs=FS):
    """Pasabanda 0,5-50 Hz con fase cero (Asgari 2015, sec. 2.1.1)."""
    sos = signal.butter(2, config.PASABANDA_WAVELET_HZ, btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def swt_coeficientes(x, wavelet=WAVELET, niveles=NIVELES):
    """SWT con relleno de ceros hasta multiplo de 2^niveles. Devuelve dos
    diccionarios {nivel: coeficientes} (detalle y aproximacion), recortados al
    largo original para que el relleno no entre en las features."""
    n = len(x)
    xp = np.pad(x, (0, (-n) % (2 ** niveles)))
    coef = pywt.swt(xp, wavelet, level=niveles, trim_approx=False)  # [(a6, d6), ..., (a1, d1)]
    d, a = {}, {}
    for i, (ca, cd) in enumerate(coef):
        nivel = niveles - i
        a[nivel], d[nivel] = ca[:n], cd[:n]
    return d, a


def ppr_banda(c, fs=FS, banda=BANDA_F_HZ):
    """Maximo / promedio del periodograma (Hamming) dentro de 4-9 Hz (Asgari 2015, ec. 3)."""
    f, p = signal.periodogram(c, fs=fs, window="hamming")
    m = (f >= banda[0]) & (f <= banda[1])
    media = p[m].mean()
    return p[m].max() / media if media > 0 else np.nan


def entropia_log_energia(c):
    """Suma de log(c^2) (Asgari 2015, ec. 4) dividida por la cantidad de muestras.
    Se excluyen los coeficientes exactamente nulos (log(0) diverge), como wentropy de Matlab."""
    c2 = c[c != 0] ** 2
    return np.sum(np.log(c2)) / len(c2) if len(c2) else np.nan


def features_wavelet(x):
    """24 features de una ventana ya filtrada."""
    d, a = swt_coeficientes(x)
    out = {}
    for tipo, cs in (("d", d), ("a", a)):
        for l in range(1, NIVELES + 1):
            out[f"ppr_{tipo}{l}"] = ppr_banda(cs[l])
    for tipo, cs in (("d", d), ("a", a)):
        for l in range(1, NIVELES + 1):
            out[f"lee_{tipo}{l}"] = entropia_log_energia(cs[l])
    return out


# ---------------------------------------------------------------------------
# Procesamiento por registro
# ---------------------------------------------------------------------------

def leer_canal(reg):
    """Registro entero del canal NASA, en mV. Reintenta si la descarga se corta."""
    nombre, pn = comun._ruta(reg)
    for intento in range(1, REINTENTOS + 1):
        try:
            rec = wfdb.rdrecord(nombre, channels=[CANAL_WAVELET], pn_dir=pn)
            return rec.p_signal[:, 0]
        except Exception as e:
            if intento == REINTENTOS:
                raise
            espera = ESPERA_S * 2 ** (intento - 1)
            print(f"  {reg}: fallo la lectura ({type(e).__name__}), reintento en {espera} s", flush=True)
            time.sleep(espera)


def leer_cache(reg, ventanas):
    """Filas guardadas de un registro, si estan y son de las mismas ventanas."""
    ruta = os.path.join(CACHE, f"{reg}.csv")
    if not os.path.exists(ruta):
        return None
    with open(ruta, newline="") as f:
        filas = list(csv.DictReader(f))
    if [fl["id_ventana"] for fl in filas] != [v["id_ventana"] for v in ventanas]:
        return None
    return [{"id_ventana": fl["id_ventana"], **{k: float(fl[k]) for k in COLUMNAS}} for fl in filas]


def guardar(ruta, filas):
    with open(ruta, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id_ventana"] + COLUMNAS)
        w.writeheader()
        for fila in filas:
            w.writerow({k: (f"{float(v):.6g}" if isinstance(v, (float, np.floating)) else v)
                        for k, v in fila.items()})


def procesar_registro(args):
    """Devuelve (reg, filas, error). Si el registro ya esta en la cache, la usa."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    reg, ventanas = args
    guardadas = leer_cache(reg, ventanas)
    if guardadas is not None:
        return reg, guardadas, None
    t0 = time.time()
    try:
        x = filtrar_wavelet(leer_canal(reg))
    except Exception as e:
        print(f"  {reg}: ERROR al leer ({type(e).__name__}: {e})", flush=True)
        return reg, None, f"{type(e).__name__}: {e}"
    salida = []
    for v in ventanas:
        a = int(round(float(v["t_ini_s"]) * FS))
        b = min(int(round(float(v["t_fin_s"]) * FS)) + 1, len(x))
        fila = {"id_ventana": v["id_ventana"]}
        try:
            fila.update(features_wavelet(x[a:b]))
        except Exception:
            fila.update({k: np.nan for k in COLUMNAS})
        salida.append(fila)
    os.makedirs(CACHE, exist_ok=True)
    guardar(os.path.join(CACHE, f"{reg}.csv"), salida)
    print(f"  {reg}: {len(ventanas)} ventanas en {time.time() - t0:.0f} s", flush=True)
    return reg, salida, None


# ---------------------------------------------------------------------------
# Figuras y resumen
# ---------------------------------------------------------------------------

def boxplots(filas):
    etiqueta = np.array([f["etiqueta"] for f in filas])
    fig, axs = plt.subplots(4, 6, figsize=(20, 13))
    for ax, col in zip(axs.flat, COLUMNAS):
        x = np.array([f[col] for f in filas], dtype=float)
        datos = [x[(etiqueta == k) & np.isfinite(x)] for k in ("FA", "noFA")]
        ax.boxplot(datos, tick_labels=["FA", "no-FA"], showfliers=False)
        ax.set_title(col, fontsize=14)
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.3)
    fig.suptitle("Caracteristicas wavelet del ECG (SWT db5, ECG2) por clase, ventanas de 60 latidos, sin outliers",
                 fontsize=15)
    fig.tight_layout()
    os.makedirs(os.path.join(FINAL, "figuras"), exist_ok=True)
    ruta = os.path.join(FINAL, "figuras", "boxplots_features_wavelet.png")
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
    ruta = os.path.join(FINAL, "figuras", "features_wavelet_top4.png")
    fig.savefig(ruta, dpi=150)
    print("Figura:", ruta)


def auc_por_caracteristica(filas):
    """AUC de cada caracteristica sola, orientada para que sea >= 0,5, y si es mayor en FA."""
    from sklearn.metrics import roc_auc_score
    y = np.array([f["etiqueta"] == "FA" for f in filas])
    aucs, mayor_en_fa = {}, {}
    for col in COLUMNAS:
        x = np.array([f[col] for f in filas], dtype=float)
        m = np.isfinite(x)
        a = roc_auc_score(y[m], x[m])
        aucs[col], mayor_en_fa[col] = max(a, 1 - a), a >= 0.5
    return aucs, mayor_en_fa


def correlacion_duracion(filas, col):
    """Spearman entre una feature y la duracion de la ventana, dentro de cada clase."""
    from scipy.stats import spearmanr
    out = {}
    for k in ("FA", "noFA"):
        sel = [f for f in filas if f["etiqueta"] == k and np.isfinite(f[col])]
        rho, _ = spearmanr([f[col] for f in sel], [f["dur_s"] for f in sel])
        out[k] = rho
    return out


def main():
    with open(os.path.join(FINAL, "ventanas.csv"), newline="") as f:
        ventanas = list(csv.DictReader(f))
    pedidos = sys.argv[1:]
    if pedidos:
        ventanas = [v for v in ventanas if v["registro"] in pedidos]
    por_reg = {}
    for v in ventanas:
        por_reg.setdefault(v["registro"], []).append(v)

    n_proc = config.N_PROCESOS or max((os.cpu_count() or 2) - 1, 1)
    print(f"{len(ventanas)} ventanas de {len(por_reg)} registros, {n_proc} en paralelo")
    t0 = time.time()
    en_cache = [r for r in por_reg if os.path.exists(os.path.join(CACHE, f"{r}.csv"))]
    if en_cache:
        print(f"{len(en_cache)} registros ya estan en {CACHE}: se usan sin recalcular")
    with Pool(n_proc) as pool:
        partes = pool.map(procesar_registro, sorted(por_reg.items()))
    fallidos = {reg: err for reg, _, err in partes if err}
    if fallidos:
        print(f"\n{len(fallidos)} registros no se pudieron leer:")
        for reg, err in fallidos.items():
            print(f"  {reg}: {err}")
        print("Los demas quedaron guardados en " + CACHE + ". Volver a correr el mismo comando: "
              "solo se calculan los que faltan. No se escribio el CSV completo.")
        sys.exit(1)
    filas = [f for _, p, _ in partes for f in p]

    salida = os.path.join(FINAL, "features_wavelet.csv" if not pedidos else "features_wavelet_prueba.csv")
    guardar(salida, filas)
    print(f"{len(filas)} ventanas -> {salida} ({os.path.getsize(salida) / 1e6:.1f} MB, "
          f"limite de GitHub: 50 MB) en {(time.time() - t0) / 60:.1f} min")

    info = {v["id_ventana"]: v for v in ventanas}
    for fila in filas:
        v = info[fila["id_ventana"]]
        fila["etiqueta"] = v["etiqueta"]
        fila["dur_s"] = float(v["t_fin_s"]) - float(v["t_ini_s"])

    print("\nMediana por clase (FA / no-FA) y ventanas con NaN:")
    e = np.array([fl["etiqueta"] for fl in filas])
    for col in COLUMNAS:
        x = np.array([fl[col] for fl in filas], dtype=float)
        print(f"  {col:7s} {np.nanmedian(x[e == 'FA']):10.4f} {np.nanmedian(x[e == 'noFA']):10.4f}   NaN: {np.isnan(x).sum()}")

    if len(set(e)) == 2:
        aucs, mayor_en_fa = auc_por_caracteristica(filas)
        print("\nAUC de cada caracteristica sola (orientada >= 0,5):")
        for col in sorted(aucs, key=aucs.get, reverse=True):
            print(f"  {col:7s} {aucs[col]:.3f}  ({'mayor' if mayor_en_fa[col] else 'menor'} en FA)")
        print("\nCorrelacion de Spearman con la duracion de la ventana, dentro de cada clase")
        print("(la duracion de 60 latidos depende de la frecuencia cardiaca, que ya esta en las features del RR):")
        for col in ("ppr_d4", "ppr_d5", "lee_d4", "lee_d5"):
            r = correlacion_duracion(filas, col)
            print(f"  {col:7s} FA rho = {r['FA']:+.2f}   no-FA rho = {r['noFA']:+.2f}")
        mejor = max(aucs, key=aucs.get)
        print(f"\nLa caracteristica que mas separa sola es {mejor} (AUC {aucs[mejor]:.2f}). "
              f"Lo que aporta la wavelet sobre el RR lo mide la ablacion de la SVM (con y sin estas 24).")
        if not pedidos:
            boxplots(filas)
            figura_presentacion(filas, aucs)
    else:
        print("\nLas ventanas pedidas son de una sola clase: no se calcula AUC.")


if __name__ == "__main__":
    main()
