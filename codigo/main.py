# MAIN: corre todo el analisis del final, de punta a punta, en orden.
#
# Que hace: llama a cada etapa como un script aparte (igual que correr_todo.py),
# en el orden en que dependen unas de otras:
#
#   0. seleccion        registros con anotaciones            (codigo/seleccion.py)
#   1. pipeline_rr      espectro, preprocesado, QRS, serie RR (codigo/correr_todo.py)
#   2. ventanas         ventanas de 60 RR "como vienen"       (codigo/ventanas.py)
#   3. folds            folds por sujeto (GroupKFold)         (codigo/folds.py)
#   4. features_hrv     features HRV por ventana              (codigo/features_hrv.py)
#   5. wavelet          SWT sobre el ECG (Asgari 2015)        (codigo/wavelet_ecg.py)
#   6. dash             linea de base: regla de Dash          (codigo/dash_baseline.py)
#   7. grilla_hsu       SVM, etapa 1 de Hsu: grilla completa   (codigo/grilla_hsu_subconjunto.py)
#   8. svm              Modelo 1: SVM RBF, etapa 2 de Hsu     (codigo/modelo_svm.py --completo --hsu)
#   9. cnn_lstm         Modelo 2: CNN-LSTM (Andersen 2019)    (codigo/modelo_cnn_lstm.py)
#  10. evaluar          metricas y comparacion de modelos     (codigo/evaluar.py)
#
# Cada etapa se saltea si su salida ya existe (para no repetir calculos largos,
# como el pipeline del ECG, que tarda entre 25 y 50 min). Con --forzar se
# vuelve a correr igual. Si el script de una etapa todavia no existe (porque
# esta en desarrollo), se avisa y se sigue con la siguiente.
#
# Como correrlo (desde la carpeta principal del repo):
#   python codigo/main.py                  # todo, salteando lo que ya esta hecho
#   python codigo/main.py --forzar         # todo, rehaciendo cada etapa
#   python codigo/main.py --desde folds    # desde una etapa en adelante
#   python codigo/main.py --solo svm       # una sola etapa
#   python codigo/main.py --listar         # muestra las etapas y su estado

import argparse
import os
import subprocess
import sys
import time

CODIGO = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join("resultados", "final")

# (nombre, script, salida que indica que la etapa ya esta hecha[, argumentos del script])
ETAPAS = [
    ("seleccion",    "seleccion.py",       "resultados/registros_anotados.csv"),
    ("pipeline_rr",  "correr_todo.py",     "resultados/rr"),
    ("ventanas",     "ventanas.py",        f"{FINAL}/ventanas.csv"),
    ("folds",        "folds.py",           f"{FINAL}/folds.csv"),
    ("features_hrv", "features_hrv.py",    f"{FINAL}/features_hrv.csv"),
    ("wavelet",      "wavelet_ecg.py",     f"{FINAL}/features_wavelet.csv"),
    ("dash",         "dash_baseline.py",   f"{FINAL}/predicciones/dash.csv"),
    ("grilla_hsu",   "grilla_hsu_subconjunto.py", f"{FINAL}/svm/grilla_hsu_subconjunto.csv"),
    ("svm",          "modelo_svm.py",      f"{FINAL}/predicciones/svm.csv", ["--completo", "--hsu"]),
    ("cnn_lstm",     "modelo_cnn_lstm.py", f"{FINAL}/predicciones/cnn_lstm.csv"),
    ("evaluar",      "evaluar.py",         f"{FINAL}/evaluacion/metricas.csv"),
]
ETAPAS = [e if len(e) == 4 else (*e, []) for e in ETAPAS]
NOMBRES = [e[0] for e in ETAPAS]


def hecha(salida):
    """Una etapa esta hecha si su archivo existe, o si su carpeta tiene archivos."""
    if os.path.isdir(salida):
        return len(os.listdir(salida)) > 0
    return os.path.isfile(salida)


def estado(nombre, script, salida):
    if not os.path.isfile(os.path.join(CODIGO, script)):
        return "falta el script"
    return "hecha" if hecha(salida) else "pendiente"


def correr(nombre, script, salida, args_script, forzar):
    est = estado(nombre, script, salida)
    if est == "falta el script":
        print(f"[{nombre}] {script} todavia no existe: se saltea")
        return True
    if est == "hecha" and not forzar:
        print(f"[{nombre}] ya hecha ({salida}): se saltea (usar --forzar para rehacer)")
        return True

    print(f"\n===== [{nombre}] python codigo/{script} {' '.join(args_script)} =====")
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(CODIGO, script)] + args_script)
    dt = (time.time() - t0) / 60
    if r.returncode != 0:
        print(f"[{nombre}] ERROR (codigo {r.returncode}) tras {dt:.1f} min")
        return False
    print(f"[{nombre}] listo en {dt:.1f} min")
    return True


def main():
    p = argparse.ArgumentParser(description="Corre el analisis completo del final.")
    p.add_argument("--forzar", action="store_true", help="rehace las etapas aunque ya esten hechas")
    p.add_argument("--desde", choices=NOMBRES, help="empieza desde esta etapa")
    p.add_argument("--solo", choices=NOMBRES, help="corre solo esta etapa")
    p.add_argument("--listar", action="store_true", help="muestra las etapas y su estado")
    args = p.parse_args()

    if args.listar:
        for nombre, script, salida, _ in ETAPAS:
            print(f"  {nombre:<13} {script:<27} {estado(nombre, script, salida)}")
        return

    etapas = ETAPAS
    if args.solo:
        etapas = [e for e in ETAPAS if e[0] == args.solo]
    elif args.desde:
        etapas = ETAPAS[NOMBRES.index(args.desde):]

    os.makedirs(os.path.join(FINAL, "predicciones"), exist_ok=True)
    t0 = time.time()
    for nombre, script, salida, args_script in etapas:
        # con --solo se fuerza esa etapa: si se pide explicitamente, es para correrla
        if not correr(nombre, script, salida, args_script, args.forzar or bool(args.solo)):
            print("\nSe corta aca: las etapas siguientes dependen de esta.")
            sys.exit(1)
    print(f"\nTodo listo en {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
