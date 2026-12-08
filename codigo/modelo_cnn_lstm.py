"""
Qué hace: red CNN-LSTM sobre la serie RR cruda, con la arquitectura de Andersen
et al. (2019): dos Conv1d, max pooling, LSTM bidireccional (con dropout a su entrada, como
en el paper) y salida sigmoide. Las convoluciones usan zero padding. Cada ventana entra como una secuencia de 60 RR, sin features. Se
entrena y evalúa con los mismos 5 folds por sujeto que los otros modelos.

Por cada fold de test:
  - el resto de los folds es train; de ahí se separan, por sujeto, el 15 % de
    los sujetos como validación para elegir el umbral de Youden (ya no hay parada anticipada);
  - los RR se recortan a [RR_MIN, RR_MAX] y se estandarizan con la media y el
    desvío del train del fold;
  - pérdida BCE sin ponderar, como el paper (ec. 9);
  - SGD con Nesterov, 50 épocas fijas por fold, como el paper; se usa el modelo de la última época.
  - el umbral de decisión se elige con el índice de Youden (Se + Esp - 1) sobre los sujetos de
    validación, no sobre el test (como Dash y la SVM); con --umbral 0.5 se usa un umbral fijo.

Qué entra: resultados/final/ventanas.csv, folds.csv y secuencias_rr.npz.

Qué sale:
  resultados/final/predicciones/cnn_lstm.csv   id_ventana, fold, y_true, score, y_pred
  resultados/final/cnn_lstm_historial.csv      pérdida de train y de validación por época
  resultados/final/cnn_lstm_metricas.csv       Se, Esp, VPP, F1, AUC y exactitud por fold y global
  resultados/final/modelos/cnn_lstm_fold<k>.pt pesos del modelo de la última época de cada fold

Cómo correrlo (desde la raíz del repo, con el entorno tp_senales):
  python codigo/modelo_cnn_lstm.py --prueba         # prueba rápida, no escribe resultados
  python codigo/modelo_cnn_lstm.py --folds 0        # solo el fold 0
  python codigo/modelo_cnn_lstm.py --umbral 0.5     # umbral fijo en 0,5 en lugar de Youden
  python codigo/modelo_cnn_lstm.py                  # los 5 folds
"""
import argparse
import copy
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # si una operación no existe en la GPU de la Mac, usa la CPU

import numpy as np
import pandas as pd
import torch
from torch import nn

DIR = os.path.join("resultados", "final")
DIR_PRED = os.path.join(DIR, "predicciones")
DIR_MOD = os.path.join(DIR, "modelos")

# Hiperparámetros de Andersen et al. (2019); la fracción de validación es nuestra.
MOMENTUM = 0.99
# Valores de Andersen et al. (2019) salvo el lote de 256, que es decisión nuestra (el paper no informa el lote de
# entrenamiento); la búsqueda de hiperparámetros parte de acá.
HP_PAPER = dict(lr=0.0013, wd=1.7e-5, dropout=0.2, f1=60, f2=80, k1=5, k2=3, unidades=100, lote=256)
ENTEROS = ("f1", "f2", "k1", "k2", "unidades", "lote")
# Espacio de búsqueda (búsqueda aleatoria, se elige por la pérdida de validación)
# El espacio es amplio a propósito: no se acota de entrada, se explora con búsqueda aleatoria.
ESPACIO = dict(lr=[0.0003, 0.0013, 0.003, 0.01, 0.03], wd=[0.0, 1.7e-5, 1e-4, 1e-3],
               dropout=[0.0, 0.2, 0.4, 0.5], f1=[16, 32, 60, 100], f2=[32, 48, 80, 128],
               k1=[3, 5, 7, 9], k2=[3, 5, 7], unidades=[32, 50, 100, 150, 200], lote=[128, 256, 512])
MAX_EPOCAS = 50
PACIENCIA = None          # None: 50 épocas fijas, como el paper (sin parada anticipada)
FRAC_VAL = 0.15          # fracción de sujetos de train que se reserva para validación
RR_MIN, RR_MAX = 0.2, 2.5    # s; recorte de los RR extremos (hay ventanas con RR de hasta 1211 s)
SEMILLA = 0


class CnnLstm(nn.Module):
    """Entrada (lote, 60, 1) -> probabilidad de FA (se devuelve el logit)."""

    def __init__(self, hp=None):
        super().__init__()
        hp = {**HP_PAPER, **(hp or {})}
        hp = {k: (int(v) if k in ENTEROS else v) for k, v in hp.items()}
        self.conv1 = nn.Conv1d(1, hp["f1"], kernel_size=hp["k1"], padding=hp["k1"] // 2)
        self.conv2 = nn.Conv1d(hp["f1"], hp["f2"], kernel_size=hp["k2"], padding=hp["k2"] // 2)
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(hp["f2"], hp["unidades"], batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(hp["dropout"])
        self.salida = nn.Linear(2 * hp["unidades"], 1)

    def forward(self, x):                      # x: (lote, 60)
        h = x.unsqueeze(1)                     # (lote, 1, 60)
        h = torch.relu(self.conv1(h))          # (lote, 60, 60)
        h = torch.relu(self.conv2(h))          # (lote, 80, 60)
        h = self.pool(h)                       # (lote, 80, 30)
        h = h.transpose(1, 2)                  # (lote, 30, 80)
        _, (hn, _) = self.lstm(self.drop(h))   # dropout a la entrada de la LSTM (Andersen 2019, sec. 4); hn: (2, lote, 100)
        h = torch.cat([hn[0], hn[1]], dim=1)   # (lote, 200)
        return self.salida(h).squeeze(1)


def dispositivo(forzar_cpu):
    if not forzar_cpu and torch.backends.mps.is_available():
        return torch.device("mps")
    if not forzar_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def cargar():
    vent = pd.read_csv(os.path.join(DIR, "ventanas.csv"), usecols=["id_ventana", "sujeto", "etiqueta"],
                       dtype={"id_ventana": str})
    folds = pd.read_csv(os.path.join(DIR, "folds.csv"))
    d = np.load(os.path.join(DIR, "secuencias_rr.npz"), allow_pickle=True)
    X, ids = d["X"].astype(np.float32), d["ids"].astype(str)
    df = vent.merge(folds, on="sujeto", how="left")
    if df["fold"].isna().any():
        raise SystemExit("hay sujetos sin fold en folds.csv")
    # alinear las secuencias con las filas de ventanas.csv por id_ventana
    pos = pd.Series(np.arange(len(ids)), index=ids)
    if not df["id_ventana"].isin(pos.index).all():
        raise SystemExit("hay ventanas en ventanas.csv que no están en secuencias_rr.npz")
    X = X[pos[df["id_ventana"]].values]
    y = (df["etiqueta"] == "FA").values.astype(np.float32)
    return df, np.clip(X, RR_MIN, RR_MAX), y


def separar_validacion(sujetos_train, rng):
    sujetos = np.array(sorted(sujetos_train))
    rng.shuffle(sujetos)
    n_val = max(1, int(round(FRAC_VAL * len(sujetos))))
    return set(sujetos[:n_val])


def lotes(X, y, tamano, mezclar, rng=None):
    idx = np.arange(len(X))
    if mezclar:
        rng.shuffle(idx)
    for i in range(0, len(idx), tamano):
        j = idx[i:i + tamano]
        yield X[j], y[j]


@torch.no_grad()
def predecir(modelo, X, disp):
    modelo.eval()
    salida = []
    for xb, _ in lotes(X, np.zeros(len(X), dtype=np.float32), 4096, False):
        salida.append(torch.sigmoid(modelo(torch.from_numpy(xb).to(disp))).cpu().numpy())
    return np.concatenate(salida)


def perdida_media(modelo, X, y, crit, disp):
    modelo.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in lotes(X, y, 4096, False):
            p = modelo(torch.from_numpy(xb).to(disp))
            tot += crit(p, torch.from_numpy(yb).to(disp)).item() * len(xb)
            n += len(xb)
    return tot / n


def auc(score, y):
    """AUC por rangos (equivale a Mann-Whitney), sin depender de scikit-learn."""
    r = pd.Series(score).rank().values
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")


def umbral_youden(score, y):
    """Umbral que maximiza el índice de Youden J = Se + Esp - 1 (Youden, 1950) sobre (score, y).
    Se predice FA si score >= umbral."""
    o = np.argsort(-score, kind="stable")
    ys = y[o].astype(bool)
    tp, fp = np.cumsum(ys), np.cumsum(~ys)
    j = tp / max(tp[-1], 1) - fp / max(fp[-1], 1)
    return float(score[o][int(np.argmax(j))])


def metricas(score, y, umbral=0.5, pred=None):
    pred = (score >= umbral) if pred is None else pred.astype(bool)
    yb = y.astype(bool)
    vp, fn = np.sum(pred & yb), np.sum(~pred & yb)
    fp, vn = np.sum(pred & ~yb), np.sum(~pred & ~yb)
    se = vp / (vp + fn) if vp + fn else np.nan
    esp = vn / (vn + fp) if vn + fp else np.nan
    vpp = vp / (vp + fp) if vp + fp else np.nan
    f1 = 2 * vpp * se / (vpp + se) if (vpp + se) else np.nan
    return {"Se": se, "Esp": esp, "VPP": vpp, "F1": f1, "AUC": auc(score, y),
            "Exactitud": (vp + vn) / len(y)}


def entrenar_fold(k, df, X, y, disp, max_epocas, historial, rng, hp=None, verboso=True):
    hp = {**HP_PAPER, **(hp or {})}
    es_test = (df["fold"] == k).values
    suj_val = separar_validacion(df.loc[~es_test, "sujeto"].unique(), rng)
    es_val = df["sujeto"].isin(suj_val).values & ~es_test
    es_tr = ~es_test & ~es_val
    mu, sd = X[es_tr].mean(), X[es_tr].std()
    Z = (X - mu) / sd
    Xtr, ytr, Xva, yva = Z[es_tr], y[es_tr], Z[es_val], y[es_val]
    if verboso: print(f"fold {k}: train {len(Xtr)} ({ytr.mean():.3f} FA), val {len(Xva)} ({len(suj_val)} sujetos), "
          f"test {es_test.sum()} | mu {mu:.3f} s, sd {sd:.3f} s")

    modelo = CnnLstm(hp).to(disp)
    crit = nn.BCEWithLogitsLoss()          # entropía cruzada binaria, como el paper (ec. 9)
    opt = torch.optim.SGD(modelo.parameters(), lr=hp["lr"], momentum=MOMENTUM, nesterov=True,
                          weight_decay=hp["wd"])
    mejor, mejor_estado, sin_mejora = float("inf"), None, 0
    for ep in range(1, max_epocas + 1):
        t0 = time.time()
        modelo.train()
        tot, n = 0.0, 0
        for xb, yb in lotes(Xtr, ytr, int(hp["lote"]), True, rng):
            xb, yb = torch.from_numpy(xb).to(disp), torch.from_numpy(yb).to(disp)
            opt.zero_grad()
            perd = crit(modelo(xb), yb)
            perd.backward()
            opt.step()
            tot += perd.item() * len(xb)
            n += len(xb)
        l_tr, l_va = tot / n, perdida_media(modelo, Xva, yva, crit, disp)
        historial.append(dict(fold=k, epoca=ep, loss_train=l_tr, loss_val=l_va))
        if verboso: print(f"  época {ep:2d}  train {l_tr:.4f}  val {l_va:.4f}  ({time.time() - t0:.0f} s)")
        if PACIENCIA is None:                  # como el paper: 50 épocas fijas, queda el modelo de la última
            mejor, mejor_estado = l_va, copy.deepcopy(modelo.state_dict())
            continue
        if l_va < mejor - 1e-4:
            mejor, mejor_estado, sin_mejora = l_va, copy.deepcopy(modelo.state_dict()), 0
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA:
                if verboso: print(f"  parada anticipada en la época {ep} (mejor val {mejor:.4f})")
                break
    modelo.load_state_dict(mejor_estado)
    s_va = predecir(modelo, Xva, disp)
    auc_val = auc(s_va, yva)
    return modelo, Z[es_test], es_test, mejor, auc_val, umbral_youden(s_va, yva)


def busqueda(n, folds, df, X, y, disp, max_epocas):
    """Búsqueda aleatoria: n configuraciones, cada una en todos los folds. Se ranquea por la
    pérdida de validación (sujetos reservados dentro del train); el test no se usa."""
    r = np.random.default_rng(SEMILLA + 1)
    configs = [dict(HP_PAPER)]                       # la primera es la del paper
    while len(configs) < n:
        c = {k: v[int(r.integers(len(v)))] for k, v in ESPACIO.items()}
        if c not in configs:
            configs.append(c)
    filas = []
    for i, c in enumerate(configs):
        t0 = time.time()
        res = []
        for k in folds:
            torch.manual_seed(SEMILLA)
            rng = np.random.default_rng(SEMILLA)
            _, _, _, l_va, a_va, _ = entrenar_fold(k, df, X, y, disp, max_epocas, [], rng, c, verboso=False)
            res.append((l_va, a_va))
        fila = dict(config=i, **c, loss_val=np.mean([a for a, _ in res]), auc_val=np.mean([b for _, b in res]))
        filas.append(fila)
        print(f"config {i}: loss val {fila['loss_val']:.4f}  AUC val {fila['auc_val']:.4f}  {c}  ({time.time() - t0:.0f} s)", flush=True)
        os.makedirs(DIR, exist_ok=True)       # se guarda en cada vuelta: si se corta, no se pierde lo hecho
        pd.DataFrame(filas).sort_values("loss_val").to_csv(os.path.join(DIR, "cnn_lstm_busqueda.csv"), index=False)
    T = pd.DataFrame(filas).sort_values("loss_val")
    os.makedirs(DIR, exist_ok=True)
    T.to_csv(os.path.join(DIR, "cnn_lstm_busqueda.csv"), index=False)
    mejor = {k: (v.item() if hasattr(v, "item") else v) for k, v in T.iloc[0][list(HP_PAPER)].items()}
    with open(os.path.join(DIR, "cnn_lstm_mejor_hp.json"), "w") as f:
        json.dump(mejor, f, indent=1)
    print("\nmejor configuración (por pérdida de validación):", mejor)
    print("guardada en resultados/final/cnn_lstm_mejor_hp.json; para el entrenamiento final:")
    print("  python codigo/modelo_cnn_lstm.py --hp resultados/final/cnn_lstm_mejor_hp.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="folds a correr (por defecto todos)")
    ap.add_argument("--prueba", action="store_true", help="prueba rápida: 1 fold, pocas ventanas, 2 épocas, no escribe")
    ap.add_argument("--cpu", action="store_true", help="forzar CPU")
    ap.add_argument("--max-epocas", type=int, default=MAX_EPOCAS)
    ap.add_argument("--busqueda", type=int, default=0, metavar="N",
                    help="búsqueda aleatoria de hiperparámetros con N configuraciones (elige por validación; no mira el test)")
    ap.add_argument("--umbral", default="youden",
                    help='"youden" (por defecto: se elige sobre los sujetos de validación de cada fold) o un número fijo, p. ej. 0.5')
    ap.add_argument("--hp", default=None, help="JSON con hiperparámetros elegidos por la búsqueda")
    a = ap.parse_args()
    hp = dict(HP_PAPER)
    if a.hp:
        with open(a.hp) as f:
            hp.update(json.load(f))
        print("hiperparámetros:", hp)

    torch.manual_seed(SEMILLA)
    rng = np.random.default_rng(SEMILLA)
    disp = dispositivo(a.cpu)
    print("dispositivo:", disp)
    df, X, y = cargar()
    folds = sorted(df["fold"].unique())
    if a.prueba:
        # submuestra chica y estratificada por fold, para ver que todo corre
        sel = df.groupby("fold", group_keys=False).apply(lambda g: g.sample(min(len(g), 2000), random_state=SEMILLA)).index.values
        df, X, y = df.iloc[sel].reset_index(drop=True), X[sel], y[sel]
        folds, a.max_epocas = [folds[0]], 2
    elif a.folds:
        folds = a.folds

    if a.busqueda:
        busqueda(a.busqueda, folds, df, X, y, disp, a.max_epocas)
        return

    historial, preds, metr = [], [], []
    for k in folds:
        torch.manual_seed(SEMILLA)                  # cada fold arranca con la misma semilla que en la búsqueda:
        rng = np.random.default_rng(SEMILLA)        # mismos sujetos de validación y mismo resultado corra solo o con los demás
        modelo, Zte, es_test, _, _, u_val = entrenar_fold(k, df, X, y, disp, a.max_epocas, historial, rng, hp)
        umbral = u_val if a.umbral == "youden" else float(a.umbral)
        score = predecir(modelo, Zte, disp)
        yk = y[es_test]
        m = metricas(score, yk, umbral)
        metr.append(dict(fold=k, umbral=umbral, **m))
        print(f"fold {k}: umbral {umbral:.3f}  " + "  ".join(f"{n} {v:.3f}" for n, v in m.items()))
        preds.append(pd.DataFrame({"id_ventana": df.loc[es_test, "id_ventana"].values, "fold": k,
                                   "y_true": yk.astype(int), "score": score, "y_pred": (score >= umbral).astype(int)}))
        if not a.prueba:
            os.makedirs(DIR_MOD, exist_ok=True)
            torch.save(modelo.state_dict(), os.path.join(DIR_MOD, f"cnn_lstm_fold{k}.pt"))

    P = pd.concat(preds, ignore_index=True)
    metr.append(dict(fold="global", **metricas(P["score"].values, P["y_true"].values.astype(float), pred=P["y_pred"].values)))
    print("global:", {n: round(float(v), 3) for n, v in metr[-1].items() if n != "fold"})
    if a.prueba:
        print("(prueba: no se escribió ningún archivo)")
        return
    os.makedirs(DIR_PRED, exist_ok=True)
    P.to_csv(os.path.join(DIR_PRED, "cnn_lstm.csv"), index=False)
    pd.DataFrame(historial).to_csv(os.path.join(DIR, "cnn_lstm_historial.csv"), index=False)
    pd.DataFrame(metr).to_csv(os.path.join(DIR, "cnn_lstm_metricas.csv"), index=False)


if __name__ == "__main__":
    main()
