"""
RESPONSABLE: Sofi

Qué hace: red CNN-LSTM sobre la serie RR cruda, con la arquitectura de Andersen
et al. (2019): dos Conv1d, max pooling, LSTM bidireccional, dropout y salida
sigmoide. Cada ventana entra como una secuencia de 60 RR, sin features. Se
entrena y evalúa con los mismos 5 folds por sujeto que los otros modelos.

Por cada fold de test:
  - el resto de los folds es train; de ahí se separan, por sujeto, el 15 % de
    los sujetos como validación para el early stopping;
  - los RR se recortan a [RR_MIN, RR_MAX] y se estandarizan con la media y el
    desvío del train del fold;
  - pérdida BCE ponderada por la proporción de clases del train;
  - SGD con Nesterov, parada anticipada sobre la pérdida de validación.

Qué entra: resultados/final/ventanas.csv, folds.csv y secuencias_rr.npz.

Qué sale:
  resultados/final/predicciones/cnn_lstm.csv   id_ventana, fold, y_true, score, y_pred
  resultados/final/cnn_lstm_historial.csv      pérdida de train y de validación por época
  resultados/final/cnn_lstm_metricas.csv       Se, Esp, VPP, F1, AUC y exactitud por fold y global
  resultados/final/modelos/cnn_lstm_fold<k>.pt pesos del mejor modelo de cada fold

Cómo correrlo (desde la raíz del repo, con el entorno tp_senales):
  python codigo/modelo_cnn_lstm.py --prueba         # prueba rápida, no escribe resultados
  python codigo/modelo_cnn_lstm.py --folds 0        # solo el fold 0
  python codigo/modelo_cnn_lstm.py                  # los 5 folds
"""
import argparse
import copy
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

# Hiperparámetros de Andersen et al. (2019); el tamaño de lote y la paciencia son nuestros.
LR = 0.0013
MOMENTUM = 0.99
WEIGHT_DECAY = 1.7e-5
DROPOUT = 0.2
MAX_EPOCAS = 50
PACIENCIA = 5
LOTE = 256
FRAC_VAL = 0.15          # fracción de sujetos de train que se reserva para validación
RR_MIN, RR_MAX = 0.2, 2.5    # s; recorte de los RR extremos (hay ventanas con RR de hasta 1211 s)
SEMILLA = 0


class CnnLstm(nn.Module):
    """Entrada (lote, 60, 1) -> probabilidad de FA (se devuelve el logit)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 60, kernel_size=5)
        self.conv2 = nn.Conv1d(60, 80, kernel_size=3)
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(80, 100, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(DROPOUT)
        self.salida = nn.Linear(200, 1)

    def forward(self, x):                      # x: (lote, 60)
        h = x.unsqueeze(1)                     # (lote, 1, 60)
        h = torch.relu(self.conv1(h))          # (lote, 60, 56)
        h = torch.relu(self.conv2(h))          # (lote, 80, 54)
        h = self.pool(h)                       # (lote, 80, 27)
        h = h.transpose(1, 2)                  # (lote, 27, 80)
        _, (hn, _) = self.lstm(h)              # hn: (2, lote, 100), último paso de cada sentido
        h = torch.cat([hn[0], hn[1]], dim=1)   # (lote, 200)
        return self.salida(self.drop(h)).squeeze(1)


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


def metricas(score, y, umbral=0.5):
    pred = score >= umbral
    yb = y.astype(bool)
    vp, fn = np.sum(pred & yb), np.sum(~pred & yb)
    fp, vn = np.sum(pred & ~yb), np.sum(~pred & ~yb)
    se = vp / (vp + fn) if vp + fn else np.nan
    esp = vn / (vn + fp) if vn + fp else np.nan
    vpp = vp / (vp + fp) if vp + fp else np.nan
    f1 = 2 * vpp * se / (vpp + se) if (vpp + se) else np.nan
    return {"Se": se, "Esp": esp, "VPP": vpp, "F1": f1, "AUC": auc(score, y),
            "Exactitud": (vp + vn) / len(y)}


def entrenar_fold(k, df, X, y, disp, max_epocas, historial, rng):
    es_test = (df["fold"] == k).values
    suj_val = separar_validacion(df.loc[~es_test, "sujeto"].unique(), rng)
    es_val = df["sujeto"].isin(suj_val).values & ~es_test
    es_tr = ~es_test & ~es_val
    mu, sd = X[es_tr].mean(), X[es_tr].std()
    Z = (X - mu) / sd
    Xtr, ytr, Xva, yva = Z[es_tr], y[es_tr], Z[es_val], y[es_val]
    print(f"fold {k}: train {len(Xtr)} ({ytr.mean():.3f} FA), val {len(Xva)} ({len(suj_val)} sujetos), "
          f"test {es_test.sum()} | mu {mu:.3f} s, sd {sd:.3f} s")

    modelo = CnnLstm().to(disp)
    pos_peso = torch.tensor((1 - ytr.mean()) / ytr.mean(), dtype=torch.float32, device=disp)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_peso)
    opt = torch.optim.SGD(modelo.parameters(), lr=LR, momentum=MOMENTUM, nesterov=True,
                          weight_decay=WEIGHT_DECAY)
    mejor, mejor_estado, sin_mejora = float("inf"), None, 0
    for ep in range(1, max_epocas + 1):
        t0 = time.time()
        modelo.train()
        tot, n = 0.0, 0
        for xb, yb in lotes(Xtr, ytr, LOTE, True, rng):
            xb, yb = torch.from_numpy(xb).to(disp), torch.from_numpy(yb).to(disp)
            opt.zero_grad()
            perd = crit(modelo(xb), yb)
            perd.backward()
            opt.step()
            tot += perd.item() * len(xb)
            n += len(xb)
        l_tr, l_va = tot / n, perdida_media(modelo, Xva, yva, crit, disp)
        historial.append(dict(fold=k, epoca=ep, loss_train=l_tr, loss_val=l_va))
        print(f"  época {ep:2d}  train {l_tr:.4f}  val {l_va:.4f}  ({time.time() - t0:.0f} s)")
        if l_va < mejor - 1e-4:
            mejor, mejor_estado, sin_mejora = l_va, copy.deepcopy(modelo.state_dict()), 0
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA:
                print(f"  parada anticipada en la época {ep} (mejor val {mejor:.4f})")
                break
    modelo.load_state_dict(mejor_estado)
    return modelo, Z[es_test], es_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="folds a correr (por defecto todos)")
    ap.add_argument("--prueba", action="store_true", help="prueba rápida: 1 fold, pocas ventanas, 2 épocas, no escribe")
    ap.add_argument("--cpu", action="store_true", help="forzar CPU")
    ap.add_argument("--max-epocas", type=int, default=MAX_EPOCAS)
    a = ap.parse_args()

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

    historial, preds, metr = [], [], []
    for k in folds:
        modelo, Zte, es_test = entrenar_fold(k, df, X, y, disp, a.max_epocas, historial, rng)
        score = predecir(modelo, Zte, disp)
        yk = y[es_test]
        m = metricas(score, yk)
        metr.append(dict(fold=k, **m))
        print(f"fold {k}: " + "  ".join(f"{n} {v:.3f}" for n, v in m.items()))
        preds.append(pd.DataFrame({"id_ventana": df.loc[es_test, "id_ventana"].values, "fold": k,
                                   "y_true": yk.astype(int), "score": score, "y_pred": (score >= 0.5).astype(int)}))
        if not a.prueba:
            os.makedirs(DIR_MOD, exist_ok=True)
            torch.save(modelo.state_dict(), os.path.join(DIR_MOD, f"cnn_lstm_fold{k}.pt"))

    P = pd.concat(preds, ignore_index=True)
    metr.append(dict(fold="global", **metricas(P["score"].values, P["y_true"].values.astype(float))))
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
