"""
Funções de dados e métricas que não dependem do PyTorch (podem ser usadas
e testadas sem GPU).
"""

import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import DISEASES, COMPETITION

PATIENT_RE = re.compile(r"(patient\d+)")


# ---------------------------------------------------------------- dados

def load_labels(train_csv):
    """Lê o train.csv do CheXpert e acrescenta a coluna 'patient'."""
    df = pd.read_csv(train_csv)
    if "path" in df.columns:
        df = df.rename(columns={"path": "Path"})
    df["patient"] = df["Path"].str.extract(PATIENT_RE, expand=False)
    if df["patient"].isna().any():
        raise ValueError("Há caminhos sem 'patientNNNNN' no train.csv.")
    return df


def read_split(splits_dir, name):
    path = os.path.join(splits_dir, f"{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} não existe. Rode preparar_dados.py antes.")
    return pd.read_csv(path)


def attach_labels(split_df, labels_df):
    """Junta rótulos e metadados (Sex, Age) às linhas de um split pelo Path."""
    cols = ["Path", "Sex", "Age"] + DISEASES
    out = split_df[["Path"]].merge(labels_df[cols], on="Path", how="left", validate="many_to_one")
    if out[DISEASES[0]].isna().all() and len(out):
        raise ValueError("Nenhum Path do split foi encontrado no train.csv.")
    return out


def label_matrix(df, policy="u-ones"):
    """Matriz 0/1 de rótulos. U-Ones: incerto (-1) vira 1; ausente vira 0."""
    y = df[DISEASES].to_numpy(dtype=np.float32, copy=True)
    y[y == -1.0] = 1.0 if policy == "u-ones" else 0.0
    y = np.nan_to_num(y, nan=0.0)
    return (y > 0).astype(np.float32)


def subset_by_patient(df, n_images, seed):
    """Sorteia pacientes inteiros até juntar pelo menos n_images imagens."""
    if n_images is None or n_images >= len(df):
        return df.copy()
    rng = np.random.RandomState(seed)
    patients = df["patient"].drop_duplicates().to_numpy()
    rng.shuffle(patients)
    counts = df.groupby("patient").size()
    chosen, total = [], 0
    for p in patients:
        chosen.append(p)
        total += counts[p]
        if total >= n_images:
            break
    return df[df["patient"].isin(set(chosen))].copy()


# ---------------------------------------------------------------- métricas

def aucs_per_class(y, p):
    """AUC por classe; NaN quando a classe tem um único valor no conjunto."""
    out = []
    for i in range(y.shape[1]):
        if len(np.unique(y[:, i])) < 2:
            out.append(float("nan"))
        else:
            out.append(float(roc_auc_score(y[:, i], p[:, i])))
    return out


def auc_summary(y, p):
    a = aucs_per_class(y, p)
    idx5 = [DISEASES.index(d) for d in COMPETITION]
    return {
        "auc14": float(np.nanmean(a)),
        "auc5": float(np.nanmean([a[i] for i in idx5])),
        "por_classe": dict(zip(DISEASES, a)),
    }


def bootstrap_auc14_by_patient(y, p, patients, n_boot=1000, seed=0):
    """IC de 95% do AUC-14 reamostrando PACIENTES (as imagens de um paciente
    não são independentes entre si)."""
    rng = np.random.RandomState(seed)
    patients = np.asarray(patients)
    uniq = np.unique(patients)
    index = {u: np.where(patients == u)[0] for u in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([index[u] for u in pick])
        vals.append(np.nanmean(aucs_per_class(y[rows], p[rows])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------- arquivos

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def com_retentativas(fn, descricao, tentativas=20, espera=30, tentativas_arquivo_ruim=3):
    """Executa fn() repetindo quando o disco some por um tempo (OSError).

    O disco E: da VM ficou indisponível algumas vezes por alguns minutos.
    Em vez de derrubar um treino de horas, espera e tenta de novo: por padrão
    20 vezes com 30 s de intervalo (10 minutos). Se o disco não voltar, o erro
    original é levantado.

    Arquivo inexistente ou imagem ilegível também aparecem durante uma queda,
    mas, se persistirem, o problema é o arquivo e não o disco. Para esses dois
    casos o limite é menor (tentativas_arquivo_ruim), para não esperar 10
    minutos por um arquivo que não vai voltar."""
    import time
    for k in range(1, tentativas + 1):
        try:
            return fn()
        except OSError as e:
            arquivo_ruim = isinstance(e, FileNotFoundError) or e.__class__.__name__ == "UnidentifiedImageError"
            limite = tentativas_arquivo_ruim if arquivo_ruim else tentativas
            if k >= limite:
                raise
            print(f"  [disco] {descricao}: {e.__class__.__name__}: {e}. "
                  f"Tentativa {k}/{limite}, esperando {espera} s.", flush=True)
            time.sleep(espera)

