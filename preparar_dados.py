"""
Passo 1 do retreino: monta um conjunto de dados mais controlado.

- Usa só radiografias FRONTAIS.
- Divide por PACIENTE: nenhum paciente aparece em mais de um conjunto.
- Treino / validação / teste são fixos e iguais para todas as seeds.
- Sorteia, também por paciente, o subconjunto de treino da triagem e o do
  treino final.
- Conta as imagens por patologia em cada conjunto.
- Mede quanto a divisão antiga (por imagem) misturava pacientes entre treino
  e teste, para registrar no texto.

Os arquivos de split guardam só Path e patient. Os rótulos continuam no
train.csv do CheXpert, que não vai para o repositório.

Uso:
    python preparar_dados.py
    python preparar_dados.py --train-csv "E:\\...\\train.csv"
"""

import argparse
import os

import numpy as np
import pandas as pd

import config as C
from dados import load_labels, subset_by_patient, save_json


def split_patients(df, frac_val, frac_test, seed):
    patients = np.sort(df["patient"].unique())
    rng = np.random.RandomState(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_test = int(round(n * frac_test))
    n_val = int(round(n * frac_val))
    test_p = set(patients[:n_test])
    val_p = set(patients[n_test:n_test + n_val])
    part = np.where(df["patient"].isin(test_p), "test",
                    np.where(df["patient"].isin(val_p), "val", "train"))
    return df.assign(conjunto=part)


def count_by_disease(df, name):
    rows = []
    for d in C.DISEASES:
        col = df[d]
        rows.append({
            "conjunto": name, "patologia": d, "imagens": len(df),
            "positivo": int((col == 1).sum()), "incerto": int((col == -1).sum()),
            "negativo": int((col == 0).sum()), "nao_mencionado": int(col.isna().sum()),
            "positivo_uones": int(((col == 1) | (col == -1)).sum()),
        })
    return rows


def diagnose_old_split(labels, old_test_csv):
    """Quanto a divisão antiga, por imagem, deixava o mesmo paciente no treino
    e no teste. Reproduz o sorteio da seed 85 do pipeline anterior."""
    if not os.path.exists(old_test_csv):
        return None
    old_test = set(pd.read_csv(old_test_csv)["Path"])
    is_test = labels["Path"].isin(old_test)
    test_df, pool = labels[is_test], labels[~is_test].reset_index(drop=True)
    pool_patients = set(pool["patient"])
    out = {
        "imagens_teste_antigo": int(len(test_df)),
        "pacientes_teste_antigo": int(test_df["patient"].nunique()),
        "imagens_teste_com_paciente_no_pool": int(test_df["patient"].isin(pool_patients).sum()),
    }
    # Mesmo sorteio do train_finetuning.py antigo (pandas sample + split 85:15).
    try:
        from sklearn.model_selection import train_test_split
        sample = pool.sample(n=min(100000, len(pool)), random_state=85).reset_index(drop=True)
        strat = (sample["Cardiomegaly"] == 1.0).astype(int)
        tr, _ = train_test_split(sample, test_size=0.15, random_state=85, stratify=strat)
        out["imagens_teste_com_paciente_no_treino_seed85"] = int(
            test_df["patient"].isin(set(tr["patient"])).sum())
    except Exception as e:  # pragma: no cover - só diagnóstico
        out["erro_seed85"] = str(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=C.TRAIN_CSV)
    ap.add_argument("--saida", default=C.SPLITS_DIR)
    ap.add_argument("--frac-val", type=float, default=0.10)
    ap.add_argument("--frac-test", type=float, default=0.10)
    ap.add_argument("--triagem-imagens", type=int, default=C.TRIAGEM_TRAIN_IMAGES)
    ap.add_argument("--final-imagens", type=int, default=C.FINAL_TRAIN_IMAGES,
                    help="0 = usar todo o treino")
    ap.add_argument("--teste-antigo", default=os.path.join(
        C.V2_DIR, "..", "results_ensemble", "common_test_set.csv"))
    args = ap.parse_args()

    os.makedirs(args.saida, exist_ok=True)
    labels = load_labels(args.train_csv)
    print(f"train.csv: {len(labels):,} imagens, {labels['patient'].nunique():,} pacientes")

    frontal = labels[labels["Frontal/Lateral"] == "Frontal"].copy()
    print(f"Frontais: {len(frontal):,} imagens, {frontal['patient'].nunique():,} pacientes")

    df = split_patients(frontal, args.frac_val, args.frac_test, C.SPLIT_SEED)
    parts = {k: df[df["conjunto"] == k] for k in ("train", "val", "test")}

    # Nenhum paciente em dois conjuntos (checagem explícita).
    pt = {k: set(v["patient"]) for k, v in parts.items()}
    assert not (pt["train"] & pt["val"]) and not (pt["train"] & pt["test"]) \
        and not (pt["val"] & pt["test"]), "paciente repetido entre conjuntos"

    final_n = None if args.final_imagens == 0 else args.final_imagens
    parts["train_final"] = subset_by_patient(parts["train"], final_n, C.SPLIT_SEED)
    parts["train_triagem"] = subset_by_patient(parts["train_final"], args.triagem_imagens, C.SPLIT_SEED)

    for name in ("train", "val", "test", "train_final", "train_triagem"):
        parts[name][["Path", "patient"]].to_csv(os.path.join(args.saida, f"{name}.csv"), index=False)

    rows = []
    for name in ("train_triagem", "train_final", "val", "test"):
        rows += count_by_disease(parts[name], name)
    pd.DataFrame(rows).to_csv(os.path.join(args.saida, "contagem_por_patologia.csv"), index=False)

    resumo = {
        "seed_divisao": C.SPLIT_SEED,
        "criterio": "apenas frontais; divisão por paciente; 80/10/10",
        "conjuntos": {k: {"imagens": int(len(v)), "pacientes": int(v["patient"].nunique())}
                      for k, v in parts.items()},
        "diagnostico_divisao_antiga": diagnose_old_split(labels, os.path.abspath(args.teste_antigo)),
    }
    save_json(resumo, os.path.join(args.saida, "resumo.json"))

    print("\nConjuntos:")
    for k, v in resumo["conjuntos"].items():
        print(f"  {k:14s} {v['imagens']:>7,} imagens  {v['pacientes']:>6,} pacientes")
    diag = resumo["diagnostico_divisao_antiga"]
    if diag:
        print("\nDivisão antiga (por imagem):")
        for k, v in diag.items():
            print(f"  {k}: {v}")
    print(f"\nArquivos salvos em {args.saida}")


if __name__ == "__main__":
    main()
