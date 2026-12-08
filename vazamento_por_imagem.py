"""
Quanto uma divisão POR IMAGEM misturaria pacientes entre treino e teste nas
radiografias frontais do CheXpert. Serve de justificativa, no texto, para a
divisão por paciente: sorteia uma divisão por imagem genérica, nas mesmas
proporções usadas no trabalho (80/10/10), e conta quantas imagens de teste têm
o mesmo paciente no treino.

    python vazamento_por_imagem.py
"""

import argparse
import os

import numpy as np

import config as C
from dados import load_labels, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=C.TRAIN_CSV)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2024, 1, 2, 3, 4])
    a = ap.parse_args()

    df = load_labels(a.train_csv)
    df = df[df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)
    por_paciente = df.groupby("patient").size()
    print(f"Frontais: {len(df):,} imagens de {len(por_paciente):,} pacientes")
    print(f"Imagens por paciente: média {por_paciente.mean():.2f}, mediana {por_paciente.median():.0f}, "
          f"máximo {por_paciente.max()}; pacientes com mais de uma imagem: "
          f"{(por_paciente > 1).mean():.1%}, que reúnem {por_paciente[por_paciente > 1].sum() / len(df):.1%} das imagens")

    res = []
    for s in a.seeds:
        idx = np.random.RandomState(s).permutation(len(df))
        n = len(df)
        n_test, n_val = int(round(0.1 * n)), int(round(0.1 * n))
        test, train = df.iloc[idx[:n_test]], df.iloc[idx[n_test + n_val:]]
        tr_p = set(train["patient"])
        img = test["patient"].isin(tr_p).mean()
        pac = np.mean([p in tr_p for p in test["patient"].unique()])
        res.append({"seed": s, "imagens_teste_com_paciente_no_treino": float(img),
                    "pacientes_teste_tambem_no_treino": float(pac)})
        print(f"seed {s}: {img:.1%} das imagens de teste têm o paciente no treino "
              f"({pac:.1%} dos pacientes de teste)")
    m = np.mean([r["imagens_teste_com_paciente_no_treino"] for r in res])
    print(f"Média nas {len(res)} divisões: {m:.1%}")
    save_json({"imagens": int(len(df)), "pacientes": int(len(por_paciente)),
               "imagens_por_paciente_media": float(por_paciente.mean()),
               "pacientes_com_mais_de_uma_imagem": float((por_paciente > 1).mean()),
               "divisoes": res}, os.path.join(C.SPLITS_DIR, "vazamento_por_imagem.json"))


if __name__ == "__main__":
    main()
