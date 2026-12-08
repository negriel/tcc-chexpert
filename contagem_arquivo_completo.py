"""Conta os rótulos de cada patologia no train.csv completo do CheXpert-v1.0-small
(frontais e laterais) e compara com a tabela tab:contagem_patologias da monografia.

Uso (na raiz do repositório, com o ambiente chexpert ativo):
    python v2/contagem_arquivo_completo.py

Saída: tabela no terminal e v2/splits/contagem_arquivo_completo.csv
Só lê o CSV de rótulos; não abre nenhuma imagem.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

PATOLOGIAS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
    "Support Devices",
]

# Valores que estão hoje na monografia: positivo, incerto, negativo, em branco
TEXTO = {
    "No Finding": (22381, 0, 0, 201033),
    "Enlarged Cardiomediastinum": (10798, 12403, 21638, 178575),
    "Cardiomegaly": (27000, 8087, 11116, 177211),
    "Lung Opacity": (105581, 5598, 6599, 105636),
    "Lung Lesion": (9186, 1488, 1270, 211470),
    "Edema": (52246, 12984, 20726, 137458),
    "Consolidation": (14783, 27742, 28097, 152792),
    "Pneumonia": (6039, 18770, 2799, 195806),
    "Atelectasis": (33376, 33739, 1328, 154971),
    "Pneumothorax": (19448, 3145, 56341, 144480),
    "Pleural Effusion": (86187, 11628, 35396, 90203),
    "Pleural Other": (3523, 2653, 316, 216922),
    "Fracture": (9040, 642, 2512, 211220),
    "Support Devices": (116001, 1079, 6137, 100197),
}


def main():
    print(f"Lendo {config.TRAIN_CSV}")
    df = pd.read_csv(config.TRAIN_CSV)
    n = len(df)
    frontais = int((df["Frontal/Lateral"] == "Frontal").sum())
    print(f"Imagens no arquivo: {n:,}  (frontais: {frontais:,}, laterais: {n - frontais:,})")
    pacientes = df["Path"].str.extract(r"(patient\d+)")[0].nunique()
    print(f"Pacientes: {pacientes:,}\n")

    linhas, divergencias = [], 0
    for p in PATOLOGIAS:
        col = df[p]
        pos = int((col == 1.0).sum())
        inc = int((col == -1.0).sum())
        neg = int((col == 0.0).sum())
        branco = int(col.isna().sum())
        outros = n - pos - inc - neg - branco
        esperado = TEXTO[p]
        ok = (pos, inc, neg, branco) == esperado and outros == 0
        divergencias += not ok
        linhas.append({
            "patologia": p, "positivo": pos, "incerto": inc, "negativo": neg,
            "em_branco": branco, "u_ones": pos + inc, "outros_valores": outros,
            "confere_com_texto": ok,
        })
        marca = "ok" if ok else f"DIFERENTE (texto: {esperado})"
        print(f"{p:28s} {pos:>8,} {inc:>8,} {neg:>8,} {branco:>9,} {pos + inc:>8,}  {marca}")

    saida = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits",
                         "contagem_arquivo_completo.csv")
    pd.DataFrame(linhas).to_csv(saida, index=False)
    print(f"\nSalvo em {saida}")
    if n != 223414:
        print(f"ATENÇÃO: o texto diz 223.414 imagens, o arquivo tem {n:,}.")
    print("Tudo confere com a monografia." if divergencias == 0 and n == 223414
          else f"{divergencias} patologia(s) com diferença em relação ao texto.")


if __name__ == "__main__":
    main()
