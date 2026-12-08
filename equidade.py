"""
Passo 8 do retreino: equidade por sexo e por faixa etária no teste, a partir
das probabilidades salvas por avaliar_final.py.

- AUC-14 por grupo para a combinação por média e para cada seed;
- gap entre grupos com IC de 95% por bootstrap de pacientes (pareado: os dois
  grupos saem da mesma reamostragem);
- desvio do gap entre as cinco seeds, como régua do quanto ele varia por acaso;
- achados positivos por imagem em cada faixa etária (U-Ones, sem No Finding).

Faixas: < 40, 40 a 64 e >= 65 anos.

    python equidade.py
"""

import argparse
import os

import numpy as np
import pandas as pd

import config as C
from dados import (attach_labels, aucs_per_class, label_matrix, load_labels, read_split,
                   save_json)

IN = os.path.join(C.EXPERIMENTS_DIR, "avaliacao_final")
OUT = os.path.join(C.EXPERIMENTS_DIR, "equidade")


def auc14(y, p, mask):
    return float(np.nanmean(aucs_per_class(y[mask], p[mask])))


def boot_gap(y, p, groups, patients, g1, g2, n_boot, seed=0):
    rng = np.random.RandomState(seed)
    uniq = np.unique(patients)
    index = {u: np.where(patients == u)[0] for u in uniq}
    vals = []
    for _ in range(n_boot):
        rows = np.concatenate([index[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
        gg = groups[rows]
        vals.append(auc14(y[rows], p[rows], gg == g1) - auc14(y[rows], p[rows], gg == g2))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--entrada", default=IN, help="pasta com os probs_*.npz de avaliar_final.py")
    ap.add_argument("--saida", default=OUT)
    ap.add_argument("--train-csv", default=C.TRAIN_CSV)
    ap.add_argument("--splits-dir", default=C.SPLITS_DIR)
    a = ap.parse_args()
    IND, OUTD = a.entrada, a.saida
    os.makedirs(OUTD, exist_ok=True)

    labels = load_labels(a.train_csv)
    split = read_split(a.splits_dir, "test")
    df = attach_labels(split, labels)
    comb = np.load(os.path.join(IND, "probs_combinacao.npz"), allow_pickle=True)
    n = len(comb["probs"])
    df, split = df.iloc[:n].reset_index(drop=True), split.iloc[:n].reset_index(drop=True)
    y = label_matrix(df)
    patients = split["patient"].to_numpy()
    seeds = {}
    for f in sorted(os.listdir(IND)):
        if f.startswith("probs_") and f.endswith(".npz") and f != "probs_combinacao.npz":
            seeds[f[len("probs_"):-len(".npz")]] = np.load(os.path.join(IND, f))["probs"]

    sexo = df["Sex"].where(df["Sex"].isin(["Male", "Female"]), "Outro").to_numpy()
    idade = pd.cut(df["Age"], bins=[0, 40, 65, 200], right=False,
                   labels=["< 40", "40 a 64", ">= 65"]).astype(str).to_numpy()

    rows, gaps = [], {}
    for nome, grupos, g1, g2 in (("sexo", sexo, "Male", "Female"), ("idade", idade, "< 40", ">= 65")):
        for g in [x for x in pd.unique(grupos) if x not in ("Outro", "nan")]:
            m = grupos == g
            r = {"variavel": nome, "grupo": g, "imagens": int(m.sum()),
                 "pacientes": int(len(np.unique(patients[m]))),
                 "auc14_combinacao": auc14(y, comb["probs"], m)}
            for s, p in seeds.items():
                r[f"auc14_{s}"] = auc14(y, p, m)
            rows.append(r)
        gap_comb = auc14(y, comb["probs"], grupos == g1) - auc14(y, comb["probs"], grupos == g2)
        lo, hi = boot_gap(y, comb["probs"], grupos, patients, g1, g2, a.n_boot)
        gap_seeds = [auc14(y, p, grupos == g1) - auc14(y, p, grupos == g2) for p in seeds.values()]
        gaps[nome] = {"grupos": f"{g1} menos {g2}", "gap_combinacao": gap_comb, "ic95_paciente": [lo, hi],
                      "gap_por_seed": gap_seeds,
                      "desvio_gap_entre_seeds": float(np.std(gap_seeds, ddof=1)) if len(gap_seeds) > 1 else None}

    # Achados positivos por imagem (U-Ones), sem No Finding, por faixa etária.
    cols = [i for i, d in enumerate(C.DISEASES) if d != "No Finding"]
    achados = y[:, cols].sum(axis=1)
    densidade = {g: float(achados[idade == g].mean()) for g in ["< 40", "40 a 64", ">= 65"] if (idade == g).any()}

    pd.DataFrame(rows).to_csv(os.path.join(OUTD, "auc_por_grupo.csv"), index=False)
    save_json({"gaps": gaps, "achados_por_imagem": densidade}, os.path.join(OUTD, "resumo.json"))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    for k, v in gaps.items():
        print(f"\nGap por {k} ({v['grupos']}): {v['gap_combinacao']:+.4f} "
              f"(IC 95% {v['ic95_paciente'][0]:+.4f} a {v['ic95_paciente'][1]:+.4f}); "
              f"desvio entre seeds {v['desvio_gap_entre_seeds']}")
    print("\nAchados por imagem:", {k: round(v, 2) for k, v in densidade.items()})


if __name__ == "__main__":
    main()
