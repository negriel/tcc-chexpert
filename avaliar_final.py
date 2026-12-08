"""
Passo 6 do retreino: avaliação no conjunto de TESTE, feita uma única vez,
depois que a configuração e as cinco seeds finais estão fechadas.

Para cada seed usa o checkpoint da MELHOR época de validação (best_model.pt).
Salva as probabilidades por imagem, que servem para a combinação por média, a
análise de equidade e os intervalos de confiança.

    python avaliar_final.py --confirmo-avaliacao-final
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config as C
from common import (ChestDataset, attach_labels, auc_summary, bootstrap_auc14_by_patient,
                    eval_transform, label_matrix, load_checkpoint, load_labels, predict,
                    read_split, save_json, pesos_das_execucoes)

OUT = os.path.join(C.EXPERIMENTS_DIR, "avaliacao_final")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmo-avaliacao-final", action="store_true",
                    help="obrigatório: o teste só deve ser usado depois de tudo decidido")
    ap.add_argument("--runs", nargs="+", default=[f"F_seed{s}" for s in C.FINAL_SEEDS],
                    help="execuções a avaliar (padrão: as cinco seeds finais)")
    ap.add_argument("--saida", default=OUT)
    ap.add_argument("--workers", type=int, default=C.DEFAULTS["workers"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--data-root", default=C.DATA_ROOT)
    ap.add_argument("--train-csv", default=C.TRAIN_CSV)
    ap.add_argument("--splits-dir", default=C.SPLITS_DIR)
    ap.add_argument("--limite-batches", type=int, default=None)
    a = ap.parse_args()
    if not a.confirmo_avaliacao_final:
        raise SystemExit("Use --confirmo-avaliacao-final. O teste não deve guiar nenhuma escolha.")

    OUTD = a.saida
    os.makedirs(OUTD, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = load_labels(a.train_csv)
    test_split = read_split(a.splits_dir, "test")
    test_df = attach_labels(test_split, labels)
    y_test = label_matrix(test_df)
    pesos = pesos_das_execucoes([os.path.join(C.EXPERIMENTS_DIR, r) for r in a.runs])
    loader = DataLoader(ChestDataset(test_df["Path"], y_test, a.data_root, eval_transform(pesos)),
                        batch_size=64, shuffle=False, num_workers=a.workers)

    rows, all_probs = [], []
    for run in a.runs:
        ck_path = os.path.join(C.EXPERIMENTS_DIR, run, "best_model.pt")
        model, ck = load_checkpoint(ck_path, device)
        model.to(device)
        p, y, _ = predict(model, loader, device, max_batches=a.limite_batches)
        np.savez_compressed(os.path.join(OUTD, f"probs_{run}.npz"), probs=p)
        s = auc_summary(y, p)
        rows.append({"execucao": run, "melhor_epoca": ck["epoch"], "auc_val": ck["auc_val"],
                     "auc14_teste": s["auc14"], "auc5_teste": s["auc5"]})
        all_probs.append(p)
        print(f"{run}: época {ck['epoch']} | AUC-14 teste {s['auc14']:.4f} | AUC-5 {s['auc5']:.4f}")

    n = len(all_probs[0])
    y = y_test[:n]
    patients = test_split["patient"].to_numpy()[:n]
    comb = np.mean(all_probs, axis=0)
    np.savez_compressed(os.path.join(OUTD, "probs_combinacao.npz"), probs=comb,
                        paths=test_df["Path"].to_numpy()[:n])
    sc = auc_summary(y, comb)
    lo, hi = bootstrap_auc14_by_patient(y, comb, patients, n_boot=a.n_boot)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(OUTD, "resultados_por_seed.csv"), index=False)
    pd.DataFrame({"patologia": list(sc["por_classe"]), "auc_combinacao": list(sc["por_classe"].values())}) \
        .to_csv(os.path.join(OUTD, "resultados_por_patologia.csv"), index=False)

    resumo = {
        "n_teste": int(n), "pacientes_teste": int(len(np.unique(patients))),
        "auc14_seeds_media": float(per_seed["auc14_teste"].mean()),
        "auc14_seeds_desvio_amostral": float(per_seed["auc14_teste"].std(ddof=1)) if len(per_seed) > 1 else None,
        "auc14_seeds_min": float(per_seed["auc14_teste"].min()),
        "auc14_seeds_max": float(per_seed["auc14_teste"].max()),
        "auc5_seeds_media": float(per_seed["auc5_teste"].mean()),
        "auc14_combinacao": sc["auc14"], "auc5_combinacao": sc["auc5"],
        "auc14_combinacao_ic95_paciente": [lo, hi],
    }
    save_json(resumo, os.path.join(OUTD, "resumo.json"))
    print("\n", per_seed.round(4).to_string(index=False))
    print(f"\nCombinação por média: AUC-14 {sc['auc14']:.4f} (IC 95% {lo:.4f} a {hi:.4f}) | AUC-5 {sc['auc5']:.4f}")
    print(f"Arquivos em {OUTD}")


if __name__ == "__main__":
    main()
