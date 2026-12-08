"""
Diagnóstico da quantização: compara configurações de int8 numa seed, usando
só a VALIDAÇÃO, para escolher a configuração sem olhar o teste.

A quantização padrão (quantizar.py --config tudo) derrubou o AUC-14 do teste
em cerca de 5 pontos, bem acima do que costuma acontecer com int8. Aqui cada
configuração é calibrada com imagens da validação e avaliada em OUTRAS
imagens da validação, de pacientes que não entram na calibração.

    python diagnostico_quant.py --run F_seed85

Depois de escolher, rode quantizar.py com --config (e --n-calibracao) iguais.
"""

import argparse
import os
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

import config as C
from common import (ChestDataset, attach_labels, auc_summary, eval_transform, label_matrix,
                    load_checkpoint, load_labels, predict, read_split, save_json)
from dados import subset_by_patient
from quantizar import CONFIGS, latency_ms, quantize, size_mb

PADRAO = ["tudo:640", "tudo:2048", "tudo_8bits:640", "tudo_sem_classificador:640",
          "conv_linear:640", "conv_linear_8bits:640"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="F_seed85")
    ap.add_argument("--testes", nargs="+", default=PADRAO, help="config:n_calibracao")
    ap.add_argument("--n-aval", type=int, default=4000, help="imagens da validação para medir o AUC")
    ap.add_argument("--lotes-tempo", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=C.DEFAULTS["workers"])
    ap.add_argument("--data-root", default=C.DATA_ROOT)
    ap.add_argument("--train-csv", default=C.TRAIN_CSV)
    ap.add_argument("--splits-dir", default=C.SPLITS_DIR)
    ap.add_argument("--saida", default=os.path.join(C.EXPERIMENTS_DIR, "diagnostico_quant"))
    a = ap.parse_args()

    os.makedirs(a.saida, exist_ok=True)
    torch.set_num_threads(a.threads)
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = load_labels(a.train_csv)
    val = read_split(a.splits_dir, "val")
    tf = eval_transform()

    # Calibração: o mesmo sorteio de quantizar.py, com o maior tamanho testado.
    n_cal_max = max(int(t.split(":")[1]) for t in a.testes)
    cal_max = subset_by_patient(val, n_cal_max, C.SPLIT_SEED)
    resto = val[~val["patient"].isin(set(cal_max["patient"]))]
    aval_split = subset_by_patient(resto, a.n_aval, C.SPLIT_SEED + 1)
    aval = attach_labels(aval_split, labels)
    aval_loader = DataLoader(ChestDataset(aval["Path"], label_matrix(aval), a.data_root, tf),
                             batch_size=32, shuffle=False, num_workers=a.workers)
    print(f"Avaliação: {len(aval):,} imagens de {aval_split['patient'].nunique():,} pacientes da validação, "
          f"fora da calibração")

    model, ck = load_checkpoint(os.path.join(C.EXPERIMENTS_DIR, a.run, "best_model.pt"), "cpu")
    model.eval()
    p32, y, _ = predict(model.to(gpu), aval_loader, gpu, amp=False)
    model.cpu()
    s32 = auc_summary(y, p32)
    tempo_batches = []
    for i, (x, _) in enumerate(aval_loader):
        if i >= a.lotes_tempo:
            break
        tempo_batches.append(x)
    ms32 = latency_ms(model, tempo_batches)
    mb32 = size_mb(model, os.path.join(a.saida, "_tmp.pt"))
    print(f"float32: AUC-14 {s32['auc14']:.4f} | AUC-5 {s32['auc5']:.4f} | {mb32:.1f} MB | {ms32:.0f} ms/lote")

    rows = []
    for t in a.testes:
        cfg, n_cal = t.split(":")[0], int(t.split(":")[1])
        cal = attach_labels(subset_by_patient(val, n_cal, C.SPLIT_SEED), labels).head(n_cal)
        cal_loader = DataLoader(ChestDataset(cal["Path"], label_matrix(cal), a.data_root, tf),
                                batch_size=32, shuffle=False, num_workers=a.workers)
        t0 = time.time()
        q = quantize(model, cal_loader, cfg)
        p8, _, _ = predict(q, aval_loader, torch.device("cpu"), amp=False)
        s8 = auc_summary(y, p8)
        r = {"config": cfg, "n_calibracao": n_cal, "auc14_fp32": s32["auc14"], "auc14_int8": s8["auc14"],
             "queda_auc14": s32["auc14"] - s8["auc14"], "auc5_int8": s8["auc5"],
             "queda_auc5": s32["auc5"] - s8["auc5"], "mb_int8": size_mb(q, os.path.join(a.saida, "_tmp.pt")),
             "ms_lote32_int8": latency_ms(q, tempo_batches), "minutos": (time.time() - t0) / 60}
        rows.append(r)
        print(f"{cfg:18s} calib {n_cal:5d} | AUC-14 {r['auc14_int8']:.4f} (queda {r['queda_auc14']:+.4f}) "
              f"| AUC-5 {r['auc5_int8']:.4f} | {r['mb_int8']:.1f} MB | {r['ms_lote32_int8']:.0f} ms/lote")

    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.saida, "comparacao.csv"), index=False)
    save_json({"run": a.run, "n_aval": int(len(aval)), "auc14_fp32": s32["auc14"], "auc5_fp32": s32["auc5"],
               "mb_fp32": mb32, "ms_lote32_fp32": ms32, "descricoes": CONFIGS, "testes": rows},
              os.path.join(a.saida, "resumo.json"))
    print("\n" + t.drop(columns=["auc14_fp32"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
