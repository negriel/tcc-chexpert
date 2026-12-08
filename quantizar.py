"""
Passo 7 do retreino: quantização estática (float32 -> int8) das CINCO seeds,
cada uma a partir do checkpoint da MELHOR época de validação, não da última.

- Calibração com imagens da VALIDAÇÃO (subconjunto fixo), nunca do teste.
- AUC no teste antes e depois, tamanho do arquivo e tempo de inferência em CPU.
- Relata cada seed e a média com desvio padrão.

    python quantizar.py --confirmo-avaliacao-final
"""

import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config as C
from common import (ChestDataset, attach_labels, auc_summary, eval_transform, label_matrix,
                    load_checkpoint, load_labels, predict, read_split, save_json, pesos_das_execucoes)
from dados import subset_by_patient

OUT = os.path.join(C.EXPERIMENTS_DIR, "quantizacao")


CONFIGS = {
    "tudo": "todas as camadas em int8 (padrão do fbgemm, ativações com 7 bits)",
    "tudo_8bits": "todas as camadas em int8, ativações com 8 bits",
    "tudo_sem_classificador": "todas as camadas em int8, menos o classificador (cabeça), que fica em float",
    "conv_linear": "só convoluções e camadas lineares em int8; BatchNorm, ReLU e concatenações em float",
    "conv_linear_8bits": "só convoluções e lineares em int8, ativações com 8 bits",
}


def mapeamento(config):
    """QConfigMapping de cada configuração.

    "tudo" é o padrão do fbgemm: pesos por canal e ativações por tensor com
    reduce_range (7 bits), o que evita estouro em CPUs sem instruções VNNI.

    "conv_linear" deixa em float as BatchNorm, ReLU e concatenações. Na
    DenseNet cada camada concatena saídas com escalas bem diferentes; em int8
    a concatenação inteira recebe uma escala só e os canais de valores
    pequenos perdem precisão. Quantizando só a entrada das convoluções, que
    vem depois de BatchNorm e ReLU (já normalizada por canal), essa perda
    deve diminuir."""
    import torch.nn as nn
    from torch.ao.quantization import QConfig, get_default_qconfig
    from torch.ao.quantization.observer import HistogramObserver, default_per_channel_weight_observer
    from torch.ao.quantization.qconfig_mapping import QConfigMapping
    if config.endswith("_8bits"):
        q = QConfig(activation=HistogramObserver.with_args(reduce_range=False),
                    weight=default_per_channel_weight_observer)
    else:
        q = get_default_qconfig("fbgemm")
    if config == "tudo_sem_classificador":
        return QConfigMapping().set_global(q).set_module_name("densenet.classifier", None)
    if config.startswith("tudo"):
        return QConfigMapping().set_global(q)
    raise SystemExit(f"Configuração desconhecida para o modo FX: {config}")


class _SoACamada(torch.nn.Module):
    """Quantiza a entrada de uma camada, roda a camada em int8 e devolve em
    float. Usado no modo eager para quantizar só convoluções e lineares: a
    quantização automática (FX) funde convolução, BatchNorm e ReLU e exige a
    mesma configuração para o bloco inteiro."""

    def __init__(self, m):
        super().__init__()
        from torch.ao.quantization import DeQuantStub, QuantStub
        self.quant, self.m, self.dequant = QuantStub(), m, DeQuantStub()

    def forward(self, x):
        return self.dequant(self.m(self.quant(x)))


def _envolver(mod, tipos, qconfig):
    for nome, filho in list(mod.named_children()):
        if isinstance(filho, tipos):
            w = _SoACamada(filho)
            w.qconfig = qconfig
            setattr(mod, nome, w)
        else:
            _envolver(filho, tipos, qconfig)


def _quantize_conv_linear(model_fp32, calib_loader, config):
    from torch.ao.quantization import QConfig, convert, get_default_qconfig, prepare
    from torch.ao.quantization.observer import HistogramObserver, default_per_channel_weight_observer
    torch.backends.quantized.engine = "fbgemm"
    q = (QConfig(activation=HistogramObserver.with_args(reduce_range=False),
                 weight=default_per_channel_weight_observer)
         if config.endswith("_8bits") else get_default_qconfig("fbgemm"))
    model = copy.deepcopy(model_fp32).cpu().eval()
    model.qconfig = None
    _envolver(model, (torch.nn.Conv2d, torch.nn.Linear), q)
    prepare(model, inplace=True)
    with torch.no_grad():
        for x, _ in calib_loader:
            model(x)
    convert(model, inplace=True)
    return model


def quantize(model_fp32, calib_loader, config="tudo"):
    if config.startswith("conv_linear"):
        return _quantize_conv_linear(model_fp32, calib_loader, config)
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    model_fp32 = copy.deepcopy(model_fp32).cpu().eval()
    qmap = mapeamento(config)
    example = (next(iter(calib_loader))[0],)
    prepared = prepare_fx(model_fp32, qmap, example)
    with torch.no_grad():
        for x, _ in calib_loader:
            prepared(x)
    return convert_fx(prepared)


def size_mb(model, tmp):
    torch.save(model.state_dict(), tmp)
    s = os.path.getsize(tmp) / 1e6
    os.remove(tmp)
    return s


@torch.no_grad()
def latency_ms(model, batches):
    model.eval()
    for x in batches[:2]:
        model(x)
    t0 = time.perf_counter()
    for x in batches:
        model(x)
    return 1000 * (time.perf_counter() - t0) / len(batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmo-avaliacao-final", action="store_true")
    ap.add_argument("--runs", nargs="+", default=[f"F_seed{s}" for s in C.FINAL_SEEDS])
    ap.add_argument("--saida", default=OUT)
    ap.add_argument("--config", choices=list(CONFIGS), default="tudo",
                    help="escolhida antes, na validação, com diagnostico_quant.py")
    ap.add_argument("--n-calibracao", type=int, default=640)
    ap.add_argument("--lotes-tempo", type=int, default=15)
    ap.add_argument("--threads", type=int, default=4, help="threads de CPU na medição de tempo")
    ap.add_argument("--workers", type=int, default=C.DEFAULTS["workers"])
    ap.add_argument("--data-root", default=C.DATA_ROOT)
    ap.add_argument("--train-csv", default=C.TRAIN_CSV)
    ap.add_argument("--splits-dir", default=C.SPLITS_DIR)
    ap.add_argument("--limite-batches", type=int, default=None)
    a = ap.parse_args()
    if not a.confirmo_avaliacao_final:
        raise SystemExit("Use --confirmo-avaliacao-final. A quantização é avaliada no teste.")

    OUTD = a.saida
    os.makedirs(OUTD, exist_ok=True)
    torch.set_num_threads(a.threads)
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = load_labels(a.train_csv)
    tf = eval_transform(pesos_das_execucoes([os.path.join(C.EXPERIMENTS_DIR, r) for r in a.runs]))

    val_split = read_split(a.splits_dir, "val")
    calib = attach_labels(subset_by_patient(val_split, a.n_calibracao, C.SPLIT_SEED), labels).head(a.n_calibracao)
    calib_loader = DataLoader(ChestDataset(calib["Path"], label_matrix(calib), a.data_root, tf),
                              batch_size=32, shuffle=False, num_workers=a.workers)

    test_df = attach_labels(read_split(a.splits_dir, "test"), labels)
    test_loader = DataLoader(ChestDataset(test_df["Path"], label_matrix(test_df), a.data_root, tf),
                             batch_size=32, shuffle=False, num_workers=a.workers)
    timing_batches = []
    for i, (x, _) in enumerate(test_loader):
        if i >= a.lotes_tempo:
            break
        timing_batches.append(x)

    rows = []
    for run in a.runs:
        ck_path = os.path.join(C.EXPERIMENTS_DIR, run, "best_model.pt")
        model, ck = load_checkpoint(ck_path, "cpu")
        model.eval()
        q = quantize(model, calib_loader, a.config)

        p32, y, _ = predict(model.to(gpu), test_loader, gpu, amp=False, max_batches=a.limite_batches)
        model.cpu()
        p8, _, _ = predict(q, test_loader, torch.device("cpu"), amp=False, max_batches=a.limite_batches)
        s32, s8 = auc_summary(y, p32), auc_summary(y, p8)
        row = {
            "execucao": run, "melhor_epoca": int(ck["epoch"]),
            "mb_fp32": size_mb(model, os.path.join(OUTD, "_tmp.pt")),
            "mb_int8": size_mb(q, os.path.join(OUTD, "_tmp.pt")),
            "ms_lote32_fp32": latency_ms(model, timing_batches),
            "ms_lote32_int8": latency_ms(q, timing_batches),
            "auc14_fp32": s32["auc14"], "auc14_int8": s8["auc14"],
            "auc5_fp32": s32["auc5"], "auc5_int8": s8["auc5"],
        }
        row["queda_auc14"] = row["auc14_fp32"] - row["auc14_int8"]
        rows.append(row)
        pd.DataFrame({"patologia": list(s32["por_classe"]), "auc_fp32": list(s32["por_classe"].values()),
                      "auc_int8": list(s8["por_classe"].values())}) \
            .to_csv(os.path.join(OUTD, f"por_patologia_{run}.csv"), index=False)
        print(f"{run} (época {ck['epoch']}): AUC-14 {row['auc14_fp32']:.4f} -> {row['auc14_int8']:.4f} "
              f"| {row['mb_fp32']:.1f} -> {row['mb_int8']:.1f} MB "
              f"| {row['ms_lote32_fp32']:.0f} -> {row['ms_lote32_int8']:.0f} ms/lote")

    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUTD, "quantizacao_por_seed.csv"), index=False)
    num = t.drop(columns=["execucao", "melhor_epoca"])
    resumo = {"config": a.config, "descricao_config": CONFIGS[a.config],
              "n_calibracao_validacao": int(len(calib)), "threads_cpu": a.threads,
              "media": num.mean().to_dict(),
              "desvio_amostral": num.std(ddof=1).to_dict() if len(t) > 1 else None}
    save_json(resumo, os.path.join(OUTD, "resumo.json"))
    print("\nMédia das seeds:")
    print(num.mean().round(4).to_string())


if __name__ == "__main__":
    main()
