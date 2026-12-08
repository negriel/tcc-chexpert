"""
Passo 3 do retreino: UMA execução de treino, curta e registrada.

O que mudou em relação ao pipeline anterior:
- conjuntos fixos por paciente (preparar_dados.py), iguais para todas as seeds;
- aumento de dados offline, com imagens sintéticas opcionais (gerar_sinteticas.py);
  as imagens não recebem nenhuma transformação aleatória durante o treino;
- até 15-20 épocas, com as três fases encurtadas;
- ReduceLROnPlateau recriado a cada fase (antes ficava preso à Fase 1);
- checkpoint e early stopping pela MESMA métrica (AUC de validação), com a
  mesma tolerância (min_delta): entre épocas empatadas fica a mais cedo; o
  early stopping só age a partir da Fase 3;
- AUC de treino medido em um subconjunto fixo do treino SEM aumento, para
  que a diferença treino - validação seja comparável;
- BatchNorm das camadas congeladas fica com as estatísticas paradas;
- drop_last no treino (evita lote de 1 imagem com batch pequeno);
- cada execução grava config.json, log.csv, resumo.json, curvas.png e uma
  entrada em experimentos/registro.csv e experimentos/diario.md.

Dois modos de ajuste fino (--ajuste):
- "fases" (o da triagem A-C): três fases, um LR por fase para todas as camadas
  liberadas, ReduceLROnPlateau recriado a cada fase;
- "gradual" (sugestões do orientador após as curvas de 20 épocas): libera um
  bloco por vez, do topo para a base, nas épocas de --etapas; o classificador
  usa --lr-head e o backbone --lr-backbone; cada bloco, ao ser liberado, sobe
  o LR linearmente de quase zero até o valor-alvo ao longo de --aquecimento
  épocas; por cima disso, um único ReduceLROnPlateau pelo AUC de validação
  para o treino inteiro ou um cosseno do início ao fim (--scheduler).
Pesos iniciais (--pesos): ImageNet ou DenseNet121 da TorchXRayVision treinada
em radiografias de outros hospitais (preparar_pesos_xrv.py).

O conjunto de teste NÃO é lido aqui.

Uso:
    python treinar.py --nome T01_base --conjunto triagem --seed 42
    python treinar.py --nome T02_sint --conjunto triagem --seed 42 \
        --sinteticas sinteticas_train_triagem_r10_t0.05_s0.05_x1.csv
    python treinar.py --nome F_seed85 --conjunto final --seed 85 --dropout 0.3 --batch 16
    python treinar.py --nome T_E1 --conjunto triagem --seed 42 --ajuste gradual --scheduler plateau
"""

import argparse
import datetime as dt
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as C
from common import (ChestDataset, DenseNet121Head, attach_labels, auc_summary, com_retentativas, eval_transform,
                    freeze_frozen_batchnorm, grupos_de_parametros, label_matrix, load_labels, predict,
                    read_split, save_json, seed_worker, set_seed, set_trainable, set_trainable_gradual,
                    subset_by_patient)


def build_args(argv=None):
    d = C.DEFAULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--nome", required=True, help="identificador da execução, ex.: T01_base")
    ap.add_argument("--conjunto", choices=["triagem", "final"], default="triagem")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sinteticas", default=None, help="CSV gerado por gerar_sinteticas.py")
    ap.add_argument("--dropout", type=float, default=d["dropout"])
    ap.add_argument("--dropout2", type=float, default=d["dropout2"])
    ap.add_argument("--batch", type=int, default=d["batch"])
    ap.add_argument("--epocas-max", type=int, default=d["epocas_max"])
    ap.add_argument("--fase2-inicio", type=int, default=d["fase2_inicio"])
    ap.add_argument("--fase3-inicio", type=int, default=d["fase3_inicio"])
    ap.add_argument("--lrs", type=float, nargs=3, default=d["lrs"])
    ap.add_argument("--weight-decay", type=float, default=d["weight_decay"])
    ap.add_argument("--paciencia", type=int, default=d["paciencia"])
    ap.add_argument("--min-delta", type=float, default=d["min_delta"])
    ap.add_argument("--scheduler-paciencia", type=int, default=d["scheduler_paciencia"])
    ap.add_argument("--ajuste", choices=["fases", "gradual"], default="fases")
    ap.add_argument("--etapas", type=int, nargs=5, default=C.ETAPAS_GRADUAL,
                    help="gradual: época em que começam classificador, bloco4, bloco3, bloco2 e base")
    ap.add_argument("--lr-head", type=float, default=C.LR_HEAD)
    ap.add_argument("--lr-backbone", type=float, default=C.LR_BACKBONE)
    ap.add_argument("--aquecimento", type=float, default=C.AQUECIMENTO_EPOCAS,
                    help="gradual: épocas de subida linear do LR de cada bloco recém-liberado (0 = sem)")
    ap.add_argument("--scheduler", choices=["plateau", "cosseno"], default="plateau")
    ap.add_argument("--pesos", choices=["imagenet"] + list(C.PESOS_XRV), default="imagenet")
    ap.add_argument("--monitor-n", type=int, default=d["monitor_n"])
    ap.add_argument("--workers", type=int, default=d["workers"])
    ap.add_argument("--anotacao", default="", help="o que você espera desta execução (vai para o diário)")
    ap.add_argument("--data-root", default=C.DATA_ROOT)
    ap.add_argument("--train-csv", default=C.TRAIN_CSV)
    ap.add_argument("--splits-dir", default=C.SPLITS_DIR)
    ap.add_argument("--saida", default=C.EXPERIMENTS_DIR)
    # Só para testes rápidos do código.
    ap.add_argument("--sem-pretreino", action="store_true")
    ap.add_argument("--limite-batches", type=int, default=None)
    ap.add_argument("--sobrescrever", action="store_true")
    ap.add_argument("--retomar", action="store_true",
                    help="continua da última época concluída (estado.pt), se o treino foi interrompido")
    ap.add_argument("--interromper-apos", type=int, default=None,
                    help="só para testar a retomada: para de propósito depois desta época")
    ap.add_argument("--teste-fumaca", action="store_true",
                    help="3 épocas curtíssimas para conferir se o código roda; não grava registro nem diário")
    a = ap.parse_args(argv)
    if a.teste_fumaca:
        a.epocas_max, a.fase2_inicio, a.fase3_inicio = 3, 1, 2
        a.etapas = [0, 1, 1, 2, 2]
        a.limite_batches = a.limite_batches or 5
        a.monitor_n = min(a.monitor_n, 320)
        a.sobrescrever = not a.retomar
    if a.dropout2 is None:
        a.dropout2 = a.dropout / 2
    if a.etapas[0] != 0 or any(x > y for x, y in zip(a.etapas, a.etapas[1:])):
        raise SystemExit("--etapas precisa começar em 0 e não pode diminuir")
    return a


def descricao_ajuste(a):
    if a.ajuste == "gradual":
        return (f"ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas "
                f"{', '.join(map(str, a.etapas))}), LR {a.lr_head:g} no classificador e {a.lr_backbone:g} "
                f"no backbone, aquecimento de {a.aquecimento:g} época por bloco, scheduler {a.scheduler}")
    return (f"ajuste em fases, LR por fase {a.lrs} (fases a partir das épocas "
            f"{a.fase2_inicio} e {a.fase3_inicio})")


def inicios_de_etapa(a):
    """Épocas em que muda o conjunto de camadas treináveis (linhas no gráfico)."""
    xs = a.etapas[1:] if a.ajuste == "gradual" else [a.fase2_inicio, a.fase3_inicio]
    return sorted(set(x for x in xs if 0 < x < a.epocas_max))


class AjusteGradual:
    """LR de cada grupo de parâmetros a cada iteração, no modo gradual.

    LR do grupo g na iteração t = base_g x aquecimento_g(t) x m(t), em que
    base_g é --lr-head (classificador) ou --lr-backbone (blocos), o
    aquecimento sobe linearmente de 1/n a 1 nas n primeiras iterações depois
    que o bloco é liberado, e m(t) é o fator do scheduler: com "plateau",
    cai pela metade quando o AUC de validação passa --scheduler-paciencia
    épocas sem melhorar mais que --min-delta; com "cosseno", desce de 1 a
    0,01 ao longo das --epocas-max épocas. Um único otimizador contém todos
    os grupos desde o início; enquanto um bloco está congelado, seus
    parâmetros não têm gradiente e o AdamW não os altera."""

    def __init__(self, model, a, iters_por_epoca):
        self.a = a
        self.grupos = grupos_de_parametros(model)
        bases = [a.lr_head] + [a.lr_backbone] * (len(self.grupos) - 1)
        self.opt = torch.optim.AdamW(
            [{"params": ps, "lr": 0.0, "base_lr": b, "nome": n} for (n, ps), b in zip(self.grupos, bases)],
            lr=a.lr_head, weight_decay=a.weight_decay)
        self.ipe = iters_por_epoca
        self.total = max(1, a.epocas_max * iters_por_epoca)
        self.n_aquec = max(1, int(round(a.aquecimento * iters_por_epoca))) if a.aquecimento > 0 else 0
        self.m_plateau, self.melhor, self.ruins = 1.0, -1.0, 0
        self.it = 0

    def etapa(self, epoch):
        return sum(e <= epoch for e in self.a.etapas)

    def fator(self, it):
        if self.a.scheduler == "cosseno":
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(it, self.total) / self.total))
        return self.m_plateau

    def lr(self, g, it):
        inicio = self.a.etapas[g] * self.ipe
        if it < inicio:
            return 0.0
        aq = min(1.0, (it - inicio + 1) / self.n_aquec) if self.n_aquec else 1.0
        return self.opt.param_groups[g]["base_lr"] * aq * self.fator(it)

    def antes_do_passo(self):
        for g, pg in enumerate(self.opt.param_groups):
            pg["lr"] = self.lr(g, self.it)
        self.it += 1

    def fim_da_epoca(self, auc_val):
        if self.a.scheduler != "plateau":
            return
        if auc_val > self.melhor + self.a.min_delta:
            self.melhor, self.ruins = auc_val, 0
        else:
            self.ruins += 1
            if self.ruins >= self.a.scheduler_paciencia:
                self.m_plateau *= 0.5
                self.ruins = 0


def phase_of(epoch, a):
    if epoch >= a.fase3_inicio:
        return 3
    if epoch >= a.fase2_inicio:
        return 2
    return 1


def make_optimizer(model, a, phase):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lrs[phase - 1], weight_decay=a.weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=a.scheduler_paciencia, min_lr=1e-7)
    return opt, sch


def mean_accuracy(y, p, threshold=0.5):
    """Acurácia média por patologia, com limiar fixo de 0,5 na probabilidade."""
    return float(((p >= threshold) == (y > 0.5)).mean()) if len(y) else float("nan")


def majority_accuracy(y):
    """Acurácia de um classificador que sempre prevê a classe mais comum de
    cada patologia. Serve de referência: com classes desbalanceadas, a
    acurácia fica alta mesmo sem aprender nada."""
    prev = y.mean(axis=0)
    return float(np.maximum(prev, 1 - prev).mean())


def plot_curves(log, best_epoch, a, path, acc_base=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(20, 4.8))
    ax[0].plot(log["epoca"], log["loss_treino"], "o-", label="Treino (lotes de treino)", color="tab:blue")
    ax[0].plot(log["epoca"], log["loss_treino_monitor"], "o--", label="Treino (sem aumento)", color="tab:cyan")
    ax[0].plot(log["epoca"], log["loss_val"], "o-", label="Validação", color="tab:red")
    ax[1].plot(log["epoca"], log["auc_treino_monitor"], "o-", label="Treino (sem aumento)", color="tab:blue")
    ax[1].plot(log["epoca"], log["auc_val"], "o-", label="Validação", color="tab:red")
    ax[2].plot(log["epoca"], log["acc_treino_monitor"], "o-", label="Treino (sem aumento)", color="tab:blue")
    ax[2].plot(log["epoca"], log["acc_val"], "o-", label="Validação", color="tab:red")
    if acc_base is not None:
        ax[2].axhline(acc_base, color="black", ls="--", lw=1, label=f"Sempre a classe mais comum ({acc_base:.3f})")
    for k in ax:
        for x in inicios_de_etapa(a):
            k.axvline(x - 0.5, color="gray", ls=":", lw=1)
        k.axvline(best_epoch, color="green", ls="--", lw=1, label=f"Melhor época ({best_epoch})")
        k.set_xlabel("Época")
        k.grid(alpha=0.3)
        k.legend()
    ax[0].set_title("Loss (BCE)")
    ax[1].set_title("AUC-ROC médio (14 patologias)")
    ax[2].set_title("Acurácia média por patologia (limiar 0,5)")
    extra = "" if a.ajuste == "fases" and a.pesos == "imagenet" else f" | ajuste {a.ajuste}"
    if a.ajuste == "gradual":
        extra += f" ({a.scheduler})"
    if a.pesos != "imagenet":
        extra += f" | pesos {a.pesos}"
    fig.suptitle(f"{a.nome} | seed {a.seed} | dropout {a.dropout} | batch {a.batch}{extra}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def append_registry(summary, a):
    reg = os.path.join(a.saida, "registro.csv")
    row = {
        "data": summary["fim"], "nome": a.nome, "conjunto": a.conjunto, "seed": a.seed,
        "sinteticas": a.sinteticas or "nenhuma", "dropout": a.dropout, "dropout2": a.dropout2,
        "batch": a.batch, "epocas_max": a.epocas_max,
        "melhor_epoca": summary["melhor_epoca"], "epocas_executadas": summary["epocas_executadas"],
        "auc_val_melhor": round(summary["auc_val_melhor"], 4),
        "auc5_val_melhor": round(summary["auc5_val_melhor"], 4),
        "auc_treino_no_melhor": round(summary["auc_treino_no_melhor"], 4),
        "gap_no_melhor": round(summary["gap_no_melhor"], 4),
        "gap_final": round(summary["gap_final"], 4),
        "loss_val_subiu": round(summary["loss_val_subiu_desde_min"], 4),
        "min_por_epoca": round(summary["min_por_epoca"], 1),
        "parada": summary["motivo_parada"],
        "ajuste": a.ajuste, "scheduler": a.scheduler if a.ajuste == "gradual" else "plateau_por_fase",
        "pesos": a.pesos,
    }
    # As execuções antigas não têm as colunas novas: ficam com os valores que
    # usavam na época (ajuste em fases, pesos da ImageNet).
    if os.path.exists(reg):
        old = pd.read_csv(reg, dtype=str, keep_default_na=False)
        for col, val in (("ajuste", "fases"), ("scheduler", "plateau_por_fase"), ("pesos", "imagenet")):
            if col not in old.columns:
                old[col] = val
        out = pd.concat([old, pd.DataFrame([{k: str(v) for k, v in row.items()}])], ignore_index=True)
    else:
        out = pd.DataFrame([row])
    out.to_csv(reg, index=False, encoding="utf-8")


def append_diary(summary, a, run_dir):
    path = os.path.join(a.saida, "diario.md")
    s = summary
    text = f"""
## {a.nome} ({s['fim']})

**Fiz isso:** conjunto `{a.conjunto}` ({s['n_treino']:,} imagens de treino, sendo {s['n_sinteticas']:,} sintéticas), seed {a.seed}, dropout {a.dropout}/{a.dropout2}, batch {a.batch}, pesos iniciais {a.pesos}, {descricao_ajuste(a)}, até {a.epocas_max} épocas.

**O que eu esperava:** {a.anotacao or '_(escrever)_'}

**Aconteceu isso:** melhor AUC de validação {s['auc_val_melhor']:.4f} (AUC-5 {s['auc5_val_melhor']:.4f}) na época {s['melhor_epoca']}, de {s['epocas_executadas']} executadas ({s['motivo_parada']}). Diferença treino - validação: {s['gap_no_melhor']:.4f} no melhor checkpoint e {s['gap_final']:.4f} na última época. A loss de validação subiu {s['loss_val_subiu_desde_min']:.4f} desde o seu mínimo. Tempo: {s['min_por_epoca']:.1f} min por época, {s['minutos_total']:.0f} min no total.

**Leitura e próximo passo:** _(escrever)_

Arquivos: `{os.path.relpath(run_dir, a.saida)}/`
"""
    with open(path, "a", encoding="utf-8") as f:
        f.write(text)


# Campos do config que precisam ser iguais para retomar uma execução.
CAMPOS_RETOMADA = ["nome", "conjunto", "seed", "sinteticas", "dropout", "dropout2", "batch", "epocas_max",
                   "ajuste", "etapas", "lr_head", "lr_backbone", "aquecimento", "scheduler", "pesos",
                   "lrs", "fase2_inicio", "fase3_inicio", "weight_decay", "paciencia", "min_delta"]


def salvar_estado(path, **estado):
    """Grava o estado do treino ao fim de cada época. Escreve num arquivo
    temporário e só depois troca, para que uma queda do disco no meio da
    gravação não estrague o estado anterior."""
    tmp = path + ".tmp"

    def gravar():
        torch.save(estado, tmp)
        os.replace(tmp, path)
    com_retentativas(gravar, "gravando estado.pt")


def main(argv=None):
    a = build_args(argv)
    run_dir = os.path.join(a.saida, a.nome)
    estado_path = os.path.join(run_dir, "estado.pt")
    if os.path.exists(os.path.join(run_dir, "resumo.json")) and not a.sobrescrever:
        print(f"{a.nome} já foi executado ({run_dir}). Use --sobrescrever para refazer.")
        return
    if os.path.exists(estado_path) and not (a.retomar or a.sobrescrever):
        raise SystemExit(f"{a.nome} foi interrompido e tem estado salvo ({estado_path}). "
                         f"Use --retomar para continuar ou --sobrescrever para começar de novo.")
    if a.sobrescrever and os.path.exists(estado_path):
        os.remove(estado_path)
    os.makedirs(run_dir, exist_ok=True)
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inicio = dt.datetime.now()

    # ---------------- dados
    labels = load_labels(a.train_csv)
    train_split = read_split(a.splits_dir, "train_triagem" if a.conjunto == "triagem" else "train_final")
    val_split = read_split(a.splits_dir, "val")

    train_df = attach_labels(train_split, labels)
    val_df = attach_labels(val_split, labels)
    monitor_df = subset_by_patient(train_split, a.monitor_n, C.SPLIT_SEED)
    monitor_df = attach_labels(monitor_df, labels).head(a.monitor_n)

    train_paths, train_y = list(train_df["Path"]), label_matrix(train_df)
    n_sint = 0
    if a.sinteticas:
        sint = pd.read_csv(os.path.join(a.splits_dir, a.sinteticas))
        ok = set(train_split["Path"])
        if not sint["origem"].isin(ok).all():
            raise SystemExit("As sintéticas vêm de imagens que não estão neste split de treino.")
        sint_lab = attach_labels(sint.rename(columns={"Path": "sint", "origem": "Path"})[["Path"]], labels)
        train_paths += list(sint["Path"])
        train_y = np.vstack([train_y, label_matrix(sint_lab)])
        n_sint = len(sint)

    tf = eval_transform(a.pesos)
    g = torch.Generator()
    g.manual_seed(a.seed)
    # Só o loader de treino mantém os processos vivos entre épocas; os de
    # avaliação reabrem a cada época, para não acumular processos no Windows.
    common_kw = dict(num_workers=a.workers, pin_memory=(device.type == "cuda"), worker_init_fn=seed_worker)
    train_loader = DataLoader(ChestDataset(train_paths, train_y, a.data_root, tf), batch_size=a.batch,
                              shuffle=True, drop_last=True, generator=g,
                              persistent_workers=(a.workers > 0), **common_kw)
    val_loader = DataLoader(ChestDataset(val_df["Path"], label_matrix(val_df), a.data_root, tf),
                            batch_size=64, shuffle=False, **common_kw)
    mon_loader = DataLoader(ChestDataset(monitor_df["Path"], label_matrix(monitor_df), a.data_root, tf),
                            batch_size=64, shuffle=False, **common_kw)

    cfg = {**vars(a), "dispositivo": str(device), "torch": torch.__version__,
           "n_treino": len(train_paths), "n_sinteticas": n_sint, "n_val": len(val_df),
           "n_monitor": len(monitor_df), "inicio": inicio.isoformat(timespec="seconds")}
    estado = None
    if a.retomar and os.path.exists(estado_path):
        estado = torch.load(estado_path, map_location="cpu", weights_only=False)
        dif = [k for k in CAMPOS_RETOMADA if estado["config"].get(k) != cfg.get(k)]
        if dif:
            raise SystemExit(f"O estado salvo foi feito com outra configuração ({', '.join(dif)}); não dá para retomar.")
        cfg["inicio"] = estado["config"]["inicio"]
        cfg["retomadas"] = estado["config"].get("retomadas", []) + [inicio.isoformat(timespec="seconds")]
    save_json(cfg, os.path.join(run_dir, "config.json"))
    print(f"[{a.nome}] treino {len(train_paths):,} (sintéticas {n_sint:,}) | val {len(val_df):,} "
          f"| monitor {len(monitor_df):,} | {device}")

    # ---------------- modelo
    model = DenseNet121Head(dropout=a.dropout, dropout2=a.dropout2, pretrained=not a.sem_pretreino,
                            pesos=a.pesos).to(device)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    log_rows, best, best_epoch, sem_melhora, phase, ref_es = [], -1.0, -1, 0, 0, -1.0
    motivo = "limite de épocas"
    iters = len(train_loader) if a.limite_batches is None else min(len(train_loader), a.limite_batches)
    agenda = AjusteGradual(model, a, iters) if a.ajuste == "gradual" else None
    ultima = len(a.etapas) if agenda else 3
    epoca_inicial = 0
    if estado is not None:
        model.load_state_dict(estado["model"])
        phase = estado["phase"]
        if agenda:
            set_trainable_gradual(model, phase)
            opt = agenda.opt
            for k, v in estado["agenda"].items():
                setattr(agenda, k, v)
        else:
            set_trainable(model, phase)
            opt, sch = make_optimizer(model, a, phase)
            sch.load_state_dict(estado["scheduler"])
        opt.load_state_dict(estado["opt"])
        scaler.load_state_dict(estado["scaler"])
        log_rows, best, best_epoch = estado["log_rows"], estado["best"], estado["best_epoch"]
        sem_melhora, ref_es = estado["sem_melhora"], estado["ref_es"]
        torch.set_rng_state(estado["rng"]["torch"])
        if torch.cuda.is_available() and estado["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(estado["rng"]["cuda"])
        np.random.set_state(estado["rng"]["numpy"])
        random.setstate(estado["rng"]["python"])
        g.set_state(estado["rng"]["loader"])
        epoca_inicial = estado["epoch"] + 1
        print(f"  Retomando depois da época {estado['epoch']} (melhor até aqui: época {best_epoch}, AUC val {best:.4f})")
    for epoch in range(epoca_inicial, a.epocas_max):
        if agenda:
            new_phase = agenda.etapa(epoch)
            if new_phase != phase:
                phase = new_phase
                trainable, total, nomes = set_trainable_gradual(model, phase)
                opt = agenda.opt
                print(f"  Etapa {phase}: {', '.join(nomes)} | {trainable:,}/{total:,} parâmetros treináveis")
        else:
            new_phase = phase_of(epoch, a)
            if new_phase != phase:
                phase = new_phase
                trainable, total = set_trainable(model, phase)
                opt, sch = make_optimizer(model, a, phase)
                print(f"  Fase {phase}: {trainable:,}/{total:,} parâmetros treináveis, LR {a.lrs[phase-1]:g}")

        t0 = time.time()
        model.train()
        freeze_frozen_batchnorm(model)
        loss_sum, n = 0.0, 0
        for b, (x, y) in enumerate(train_loader):
            if a.limite_batches is not None and b >= a.limite_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if agenda:
                agenda.antes_do_passo()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)

        pv, yv, loss_v = predict(model, val_loader, device, criterion=criterion, max_batches=a.limite_batches)
        pm, ym, loss_m = predict(model, mon_loader, device, criterion=criterion, max_batches=a.limite_batches)
        sv, sm = auc_summary(yv, pv), auc_summary(ym, pm)
        if agenda:
            agenda.fim_da_epoca(sv["auc14"])
        else:
            sch.step(sv["auc14"])
        minutos = (time.time() - t0) / 60

        lr_bb = (opt.param_groups[1]["lr"] if agenda else (opt.param_groups[0]["lr"] if phase >= 2 else 0.0))
        row = {"epoca": epoch, "fase": phase, "lr": opt.param_groups[0]["lr"], "lr_backbone": lr_bb,
               "loss_treino": loss_sum / max(n, 1), "loss_treino_monitor": loss_m, "loss_val": loss_v,
               "auc_treino_monitor": sm["auc14"], "auc_val": sv["auc14"], "auc5_val": sv["auc5"],
               "gap": sm["auc14"] - sv["auc14"],
               "acc_treino_monitor": mean_accuracy(ym, pm), "acc_val": mean_accuracy(yv, pv),
               "minutos": minutos}
        log_rows.append(row)
        com_retentativas(lambda: pd.DataFrame(log_rows).to_csv(os.path.join(run_dir, "log.csv"), index=False),
                         "gravando log.csv")
        print(f"  ep {epoch:2d} F{phase} | loss tr {row['loss_treino']:.4f} val {loss_v:.4f} "
              f"| AUC tr {sm['auc14']:.4f} val {sv['auc14']:.4f} gap {row['gap']:+.4f} "
              f"| acc tr {row['acc_treino_monitor']:.4f} val {row['acc_val']:.4f} | {minutos:.1f} min")

        # Checkpoint: só troca quando o AUC de validação melhora mais que
        # min_delta. Entre épocas empatadas fica a mais cedo, que sobreajusta
        # menos (na triagem, a R1 trocou a época 4 pela 5 por 0,0003 de AUC e o
        # gap foi de 0,063 para 0,104).
        if sv["auc14"] > best + a.min_delta:
            best, best_epoch = sv["auc14"], epoch
            ck = {"epoch": epoch, "model_state_dict": model.state_dict(), "config": cfg,
                  "auc_val": sv["auc14"], "auc_val_por_classe": sv["por_classe"]}
            com_retentativas(lambda: torch.save(ck, os.path.join(run_dir, "best_model.pt")),
                             "gravando best_model.pt")
        # Early stopping: melhora só conta se passar de min_delta; age só depois
        # que todas as camadas foram liberadas (Fase 3 ou última etapa).
        if sv["auc14"] > ref_es + a.min_delta:
            ref_es, sem_melhora = sv["auc14"], 0
        elif phase == ultima:
            sem_melhora += 1
            if sem_melhora >= a.paciencia:
                motivo = (f"early stopping ({a.paciencia} épocas sem melhora na Fase 3)" if not agenda else
                          f"early stopping ({a.paciencia} épocas sem melhora depois de liberar tudo)")
                break

        salvar_estado(
            estado_path, epoch=epoch, phase=phase, config=cfg, model=model.state_dict(),
            opt=opt.state_dict(), scaler=scaler.state_dict(),
            scheduler=None if agenda else sch.state_dict(),
            agenda={k: getattr(agenda, k) for k in ("it", "m_plateau", "melhor", "ruins")} if agenda else None,
            log_rows=log_rows, best=best, best_epoch=best_epoch, sem_melhora=sem_melhora, ref_es=ref_es,
            rng={"torch": torch.get_rng_state(),
                 "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 "numpy": np.random.get_state(), "python": random.getstate(), "loader": g.get_state()})
        if a.interromper_apos is not None and epoch >= a.interromper_apos:
            raise SystemExit(f"[{a.nome}] interrompido de propósito depois da época {epoch} (teste de retomada)")

    log = pd.DataFrame(log_rows)
    b = log.loc[log["epoca"] == best_epoch].iloc[0]
    fim = dt.datetime.now()
    summary = {
        "nome": a.nome, "fim": fim.isoformat(timespec="seconds"),
        "melhor_epoca": int(best_epoch), "epocas_executadas": int(len(log)),
        "auc_val_melhor": float(b["auc_val"]), "auc5_val_melhor": float(b["auc5_val"]),
        "auc_treino_no_melhor": float(b["auc_treino_monitor"]),
        "gap_no_melhor": float(b["gap"]), "gap_final": float(log["gap"].iloc[-1]),
        "loss_val_subiu_desde_min": float(log["loss_val"].iloc[-1] - log["loss_val"].min()),
        "min_por_epoca": float(log["minutos"].mean()), "minutos_total": float(log["minutos"].sum()),
        "acc_val_no_melhor": float(b["acc_val"]), "acc_treino_no_melhor": float(b["acc_treino_monitor"]),
        "acc_val_classe_mais_comum": majority_accuracy(label_matrix(val_df)),
        "auc_val_maximo": float(log["auc_val"].max()), "epoca_auc_val_maximo": int(log.loc[log["auc_val"].idxmax(), "epoca"]),
        "regra_checkpoint": f"troca so com melhora > {a.min_delta}",
        "motivo_parada": motivo, "n_treino": len(train_paths), "n_sinteticas": n_sint,
        "auc_val_por_classe_no_melhor": torch.load(os.path.join(run_dir, "best_model.pt"),
                                                   map_location="cpu", weights_only=False)["auc_val_por_classe"],
    }
    save_json(summary, os.path.join(run_dir, "resumo.json"))
    if os.path.exists(estado_path):
        os.remove(estado_path)
    plot_curves(log, best_epoch, a, os.path.join(run_dir, "curvas.png"), acc_base=summary["acc_val_classe_mais_comum"])
    if not a.teste_fumaca:
        append_registry(summary, a)
        append_diary(summary, a, run_dir)
    print(f"[{a.nome}] melhor época {best_epoch} | AUC val {best:.4f} | gap {summary['gap_no_melhor']:+.4f} "
          f"| {summary['minutos_total']:.0f} min | {motivo}")
    return summary


if __name__ == "__main__":
    main()
