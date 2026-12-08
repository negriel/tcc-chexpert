"""
Peças do retreino (v2) que dependem do PyTorch: dataset, modelo,
transformações e predição. O que não depende do PyTorch está em dados.py.
"""

import os
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision import models

from config import DISEASES, PESOS_XRV
from dados import (com_retentativas, load_labels, read_split, attach_labels, label_matrix, subset_by_patient,  # noqa: F401
                   aucs_per_class, auc_summary, bootstrap_auc14_by_patient, save_json, load_json)


class ChestDataset(Dataset):
    """Imagens + rótulos já binarizados. 'paths' são relativos a data_root."""

    def __init__(self, paths, labels, data_root, transform):
        self.paths = list(paths)
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.float32))
        self.data_root = data_root
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        full = os.path.join(self.data_root, self.paths[i]).replace("/", os.sep)
        img = com_retentativas(lambda: Image.open(full).convert("RGB"), f"lendo {self.paths[i]}")
        return self.transform(img), self.labels[i]


def eval_transform(pesos="imagenet"):
    """Usado em treino, validação e teste: o aumento de dados é offline.

    Com pesos da ImageNet: redimensiona para 256, recorta 224 no centro e
    normaliza com a média e o desvio da ImageNet. Com pesos da
    TorchXRayVision: recorta o quadrado central e redimensiona para 224, e
    leva os pixels de [0, 255] para [-1024, 1024], como no treino daqueles
    pesos. As três cópias do canal de cinza recebem o mesmo valor."""
    if pesos.startswith("xrv"):
        return T.Compose([
            T.Resize(224),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.5] * 3, std=[1 / 2048] * 3),
        ])
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def pesos_das_execucoes(run_dirs):
    """Lê o 'pesos' do config.json de cada execução. Todas precisam usar o
    mesmo pré-processamento para dividir o mesmo DataLoader."""
    import json
    vistos = set()
    for d in run_dirs:
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            vistos.add(json.load(f).get("pesos", "imagenet"))
    if len(vistos) != 1:
        raise SystemExit(f"Execuções com pesos iniciais diferentes ({sorted(vistos)}); avalie em separado.")
    return vistos.pop()


# ---------------------------------------------------------------- modelo

class DenseNet121Head(nn.Module):
    """DenseNet121 com o classificador do trabalho.

    pesos="imagenet": pesos da ImageNet (torchvision).
    pesos="xrv_mimic_ch" ou "xrv_nih": camadas convolucionais da DenseNet121
    da TorchXRayVision, convertidas por preparar_pesos_xrv.py para o formato
    do torchvision. O classificador é sempre novo."""

    def __init__(self, num_classes=14, dropout=0.5, dropout2=None, pretrained=True, pesos="imagenet"):
        super().__init__()
        if pesos == "imagenet":
            self.densenet = models.densenet121(weights="DEFAULT" if pretrained else None)
        elif pesos in PESOS_XRV:
            self.densenet = models.densenet121(weights=None)
            if pretrained:
                arq = PESOS_XRV[pesos]
                if not os.path.exists(arq):
                    raise SystemExit(f"Pesos {pesos} não encontrados em {arq}. "
                                     f"Rode antes: python preparar_pesos_xrv.py --pesos {pesos}")
                self.densenet.features.load_state_dict(torch.load(arq, map_location="cpu"), strict=True)
        else:
            raise SystemExit(f"Pesos desconhecidos: {pesos}")
        n = self.densenet.classifier.in_features
        d2 = dropout / 2 if dropout2 is None else dropout2
        self.densenet.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(n, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=d2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.densenet(x)


# Blocos do topo para a base, usados no descongelamento gradual. Cada bloco
# leva junto a camada de transição (ou a norm5) que fica logo acima dele.
BLOCOS_TOPO_PARA_BASE = [
    ("classificador", ["classifier"]),
    ("bloco4", ["features.norm5", "features.denseblock4"]),
    ("bloco3", ["features.transition3", "features.denseblock3"]),
    ("bloco2", ["features.transition2", "features.denseblock2"]),
    ("base", ["features.transition1", "features.denseblock1", "features.norm0", "features.conv0"]),
]


def grupos_de_parametros(model):
    """Lista (nome, parâmetros) na ordem de BLOCOS_TOPO_PARA_BASE. Confere
    que todo parâmetro do modelo está em exatamente um grupo."""
    dn = model.densenet
    grupos, vistos = [], set()
    for nome, mods in BLOCOS_TOPO_PARA_BASE:
        ps = []
        for m in mods:
            ps += list(dn.get_submodule(m).parameters())
        grupos.append((nome, ps))
        vistos |= {id(p) for p in ps}
    todos = list(model.parameters())
    assert len(vistos) == len(todos) == sum(len(ps) for _, ps in grupos), \
        "os grupos de descongelamento não cobrem o modelo exatamente uma vez"
    return grupos


def set_trainable_gradual(model, n_grupos):
    """Libera os n_grupos primeiros blocos de BLOCOS_TOPO_PARA_BASE."""
    for p in model.parameters():
        p.requires_grad = False
    nomes = []
    for nome, ps in grupos_de_parametros(model)[:n_grupos]:
        nomes.append(nome)
        for p in ps:
            p.requires_grad = True
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total, nomes


def set_trainable(model, phase):
    """Fase 1: só o classificador. Fase 2: + denseblock3/4. Fase 3: tudo."""
    feats = model.densenet.features
    for p in model.parameters():
        p.requires_grad = False
    for p in model.densenet.classifier.parameters():
        p.requires_grad = True
    if phase >= 2:
        for blk in (feats.denseblock3, feats.denseblock4):
            for p in blk.parameters():
                p.requires_grad = True
    if phase >= 3:
        for p in model.parameters():
            p.requires_grad = True
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def freeze_frozen_batchnorm(model):
    """Põe em modo de avaliação as BatchNorm cujos parâmetros estão congelados,
    para que suas estatísticas não mudem enquanto a camada está congelada.
    Chamar logo depois de model.train()."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = DenseNet121Head(dropout=cfg["dropout"], dropout2=cfg["dropout2"], pretrained=False,
                            pesos=cfg.get("pesos", "imagenet"))
    model.load_state_dict(ck["model_state_dict"])
    return model, ck


@torch.no_grad()
def predict(model, loader, device, amp=True, criterion=None, max_batches=None):
    """Probabilidades, rótulos e, se 'criterion' vier, a loss média."""
    model.eval()
    probs, labels, loss_sum, n = [], [], 0.0, 0
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
            logits = model(x)
        if criterion is not None:
            loss_sum += criterion(logits.float(), y).item() * x.size(0)
            n += x.size(0)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.cpu().numpy())
    probs = np.vstack(probs) if probs else np.zeros((0, len(DISEASES)))
    labels = np.vstack(labels) if labels else np.zeros((0, len(DISEASES)))
    return probs, labels, (loss_sum / n if n else float("nan"))


# ---------------------------------------------------------------- utilidades

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


