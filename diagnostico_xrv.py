"""
Diagnóstico da F1: os pesos da TorchXRayVision (MIMIC-CXR) deram AUC de
validação menor que os da ImageNet. Este script separa duas explicações:

1. As características aprendidas no MIMIC-CXR transferem mal para o CheXpert.
2. Algo na nossa adaptação (pré-processamento ou precisão mista) estraga a
   entrada da rede.

Para isso, usa o modelo ORIGINAL da TorchXRayVision, com o classificador dele,
nas patologias que ele e o CheXpert têm em comum, e mede o AUC na nossa
validação de três jeitos:

    A. pré-processamento da própria biblioteca, float32
    B. o nosso pré-processamento (eval_transform), float32
    C. o nosso pré-processamento com precisão mista (como no treino)

Se A for bom e B ou C ruins, o problema está na adaptação. Se A já for
ruim, os pesos não transferem bem. Opcionalmente mede o melhor checkpoint de
uma execução nas mesmas patologias, para comparar.

    python diagnostico_xrv.py --n 5000 --comparar T_E2_gradual_cosseno T_F1_pesos_mimic
"""

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

import config as C
from common import (ChestDataset, attach_labels, eval_transform, label_matrix, load_checkpoint,
                    load_labels, predict, read_split)
from dados import save_json

NOME_XRV = {"Pleural Effusion": "Effusion"}


def importar_xrv():
    """Importa a TorchXRayVision sem deixar sys.path alterado: um submódulo
    dela põe no início do caminho uma pasta com outro 'config', e no Windows
    os processos do DataLoader herdam esse caminho e importam o config errado."""
    antes = list(sys.path)
    import torchxrayvision as xrv
    sys.path[:] = antes
    return xrv


class XrvNativo(Dataset):
    def __init__(self, paths, data_root):
        xrv = importar_xrv()
        self.paths, self.root = list(paths), data_root
        self.crop = xrv.datasets.XRayCenterCrop()
        self.resize = xrv.datasets.XRayResizer(224, engine="cv2" if _tem_cv2() else "skimage")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        full = os.path.join(self.root, self.paths[i]).replace("/", os.sep)
        img = np.array(Image.open(full).convert("L")).astype(np.float32)
        img = importar_xrv().datasets.normalize(img, 255)[None]
        img = self.resize(self.crop(img))
        return torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))


def _tem_cv2():
    try:
        import cv2  # noqa: F401
        return True
    except Exception:
        return False


@torch.no_grad()
def saidas(model, loader, device, amp, um_canal):
    out = []
    for batch in loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        if um_canal:
            x = x[:, :1]
        x = x.to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def aucs(y, p, cols):
    r = {}
    for nome, j_y, j_p in cols:
        yy = y[:, j_y]
        r[nome] = float(roc_auc_score(yy, p[:, j_p])) if 0 < yy.sum() < len(yy) else float("nan")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="imagens da validação (0 = todas)")
    ap.add_argument("--comparar", nargs="*", default=[], help="execuções cujo best_model.pt entra na tabela")
    ap.add_argument("--workers", type=int, default=C.DEFAULTS["workers"])
    ap.add_argument("--data-root", default=C.DATA_ROOT)
    ap.add_argument("--train-csv", default=C.TRAIN_CSV)
    ap.add_argument("--splits-dir", default=C.SPLITS_DIR)
    a = ap.parse_args()

    xrv = importar_xrv()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = attach_labels(read_split(a.splits_dir, "val"), load_labels(a.train_csv))
    if a.n:
        val = val.head(a.n)
    y = label_matrix(val)

    m = xrv.models.DenseNet(weights="densenet121-res224-mimic_ch").to(device).eval()
    cols = []
    for j, d in enumerate(C.DISEASES):
        nx = NOME_XRV.get(d, d)
        if nx in m.pathologies:
            cols.append((d, j, m.pathologies.index(nx)))
    print(f"{len(val):,} imagens da validação | patologias em comum: {', '.join(c[0] for c in cols)}")

    kw = dict(batch_size=64, shuffle=False, num_workers=a.workers)
    nat = DataLoader(XrvNativo(val["Path"], a.data_root), **kw)
    nosso = DataLoader(ChestDataset(val["Path"], y, a.data_root, eval_transform("xrv_mimic_ch")), **kw)

    res = {}
    res["A_xrv_nativo_fp32"] = aucs(y, saidas(m, nat, device, False, False), cols)
    print("A pronto")
    pb = saidas(m, nosso, device, False, True)
    res["B_nosso_preproc_fp32"] = aucs(y, pb, cols)
    print("B pronto")
    pc = saidas(m, nosso, device, True, True)
    res["C_nosso_preproc_amp"] = aucs(y, pc, cols)
    print(f"C pronto | diferença máxima entre B e C: {np.nanmax(np.abs(pb - pc)):.4f}")

    idx = [c[1] for c in cols]
    for run in a.comparar:
        model, ck = load_checkpoint(os.path.join(C.EXPERIMENTS_DIR, run, "best_model.pt"), device)
        model.to(device).eval()
        tf = eval_transform(ck["config"].get("pesos", "imagenet"))
        ld = DataLoader(ChestDataset(val["Path"], y, a.data_root, tf), **kw)
        p, yy, _ = predict(model, ld, device)
        res[f"{run}_ep{ck['epoch']}"] = {d: float(roc_auc_score(yy[:, j], p[:, j])) for d, j, _ in cols}
        print(f"{run} pronto")

    nomes = list(res)
    print("\nAUC na validação por patologia")
    print(f"{'patologia':28s}" + "".join(f"{k[:24]:>26s}" for k in nomes))
    for d, _, _ in cols:
        print(f"{d:28s}" + "".join(f"{res[k][d]:26.4f}" for k in nomes))
    print(f"{'média':28s}" + "".join(f"{np.nanmean(list(res[k].values())):26.4f}" for k in nomes))
    save_json({"n": int(len(val)), "auc": res}, os.path.join(C.EXPERIMENTS_DIR, "diagnostico_xrv.json"))
    print(f"\nSalvo em {os.path.join(C.EXPERIMENTS_DIR, 'diagnostico_xrv.json')}")


if __name__ == "__main__":
    main()
