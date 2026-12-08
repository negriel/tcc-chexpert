"""
Converte a DenseNet121 da TorchXRayVision (pesos treinados em radiografias de
tórax) para o formato da DenseNet121 do torchvision usada no trabalho.

Só as camadas convolucionais (features) são aproveitadas; o classificador é
sempre novo. A primeira convolução da TorchXRayVision recebe 1 canal; aqui ela
vira uma convolução de 3 canais com o peso original dividido por 3 em cada
canal. Como as três cópias do canal de cinza chegam iguais, a saída é a mesma.

Só oferece versões que NÃO usaram o CheXpert no treino. As versões "chex" e
"all" da TorchXRayVision viram imagens dos nossos pacientes de validação e
teste, o que seria vazamento de dados.

Precisa da biblioteca e de internet só uma vez, para baixar os pesos:
    pip install torchxrayvision
    python preparar_pesos_xrv.py --pesos xrv_mimic_ch

Depois disso o treino lê o arquivo salvo em v2/pesos/ e não usa a biblioteca.
"""

import argparse
import os

import torch
import torch.nn.functional as F
from torchvision import models

import config as C
from dados import save_json

NOMES_XRV = {"xrv_mimic_ch": "densenet121-res224-mimic_ch", "xrv_nih": "densenet121-res224-nih"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", choices=list(NOMES_XRV), default="xrv_mimic_ch")
    a = ap.parse_args()

    import torchxrayvision as xrv
    nome = NOMES_XRV[a.pesos]
    src = xrv.models.DenseNet(weights=nome).eval()
    sd = {k[len("features."):]: v for k, v in src.state_dict().items() if k.startswith("features.")}
    w0 = sd["conv0.weight"]
    if w0.shape[1] != 1:
        raise SystemExit(f"Esperava conv0 com 1 canal, veio {tuple(w0.shape)}")
    sd["conv0.weight"] = w0.repeat(1, 3, 1, 1) / 3.0

    dst = models.densenet121(weights=None).eval()
    dst.features.load_state_dict(sd, strict=True)

    # Conferência: mesma imagem nos dois modelos, cada um com a sua entrada.
    torch.manual_seed(0)
    x1 = torch.rand(2, 1, 224, 224) * 2048 - 1024          # 1 canal, faixa [-1024, 1024]
    with torch.no_grad():
        a_ = F.adaptive_avg_pool2d(F.relu(src.features(x1)), 1).flatten(1)
        b_ = F.adaptive_avg_pool2d(F.relu(dst.features(x1.repeat(1, 3, 1, 1))), 1).flatten(1)
    dif = float((a_ - b_).abs().max())
    rel = dif / float(a_.abs().max())
    print(f"Diferença máxima entre as saídas: {dif:.2e} (relativa {rel:.2e})")
    if rel > 1e-4:
        raise SystemExit("A conversão não reproduziu a rede original; nada foi salvo.")

    os.makedirs(C.PESOS_DIR, exist_ok=True)
    arq = C.PESOS_XRV[a.pesos]
    torch.save(dst.features.state_dict(), arq)
    save_json({"pesos": a.pesos, "origem": f"torchxrayvision {xrv.__version__}, {nome}",
               "diferenca_relativa_conferencia": rel, "arquivo": os.path.basename(arq)},
              arq.replace(".pt", ".json"))
    print(f"Salvo em {arq}")
    print(f"Use em treinar.py com: --pesos {a.pesos}")


if __name__ == "__main__":
    main()
