"""
Passo 2 do retreino: gera imagens sintéticas a partir do TREINO, com poucas
transformações geométricas e limites fixos.

Cada imagem de treino ganha 'copias' versões transformadas, salvas em disco
dentro de DATA_ROOT/sinteticas_v2/<nome>/. Os parâmetros sorteados para cada
cópia ficam registrados em um CSV, então o conjunto é reproduzível e
auditável. Validação e teste nunca recebem sintéticas.

Transformações (sem espelhamento):
- rotação uniforme em [-rot, +rot] graus;
- translação uniforme de até 'trans' da largura e da altura;
- escala uniforme em [1 - escala, 1 + escala];
- opcionalmente, brilho e contraste multiplicados por fatores uniformes em
  [1 - brilho, 1 + brilho] e [1 - contraste, 1 + contraste].

Os sorteios geométricos vêm antes dos de brilho e contraste, com a mesma
semente. Com os mesmos rot/trans/escala, a geometria de cada cópia é igual à
do conjunto sem brilho e contraste, e a comparação entre os dois isola o
efeito da intensidade. Brilho e contraste são aplicados antes da
transformação afim, para que o fundo preto das bordas continue preto.

Uso:
    python gerar_sinteticas.py --split train_triagem
    python gerar_sinteticas.py --split train_final --copias 1 --rot 10 --trans 0.05 --escala 0.05
    python gerar_sinteticas.py --split train_triagem --brilho 0.1 --contraste 0.1
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import config as C
from dados import com_retentativas, save_json

_ARGS = None


def _init(args):
    global _ARGS
    _ARGS = args


def affine(img, angle_deg, tx_frac, ty_frac, scale):
    """Rotação + escala em torno do centro, seguidas de translação. O fundo que
    aparece nas bordas fica preto. Usa a transformação afim inversa do PIL
    (para cada pixel de saída, de onde ele vem na imagem original)."""
    w, h = img.size
    cx, cy = w / 2.0, h / 2.0
    tx, ty = tx_frac * w, ty_frac * h
    t = np.deg2rad(angle_deg)
    cos, sin = np.cos(t), np.sin(t)
    a, b = cos / scale, sin / scale
    d, e = -sin / scale, cos / scale
    c = cx - a * (cx + tx) - b * (cy + ty)
    f = cy - d * (cx + tx) - e * (cy + ty)
    return img.transform((w, h), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BILINEAR, fillcolor=0)


def _make_one(job):
    i, path, patient, copia = job
    a = _ARGS
    rng = np.random.RandomState(a["seed"] + 1_000_003 * copia + i)
    angle = float(rng.uniform(-a["rot"], a["rot"]))
    tx_frac = float(rng.uniform(-a["trans"], a["trans"]))
    ty_frac = float(rng.uniform(-a["trans"], a["trans"]))
    scale = float(rng.uniform(1 - a["escala"], 1 + a["escala"]))
    bright = float(rng.uniform(1 - a["brilho"], 1 + a["brilho"])) if a["brilho"] > 0 else 1.0
    contrast = float(rng.uniform(1 - a["contraste"], 1 + a["contraste"])) if a["contraste"] > 0 else 1.0

    rel = os.path.join(C.SYNTHETIC_SUBDIR, a["nome"], f"c{copia}", path)
    dst = os.path.join(a["data_root"], rel).replace("/", os.sep)

    def ja_existe():
        # Retomada: os sorteios dependem só da seed e da posição, então uma
        # imagem já gravada e legível é igual à que seria gerada agora.
        if not os.path.exists(dst):
            return False
        try:
            with Image.open(dst) as im:
                im.load()
            return True
        except Exception:
            return False

    refeita = not com_retentativas(ja_existe, f"conferindo {rel}")
    if refeita:
        src = os.path.join(a["data_root"], path).replace("/", os.sep)
        img = com_retentativas(lambda: Image.open(src).convert("L"), f"lendo {path}")
        if bright != 1.0:
            img = ImageEnhance.Brightness(img).enhance(bright)
        if contrast != 1.0:
            img = ImageEnhance.Contrast(img).enhance(contrast)
        out = affine(img, angle, tx_frac, ty_frac, scale)

        def gravar():
            # Grava num temporário, força a ida para o disco (fsync) e só então
            # troca pelo nome final. Sem o fsync, uma queda do disco logo depois
            # da gravação apagava ou truncava imagens que pareciam prontas.
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".tmp"
            with open(tmp, "wb") as f:
                out.save(f, format="JPEG", quality=95)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, dst)
        com_retentativas(gravar, f"gravando {rel}")
    return {"Path": rel.replace(os.sep, "/"), "patient": patient, "origem": path, "copia": copia,
            "rotacao_graus": angle, "transl_x": tx_frac, "transl_y": ty_frac, "escala": scale,
            "brilho": bright, "contraste": contrast, "_refeita": refeita}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train_triagem", help="nome do CSV em splits/ (só treino)")
    ap.add_argument("--copias", type=int, default=1)
    ap.add_argument("--rot", type=float, default=10.0)
    ap.add_argument("--trans", type=float, default=0.05)
    ap.add_argument("--escala", type=float, default=0.05)
    ap.add_argument("--brilho", type=float, default=0.0, help="0 = sem mudança de brilho")
    ap.add_argument("--contraste", type=float, default=0.0, help="0 = sem mudança de contraste")
    ap.add_argument("--seed", type=int, default=C.SPLIT_SEED)
    ap.add_argument("--data-root", default=C.DATA_ROOT)
    ap.add_argument("--splits-dir", default=C.SPLITS_DIR)
    ap.add_argument("--processos", type=int, default=4)
    args = ap.parse_args()

    if not args.split.startswith("train"):
        raise SystemExit("Sintéticas só podem ser geradas a partir de um split de treino.")

    split = pd.read_csv(os.path.join(args.splits_dir, f"{args.split}.csv"))
    intensidade = f"_b{args.brilho:g}_c{args.contraste:g}" if (args.brilho or args.contraste) else ""
    nome = f"{args.split}_r{args.rot:g}_t{args.trans:g}_s{args.escala:g}{intensidade}_x{args.copias}"
    params = {"nome": nome, "seed": args.seed, "rot": args.rot, "trans": args.trans,
              "escala": args.escala, "brilho": args.brilho, "contraste": args.contraste,
              "data_root": args.data_root}

    jobs = [(i, p, pt, c) for c in range(args.copias)
            for i, (p, pt) in enumerate(zip(split["Path"], split["patient"]))]
    print(f"Gerando {len(jobs):,} imagens sintéticas a partir de {len(split):,} imagens de '{args.split}'")

    with Pool(args.processos, initializer=_init, initargs=(params,)) as pool:
        rows = []
        for k, r in enumerate(pool.imap(_make_one, jobs, chunksize=64), 1):
            rows.append(r)
            if k % 5000 == 0:
                print(f"  {k:,}/{len(jobs):,}")

    df = pd.DataFrame(rows)
    n_ref = int(df.pop("_refeita").sum())
    print(f"{n_ref:,} imagens geradas agora; {len(df) - n_ref:,} já estavam gravadas e legíveis.")
    if n_ref:
        print("Rode o mesmo comando mais uma vez para conferir: o certo é sair 0 geradas agora.")
    out_csv = os.path.join(args.splits_dir, f"sinteticas_{nome}.csv")
    df.to_csv(out_csv, index=False)
    save_json({**params, "split": args.split, "copias": args.copias, "imagens": len(rows),
               "csv": os.path.basename(out_csv)},
              os.path.join(args.splits_dir, f"sinteticas_{nome}.json"))
    print(f"Lista salva em {out_csv}")
    print(f"Use em treinar.py com: --sinteticas {os.path.basename(out_csv)}")


if __name__ == "__main__":
    main()
