"""
Passo 5 do retreino: a configuração escolhida na triagem, treinada com o
conjunto final (train_final) nas cinco seeds. Uma seed por vez.

    python final.py status
    python final.py proximo
    python final.py rodar 85
"""

import argparse
import os
import sys

import config as C
from dados import load_json
import triagem as TR


def chosen_config():
    """Configuração da última etapa decidida (F, senão E, D, C)."""
    d = TR.decisions()
    if not all(k in d for k in ("A", "B", "C")):
        raise SystemExit("A triagem ainda não terminou (faltam decisões A, B e C).")
    etapa = next(k for k in ("F", "E", "D", "C") if k in d)
    cfg = TR.plan()[d[etapa]]
    sint = cfg["sinteticas"]
    if sint:
        sint_tri = sint
        sint = sint.replace("sinteticas_train_triagem_", "sinteticas_train_final_")
        if not os.path.exists(os.path.join(C.SPLITS_DIR, sint)):
            pj = os.path.join(C.SPLITS_DIR, sint_tri.replace(".csv", ".json"))
            if not os.path.exists(pj):
                raise SystemExit(f"Falta gerar as sintéticas do conjunto final ({sint}), com os mesmos "
                                 f"parâmetros de {sint_tri}: python gerar_sinteticas.py --split train_final ...")
            p = load_json(pj)
            cmd = (f"python gerar_sinteticas.py --split train_final --copias {p['copias']} --rot {p['rot']:g} "
                   f"--trans {p['trans']:g} --escala {p['escala']:g}")
            if p.get("brilho") or p.get("contraste"):
                cmd += f" --brilho {p['brilho']:g} --contraste {p['contraste']:g}"
            raise SystemExit(f"Falta gerar as sintéticas do conjunto final ({sint}), com os mesmos "
                             f"parâmetros da triagem:\n    {cmd}")
    if cfg["pesos"] != "imagenet" and not os.path.exists(C.PESOS_XRV[cfg["pesos"]]):
        raise SystemExit(f"Prepare os pesos antes: python preparar_pesos_xrv.py --pesos {cfg['pesos']}")
    return {"dropout": cfg["dropout"], "batch": cfg["batch"], "sinteticas": sint, "ajuste": cfg["ajuste"],
            "scheduler": cfg["scheduler"], "pesos": cfg["pesos"], "origem": d[etapa]}


def run_name(seed):
    return f"F_seed{seed}"


def cmd_status():
    cfg = chosen_config()
    print("Configuração final:", cfg)
    for s in C.FINAL_SEEDS:
        p = os.path.join(C.EXPERIMENTS_DIR, run_name(s), "resumo.json")
        if os.path.exists(p):
            r = load_json(p)
            print(f"  seed {s}: AUC val {r['auc_val_melhor']:.4f} | gap {r['gap_no_melhor']:+.4f} "
                  f"| melhor época {r['melhor_epoca']} de {r['epocas_executadas']}")
        else:
            print(f"  seed {s}: pendente")


def run_seed(seed, extra):
    cfg = chosen_config()
    import treinar
    argv = ["--nome", run_name(seed), "--conjunto", "final", "--seed", str(seed),
            "--dropout", str(cfg["dropout"]), "--batch", str(cfg["batch"]),
            "--ajuste", cfg["ajuste"], "--scheduler", cfg["scheduler"], "--pesos", cfg["pesos"],
            "--anotacao", f"treino final, configuração {cfg['origem']} da triagem"]
    if cfg["sinteticas"]:
        argv += ["--sinteticas", cfg["sinteticas"]]
    treinar.main(argv + extra)


if __name__ == "__main__":
    extra = []
    if "--" in sys.argv:
        i = sys.argv.index("--")
        extra, sys.argv = sys.argv[i + 1:], sys.argv[:i]
    ap = argparse.ArgumentParser()
    ap.add_argument("comando", choices=["status", "proximo", "rodar"])
    ap.add_argument("seed", nargs="?", type=int)
    a = ap.parse_args()
    if a.comando == "status":
        cmd_status()
    elif a.comando == "rodar":
        run_seed(a.seed, extra)
    else:
        for s in C.FINAL_SEEDS:
            if not os.path.exists(os.path.join(C.EXPERIMENTS_DIR, run_name(s), "resumo.json")):
                run_seed(s, extra)
                break
        else:
            print("As cinco seeds já foram treinadas. Próximo passo: avaliar_final.py")
