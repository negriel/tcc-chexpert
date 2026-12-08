"""
Passo 4 do retreino: triagem controlada, um fator por vez.

Todas as execuções da triagem usam o mesmo subconjunto de treino
(train_triagem), a mesma validação, a mesma seed e até 15 épocas. Cada etapa
muda um único fator e parte das decisões das etapas anteriores:

    Etapa A, aumento de dados:  A1 sem sintéticas | A2 com sintéticas
    Etapa B, dropout:           B1 0,2 | B2 0,3 | (0,5 = vencedor de A)
    Etapa C, batch:             C1 8 | C2 16 | (32 = vencedor de B)
    Etapa R, repetição:         as duas melhores configurações com outra seed,
                                para ver se a diferença entre elas passa do ruído

Depois das curvas de 20 épocas, a partir das sugestões do orientador, cada
etapa parte da configuração escolhida na anterior (a primeira, da escolha C):

    Etapa D, intensidade:       D1 sintéticas com brilho e contraste (±10%)
    Etapa E, ajuste fino:       E1 descongelamento gradual + LR por bloco +
                                aquecimento + ReduceLROnPlateau único
                                E2 o mesmo com cosseno
    Etapa F, pesos iniciais:    F1 DenseNet121 da TorchXRayVision (MIMIC-CXR)

Comandos (uma execução por vez, para não deixar a máquina horas num teste):
    python triagem.py status
    python triagem.py proximo            # roda a próxima execução pendente
    python triagem.py rodar A2
    python triagem.py decidir A          # compara e sugere pela regra
    python triagem.py decidir A --escolher A2
"""

import argparse
import glob
import os
import re
import sys

import pandas as pd

import config as C
from dados import load_json, save_json

SEED_TRIAGEM = 42
SEED_REPETICAO = 7
DECISOES = os.path.join(C.EXPERIMENTS_DIR, "decisoes.json")


def decisions():
    return load_json(DECISOES) if os.path.exists(DECISOES) else {}


def triagem_sinteticas_csv(intensidade=False):
    """CSV de sintéticas da triagem só com geometria (A2) ou também com
    brilho e contraste (D1). Os dois tipos convivem na mesma pasta."""
    padrao = (r"^sinteticas_train_triagem_r[^_]+_t[^_]+_s[^_]+_b[^_]+_c[^_]+_x\d+\.csv$" if intensidade
              else r"^sinteticas_train_triagem_r[^_]+_t[^_]+_s[^_]+_x\d+\.csv$")
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(C.SPLITS_DIR, "sinteticas_train_triagem_*.csv")))
    files = [f for f in files if re.match(padrao, f)]
    if not files:
        return None
    if len(files) > 1:
        print("Aviso: há mais de um CSV de sintéticas desse tipo; usando", files[0])
    return files[0]


def plan():
    """Lista de execuções. Uma execução só fica disponível quando as decisões
    de que depende já foram tomadas."""
    d = decisions()
    sint = triagem_sinteticas_csv()
    base = {"conjunto": "triagem", "seed": SEED_TRIAGEM, "dropout": 0.5, "batch": 32, "sinteticas": None,
            "ajuste": "fases", "scheduler": "plateau", "pesos": "imagenet"}
    runs = {
        "A1": {**base, "nome": "T_A1_sem_sinteticas", "etapa": "A", "requer": []},
        "A2": {**base, "nome": "T_A2_com_sinteticas", "etapa": "A", "requer": [], "sinteticas": sint},
    }
    if "A" in d:
        a_cfg = runs[d["A"]]
        for rid, dp in (("B1", 0.2), ("B2", 0.3)):
            runs[rid] = {**a_cfg, "nome": f"T_{rid}_dropout{dp}", "etapa": "B", "requer": ["A"], "dropout": dp}
    if "A" in d and "B" in d:
        b_cfg = runs[d["B"]] if d["B"] in runs else runs[d["A"]]
        for rid, bs in (("C1", 8), ("C2", 16)):
            runs[rid] = {**b_cfg, "nome": f"T_{rid}_batch{bs}", "etapa": "C", "requer": ["A", "B"], "batch": bs}
    if "C" in d and "R_candidatos" in d:
        for k, rid0 in enumerate(d["R_candidatos"], 1):
            cfg = runs.get(rid0) or {}
            if cfg:
                runs[f"R{k}"] = {**cfg, "nome": f"T_R{k}_{rid0}_seed{SEED_REPETICAO}", "etapa": "R",
                                 "requer": ["C"], "seed": SEED_REPETICAO}
    if "C" in d:
        c_cfg = runs[d["C"]]
        runs["D1"] = {**c_cfg, "nome": "T_D1_brilho_contraste", "etapa": "D", "requer": ["C"],
                      "sinteticas": triagem_sinteticas_csv(intensidade=True)}
    if "D" in d:
        d_cfg = runs[d["D"]]
        for rid, sch in (("E1", "plateau"), ("E2", "cosseno")):
            runs[rid] = {**d_cfg, "nome": f"T_{rid}_gradual_{sch}", "etapa": "E", "requer": ["D"],
                         "ajuste": "gradual", "scheduler": sch}
    if "E" in d:
        e_cfg = runs[d["E"]]
        runs["F1"] = {**e_cfg, "nome": "T_F1_pesos_mimic", "etapa": "F", "requer": ["E"], "pesos": "xrv_mimic_ch"}
    return runs


def stage_members(stage, runs, d):
    """Execuções comparadas em cada etapa (inclui o vencedor reaproveitado)."""
    if stage == "A":
        return ["A1", "A2"]
    if stage == "B":
        return ["B1", "B2", d["A"]]
    if stage == "C":
        return ["C1", "C2", d["B"]]
    if stage == "D":
        return ["D1", d["C"]]
    if stage == "E":
        return ["E1", "E2", d["D"]]
    if stage == "F":
        return ["F1", d["E"]]
    raise SystemExit("Etapas: A, B, C, D, E, F")


def result(run):
    path = os.path.join(C.EXPERIMENTS_DIR, run["nome"], "resumo.json")
    return load_json(path) if os.path.exists(path) else None


def cmd_status():
    runs, d = plan(), decisions()
    rows = []
    for rid, r in runs.items():
        s = result(r)
        sint = "não" if not r["sinteticas"] else ("sim+bc" if "_b" in r["sinteticas"] else "sim")
        ajuste = r["ajuste"] if r["ajuste"] == "fases" else f"gradual-{r['scheduler']}"
        rows.append({"id": rid, "etapa": r["etapa"], "sinteticas": sint,
                     "dropout": r["dropout"], "batch": r["batch"], "ajuste": ajuste, "pesos": r["pesos"],
                     "seed": r["seed"],
                     "auc_val": round(s["auc_val_melhor"], 4) if s else None,
                     "gap": round(s["gap_no_melhor"], 4) if s else None,
                     "melhor_ep": s["melhor_epoca"] if s else None,
                     "min_ep": round(s["min_por_epoca"], 1) if s else None,
                     "feito": "sim" if s else "não"})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nDecisões:", d if d else "nenhuma ainda")
    if not triagem_sinteticas_csv():
        print("\nAs sintéticas da triagem ainda não foram geradas: python gerar_sinteticas.py --split train_triagem")
    if "D1" in runs and not runs["D1"]["sinteticas"]:
        print("\nPara a D1, gere antes: python gerar_sinteticas.py --split train_triagem --brilho 0.1 --contraste 0.1")


def run_one(rid):
    runs = plan()
    if rid not in runs:
        raise SystemExit(f"{rid} não está disponível agora. Veja 'python triagem.py status'.")
    r = runs[rid]
    if rid == "A2" and not r["sinteticas"]:
        raise SystemExit("Gere as sintéticas antes: python gerar_sinteticas.py --split train_triagem")
    if rid == "D1" and not r["sinteticas"]:
        raise SystemExit("Gere as sintéticas antes: "
                         "python gerar_sinteticas.py --split train_triagem --brilho 0.1 --contraste 0.1")
    if r["pesos"] != "imagenet" and not os.path.exists(C.PESOS_XRV[r["pesos"]]):
        raise SystemExit(f"Prepare os pesos antes: python preparar_pesos_xrv.py --pesos {r['pesos']}")
    import treinar
    argv = ["--nome", r["nome"], "--conjunto", r["conjunto"], "--seed", str(r["seed"]),
            "--dropout", str(r["dropout"]), "--batch", str(r["batch"]),
            "--ajuste", r["ajuste"], "--scheduler", r["scheduler"], "--pesos", r["pesos"],
            "--anotacao", f"triagem, etapa {r['etapa']} ({rid})"]
    if r["sinteticas"]:
        argv += ["--sinteticas", r["sinteticas"]]
    argv += EXTRA
    treinar.main(argv)


def cmd_proximo():
    for rid, r in plan().items():
        if result(r) is None:
            print(f"Próxima execução: {rid} ({r['nome']})")
            return run_one(rid)
    print("Nada pendente. Tome a próxima decisão com 'python triagem.py decidir <etapa>'.")


def cmd_decidir(stage, escolher):
    runs, d = plan(), decisions()
    members = stage_members(stage, runs, d)
    rows = []
    for rid in members:
        s = result(runs[rid])
        if s is None:
            raise SystemExit(f"{rid} ainda não foi executado.")
        rows.append({"id": rid, "auc_val": s["auc_val_melhor"], "gap": s["gap_no_melhor"],
                     "gap_final": s["gap_final"], "melhor_ep": s["melhor_epoca"]})
    t = pd.DataFrame(rows).sort_values("auc_val", ascending=False)
    print(t.round(4).to_string(index=False))

    ok = t[t["gap"] <= C.LIMIAR_GAP]
    sugestao = ok.iloc[0]["id"] if len(ok) else t.sort_values("gap").iloc[0]["id"]
    regra = (f"maior AUC de validação entre as com gap <= {C.LIMIAR_GAP}" if len(ok)
             else f"nenhuma com gap <= {C.LIMIAR_GAP}; escolhida a de menor gap")
    print(f"\nSugestão pela regra ({regra}): {sugestao}")
    if len(t) > 1 and abs(t.iloc[0]["auc_val"] - t.iloc[1]["auc_val"]) < 0.002:
        print("Atenção: as duas primeiras diferem em menos de 0,002, perto do ruído entre seeds "
              "(desvio de 0,0011 no pipeline anterior). Considere a etapa R antes de concluir.")

    if escolher:
        if escolher not in members:
            raise SystemExit(f"{escolher} não faz parte da etapa {stage}.")
        d[stage] = escolher
        if stage == "C":
            # A escolhida e a de maior AUC entre as demais.
            outra = next(r for r in t["id"] if r != escolher)
            d["R_candidatos"] = [escolher, outra]
        save_json(d, DECISOES)
        with open(os.path.join(C.EXPERIMENTS_DIR, "diario.md"), "a", encoding="utf-8") as f:
            f.write(f"\n### Decisão da etapa {stage}: {escolher}\n\n"
                    f"Comparação: {', '.join(f'{r.id} AUC {r.auc_val:.4f} gap {r.gap:.4f}' for r in t.itertuples())}. "
                    f"Sugestão da regra: {sugestao}. **Motivo da escolha:** _(escrever)_\n")
        print(f"Decisão gravada em {DECISOES}")


EXTRA = []

if __name__ == "__main__":
    # Argumentos depois de '--' vão direto para treinar.py (ex.: -- --workers 4)
    if "--" in sys.argv:
        i = sys.argv.index("--")
        EXTRA, sys.argv = sys.argv[i + 1:], sys.argv[:i]
    ap = argparse.ArgumentParser()
    ap.add_argument("comando", choices=["status", "proximo", "rodar", "decidir"])
    ap.add_argument("alvo", nargs="?")
    ap.add_argument("--escolher")
    a = ap.parse_args()
    os.makedirs(C.EXPERIMENTS_DIR, exist_ok=True)
    if a.comando == "status":
        cmd_status()
    elif a.comando == "proximo":
        cmd_proximo()
    elif a.comando == "rodar":
        run_one(a.alvo)
    else:
        cmd_decidir(a.alvo, a.escolher)
