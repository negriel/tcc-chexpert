"""Gera as três figuras da monografia a partir dos logs em v2/experimentos."""
import csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D

AQUI = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(AQUI, "experimentos")
OUT = os.path.join(AQUI, "figuras")
os.makedirs(OUT, exist_ok=True)
AZUL, LARANJA, CINZA = "#2266CC", "#E0662B", "#555555"

plt.rcParams.update({
    "font.family": "Inter", "font.size": 8, "axes.titlesize": 8.5,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "xtick.color": "#444444",
    "ytick.color": "#444444", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E4E4E4", "grid.linewidth": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42,
})
virg = FuncFormatter(lambda v, _: (f"{v:.3f}".rstrip("0").rstrip(".")).replace(".", ","))


def ler(nome):
    with open(os.path.join(EXP, nome, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def salva(fig, nome):
    fig.savefig(os.path.join(OUT, nome), bbox_inches="tight")
    plt.close(fig)


# ---------- Figura 1: A2 e E2 por 20 épocas na triagem
a2, e2 = ler("T_A2_curvas_20ep"), ler("T_E2_curvas_20ep")
salvo = {"A2": 4, "E2": 12}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for d, cor, nome in [(a2, AZUL, "A2"), (e2, LARANJA, "E2")]:
    ep = d["epoca"]; k = salvo[nome]
    ax[0].plot(ep, d["auc_treino_monitor"], "--", color=cor, lw=1.3)
    ax[0].plot(ep, d["auc_val"], "-", color=cor, lw=1.3)
    ax[0].plot(k, d["auc_val"][k], "o", color=cor, ms=5, mec="white", mew=1)
    ax[1].plot(ep, d["gap"], "-", color=cor, lw=1.3)
    ax[1].plot(k, d["gap"][k], "o", color=cor, ms=5, mec="white", mew=1)
    ax[2].plot(ep, d["loss_val"], "-", color=cor, lw=1.3)
    ax[2].plot(k, d["loss_val"][k], "o", color=cor, ms=5, mec="white", mew=1)
ax[0].set_title("AUC-ROC média"); ax[0].set_ylim(0.6, 1.0)
ax[1].set_title(r"$\it{Gap}$ (treino menos validação)"); ax[1].set_ylim(0, None)
ax[2].set_title("Perda de validação")
for a in ax:
    a.set_xlabel("Época"); a.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    a.yaxis.set_major_formatter(virg)
h = [Line2D([], [], color=AZUL, lw=1.5), Line2D([], [], color=LARANJA, lw=1.5),
     Line2D([], [], color=CINZA, lw=1.2, ls="--"), Line2D([], [], color=CINZA, lw=1.2),
     Line2D([], [], color=CINZA, marker="o", ls="", ms=5)]
fig.legend(h, ["A2: três fases", "E2: gradual com cosseno", "treino (5.000 imagens)",
               "validação", "época salva"], loc="lower center", ncol=5,
           bbox_to_anchor=(0.5, -0.1), handlelength=2.2, columnspacing=1.4)
fig.tight_layout()
salva(fig, "curvas_triagem_20ep.pdf")

# ---------- Figura 2: treino final, média e faixa das cinco sementes
seeds = [85, 42, 123, 777, 999]
L = [ler(f"F_seed{s}") for s in seeds]
n = min(len(d["epoca"]) for d in L)
ep = L[0]["epoca"][:n]
def faixa(chave):
    cols = list(zip(*[d[chave][:n] for d in L]))
    return [sum(c) / len(c) for c in cols], [min(c) for c in cols], [max(c) for c in cols]
acc_comum = json.load(open(os.path.join(EXP, "T_A2_curvas_20ep", "resumo.json")))["acc_val_classe_mais_comum"]
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8))
paineis = [
    (ax[0, 0], "AUC-ROC média", [("auc_treino_monitor", LARANJA, "--"), ("auc_val", AZUL, "-")], (0, 1)),
    (ax[0, 1], r"$\it{Gap}$ (treino menos validação)", [("gap", AZUL, "-")], None),
    (ax[1, 0], "Perda (entropia cruzada binária)", [("loss_treino_monitor", LARANJA, "--"), ("loss_val", AZUL, "-")], (0, None)),
    (ax[1, 1], "Acurácia média por achado", [("acc_treino_monitor", LARANJA, "--"), ("acc_val", AZUL, "-")], (0, 1)),
]
for a, titulo, series, lim in paineis:
    for chave, cor, ls in series:
        m, lo, hi = faixa(chave)
        a.fill_between(ep, lo, hi, color=cor, alpha=0.18, lw=0)
        a.plot(ep, m, ls, color=cor, lw=1.3)
    a.axvline(10, color=CINZA, lw=0.8, ls=(0, (3, 2)))
    a.set_title(titulo); a.set_xlabel("Época")
    a.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    a.yaxis.set_major_formatter(virg)
    if lim: a.set_ylim(*lim)
ax[0, 0].axhline(0.5, color=CINZA, lw=0.8, ls=":")
ax[0, 0].text(ep[-1], 0.52, "acaso", ha="right", va="bottom", color=CINZA, fontsize=7)
g = faixa("gap")[0]
ax[0, 1].annotate("0,043", (10, g[10]), xytext=(6, -10), textcoords="offset points", color=CINZA, fontsize=7)
ax[1, 1].axhline(acc_comum, color=CINZA, lw=0.8, ls=":")
ax[1, 1].text(ep[-1], acc_comum - 0.03, f"classe mais comum ({acc_comum:.3f})".replace(".", ","),
              ha="right", va="top", color=CINZA, fontsize=7)
h = [Line2D([], [], color=LARANJA, lw=1.3, ls="--"), Line2D([], [], color=AZUL, lw=1.3),
     Line2D([], [], color=CINZA, lw=0.8, ls=(0, (3, 2)))]
fig.legend(h, ["treino (5.000 imagens originais)", "validação", "época salva (10)"],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(h_pad=1.6)
salva(fig, "curvas_treino_final.pdf")

# ---------- Figura 3: AUC-ROC por achado
with open(os.path.join(EXP, "avaliacao_final", "resultados_por_patologia.csv")) as f:
    rows = [(r["patologia"], float(r["auc_combinacao"])) for r in csv.DictReader(f)]
rows.sort(key=lambda r: r[1])
media = json.load(open(os.path.join(EXP, "avaliacao_final", "resumo.json")))["auc14_combinacao"]
fig, a = plt.subplots(figsize=(7.2, 3.9))
y = range(len(rows))
a.barh(y, [r[1] - 0.4 for r in rows], left=0.4, height=0.68, color=AZUL)
for i, (nome, v) in enumerate(rows):
    a.text(v - 0.004, i, f"{v:.3f}".replace(".", ","), ha="right", va="center", color="white", fontsize=7)
a.set_yticks(list(y)); a.set_yticklabels([r[0] for r in rows], fontstyle="italic")
a.set_xlim(0.4, 0.92); a.xaxis.set_major_formatter(virg)
a.grid(axis="x", color="#E4E4E4", lw=0.6); a.grid(axis="y", visible=False)
a.axvline(media, color=CINZA, lw=0.9, ls=(0, (3, 2)), zorder=0)
a.text(media, len(rows) - 0.3, f"  AUC-14 = {media:.3f}".replace(".", ","), color=CINZA, fontsize=7, va="bottom")
a.axvline(0.5, color=CINZA, lw=0.8, ls=":", zorder=0)
a.text(0.5, len(rows) - 0.3, "  acaso", color=CINZA, fontsize=7, va="bottom")
a.set_ylim(-0.6, len(rows) + 0.2)
a.set_xlabel("AUC-ROC no teste (combinação das cinco sementes)")
a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
fig.tight_layout()
salva(fig, "auc_por_patologia.pdf")
print("ok")
