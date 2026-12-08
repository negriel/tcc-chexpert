"""
Caminhos e valores padrão do retreino (v2).

Ajuste DATA_ROOT e TRAIN_CSV para a sua máquina. Todo o resto pode ser
sobrescrito pela linha de comando dos scripts.
"""

import os

# Pasta que CONTÉM a pasta CheXpert-v1.0-small (os caminhos do train.csv
# começam com "CheXpert-v1.0-small/...").
DATA_ROOT = os.environ.get("CHEXPERT_ROOT", r"E:\GabrielRibeiro\chexpert_project\data")
TRAIN_CSV = os.environ.get(
    "CHEXPERT_TRAIN_CSV",
    os.path.join(DATA_ROOT, "CheXpert-v1.0-small", "train.csv"),
)

V2_DIR = os.path.dirname(os.path.abspath(__file__))
SPLITS_DIR = os.environ.get("V2_SPLITS_DIR", os.path.join(V2_DIR, "splits"))  # listas de caminhos (sem rótulos)
EXPERIMENTS_DIR = os.environ.get("V2_EXPERIMENTS_DIR", os.path.join(V2_DIR, "experimentos"))  # uma pasta por execução
SYNTHETIC_SUBDIR = "sinteticas_v2"                    # criado dentro de DATA_ROOT

# Seed usada só para dividir pacientes e sortear subconjuntos fixos.
# É diferente das seeds de treino de propósito.
SPLIT_SEED = 2024
FINAL_SEEDS = [85, 42, 123, 777, 999]

DISEASES = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
]
COMPETITION = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

# Padrões de treino. Cada um pode ser trocado por argumento em treinar.py.
DEFAULTS = {
    "epocas_max": 15,          # orientador: testes curtos (15 a 20 épocas)
    "fase2_inicio": 3,         # épocas 0-2: só o classificador
    "fase3_inicio": 8,         # épocas 3-7: + denseblock3/4; 8 em diante: tudo
    "lrs": [1e-4, 3e-5, 1e-5],  # LR inicial de cada fase
    "weight_decay": 1e-4,
    "dropout": 0.5,
    "dropout2": None,          # None = dropout / 2, como na versão anterior
    "batch": 32,
    "paciencia": 4,            # early stopping pelo AUC de validação, só na Fase 3
    "min_delta": 0.0005,
    "scheduler_paciencia": 2,  # ReduceLROnPlateau, recriado a cada fase
    "monitor_n": 5000,         # imagens de treino SEM aumento para medir o AUC de treino
    "workers": 6,
}

# Pesos de radiografia da TorchXRayVision, convertidos por preparar_pesos_xrv.py.
# Só versões que NÃO usaram o CheXpert no treino: as versões "chex" e "all"
# viram imagens dos nossos pacientes de validação e teste.
PESOS_DIR = os.environ.get("V2_PESOS_DIR", os.path.join(V2_DIR, "pesos"))
PESOS_XRV = {
    "xrv_mimic_ch": os.path.join(PESOS_DIR, "xrv_densenet121-res224-mimic_ch_features.pt"),
    "xrv_nih": os.path.join(PESOS_DIR, "xrv_densenet121-res224-nih_features.pt"),
}

# Ajuste fino gradual (treinar.py --ajuste gradual): época em que cada bloco
# começa a treinar, do topo para a base (classificador, bloco4, bloco3,
# bloco2, base).
ETAPAS_GRADUAL = [0, 3, 5, 7, 9]
LR_HEAD = 1e-4
LR_BACKBONE = 1e-5
AQUECIMENTO_EPOCAS = 1.0

# Tamanhos dos conjuntos de treino (em imagens, sorteadas por paciente).
TRIAGEM_TRAIN_IMAGES = 20000
FINAL_TRAIN_IMAGES = 85000

# Critério de leitura do sobreajuste usado na escolha entre configurações:
# diferença entre o AUC de treino (sem aumento) e o de validação no melhor
# checkpoint. É um critério do trabalho, a combinar com o orientador.
LIMIAR_GAP = 0.02
