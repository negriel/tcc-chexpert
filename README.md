# Código e diário de experimentos do TCC

Classificação de 14 achados em radiografias torácicas do CheXpert com DenseNet-121,
com análise de equidade por sexo e idade e quantização para inteiros de 8 bits.
Trabalho de conclusão de curso de Gabriel Teodoro Ribeiro (Bacharelado em Ciência
da Computação, Universidade Federal de Uberlândia), orientado pelo Prof. Dr.
Marcelo Zanchetta do Nascimento.

As imagens e os rótulos do CheXpert **não** estão neste repositório. A base é
distribuída pela Stanford sob termos próprios e precisa ser obtida
pela página oficial (https://stanfordmlgroup.github.io/competitions/chexpert/).
Aqui ficam o código, os registros de cada execução (`experimentos/`, com
`diario.md` e `registro.csv`) e contagens agregadas (`splits/`).

## Histórico do pipeline

Pipeline novo, pensado para controlar o sobreajuste e registrar cada decisão.
Segue os pontos da reunião com o orientador:

| Ponto da reunião | Onde está no código |
| --- | --- |
| 1. Conjunto de dados mais controlado | `preparar_dados.py`: só frontais, divisão por paciente, splits fixos para todas as seeds |
| 2. Imagens sintéticas com poucas transformações geométricas | `gerar_sinteticas.py`: rotação ±10°, translação ±5%, escala ±5%, parâmetros registrados por imagem |
| 3. Testes controlados de dropout | `triagem.py`, etapa B (0,2 / 0,3 / 0,5) |
| 4. Batch menor (8, 16, 32) | `triagem.py`, etapa C |
| 5. Anotações "fiz isso e aconteceu isso" | `experimentos/diario.md` e `experimentos/registro.csv`, preenchidos a cada execução |
| 6. Testes curtos (15 a 20 épocas) | máximo de 15 épocas, fases nas épocas 0-2, 3-7 e 8 em diante |
| 7. Quantizar a melhor época | `quantizar.py` usa o `best_model.pt` (melhor AUC de validação) das cinco seeds |

Correções do pipeline anterior que entram junto: scheduler recriado a cada
fase, checkpoint e early stopping pela mesma métrica, AUC de treino medido sem
aumento de dados, BatchNorm congelada parada, calibração da quantização com a
validação e o teste usado só no fim.

## Ordem de execução

Rode tudo da raiz do repositório, com o ambiente `chexpert` ativo. Ajuste `DATA_ROOT`
em `config.py` se o caminho do CheXpert não for `E:\GabrielRibeiro\chexpert_project\data`.

```bash
# 1. Dados (uma vez) e conferência de que o treino roda (minutos)
python preparar_dados.py
python treinar.py --nome TESTE_fumaca --teste-fumaca --workers 0
python gerar_sinteticas.py --split train_triagem

# 2. Triagem: uma execução por vez
python triagem.py status
python triagem.py proximo          # A1, depois A2
python triagem.py decidir A        # mostra a comparação e a sugestão
python triagem.py decidir A --escolher A2
python triagem.py proximo          # B1, B2 ...
python triagem.py decidir B --escolher ...
python triagem.py proximo          # C1, C2 ...
python triagem.py decidir C --escolher ...
python triagem.py proximo          # R1, R2 (repetição com outra seed)

# 3. Treino final nas cinco seeds (uma por vez)
python gerar_sinteticas.py --split train_final   # só se a etapa A escolheu sintéticas
python final.py status
python final.py proximo

# 4. Avaliação no teste, uma vez, no fim
python avaliar_final.py --confirmo-avaliacao-final
python quantizar.py --confirmo-avaliacao-final
python equidade.py
```

Depois do teste de fumaça, apague a pasta `experimentos/TESTE_fumaca`.

Argumentos depois de `--` em `triagem.py` e `final.py` vão direto para
`treinar.py`, por exemplo `python triagem.py proximo -- --workers 4`.

## O que cada execução grava

Em `experimentos/<nome>/`: `config.json` (tudo o que foi usado), `log.csv`
(uma linha por época), `resumo.json`, `curvas.png` e `best_model.pt`. Cada
execução também acrescenta uma linha em `experimentos/registro.csv` e uma
entrada em `experimentos/diario.md`, com os campos "O que eu esperava" e
"Leitura e próximo passo" para você completar.

## Regra de escolha na triagem

Em cada etapa, `triagem.py decidir` sugere a configuração de maior AUC de
validação entre as que têm diferença treino − validação de até 0,02 no melhor
checkpoint (`LIMIAR_GAP` em `config.py`). Esse limiar é um critério do
trabalho. A decisão final é sua e fica registrada no diário com o motivo.

## Segunda rodada (sugestões do orientador após as curvas de 20 épocas)

As curvas de 20 épocas da A2 mostraram que a diferença treino − validação
cresce quando o denseblock3 e o denseblock4 são liberados juntos. A segunda
rodada segue a mesma lógica da triagem, um fator por vez, partindo da
configuração escolhida na etapa anterior:

| Etapa | Execução | O que muda |
| --- | --- | --- |
| D | D1 | sintéticas com brilho e contraste (±10%), mesma geometria da A2 |
| E | E1 | descongelamento gradual (classificador, bloco4, bloco3, bloco2, base nas épocas 0, 3, 5, 7, 9), LR 1e-4 no classificador e 1e-5 no backbone, aquecimento de 1 época por bloco, um ReduceLROnPlateau para o treino inteiro |
| E | E2 | o mesmo com cosseno |
| F | F1 | pesos da DenseNet121 da TorchXRayVision treinada no MIMIC-CXR |

```bash
python gerar_sinteticas.py --split train_triagem --brilho 0.1 --contraste 0.1
python -u triagem.py proximo            # D1
python triagem.py decidir D --escolher <D1 ou A2>
python -u triagem.py proximo            # E1, depois E2
python triagem.py decidir E --escolher <E1, E2 ou o vencedor de D>
pip install torchxrayvision             # uma vez
python preparar_pesos_xrv.py --pesos xrv_mimic_ch
python -u triagem.py proximo            # F1
python triagem.py decidir F --escolher <F1 ou o vencedor de E>
```

Os pesos "chex" e "all" da TorchXRayVision não são oferecidos: foram treinados
com o CheXpert, inclusive com os pacientes da nossa validação e do nosso teste.
`final.py` usa a configuração da última etapa decidida (F, senão E, D ou C).

## Retomar um treino interrompido

Ao fim de cada época, `treinar.py` grava `estado.pt` na pasta da execução
(modelo, otimizador, scheduler, contadores do early stopping e estados dos
geradores aleatórios). Se o treino cair, por exemplo porque o disco ficou
indisponível, ele continua da última época concluída:

```bash
python -u final.py rodar 85 -- --retomar
```

Sem `--retomar`, uma execução com `estado.pt` se recusa a recomeçar do zero
(use `--sobrescrever` para isso). O arquivo é apagado quando o treino termina.
A ordem das imagens nas épocas depois da retomada pode diferir de um treino
sem interrupção, porque o DataLoader é recriado.
