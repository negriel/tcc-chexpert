# Diário do retreino

## Preparação dos dados e testes iniciais (03/11/2026)

**Fiz isso:** rodei `preparar_dados.py`. Só radiografias frontais (191.027 imagens de 64.534 pacientes, das 223.414 do train.csv), divisão por paciente 80/10/10 com a seed 2024. Ficaram: treino 152.691 imagens (51.628 pacientes), validação 19.421 (6.453), teste 18.915 (6.453), treino final 85.008 (28.603) e treino da triagem 20.029 (6.903). Nenhum paciente aparece em mais de um conjunto.

**Aconteceu isso:** o diagnóstico da divisão antiga, feita por imagem, mostrou que das 20.000 imagens do teste antigo 17.701 (88,5%) eram de pacientes com outras imagens no pool de treino, e 14.596 (73,0%) eram de pacientes presentes no treino da seed 85. A maior parte do teste antigo vinha de pacientes que o modelo já tinha visto, o que justifica a divisão por paciente.

**Fiz isso:** gerei 20.029 imagens sintéticas a partir do treino da triagem, uma cópia por imagem, com rotação de até 10 graus, translação de até 5% e escala de 95% a 105%. Os parâmetros de cada imagem estão em `splits/sinteticas_train_triagem_r10_t0.05_s0.05_x1.csv`.

**Fiz isso:** teste de fumaça com 3 épocas curtíssimas. O código rodou de ponta a ponta na GPU, e os parâmetros treináveis bateram com a conta: 533.006, 5.528.846 e 7.486.862 nas Fases 1, 2 e 3.

**Observação:** com a saída passando pelo `tee`, a tela só atualizava no fim do treino, por causa do buffer do Python. A partir da A2 passei a rodar com `python -u`.

## T_A1_sem_sinteticas (2026-11-03T16:00:40)

**Fiz isso:** conjunto `triagem` (20,029 imagens de treino, sendo 0 sintéticas), seed 42, dropout 0.5/0.25, batch 32, LR por fase [0.0001, 3e-05, 1e-05], até 15 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** linha de base da triagem, sem sintéticas, com dropout 0,5 e batch 32, para medir o sobreajuste com o conjunto novo (só frontais, divisão por paciente). Esperava AUC de validação abaixo do pipeline antigo, por ter só 20 mil imagens de treino e pacientes inéditos na validação.

**Aconteceu isso:** melhor AUC de validação 0.7226 (AUC-5 0.7448) na época 5, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.0724 no melhor checkpoint e 0.1426 na última época. A loss de validação subiu 0.0059 desde o seu mínimo. Tempo: 11.0 min por época, 133 min no total.

**Leitura e próximo passo:** o modelo decora o treino já na Fase 2: na época 7 o AUC de treino (sem aumento) chega a 0,856, contra 0,720 na validação. A melhor validação foi na época 5 (0,7226), com diferença treino - validação de 0,072, muito acima do limiar de 0,02. A Fase 3 não melhorou a validação e o early stopping parou na época 11. Tempo: cerca de 8, 10 e 15 min por época nas Fases 1, 2 e 3. Próximo passo: A2, para ver se as sintéticas reduzem a diferença.

Arquivos: `T_A1_sem_sinteticas/`

## T_A2_com_sinteticas (2026-11-03T19:39:18)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 32, LR por fase [0.0001, 3e-05, 1e-05], até 15 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** mesma configuração da A1, acrescentando uma cópia sintética de cada imagem de treino. Esperava diferença treino - validação menor que a da A1.

**Aconteceu isso:** melhor AUC de validação 0.7317 (AUC-5 0.7564) na época 4, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.0629 no melhor checkpoint e 0.2004 na última época. A loss de validação subiu 0.0311 desde o seu mínimo. Tempo: 17.3 min por época, 208 min no total.

**Leitura e próximo passo:** melhor validação na época 4 (0,7317), acima da A1 (0,7226), com diferença treino - validação de 0,063 no melhor checkpoint, contra 0,072 na A1. Depois disso o sobreajuste vem mais rápido: na época 7 o treino chega a 0,897 e a loss de validação sobe de 0,381 para 0,412 até o fim. As sintéticas são cópias muito parecidas das originais, então o modelo vê o mesmo conteúdo duas vezes por época. A Fase 3 de novo não melhorou a validação. Tempo: cerca de 11, 15 e 25 min por época. Próximo passo: etapa B (dropout 0,2 e 0,3) com sintéticas.

Arquivos: `T_A2_com_sinteticas/`

### Decisão da etapa A: A2

Comparação: A2 AUC 0.7317 gap 0.0629, A1 AUC 0.7226 gap 0.0724. Sugestão da regra: A2. **Motivo da escolha:** pela regra, nenhuma ficou abaixo de 0,02, então vale a de menor diferença treino - validação, que é a A2 (0,063 contra 0,072). A A2 também teve o maior AUC de validação (+0,009), diferença maior que o ruído entre seeds visto antes (desvio de 0,0011). Custo: as sintéticas dobram o tempo de treino, o que pesa no treino final.

## T_B1_dropout0.2 (2026-11-03T23:48:39)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.2/0.1, batch 32, LR por fase [0.0001, 3e-05, 1e-05], até 15 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** mesma configuração da A2 (com sintéticas, batch 32), trocando só o dropout do classificador de 0,5 para 0,2. Esperava aprendizado mais rápido do classificador e, provavelmente, mais sobreajuste.

**Aconteceu isso:** melhor AUC de validação 0.7333 (AUC-5 0.7533) na época 4, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.1058 no melhor checkpoint e 0.2402 na última época. A loss de validação subiu 0.0539 desde o seu mínimo. Tempo: 17.3 min por época, 207 min no total.

**Leitura e próximo passo:** melhor validação na época 4 (0,7333), praticamente igual à A2 (0,7317; diferença de 0,0016, perto do ruído entre seeds), mas com diferença treino - validação bem maior no melhor checkpoint: 0,106 contra 0,063 na A2. O sobreajuste vem mais cedo e mais forte: na época 7 o treino chega a 0,945, contra 0,897 na A2. Na Fase 1 a validação subiu mais rápido (0,694 contra 0,678 na época 2), o que combina com menos regularização no classificador. A Fase 3 de novo não melhorou a validação. Tempo: 207 min. Próximo passo: B2 (dropout 0,3).

Arquivos: `T_B1_dropout0.2/`

## T_B2_dropout0.3 (2026-11-04T13:00:55)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.3/0.15, batch 32, LR por fase [0.0001, 3e-05, 1e-05], até 15 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** mesma configuração da A2 (com sintéticas, batch 32), com dropout 0,3 no classificador, entre o 0,2 da B1 e o 0,5 da A2.

**Aconteceu isso:** melhor AUC de validação 0.7339 (AUC-5 0.7555) na época 4, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.0894 no melhor checkpoint e 0.2268 na última época. A loss de validação subiu 0.0460 desde o seu mínimo. Tempo: 18.8 min por época, 225 min no total.

**Leitura e próximo passo:** melhor validação na época 4 (0,7339), empatada com a B1 (0,7333) e a A2 (0,7317): as três ficam dentro de 0,0022, perto do ruído entre seeds. A diferença treino - validação no melhor checkpoint foi 0,089, entre a B1 (0,106) e a A2 (0,063). O efeito do dropout aparece no sobreajuste, não no AUC: quanto maior o dropout, menor a diferença (0,2: 0,106; 0,3: 0,089; 0,5: 0,063). A Fase 3 de novo não melhorou a validação. Tempo: 225 min (a época 8 levou 41 min, fora do padrão de 25). Próximo passo: decidir a etapa B e seguir para a C (batch 8 e 16).

Arquivos: `T_B2_dropout0.3/`

### Decisão da etapa B: A2

Comparação: B2 AUC 0.7339 gap 0.0894, B1 AUC 0.7333 gap 0.1058, A2 AUC 0.7317 gap 0.0629. Sugestão da regra: A2. **Motivo da escolha:** nenhuma ficou abaixo de 0,02, então vale a de menor diferença treino - validação, que é a A2, com dropout 0,5 (0,063, contra 0,089 da B2 e 0,106 da B1). O AUC de validação das três ficou dentro de 0,0022, então o critério que separa as configurações é o sobreajuste. A tendência foi monótona: mais dropout, menos sobreajuste, sem perda de AUC.

## T_C1_batch8 (2026-11-04T18:44:37)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 8, LR por fase [0.0001, 3e-05, 1e-05], até 15 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** mesma configuração da A2 (com sintéticas, dropout 0,5), trocando só o batch de 32 para 8. LR mantido igual para que só o batch mude. Esperava treino mais lento e, talvez, menos sobreajuste pelo ruído maior no gradiente.

**Aconteceu isso:** melhor AUC de validação 0.7379 (AUC-5 0.7618) na época 4, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.0758 no melhor checkpoint e 0.2366 na última época. A loss de validação subiu 0.0575 desde o seu mínimo. Tempo: 20.3 min por época, 244 min no total.

**Leitura e próximo passo:** melhor validação na época 4 (0,7379), acima da A2 (0,7317, +0,0062), mas com diferença treino - validação maior no melhor checkpoint: 0,076 contra 0,063. O batch menor não reduziu o sobreajuste. A Fase 3 de novo não melhorou a validação. Tempo: 244 min, cerca de 13, 18 e 28 min por época nas Fases 1, 2 e 3, só um pouco mais lento que com batch 32. Reprodutibilidade: a primeira tentativa foi interrompida na época 4 (Ctrl+C sem querer) e a segunda repetiu exatamente os mesmos valores nas épocas 0 a 4 (por exemplo, AUC de validação 0,7379 na época 4), o que confirma que, com a mesma seed, o treino é determinístico. Próximo passo: C2 (batch 16).

Arquivos: `T_C1_batch8/`

## T_C2_batch16 (2026-11-04T23:06:57)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 16, LR por fase [0.0001, 3e-05, 1e-05], até 15 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** mesma configuração da A2 (com sintéticas, dropout 0,5), com batch 16, entre o 8 da C1 e o 32 da A2. LR mantido igual.

**Aconteceu isso:** melhor AUC de validação 0.7347 (AUC-5 0.7599) na época 4, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.0766 no melhor checkpoint e 0.2256 na última época. A loss de validação subiu 0.0472 desde o seu mínimo. Tempo: 18.2 min por época, 219 min no total.

**Leitura e próximo passo:** melhor validação na época 4 (0,7347), entre a C1 (0,7379) e a A2 (0,7317). Diferença treino - validação no melhor checkpoint de 0,077, praticamente igual à da C1 (0,076) e maior que a da A2 (0,063). O batch menor deu um pouco mais de AUC, mas não reduziu o sobreajuste. A Fase 3 de novo não melhorou a validação. Tempo: cerca de 11, 16 e 26 min por época. Próximo passo: decidir a etapa C e rodar a etapa R.

Arquivos: `T_C2_batch16/`

### Decisão da etapa C: A2

Comparação: C1 AUC 0.7379 gap 0.0758, C2 AUC 0.7347 gap 0.0766, A2 AUC 0.7317 gap 0.0629. Sugestão da regra: A2. **Motivo da escolha:** nenhuma ficou abaixo de 0,02, então vale a de menor diferença treino - validação, que é a A2, com batch 32 (0,063, contra 0,076 da C1 e 0,077 da C2). Os batches menores deram AUC um pouco maior (+0,006 com batch 8 e +0,003 com batch 16), mas não reduziram o sobreajuste, que é o objetivo desta triagem. Como a A2 tem o menor gap e a C1 o maior AUC, a etapa R repete as duas com a seed 7, para ver se essas diferenças se sustentam com outra seed.

## T_R1_A2_seed7 (2026-11-05T12:45:57)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 7, dropout 0.5/0.25, batch 32, LR por fase [0.0001, 3e-05, 1e-05], até 15 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** repetição da A2 (com sintéticas, dropout 0,5, batch 32) com a seed 7 no lugar da 42, para medir quanto o resultado varia só pela seed.

**Aconteceu isso:** melhor AUC de validação 0.7314 (AUC-5 0.7543) na época 5, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.1038 no melhor checkpoint e 0.1977 na última época. A loss de validação subiu 0.0318 desde o seu mínimo. Tempo: 18.9 min por época, 226 min no total.

**Leitura e próximo passo:** o AUC se repetiu quase exatamente: 0,7314 na melhor época, contra 0,7317 na A2 (diferença de 0,0003). A melhor época foi a 5, e não a 4 como na A2, mas por apenas 0,0003 sobre a época 4 (0,7311). Essa troca de época faz a diferença treino - validação no checkpoint saltar de 0,063 (época 4) para 0,104 (época 5). Na época 4, a R1 tem AUC de 0,7311 e gap de 0,063, praticamente iguais aos da A2 na mesma época (0,7317 e 0,063). Conclusão: a configuração A2 é reprodutível entre seeds, e o gap medido no melhor checkpoint é sensível a empates de AUC entre épocas vizinhas. Próximo passo: R2 (C1 com seed 7).

Arquivos: `T_R1_A2_seed7/`

## T_R2_C1_seed7 (2026-11-05T21:03:14)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 7, dropout 0.5/0.25, batch 8, LR por fase [0.0001, 3e-05, 1e-05], até 15 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** repetição da C1 (com sintéticas, dropout 0,5, batch 8) com a seed 7, para ver se o AUC maior e o gap maior da C1 se repetem com outra seed.

**Aconteceu isso:** melhor AUC de validação 0.7344 (AUC-5 0.7604) na época 4, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.0777 no melhor checkpoint e 0.2392 na última época. A loss de validação subiu 0.0587 desde o seu mínimo. Tempo: 28.1 min por época, 337 min no total.

**Leitura e próximo passo:** melhor validação na época 4 (0,7344), contra 0,7379 da C1 com seed 42; gap no checkpoint de 0,078, contra 0,076. O padrão da C1 se repetiu: AUC um pouco maior que o da A2 e sobreajuste maior. Tempo: 337 min, com épocas bem mais lentas que o normal nas Fases 1 e 2 (27 a 40 min), provavelmente por outro uso da VM.

Arquivos: `T_R2_C1_seed7/`

## Conclusão da triagem

| Configuração | Seed | AUC val (época 4) | Gap na época 4 | Gap na época 5 |
| --- | --- | --- | --- | --- |
| A2 (batch 32) | 42 | 0,7317 | 0,063 | 0,104 |
| A2 (batch 32) | 7 | 0,7311 | 0,063 | 0,104 |
| C1 (batch 8) | 42 | 0,7379 | 0,076 | 0,120 |
| C1 (batch 8) | 7 | 0,7344 | 0,078 | 0,120 |

**Configuração escolhida para o treino final:** A2, com sintéticas, dropout 0,5 e batch 32.

**Motivo:** nas duas seeds, a A2 tem diferença treino - validação menor que a C1 em todas as épocas da Fase 2, não só no checkpoint. A comparação época a época não depende da regra de escolha do checkpoint, que só foi ajustada depois da R1. A C1 tem AUC de validação um pouco maior nas duas seeds (cerca de +0,005 na média), mas o critério da triagem é o sobreajuste. A A2 também é mais rápida (cerca de 210 a 230 min, contra 245 a 340 min). A variação entre seeds da A2 foi de 0,0003 no AUC, e a da C1, de 0,0035.

**Achados gerais da triagem:** as sintéticas reduziram o sobreajuste e aumentaram o AUC; mais dropout reduziu o sobreajuste sem mudar o AUC; batch menor aumentou um pouco o AUC e o sobreajuste. Em todas as oito execuções a melhor época foi a 4 ou a 5, na Fase 2, e a Fase 3 nunca melhorou a validação. Nenhuma configuração ficou abaixo do limiar de 0,02 com 20 mil imagens de treino.

## T_A2_curvas_20ep (2026-11-09T20:31:16)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 32, LR por fase [0.0001, 3e-05, 1e-05], até 20 épocas (fases a partir das épocas 3 e 8).

**O que eu esperava:** Pedido do orientador: config A2 por 20 epocas sem early stopping, para ver as curvas de loss, AUC e acuracia

**Aconteceu isso:** melhor AUC de validação 0.7317 (AUC-5 0.7564) na época 4, de 20 executadas (limite de épocas). Diferença treino - validação: 0.0629 no melhor checkpoint e 0.2467 na última época. A loss de validação subiu 0.0587 desde o seu mínimo. Tempo: 20.3 min por época, 407 min no total.

**Leitura e próximo passo:** as épocas 0 a 11 repetiram a A2 em todas as casas decimais, então o treino é reproduzível. A validação atinge o máximo na época 4 (AUC 0,7317, acurácia 0,836) e depois só piora: na época 19 o AUC de validação é 0,697 e a loss de validação, que teve mínimo na época 5 (0,381), chega a 0,44. No treino, o AUC vai a 0,943 e a acurácia a 0,935. O gap sai de 0,019 na época 2 para 0,063 na 4, 0,180 na 7 e 0,247 na 19. O sobreajuste começa na Fase 2, quando o denseblock3 e o denseblock4 são liberados (cerca de 5,5 milhões de parâmetros para 6.903 pacientes), e a Fase 3 não recupera a validação. A acurácia de validação ficou entre 0,817 e 0,836, pouco acima dos 0,795 de quem sempre chuta a classe mais comum de cada patologia, o que mostra por que o AUC é a métrica de acompanhamento. Na entrada da Fase 3 (época 8) o desempenho no treino caiu (AUC de 0,897 para 0,848); uma hipótese, não testada, é a mudança nas estatísticas de BatchNorm das camadas liberadas junto com o otimizador recriado. Conclusão: usar o checkpoint da melhor época é necessário, e os próximos testes devem mexer na Fase 2 (liberar só o denseblock4, LR menor, weight decay maior) ou usar mais dados.

Arquivos: `T_A2_curvas_20ep/`

## T_D1_brilho_contraste (2026-11-10T20:22:11)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste em fases, LR por fase [0.0001, 3e-05, 1e-05] (fases a partir das épocas 3 e 8), até 15 épocas.

**O que eu esperava:** triagem, etapa D (D1)

**Aconteceu isso:** melhor AUC de validação 0.7312 (AUC-5 0.7552) na época 4, de 12 executadas (early stopping (4 épocas sem melhora na Fase 3)). Diferença treino - validação: 0.0629 no melhor checkpoint e 0.1985 na última época. A loss de validação subiu 0.0307 desde o seu mínimo. Tempo: 17.3 min por época, 208 min no total.

**Leitura e próximo passo:** _(escrever)_

Arquivos: `T_D1_brilho_contraste/`

### Decisão da etapa D: A2

Comparação: A2 AUC 0.7317 gap 0.0629, D1 AUC 0.7312 gap 0.0629. Sugestão da regra: D1. **Motivo da escolha:** D1 e A2 empataram (AUC com diferença abaixo do ruído e gap igual). Fica a A2, que é a mais simples. O sobreajuste não depende da intensidade das imagens.

## T_E1_gradual_plateau (2026-11-11T13:48:19)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler plateau, até 15 épocas.

**O que eu esperava:** triagem, etapa E (E1)

**Aconteceu isso:** melhor AUC de validação 0.7401 (AUC-5 0.7582) na época 10, de 15 executadas (early stopping (4 épocas sem melhora depois de liberar tudo)). Diferença treino - validação: 0.0736 no melhor checkpoint e 0.1534 na última época. A loss de validação subiu 0.0224 desde o seu mínimo. Tempo: 18.3 min por época, 275 min no total.

**Leitura e próximo passo:** _(escrever)_

Arquivos: `T_E1_gradual_plateau/`

## T_E2_gradual_cosseno (2026-11-11T20:03:52)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler cosseno, até 15 épocas.

**O que eu esperava:** triagem, etapa E (E2)

**Aconteceu isso:** melhor AUC de validação 0.7322 (AUC-5 0.7506) na época 12, de 15 executadas (limite de épocas). Diferença treino - validação: 0.0403 no melhor checkpoint e 0.0412 na última época. A loss de validação subiu 0.0003 desde o seu mínimo. Tempo: 18.3 min por época, 275 min no total.

**Leitura e próximo passo:** _(escrever)_

Arquivos: `T_E2_gradual_cosseno/`

### Decisão da etapa E: E2

Comparação: E1 AUC 0.7401 gap 0.0736, E2 AUC 0.7322 gap 0.0403, A2 AUC 0.7317 gap 0.0629. Sugestão da regra: E2. **Motivo da escolha:** a E2 tem o menor gap (0,040) e a curva de validação estável até o fim, que é o ponto que o orientador pediu para corrigir. A E1 tem AUC maior (0,7401), mas no mesmo nível de gap as duas se equivalem e a E1 volta a sobreajustar depois da época 10. A regra também sugere a E2.

## T_F1_pesos_mimic (2026-11-12T14:10:25)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 32, pesos iniciais xrv_mimic_ch, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler cosseno, até 15 épocas.

**O que eu esperava:** triagem, etapa F (F1)

**Aconteceu isso:** melhor AUC de validação 0.6912 (AUC-5 0.7226) na época 13, de 15 executadas (limite de épocas). Diferença treino - validação: 0.0228 no melhor checkpoint e 0.0233 na última época. A loss de validação subiu 0.0006 desde o seu mínimo. Tempo: 18.4 min por época, 275 min no total.

**Leitura e próximo passo:** _(escrever)_

Arquivos: `T_F1_pesos_mimic/`

### Decisão da etapa F: E2

Comparação: E2 AUC 0.7322 gap 0.0403, F1 AUC 0.6912 gap 0.0228. Sugestão da regra: F1. **Motivo da escolha:** a regra sugere a F1 por ter o menor gap, mas esse gap baixo vem de a rede não aprender. A F1 ficou abaixo da E2 em todas as patologias, e o modelo original da TorchXRayVision já tem AUC médio de 0,61 na nossa validação. Fica a E2, com pesos da ImageNet.

## T_E2_curvas_20ep (2026-11-13T18:56:25)

**Fiz isso:** conjunto `triagem` (40,058 imagens de treino, sendo 20,029 sintéticas), seed 42, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler cosseno, até 20 épocas.

**O que eu esperava:** Configuracao E2 por 20 epocas sem early stopping, para mostrar as curvas ao orientador

**Aconteceu isso:** melhor AUC de validação 0.7381 (AUC-5 0.7552) na época 12, de 20 executadas (limite de épocas). Diferença treino - validação: 0.0669 no melhor checkpoint e 0.0884 na última época. A loss de validação subiu 0.0019 desde o seu mínimo. Tempo: 20.2 min por época, 403 min no total.

**Leitura e próximo passo:** _(escrever)_

Arquivos: `T_E2_curvas_20ep/`

## F_seed85 (2026-11-18T05:30:18)

**Fiz isso:** conjunto `final` (170,016 imagens de treino, sendo 85,008 sintéticas), seed 85, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler cosseno, até 20 épocas.

**O que eu esperava:** treino final, configuração E2 da triagem, com 85 mil imagens de treino e 20 épocas no máximo. Que mais dados aumentassem o AUC de validação e reduzissem o gap em relação à triagem com 20 mil imagens.

**Aconteceu isso:** melhor AUC de validação 0.7658 (AUC-5 0.7795) na época 10, de 15 executadas (early stopping (4 épocas sem melhora depois de liberar tudo)). Diferença treino - validação: 0.0431 no melhor checkpoint e 0.0735 na última época. A loss de validação subiu 0.0065 desde o seu mínimo. Tempo: 62.4 min por época, 936 min no total.

**Leitura e próximo passo:** melhor época 10, AUC de validação 0,7658 e gap 0,0431. Na triagem com 20 mil imagens a mesma configuração tinha chegado a 0,7381 com gap de 0,0669: com quatro vezes mais dados a validação subiu quase 3 pontos e o gap da época salva caiu cerca de um terço. Depois da época 10 a validação cede pouco (0,7614 na época 14, loss de 0,358 para 0,364) e o early stopping parou na época 14. Levou 15,6 h. Próximo passo: as outras quatro seeds.

Arquivos: `F_seed85/`

## F_seed42 (2026-11-19T01:46:06)

**Fiz isso:** conjunto `final` (170,016 imagens de treino, sendo 85,008 sintéticas), seed 42, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler cosseno, até 20 épocas.

**O que eu esperava:** treino final, configuração E2 da triagem, com 85 mil imagens de treino e 20 épocas no máximo. Que o resultado ficasse próximo ao da seed 85, mostrando que ele vem da configuração e não da seed.

**Aconteceu isso:** melhor AUC de validação 0.7656 (AUC-5 0.7797) na época 10, de 15 executadas (early stopping (4 épocas sem melhora depois de liberar tudo)). Diferença treino - validação: 0.0427 no melhor checkpoint e 0.0753 na última época. A loss de validação subiu 0.0071 desde o seu mínimo. Tempo: 62.9 min por época, 943 min no total.

**Leitura e próximo passo:** melhor época 10, AUC de validação 0,7656 e gap 0,0427, praticamente igual à seed 85 em todas as épocas. Early stopping na época 14, 15,7 h.

Arquivos: `F_seed42/`

## F_seed123 (2026-11-19T17:29:17)

**Fiz isso:** conjunto `final` (170,016 imagens de treino, sendo 85,008 sintéticas), seed 123, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler cosseno, até 20 épocas.

**O que eu esperava:** treino final, configuração E2 da triagem, com 85 mil imagens de treino e 20 épocas no máximo. Que o resultado ficasse próximo ao da seed 85, mostrando que ele vem da configuração e não da seed.

**Aconteceu isso:** melhor AUC de validação 0.7660 (AUC-5 0.7795) na época 10, de 15 executadas (early stopping (4 épocas sem melhora depois de liberar tudo)). Diferença treino - validação: 0.0431 no melhor checkpoint e 0.0770 na última época. A loss de validação subiu 0.0060 desde o seu mínimo. Tempo: 62.9 min por época, 943 min no total.

**Leitura e próximo passo:** melhor época 10, AUC de validação 0,7660 e gap 0,0431. Mesmo padrão das seeds anteriores. Early stopping na época 14, 15,7 h.

Arquivos: `F_seed123/`

## F_seed777 (2026-11-20T09:04:09)

**Fiz isso:** conjunto `final` (170,016 imagens de treino, sendo 85,008 sintéticas), seed 777, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler cosseno, até 20 épocas.

**O que eu esperava:** treino final, configuração E2 da triagem, com 85 mil imagens de treino e 20 épocas no máximo. Que o resultado ficasse próximo ao da seed 85, mostrando que ele vem da configuração e não da seed.

**Aconteceu isso:** melhor AUC de validação 0.7654 (AUC-5 0.7791) na época 10, de 15 executadas (early stopping (4 épocas sem melhora depois de liberar tudo)). Diferença treino - validação: 0.0441 no melhor checkpoint e 0.0764 na última época. A loss de validação subiu 0.0075 desde o seu mínimo. Tempo: 62.3 min por época, 935 min no total.

**Leitura e próximo passo:** melhor época 10, AUC de validação 0,7654 e gap 0,0441. Mesmo padrão. Early stopping na época 14, 15,6 h.

Arquivos: `F_seed777/`

## F_seed999 (2026-11-21T00:44:10)

**Fiz isso:** conjunto `final` (170,016 imagens de treino, sendo 85,008 sintéticas), seed 999, dropout 0.5/0.25, batch 32, pesos iniciais imagenet, ajuste gradual (classificador, bloco4, bloco3, bloco2 e base a partir das épocas 0, 3, 5, 7, 9), LR 0.0001 no classificador e 1e-05 no backbone, aquecimento de 1 época por bloco, scheduler cosseno, até 20 épocas.

**O que eu esperava:** treino final, configuração E2 da triagem, com 85 mil imagens de treino e 20 épocas no máximo. Que o resultado ficasse próximo ao da seed 85, mostrando que ele vem da configuração e não da seed.

**Aconteceu isso:** melhor AUC de validação 0.7654 (AUC-5 0.7801) na época 10, de 15 executadas (early stopping (4 épocas sem melhora depois de liberar tudo)). Diferença treino - validação: 0.0431 no melhor checkpoint e 0.0744 na última época. A loss de validação subiu 0.0067 desde o seu mínimo. Tempo: 62.7 min por época, 940 min no total.

**Leitura e próximo passo:** melhor época 10, AUC de validação 0,7654 e gap 0,0431. Nas cinco seeds a melhor época foi a 10, o AUC de validação ficou entre 0,7654 e 0,7660 (média 0,7656, desvio 0,0003) e o gap entre 0,0427 e 0,0441. O treino final somou cerca de 78 h. Próximo passo: avaliação única no teste.

Arquivos: `F_seed999/`

## Avaliação no teste (2026-11-23)

Feita uma única vez, com `avaliar_final.py`, depois de fechadas a configuração e as cinco seeds. Teste: 18.915 imagens de 6.453 pacientes, nenhum deles presente no treino ou na validação.

AUC-14 no teste por seed: 0,7637 (85), 0,7641 (42), 0,7632 (123), 0,7636 (777) e 0,7639 (999); AUC-5 entre 0,7754 e 0,7768. Os valores ficaram próximos aos da validação (0,7654 a 0,7660), então a escolha da configuração e da época pela validação não inflou o resultado. A combinação por média das cinco seeds chegou a AUC-14 de 0,7660 (IC 95% por paciente de 0,7621 a 0,7702) e AUC-5 de 0,7783, cerca de 0,002 acima de uma seed sozinha, como esperado para modelos tão parecidos entre si.

Equidade (`equidade.py`, combinação por média): mulheres 0,7708 e homens 0,7625, gap de 0,83 ponto percentual a favor das mulheres (IC 95% de 0,11 a 1,70), abaixo do limite de 1 ponto do critério do trabalho. Por idade: 0,7840 abaixo de 40 anos, 0,7672 de 40 a 64 e 0,7515 a partir de 65; gap de 3,25 pontos entre os extremos (IC 95% de 2,07 a 4,38), acima do limite de 3 pontos. O desvio desses gaps entre as seeds foi de 0,0006 (sexo) e 0,0012 (idade). Os pacientes a partir de 65 anos têm mais achados por imagem (3,12, contra 2,60 abaixo de 40), o que pode explicar parte da diferença; é uma hipótese, não testada.

Próximo passo: mostrar os resultados ao orientador antes da quantização.

O orientador viu as curvas das cinco seeds (refeitas com eixo de 0 a 1 e com a curva de treino renomeada, porque "treino sem aumento" dava a entender que o treino não usava aumento de dados) e considerou a diferença entre treino e validação pequena. Liberou a quantização em 26/11.

## Quantização (2026-11-27)

**1. Configuração padrão (`quantizar.py --config tudo`).** Todas as camadas em int8 com o padrão do fbgemm (pesos por canal, ativações por tensor com 7 bits), calibração com 640 imagens da validação, checkpoint da época 10 de cada seed. Média das cinco seeds no teste: AUC-14 de 0,7637 para 0,7124 (queda de 5,1 pontos) e AUC-5 de 0,7761 para 0,7355 (4,1 pontos); arquivo de 30,5 para 8,5 MB (3,6 vezes menor); tempo por lote de 32 imagens na CPU de 1.211 para 616 ms (2,0 vezes mais rápido). A queda ficou bem acima do que costuma acontecer com int8 em redes convolucionais, então antes de aceitar o número investiguei a causa.

**2. Diagnóstico na validação (`diagnostico_quant.py`, seed 85).** Para escolher sem olhar o teste, cada configuração foi calibrada com pacientes da validação e avaliada em cerca de 4.000 imagens de outros pacientes da validação. As duas rodadas usaram conjuntos de avaliação um pouco diferentes (1.301 e 1.273 pacientes, porque o maior tamanho de calibração mudou), então cada queda é medida contra o float32 do mesmo conjunto (AUC-14 de 0,7615 na primeira rodada e 0,7604 na segunda).

| Configuração | Calibração | Queda AUC-14 | Queda AUC-5 | MB | ms/lote |
| --- | --- | --- | --- | --- | --- |
| tudo | 640 | 0,0430 | 0,0409 | 8,5 | 610 |
| tudo | 2.048 | 0,0545 | 0,0450 | 8,5 | 608 |
| tudo_8bits | 640 | 0,0466 | 0,0558 | 8,5 | 614 |
| tudo_sem_classificador | 640 | 0,0406 | 0,0320 | 10,1 | 605 |
| conv_linear | 640 | 0,0186 | 0,0148 | 8,7 | 1.056 |
| conv_linear_8bits | 640 | 0,0428 | 0,0502 | 8,7 | 1.053 |

Leitura: calibrar com mais imagens e usar 8 bits nas ativações não ajudaram, então a perda não vinha da calibração nem do reduce_range. Manter o classificador em float também quase não mudou nada. A maior parte da perda vinha de quantizar as BatchNorm e as concatenações da DenseNet: cada camada concatena saídas com escalas muito diferentes e, em int8, o tensor concatenado recebe uma escala só. Quantizando só convoluções e camadas lineares (BatchNorm, ReLU e concatenações em float), a queda caiu de 4,3 para 1,9 pontos. Os 8 bits pioraram nos dois modos; a hipótese, não testada, é que o processador da VM não tem as instruções VNNI que evitam estouro nas contas do fbgemm com 8 bits, motivo pelo qual o padrão usa 7. O modo FX não permitiu a configuração conv_linear (ele funde convolução, BatchNorm e ReLU e exige a mesma configuração no bloco), então ela foi feita em modo eager, envolvendo cada Conv2d e Linear com quantização da entrada e retorno para float na saída.

**Motivo da escolha:** conv_linear, a de menor queda na validação.

**3. Configuração escolhida no teste (`quantizar.py --config conv_linear`).** Média das cinco seeds: AUC-14 de 0,7637 para 0,7447 (queda de 1,9 ponto, igual à prevista na validação) e AUC-5 de 0,7761 para 0,7599 (1,6 ponto); seeds entre 0,7421 e 0,7459. Arquivo de 30,5 para 8,7 MB (3,5 vezes menor); tempo por lote de 1.245 para 1.068 ms (1,2 vez mais rápido), porque cada camada converte de e para int8. Nenhuma configuração ganha em tamanho, velocidade e AUC ao mesmo tempo: a padrão é duas vezes mais rápida e perde 5 pontos; a conv_linear perde menos de 2 pontos e o ganho que sobra é principalmente o de tamanho. As duas entram no texto.

Arquivos: `quantizacao/` (tudo), `diagnostico_quant/` (só a segunda rodada; a primeira está nesta entrada) e `quantizacao_conv_linear/`.

Próximo passo: reescrever Metodologia, Resultados e Conclusão do texto.

