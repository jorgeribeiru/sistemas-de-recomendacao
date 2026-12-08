# Relatório dos resultados — Atividade 4

## 1. Objetivo e configuração

Este relatório reúne os resultados apresentados em `python atividade-4/main.py` e no experimento MovieLens executado com:

```bash
python atividade-4/main.py --movielens --vizinhos 10 20 40
```

O MovieLens 1M contém 1.000.209 avaliações, 6.040 usuários e 3.706 filmes observados. Com semente 42, a divisão aleatória por avaliação ficou em 800.167 registros de treino (80%) e 200.042 de teste (20%). A esparsidade calculada sobre os usuários e filmes observados é 95,53%: a grande maioria das combinações usuário-filme não tem nota.

O recomendador é colaborativo baseado em usuários. Ele calcula Pearson nos filmes avaliados em comum, seleciona até `k` vizinhos com correlação positiva que avaliaram o filme e combina os desvios das notas em relação às médias dos vizinhos. A previsão final é limitada à escala de 1 a 5. Para Precision e Recall, nota real ≥ 4 define relevância e previsão ≥ 4 define recomendação.

## 2. Classificação — exercício do Slide 10

| Recomendador | VP | FP | FN | VN | Precision | Recall | F1 | Acurácia |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recomendador 1 (Top-10) | 5 | 5 | 15 | 25 | 50% | 25% | 33,33% | 60% |
| Recomendador 2 (Top-5) | 3 | 2 | 17 | 28 | 60% | 15% | 24% | 62% |

O Recomendador 2 é mais seletivo: acerta 3 dos 5 itens recuperados, elevando Precision para 60%. Porém, só encontra 3 dos 20 itens relevantes; por isso seu Recall cai para 15% e o F1 também cai. O Recomendador 1 encontra mais relevantes (5), então seu Recall e F1 são maiores, embora sua Precision seja menor. A Acurácia é ilustrativa porque o total do catálogo foi fixado em 50 para o exercício.

## 3. Erros de previsão — Slides 5 a 7

| Modelo ilustrativo | MAE | NMAE | MSE | RMSE | Maior erro absoluto |
| --- | ---: | ---: | ---: | ---: | ---: |
| A — erros leves | 0,5000 | 0,1250 | 0,2500 | 0,5000 | 0,50 |
| B — erros grandes | 0,5000 | 0,1250 | 1,0000 | 1,0000 | 2,00 |

Os modelos têm o mesmo MAE porque a média dos erros absolutos é igual. O MSE do Modelo B é maior porque elevar os erros ao quadrado penaliza os dois desvios grandes de 2 pontos. O RMSE é a raiz do MSE e volta à unidade original da nota. O NMAE divide o MAE pela amplitude da escala (5 − 1 = 4).

## 4. Ranking, Top-N e AUC dos exemplos didáticos

### DCG e NDCG

Para relevâncias `[3, 2, 3]`, o DCG é 6,8928. O ranking ideal `[3, 3, 2]` tem IDCG 7,2619; portanto, o NDCG é 0,9492. O valor alto indica que a ordem observada está próxima da ideal, embora a relevância 2 esteja antes de uma relevância 3.

Na amostra didática com três perfis, os NDCG@5 foram 0,8374 para `u1`, 1,0000 para `u2` e 0,2577 para `u3`. `u2` coloca os itens mais relevantes no topo; `u3` deixa os relevantes mais para baixo. O NDCG compara a ordem com a ordem ideal e fica entre 0 e 1.

### Exemplo do livro — usuário 234

Este é um exemplo transcrito do livro, não uma saída produzida pelo nosso recomendador MovieLens. O teste contém dois itens relevantes, nas posições 4 e 20 do ranking.

| Corte | Acertos | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Top-3 | 0 de 2 | 0% | 0% | 0% |
| Top-5 | 1 de 2 | 20% | 50% | 28,57% |
| Top-20 | 2 de 2 | 10% | 100% | 18,18% |

Top-20 encontra os dois relevantes, mas também inclui 18 itens não relevantes, reduzindo a Precision e o F1. O MAE é 0,65; esse erro de nota razoável não garante acertos no topo da lista. O Half-Life Rank Score normalizado é 0,56 e o Lift Index é 0,50, refletindo que um dos acertos está apenas na posição 20.

### Caso individual favorável — usuário 1 do MovieLens

No split de semente 42 e `k=40`, o usuário 1 tinha 48 avaliações de treino e 5 de teste. Os cinco filmes de teste tinham nota real ≥ 4 e ficaram no Top-5 da ordem por nota prevista.

| Corte | Acertos | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Top-3 | 3 de 5 | 100% | 60% | 75% |
| Top-5 | 5 de 5 | 100% | 100% | 100% |

Nesse usuário, MAE = 0,4742 e MSE = 0,2455. É um caso individual selecionado para ilustrar que o recomendador pode funcionar muito bem para um perfil; não representa o desempenho médio da base.

### Curva ROC e AUC

Os perfis ROC `u1`, `u2` e `u3` vêm do arquivo didático `rankings_usuarios.csv`, não são a curva agregada do experimento MovieLens.

| Perfil | AUC | Interpretação |
| --- | ---: | --- |
| `u1` | 0,8125 | Ordena os relevantes acima dos não relevantes com boa qualidade. |
| `u2` | 1,0000 | Separação perfeita: relevantes antes dos não relevantes. |
| `u3` | 0,3750 | Pior que o acaso; muitos relevantes ficam depois dos não relevantes. |

A curva mostra como TPR (Recall) e FPR variam quando o limiar/corte percorre a lista. A AUC resume a área: 1 representa separação perfeita, 0,5 equivale ao acaso e abaixo de 0,5 indica ordenação invertida em relação ao desejado.

## 5. Filtragem baseada em conhecimento — Given 0

O catálogo contém oito câmeras e quatro sessões de requisitos. Given 0 significa que o sistema recebe os requisitos sem histórico de notas do usuário.

| Estratégia | Precision | Recall | F1 | Acurácia | Hit Rate | Ucov | Ccov | NDCG | ILS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Restrições conjuntivas | 100,0% | 70,0% | 82,4% | 90,6% | 75% | 75% | 88% | 0,690 | 1,242 |
| Similaridade LIB/MIB/CAT (Top-3) | 83,3% | 100,0% | 90,9% | 93,8% | 100% | 100% | 100% | 0,954 | 1,838 |

As restrições conjuntivas só recomendam câmeras que atendem a todos os requisitos. Isso explica Precision de 100%, mas uma sessão tem requisitos incompatíveis e recebe lista vazia; outra deixa de recuperar um item relevante. Assim, Recall fica em 70%, Hit Rate e Ucov em 75%.

A similaridade baseada em casos dá uma pontuação gradual a cada requisito (LIB para atributos em que menor é melhor, MIB para maior é melhor e CAT para atributos categóricos) e sempre retorna Top-3. Ela consegue incluir todos os relevantes nas quatro sessões, resultando em Recall, Hit Rate e coberturas de 100%. Os falsos positivos reduzem Precision para 83,3%. Seu NDCG maior (0,954) indica melhor ordenação dos itens relevantes. O ILS mede soma de similaridades entre os itens recomendados: aqui, o valor maior da similaridade Top-3 (1,838 contra 1,242) indica listas internamente mais parecidas e, portanto, menos diversas.

## 6. Experimento MovieLens 1M — comparação de vizinhos

| k | Precision | Recall | F1 | MAE | MSE | RMSE | NMAE | Acurácia | Cob. vizinhos | Ucov | Ccov |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 81,85% | 41,60% | 55,16% | 0,7569 | 0,9223 | 0,9603 | 0,1892 | 61,04% | 99,97% | 83,10% | 59,01% |
| 20 | 83,20% | 42,20% | 55,99% | 0,7352 | 0,8711 | 0,9333 | 0,1838 | 61,79% | 99,97% | 80,12% | 55,61% |
| 40 | 83,91% | 43,35% | 57,17% | 0,7226 | 0,8430 | 0,9182 | 0,1806 | 62,58% | 99,97% | 78,66% | 53,64% |

### Por que as métricas variam com k

- **Precision sobe (81,85% → 83,91%)**: entre as avaliações cuja previsão chega a 4 ou mais, cresce a fração que realmente recebeu nota 4 ou 5. Os falsos positivos caem de 10.630 para 9.582.
- **Recall sobe (41,60% → 43,35%)**: o uso de mais vizinhos recupera um pouco mais das avaliações realmente relevantes. Ainda assim, o recomendador não identifica cerca de 56,65% dos registros relevantes do teste, pois suas previsões ficam abaixo do limiar 4.
- **F1 sobe (55,16% → 57,17%)**: como Precision e Recall melhoram, a média harmônica entre elas também melhora. A subida é moderada porque o Recall continua mais baixo que a Precision.
- **MAE e MSE caem (0,7569 → 0,7226 e 0,9223 → 0,8430)**: mais vizinhos positivos suavizam a estimativa e aproximam, nesta divisão, as notas previstas das reais. O MSE dá mais peso aos erros grandes; sua queda indica redução também nesses erros.
- **RMSE cai (0,9603 → 0,9182)**: acompanha a redução do MSE e representa o erro na escala original de notas, de 1 a 5.
- **NMAE cai (0,1892 → 0,1806)**: o MAE normalizado pela amplitude de 4 pontos da escala também confirma a melhora do erro relativo.
- **Acurácia sobe (61,04% → 62,58%)**: aumenta a fração de classificações corretas entre VP, VN, FP e FN. Neste conjunto, é menos informativa que Precision/Recall porque combina classes positivas e negativas.
- **Cobertura de vizinhos fica em 99,97%**: quase todas as previsões contaram com ao menos um vizinho positivo; a média do usuário foi usada como fallback em pouquíssimos casos.
- **Ucov e Ccov caem**: com o critério previsão ≥ 4, `k=40` gera recomendações para menos usuários únicos (78,66% contra 83,10%) e menos filmes únicos (53,64% contra 59,01%). A combinação de mais vizinhos pode suavizar scores para baixo do limiar, diminuindo a quantidade de usuários/filmes que contam como recomendados.

### Síntese

Entre os três valores testados, `k=40` vence nas métricas principais de erro e classificação. `k=10` apresenta maior cobertura de usuários e catálogo. Portanto, `k=40` é a melhor escolha se a prioridade for prever notas e identificar avaliações relevantes; `k=10` pode ser preferível quando se quer recomendações para mais usuários e maior variedade de filmes. A conclusão é específica ao split aleatório de semente 42 e ao limiar 4; outro split ou limiar pode alterar o resultado.

## 7. Verificações

Na execução reportada, a base inteira foi processada: 1.000.209 registros no total. A suíte da Atividade 4 contém 19 testes unitários e passou na execução registrada. Os exemplos do Slide 10, do livro, da filtragem Given 0 e os perfis ROC didáticos são conjuntos pequenos de demonstração; não devem ser interpretados como métricas médias do MovieLens.

## 8. Métricas de recomendação para cinco usuários aleatórios

Para observar resultados individuais depois do treinamento, selecionei cinco usuários aleatoriamente com semente `2026`, entre os usuários que tinham pelo menos um item relevante no conjunto de teste. O modelo foi treinado nos mesmos 800.167 registros (80%) e avaliado com `k=40`.

Para cada usuário, as recomendações foram ordenadas pela nota prevista entre os itens daquele usuário no conjunto de teste. Isso permite comparar recomendações com notas reais conhecidas, sem tratar filmes sem avaliação como falsos positivos. Assim, as métricas abaixo são `Precision@5`, `Recall@5` e `F1@5` sobre os candidatos rotulados do teste; não são uma busca Top-5 sobre todo o catálogo. `MAE` e `MSE` usam todas as avaliações de teste daquele usuário.

| Usuário | Avaliações no teste | Relevantes no teste | Acertos no Top-5 | Precision@5 | Recall@5 | F1@5 | MAE | MSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1885 | 13 | 8 | 3 | 60,00% | 37,50% | 46,15% | 0,6605 | 0,6814 |
| 3377 | 36 | 30 | 4 | 80,00% | 13,33% | 22,86% | 0,5814 | 0,5520 |
| 475 | 60 | 39 | 5 | 100,00% | 12,82% | 22,73% | 0,6146 | 0,5643 |
| 4818 | 12 | 9 | 5 | 100,00% | 55,56% | 71,43% | 0,5218 | 0,4509 |
| 5826 | 35 | 18 | 5 | 100,00% | 27,78% | 43,48% | 0,6814 | 0,6438 |
| **Média dos cinco usuários** | **31,2** | **20,8** | **4,4** | **88,00%** | **29,40%** | **41,33%** | **0,6119** | **0,5785** |

O Hit Rate@5 da amostra foi 100%: todos os cinco usuários tiveram ao menos um acerto no Top-5. A Precision@5 média de 88% significa que, das 25 posições recomendadas (cinco para cada usuário), 22 continham itens relevantes. O Recall médio, 29,40%, é menor porque cada usuário pode ter muitos itens relevantes no teste, enquanto o corte mostra apenas cinco recomendações. Isso aparece com clareza no usuário 475: o Top-5 acertou todos os itens, mas havia 39 relevantes no teste, então Recall@5 ficou em 12,82%.

O usuário 4818 teve o melhor F1@5 (71,43%) e o menor MAE/MSE desta amostra; o usuário 3377 teve MAE relativamente baixo (0,5814), mas F1@5 de apenas 22,86%, pois encontrou 4 de 30 itens relevantes. Esse contraste mostra por que erro de nota e qualidade de ranking medem aspectos diferentes. A amostra é pequena e aleatória: seus valores descrevem esses cinco usuários e não substituem as métricas agregadas sobre os 200.042 registros de teste.

## 9. Ranking da Taxa de Erro e gráficos de MAE/MSE por k

A Taxa de Erro de classificação é calculada por `(FP + FN) / total de avaliações de teste`; neste experimento, o critério binário continua sendo nota real e prevista ≥ 4. Ordenando do menor erro para o maior:

| Posição | k | FP + FN | Taxa de Erro | MAE | MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1º | 40 | 74.863 | 37,42% | 0,7226 | 0,8430 |
| 2º | 20 | 76.438 | 38,21% | 0,7352 | 0,8711 |
| 3º | 10 | 77.932 | 38,96% | 0,7569 | 0,9223 |

Nesse split, `k=40` tem a menor Taxa de Erro, o menor MAE e o menor MSE. A Taxa de Erro conta classificações binárias incorretas; MAE e MSE medem o desvio das notas previstas. São medidas relacionadas, mas não intercambiáveis.

**MAE por quantidade de vizinhos** — cada diferença absoluta entre a nota real e a prevista recebe o mesmo peso; quanto menor, melhor.

![Gráfico de MAE para k igual a 10, 20 e 40](results/mae_por_k.png)

**MSE por quantidade de vizinhos** — erros maiores são penalizados ao quadrado; quanto menor, melhor.

![Gráfico de MSE para k igual a 10, 20 e 40](results/mse_por_k.png)

Os dois gráficos mostram uma redução progressiva do erro nos três valores de `k` avaliados. Essa tendência vale para a divisão aleatória de semente 42 e não garante que qualquer aumento de `k` melhore o resultado em outras divisões.
