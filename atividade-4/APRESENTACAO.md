# Roteiro de apresentação — Atividade 4

Este guia organiza a apresentação do código da **Atividade 4** de forma direta, mostrando **qual arquivo abrir**, **o que cada módulo e função faz** e **como explicar os resultados** exibidos no terminal.

## Comandos para a apresentação

```bash
# 1. Exemplos didáticos (classificação, erro, ranking, ROC e filtragem baseada em conhecimento)
python3 atividade-4/main.py

# 2. Projeto completo com MovieLens 1M (80% treino / 20% teste, k = 10, 20, 40)
python3 atividade-4/main.py --movielens

# 3. Personalizando os valores de k (exemplo: 5, 15, 30)
python3 atividade-4/main.py --movielens --vizinhos 5 15 30

# 4. Caso o ambiente apresente erro de certificado SSL no primeiro download:
python3 atividade-4/main.py --movielens --sem-verificar-ssl

# 5. Suíte de testes unitários (19 testes)
cd atividade-4 && python3 -m unittest discover -v
```

> **Dica para o dia da apresentação:** depois do primeiro download, `ratings.dat` e `README` ficam salvos localmente em `atividade-4/data/ml-1m/` (fora do Git). Nas execuções seguintes, `python3 atividade-4/main.py --movielens` funciona sem internet e sem precisar de `--sem-verificar-ssl`.

---

## Mapa rápido dos arquivos (o que cada coisa faz)

| Arquivo | Papel na arquitetura | O que destacar na fala |
| :--- | :--- | :--- |
| `main.py` | Ponto de entrada (~90 linhas) e CLI | Mostra as 6 seções na ordem exata de execução em uma única tela |
| `avaliacao/apresentacao.py` | Formatação das tabelas de terminal | Separa `print` da matemática; saída limpa sem poluição visual |
| `avaliacao/classificacao.py` | Métricas de classificação binária | Matriz de confusão (`VP`, `FP`, `FN`, `VN`), Acurácia, Taxa de Erro, Precision, Recall e F1 |
| `avaliacao/erro.py` | Métricas de erro de predição | MAE, NMAE, MSE e RMSE; penalização de erros grandes |
| `avaliacao/ranking.py` | Métricas sensíveis à posição | DCG, IDCG, NDCG, Half-Life Rank Score e Lift Index |
| `avaliacao/cobertura.py` | Métricas de base e diversidade | Esparsidade, Hit Rate, Cobertura de Usuários (`Ucov`), Catálogo (`Ccov`) e `ILS` |
| `avaliacao/roc.py` | Curva ROC e AUC | Evolução de `FPR` × `TPR` por limiar e integração por trapézios |
| `avaliacao/conhecimento.py` | Filtragem baseada em conhecimento | Protocolo *Given 0*: restrições conjuntivas vs. similaridade `LIB`/`MIB`/`CAT` |
| `avaliacao/movielens.py` | MovieLens 1M — Passos 1 e 2 | Download com fallback SSL seguro, leitura de `ratings.dat` e split 80/20 |
| `avaliacao/colaborativo.py` | MovieLens 1M — Passos 3 e 4 | Correlação de Pearson com cache simétrico e predição User-Based *k*-NN |
| `avaliacao/experimento.py` | MovieLens 1M — Passos 5, 6 e 7 | Teste nos 20%, cálculo das métricas e comparação automática entre valores de `k` |
| `avaliacao/exemplos.py` | Constantes didáticas | Dados dos cenários de classificação, DCG e Usuário 234 (80/20) |
| `avaliacao/dados.py` | Leitura dos CSVs didáticos | Carrega `predicoes_notas.csv` e `rankings_usuarios.csv` |
| `tests/test_avaliacao.py` | Verificação automatizada | 19 testes unitários garantindo correção matemática e casos de borda |

---

## Ordem sugerida de apresentação

### 1. Visão geral: `main.py` e `avaliacao/apresentacao.py`

Comece abrindo `atividade-4/main.py`: ele tem menos de 100 linhas e funciona como o "sumário executável" da atividade.

- `criar_parser()` configura as flags `--movielens`, `--vizinhos`, `--limiar`, `--semente` e `--sem-verificar-ssl`.
- `main()` dispara em sequência as 6 funções de `avaliacao/apresentacao.py`:
  1. `exibir_secao_classificacao()`
  2. `exibir_secao_erros()`
  3. `exibir_secao_ranking()`
  4. `exibir_secao_roc()`
  5. `exibir_secao_conhecimento()`
  6. `exibir_experimento_movielens()` (quando `--movielens` é informado)

Explique por que separamos `apresentacao.py` dos demais módulos: os arquivos de cálculo permanecem puros (recebem dados e retornam números/dataclasses), facilitando tanto a leitura quanto os testes unitários.

---

### 2. Classificação e recuperação: `avaliacao/classificacao.py`

**O que faz:** modela a tabela 2×2 entre o que o sistema recomendou e o que realmente era relevante para o usuário.

- `MatrizConfusao`: guarda `vp`, `fp`, `fn` e `vn`.
  - `de_resultados_binarios(...)`: recebe uma sequência de `0` e `1` (itens não relevantes e relevantes na lista retornada), o total de relevantes na base (`20`) e um tamanho de catálogo opcional (`50`).
  - `de_conjuntos(...)`: constrói a mesma matriz a partir de conjuntos de IDs (usada tanto no Usuário 234 quanto na filtragem baseada em conhecimento).
- Funções de métricas:
  - `calcular_precisao(vp, fp)` = $VP / (VP + FP)$ — *"do que recomendei, quanto acertei?"*
  - `calcular_recall(vp, fn)` = $VP / (VP + FN)$ — *"de tudo que era relevante, quanto consegui recuperar?"*
  - `calcular_f_measure(precisao, recall, beta=1.0)` = $2 \cdot \frac{P \cdot R}{P + R}$ — equilibra Precision e Recall.
  - `calcular_acuracia` e `calcular_taxa_erro` — fração total de acertos e erros (sempre somam 100%).

**Resultado no terminal (Seção 1):**
- **Recomendador 1 (Top-10):** `VP=5`, `FP=5`, `FN=15` → `Precision = 50,00%`, `Recall = 25,00%`, `F1 = 33,33%`.
- **Recomendador 2 (Top-5):** `VP=3`, `FP=2`, `FN=17` → `Precision = 60,00%`, `Recall = 15,00%`, `F1 = 24,00%`.
- **Ponto-chave para comentar:** lista menor tende a ter maior Precision (mais seletiva), enquanto lista maior aumenta o Recall.

---

### 3. Erro de predição de notas: `avaliacao/erro.py`

**O que faz:** compara a nota real ($y_i$) com a nota prevista ($\hat{y}_i$) pelo recomendador.

- `calcular_mae`: média dos desvios absolutos $|y_i - \hat{y}_i|$ (todos os erros têm o mesmo peso linear).
- `calcular_nmae`: $\text{MAE} / (r_{\max} - r_{\min})$ — normaliza o erro para `[0, 1]`, permitindo comparar sistemas em escalas diferentes (ex.: 1..5 vs. 1..10).
- `calcular_mse`: média de $(y_i - \hat{y}_i)^2$ — eleva o erro ao quadrado, punindo fortemente erros grandes.
- `calcular_rmse`: $\sqrt{\text{MSE}}$ — mantém a penalização a erros grandes, mas volta para a mesma unidade da nota.
- `resumir_erros`: calcula todas de uma vez e informa o maior erro absoluto.

**Resultado no terminal (Seção 2 — `data/predicoes_notas.csv`):**
- **Modelo A** (8 pequenos erros de `0,5`): `MAE = 0,5000`, `NMAE = 0,1250`, `MSE = 0,2500`, `RMSE = 0,5000`.
- **Modelo B** (6 acertos exatos e 2 erros grandes de `2,0`): `MAE = 0,5000`, `NMAE = 0,1250`, `MSE = 1,0000`, `RMSE = 1,0000`.
- **Ponto-chave para comentar:** ambos empatam em MAE, mas MSE/RMSE denunciam os erros graves do Modelo B.

---

### 4. Ranking ponderado e métricas complementares: `avaliacao/ranking.py` e `avaliacao/cobertura.py`

**Em `ranking.py` (valorizam acertos nas primeiras posições):**
- `calcular_desconto_posicao(p)`: aplica $\max(1, \log_2 p)$ — posições 1 e 2 têm divisor `1,0`; a partir da posição 3 o peso cai logaritmicamente.
- `detalhar_dcg_posicoes` e `calcular_dcg`: para `[3, 2, 3]`, gera `3,00 + 2,00 + 1,89 = 6,8928`.
- `calcular_idcg` e `calcular_ndcg`: ordena idealmente (`[3, 3, 2]` → `IDCG = 7,2619`) e divide `DCG / IDCG = 0,9492`.
- `calcular_dcg_medio_usuarios` e `calcular_ndcg_medio_usuarios`: consolidam o ranking Top-5 dos usuários `u1`, `u2` e `u3` de `data/rankings_usuarios.csv`.
- `calcular_rank_score_half_life`: decaimento exponencial de meia-vida $\alpha = 10$ (no Usuário 234 com acertos nas posições `[4, 20]`: `1,08 / 1,93 = 0,56`).
- `calcular_lift_index`: divide a lista em 10 decis com pesos de `1,0` a `0,1` (no Usuário 234: `0,50`).

**Em `cobertura.py` (métricas de sistema, cobertura e diversidade):**
- `calcular_esparsidade`: $1 - |R| / (|I| \cdot |U|)$ — mostra o quão vazia é a matriz de avaliações.
- `calcular_hit_rate`: fração de usuários com pelo menos 1 acerto.
- `calcular_cobertura_usuarios` (`Ucov`): fração de usuários que receberam lista não vazia.
- `calcular_cobertura_catalogo` (`Ccov`): fração de itens distintos do catálogo recomendados.
- `calcular_ils`: *Intra-List Similarity* — quanto menor, mais diversa é a lista recomendada.

**Ponto-chave na Seção 3C (Usuário 234 — 8 treino / 2 teste):**
- Mostra que um mesmo recomendador com bom erro de predição (`MAE = 0,65`) pode ter `Precision = 0%` e `Recall = 0%` no Top-3, passar para `20% / 50%` no Top-5 e chegar a `10% / 100%` no Top-20.

**Caso favorável adicional na Seção 3D (usuário 1 do MovieLens 1M):** com a divisão seed `42` e `k=40`, os cinco itens de teste relevantes aparecem no Top-5, resultando em Precision, Recall e F1 de `100%` nesse corte. No Top-3, Precision = `100%`, Recall = `60%` e F1 = `75%`; MAE = `0,4742` e MSE = `0,2455`. É um caso individual selecionado para ilustração; os resultados agregados da base completa continuam na Seção 6.

---

### 5. Curva ROC e AUC: `avaliacao/roc.py`

**O que faz:** avalia a qualidade da ordenação dos scores variando o ponto de corte do início ao fim da lista.

- `calcular_curva_roc_ranking`: parte de `(FPR=0, TPR=0)` e percorre os itens em ordem decrescente de score (agrupando empates no mesmo limiar), calculando `FPR = FP / (FP + VN)` e `TPR = Recall`.
- `calcular_auc_roc`: calcula a área sob a curva pela regra do trapézio.

**Resultado no terminal (Seção 4):**
- `u2` (perfeito): `AUC = 1,0000`
- `u1` (bom): `AUC = 0,8125`
- `u3` (fraco, abaixo do acaso): `AUC = 0,3750`

---

### 6. Filtragem baseada em conhecimento (*Given 0*): `avaliacao/conhecimento.py`

**O que faz:** demonstra como avaliar recomendadores baseados em conhecimento, que não usam histórico prévio de notas do usuário (protocolo ***Given 0*** — zero notas de treino para o usuário avaliado), mas sim requisitos explícitos sobre os atributos do catálogo `P1–P8` (`data/cameras_conhecimento.csv`).

- **Estratégia 1 — `recomendar_por_restricoes()`:** consulta conjuntiva (*AND*): só retorna câmeras que atendem a 100% dos requisitos. Se houver conflito (como `u_viagem`: preço $\le 180$, zoom $\ge 10\times$ e à prova d'água), retorna lista vazia.
- **Estratégia 2 — `recomendar_por_similaridade()`:** calcula similaridades locais `LIB` (preço: menor é melhor), `MIB` (mpix, zoom, tela: maior é melhor) e `CAT` (vídeo, som, prova d'água: categórico) e devolve o Top-3 mais próximo mesmo quando há conflito.
- `avaliar_conhecimento_given_zero()`: executa as 4 sessões (`SESSOES_CONHECIMENTO_PADRAO`) e consolida Precision, Recall, F1, Acurácia, Hit Rate, `Ucov`, `Ccov`, NDCG e ILS.

**Resultado no terminal (Seção 5):**

| Estratégia | Precision | Recall | F1 | Acurácia | Hit Rate | Ucov | Ccov | NDCG | ILS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Restrições conjuntivas | 100,0% | 70,0% | 82,4% | 90,6% | 75% | 75% | 88% | 0,690 | 1,242 |
| Similaridade `LIB`/`MIB`/`CAT` (Top-3) | 83,3% | 100,0% | 90,9% | 93,8% | 100% | 100% | 100% | 0,954 | 1,838 |

**Ponto-chave para comentar:** restrições rígidas nunca erram o que recomendam (`Precision = 100%`), mas deixam o usuário sem resposta quando há conflito (`Ucov = 75%`); já a similaridade garante atendimento em 100% das sessões e maior `Recall`, `F1` e `NDCG`.

---

### 7. Projeto MovieLens 1M (Passos 1 a 7): `movielens.py`, `colaborativo.py` e `experimento.py`

A parte prática com a base real está dividida exatamente na ordem dos 7 passos do projeto:

1. **Passo 1 (`movielens.py` → `baixar_movielens_1m` e `carregar_movielens_1m`):**
   - Baixa `ml-1m.zip` do GroupLens e extrai apenas `ratings.dat` e `README` em `atividade-4/data/ml-1m/`.
   - Inclui fallback automático seguro para problemas de certificado SSL (`urlopen` padrão → `certifi`/CA do sistema → `curl` do SO) e a opção `--sem-verificar-ssl` caso o ambiente local bloqueie a cadeia TLS.
   - Lê `1.000.209` avaliações (`UserID::MovieID::Rating::Timestamp`), validando notas no intervalo `[1, 5]`.
2. **Passo 2 (`movielens.py` → `dividir_treinamento_teste` e `experimento.py` → `resumir_base_movielens`):**
   - Embaralha com semente fixa (`42`) e divide em **80% treinamento** (`800.167`) e **20% teste** (`200.042`).
   - Ordena o teste por `(usuario, filme)` para maximizar o reaproveitamento do cache de Pearson e calcula a **esparsidade** da base (`~95,5%` sobre os filmes avaliados em `ratings.dat`).
3. **Passos 3 e 4 (`colaborativo.py` → `RecomendadorColaborativo`):**
   - Indexa somente os 80% de treino em `self.notas`, `self.usuarios_por_filme` e `self.medias_usuario`.
   - Calcula a **correlação de Pearson** (`_pearson_em_cache`) sobre filmes avaliados em comum (`min_comum=2`) com cache simétrico (`sim(a, b) == sim(b, a)`).
   - Prevê a nota com `prever_varios_k_detalhado`: parte da média do usuário ativo e soma a média ponderada dos desvios dos até `k` vizinhos positivos mais próximos (recorrendo à média do usuário quando não há vizinhos positivos).
4. **Passos 5 e 6 (`experimento.py` → `avaliar_recomendador`):**
   - Percorre todos os registros de teste calculando as previsões para todos os valores de `k` em uma única passagem.
   - Reutiliza `MatrizConfusao`, `calcular_precisao`, `calcular_recall`, `calcular_f_measure`, `calcular_acuracia` e `calcular_taxa_erro`.
   - Critério de relevância: nota real $\ge 4{,}0$ define filme relevante; previsão $\ge 4{,}0$ classifica o filme como recomendado.
   - Reporta **Precision, Recall, MAE e MSE**, além de **F1, RMSE, NMAE, Acurácia, matriz de confusão (`VP`, `FP`, `FN`, `VN`), cobertura de vizinhos, `Ucov` e `Ccov`**.
5. **Passo 7 (`experimento.py` → `comparar_resultados_vizinhos`):**
   - Compara os valores de `k` (padrão `10`, `20`, `40`) e destaca automaticamente qual `k` obteve menor `MAE`, menor `MSE`, menor `RMSE` e maiores `Precision`, `Recall` e `F1`.

**Resultados de referência na base MovieLens 1M (semente `42`, 800.167 treino / 200.042 teste):**

| Vizinhos (k) | Precision | Recall | MAE | MSE | RMSE | NMAE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 81,85% | 41,59% | 0,7569 | 0,9223 | 0,9604 | 0,1892 |
| 20 | 83,19% | 42,19% | 0,7352 | 0,8711 | 0,9333 | 0,1838 |
| 40 | 83,91% | 43,36% | 0,7226 | 0,8430 | 0,9182 | 0,1807 |

**Conclusão para a apresentação:** ao aumentar `k` de `10` para `20` e `40`, o erro de predição cai consistentemente (`MAE`: `0,7569 → 0,7226`; `MSE`: `0,9223 → 0,8430`) e a qualidade de classificação melhora (`Precision`: `81,85% → 83,91%`; `Recall`: `41,59% → 43,36%`), porque combinar mais vizinhos positivos ponderados por Pearson reduz o ruído das estimativas individuais.

---

### 8. Verificação por testes unitários: `tests/test_avaliacao.py`

Para fechar a apresentação mostrando confiabilidade do código, execute a suíte com **19 testes unitários**, que valida:
- Gabaritos exatos de classificação (`Precision`, `Recall`, `F1`, `Acurácia`, `Taxa de Erro`);
- Consistência de `MAE`, `NMAE`, `MSE` e `RMSE`;
- Memória de cálculo do `DCG`/`NDCG`, Usuário 234 (`Half-Life Rank Score` e `Lift Index`), esparsidade, `Hit Rate`, `Ucov`, `Ccov` e `ILS`;
- Curva ROC e `AUC` (casos perfeito, invertido, empate e perfis do CSV);
- Filtragem baseada em conhecimento sob *Given 0* (conflito de restrições vs. similaridade);
- Leitura/split 80/20 do MovieLens, fallback SSL, predição colaborativa com Pearson (reproduzindo `4,87` no exemplo clássico da Alice) e execução ponta a ponta do `main.py`.
