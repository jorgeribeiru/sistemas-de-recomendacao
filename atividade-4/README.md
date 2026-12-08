# Atividade 4 — Métricas de avaliação, filtragem baseada em conhecimento e MovieLens 1M

Implementação didática e modular das métricas de avaliação de Sistemas de Recomendação com base nos slides da disciplina ([MetricasDeAvaliacao.pdf](MetricasDeAvaliacao.pdf)) e no livro-texto *Recommender Systems: An Introduction* ([Livro-RecommenderSystems.pdf](../Livro-RecommenderSystems.pdf), Capítulos 2, 4 e 7), incluindo avaliação de filtragem baseada em conhecimento (*Given 0*) e o experimento colaborativo completo com a base **MovieLens 1M**. Requer Python 3.10+ e utiliza apenas a biblioteca padrão.

## Executar

Na raiz do repositório:

```bash
python atividade-4/main.py
```

Para executar também o projeto completo com a base real (baixa o MovieLens 1M na primeira execução):

```bash
python atividade-4/main.py --movielens
```

O comparativo padrão usa `k = 10, 20, 40`, limiar de relevância `4.0` e semente `42`. Para personalizar os parâmetros:

```bash
python atividade-4/main.py --movielens --vizinhos 5 15 30 --limiar 4.0 --semente 42
```

> **Sobre certificados SSL no download do MovieLens 1M:** o módulo `movielens.py` tenta primeiro o contexto SSL padrão do Python, depois recorre automaticamente a pacotes CA confiáveis (`certifi` / certificados do sistema) e ao `curl` nativo do sistema operacional (sempre com verificação ativa). Se mesmo assim sua rede ou ambiente local bloquear a cadeia de certificados, você pode baixar manualmente `ml-1m.zip` e extrair `ratings.dat` e `README` em `atividade-4/data/ml-1m/`, ou executar com `python atividade-4/main.py --movielens --sem-verificar-ssl`.

Para executar a suíte de testes unitários (19 testes cobrindo slides, livro, filtragem baseada em conhecimento, fallback SSL e experimento colaborativo):

```bash
cd atividade-4
python -m unittest discover -v
```

## Métricas e abordagens cobertas

1. **Classificação e recuperação (`avaliacao/classificacao.py` — Slides 2–4, 10; Livro Fig. 7.1 e Eq. 7.4–7.6):**
   - Matriz de confusão: Verdadeiro Positivo (`VP`), Falso Positivo (`FP`), Falso Negativo (`FN`) e Verdadeiro Negativo (`VN`).
   - **Acurácia:** $(VP + VN) / (VP + VN + FP + FN)$
   - **Taxa de erro:** $(FP + FN) / (VP + VN + FP + FN)$
   - **Precision:** $VP / (VP + FP)$
   - **Recall:** $VP / (VP + FN)$
   - **F-Measure ($F_1$):** $2 \cdot (\text{Precision} \cdot \text{Recall}) / (\text{Precision} + \text{Recall})$
   - Resolução completa do **Exercício do Slide 10** (Recomendador 1 vs. Recomendador 2, com 20 itens relevantes na base).

2. **Erro de predição de notas (`avaliacao/erro.py` — Slides 5–7; Livro Eq. 7.2–7.3):**
   - **MAE (*Mean Absolute Error*):** média de $|y_i - \hat{y}_i|$.
   - **NMAE (*Normalized MAE*):** $\text{MAE} / (r_{\max} - r_{\min})$ (Livro Eq. 7.3), permitindo comparação entre escalas distintas.
   - **MSE (*Mean Square Error*):** média de $(y_i - \hat{y}_i)^2$.
   - **RMSE (*Root Mean Square Error*):** $\sqrt{\text{MSE}}$.
   - Comparação sobre `data/predicoes_notas.csv` mostrando por que dois modelos com o mesmo MAE (`0,50`) apresentam MSE e RMSE distintos quando um deles comete erros grandes.

3. **Ranking ponderado e métricas do Capítulo 7 (`avaliacao/ranking.py` — Slides 8–9; Livro Eq. 7.1 e 7.7–7.16):**
   - **DCG (*Discounted Cumulative Gain*):** desconto posicional $\max(1, \log_2 p)$ definido no **Slide 8**, reproduzindo `[3, 2, 3]` ($\text{DCG} \approx 6{,}89$).
   - **IDCG e NDCG (*Normalized DCG*):** normalização pelo ranking ideal ($\text{DCG} / \text{IDCG} \in [0, 1]$), individual e multiusuário (`data/rankings_usuarios.csv`).
   - **Exemplo do Livro (Tabela 7.4 — Usuário 234, 80% treino / 20% teste):** demonstração do trade-off Precision × Recall em Top-3, Top-5 e Top-20, **Half-Life Utility Rank Score** (Breese et al., Eq. 7.8–7.10) e **Lift Index** (Ling & Li, Eq. 7.11–7.12).
   - **Métricas complementares:** **Esparsidade** (Eq. 7.1), **Hit Rate** (Eq. 7.7), **Cobertura de Usuários ($U_{\text{cov}}$, Eq. 7.13)**, **Cobertura de Catálogo ($C_{\text{cov}}$, Eq. 7.15)** e **Intra-List Similarity ($ILS$, Eq. 7.16)**.

4. **Curva ROC e AUC (`avaliacao/roc.py` — Slide 9):**
   - Evolução da Taxa de Verdadeiros Positivos ($\text{TPR} = \text{Recall}$) contra a Taxa de Falsos Positivos ($\text{FPR} = FP / (FP + VN)$) variando o corte/limiar de recomendação.
   - Área sob a curva (**AUC-ROC**) pela regra do trapézio.

5. **Avaliação de Filtragem Baseada em Conhecimento (`avaliacao/conhecimento.py` — Livro Cap. 4 e Seção 7.4.1):**
   - Avaliação sob o protocolo ***Given 0*** (p. 179 do livro), próprio de recomendadores baseados em conhecimento que operam sobre requisitos explícitos sem histórico de notas.
   - Compara **restrições conjuntivas** (*constraint-based*) contra **similaridade baseada em casos (`LIB`/`MIB`/`CAT`, Top-3)** sobre o catálogo de câmeras `P1–P8` (`data/cameras_conhecimento.csv`), medindo Precision, Recall, F1, Acurácia, Hit Rate, $U_{\text{cov}}$, $C_{\text{cov}}$, NDCG e ILS.

6. **Projeto MovieLens 1M (`avaliacao/movielens.py`, `avaliacao/colaborativo.py`, `avaliacao/experimento.py`):**
   - Executa as 7 etapas do roteiro:
     1. Baixar a base oficial [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) (`ratings.dat` e `README`, fora do Git).
     2. Dividir aleatoriamente em **80% treinamento** e **20% teste** (semente fixa `42`) e calcular a **esparsidade** (Eq. 7.1).
     3. Aplicar o recomendador colaborativo baseado em usuários com correlação de Pearson e predição centrada na média (Livro Cap. 2, Eq. 2.1 e 2.3).
     4. Treinar com os 80% de registros.
     5. Testar nos 20% de registros.
     6. Avaliar com **Precision, Recall, MAE e MSE** (além de **F1, RMSE, NMAE, Acurácia, Taxa de Erro e Coberturas**), usando nota $\ge 4$ como critério de relevância (Livro Seção 7.4.1, p. 179).
     7. Repetir com diferentes quantidades de vizinhos (`k`) e comparar automaticamente os valores das métricas.

## Organização

A arquitetura foi separada em módulos pequenos e bem comentados para facilitar a leitura e a apresentação em sala:

- `main.py`: ponto de entrada enxuto (~90 linhas) com o roteiro das 6 seções e os argumentos de linha de comando.
- `avaliacao/apresentacao.py`: formatação das tabelas e relatórios exibidos no terminal (separado da lógica matemática).
- `avaliacao/classificacao.py`: matriz de confusão, Acurácia, Taxa de Erro, Precision, Recall e F-Measure.
- `avaliacao/erro.py`: cálculos de MAE, NMAE, MSE e RMSE.
- `avaliacao/ranking.py`: DCG, IDCG, NDCG, Half-Life Rank Score e Lift Index.
- `avaliacao/cobertura.py`: Esparsidade (Eq. 7.1), Hit Rate (Eq. 7.7), $U_{\text{cov}}$ (Eq. 7.13), $C_{\text{cov}}$ (Eq. 7.15) e $ILS$ (Eq. 7.16).
- `avaliacao/roc.py`: curva ROC por corte/limiar e cálculo de AUC.
- `avaliacao/conhecimento.py`: recomendação baseada em restrições e por similaridade (`LIB`/`MIB`/`CAT`) avaliadas em *Given 0*.
- `avaliacao/exemplos.py`: dados literais dos Slides 8 e 10 e da Tabela 7.4 do livro (Usuário 234).
- `avaliacao/dados.py`: leitura dos arquivos CSV em `data/`.
- `avaliacao/movielens.py`: Passos 1–2 do projeto — download com fallback SSL seguro, leitura e divisão 80/20 do MovieLens 1M.
- `avaliacao/colaborativo.py`: Passos 3–4 — recomendador colaborativo baseado em Pearson (Eq. 2.1) e *k* vizinhos (Eq. 2.3).
- `avaliacao/experimento.py`: Passos 5–7 — teste nos 20%, cálculo consolidado das métricas e comparação automática entre valores de `k`.
- `tests/test_avaliacao.py`: suíte com 19 testes unitários validando gabaritos dos slides, do livro e casos de borda.

## Apresentação do código

Consulte o [roteiro de apresentação](APRESENTACAO.md) para explicar a ordem de execução, cada módulo, suas funções, variáveis e resultados exibidos no terminal.

Consulte também o [relatório detalhado dos resultados](RELATORIO_RESULTADOS.md), com a interpretação das métricas dos exemplos e do experimento MovieLens 1M.
