"""Pacote modular de Métricas de Avaliação em Sistemas de Recomendação (Atividade 4).

Mapa rápido dos módulos (pensado para facilitar a apresentação):
  - classificacao.py : Matriz de Confusão, Precision, Recall, F1, Acurácia e Taxa de Erro
  - erro.py          : MAE, NMAE, MSE e RMSE
  - ranking.py       : DCG, IDCG, NDCG, Half-Life Rank Score e Lift Index
  - cobertura.py     : Esparsidade, Hit Rate, Ucov, Ccov e ILS (Livro Cap. 7)
  - roc.py           : Curva ROC e AUC
  - conhecimento.py  : Filtragem Baseada em Conhecimento sob protocolo Given 0 (Cap. 4 e 7)
  - movielens.py     : Passos 1–2 do MovieLens 1M (download, carga e divisão 80/20)
  - colaborativo.py  : Passos 3–4 (Pearson e predição User-Based k-NN)
  - experimento.py   : Passos 5–7 (teste nos 20%, métricas e comparação entre k vizinhos)
  - apresentacao.py  : Formatação das tabelas exibidas no terminal
"""

from .apresentacao import (
    exibir_experimento_movielens,
    exibir_secao_classificacao,
    exibir_secao_conhecimento,
    exibir_secao_erros,
    exibir_secao_ranking,
    exibir_secao_roc,
)
from .classificacao import (
    MatrizConfusao,
    ResumoClassificacao,
    avaliar_classificacao,
    calcular_acuracia,
    calcular_f_measure,
    calcular_precisao,
    calcular_recall,
    calcular_taxa_erro,
)
from .cobertura import (
    calcular_cobertura_catalogo,
    calcular_cobertura_usuarios,
    calcular_esparsidade,
    calcular_hit_rate,
    calcular_ils,
)
from .colaborativo import RecomendadorColaborativo
from .conhecimento import (
    SESSOES_CONHECIMENTO_PADRAO,
    Camera,
    ResultadoAvaliacaoConhecimento,
    SessaoConhecimento,
    avaliar_conhecimento_given_zero,
    carregar_catalogo_cameras,
    recomendar_por_restricoes,
    recomendar_por_similaridade,
    similaridade_entre_cameras,
)
from .dados import (
    ItemRanqueado,
    RegistroPredicao,
    carregar_predicoes_notas,
    carregar_rankings_usuarios,
)
from .erro import (
    ResumoErro,
    calcular_mae,
    calcular_mse,
    calcular_nmae,
    calcular_rmse,
    resumir_erros,
)
from .experimento import (
    ResultadoExperimento,
    ResumoBaseMovieLens,
    avaliar_recomendador,
    comparar_resultados_vizinhos,
    resumir_base_movielens,
)
from .movielens import (
    AvaliacaoFilme,
    baixar_movielens_1m,
    carregar_movielens_1m,
    dividir_treinamento_teste,
)
from .ranking import (
    PassoDCG,
    ResultadoRankScore,
    calcular_dcg,
    calcular_dcg_medio_usuarios,
    calcular_desconto_posicao,
    calcular_idcg,
    calcular_lift_index,
    calcular_ndcg,
    calcular_ndcg_medio_usuarios,
    calcular_rank_score_half_life,
    detalhar_dcg_posicoes,
)
from .roc import (
    PontoROC,
    calcular_auc_roc,
    calcular_curva_roc_ranking,
    calcular_fpr,
)

__all__ = [
    "AvaliacaoFilme",
    "Camera",
    "ItemRanqueado",
    "MatrizConfusao",
    "PassoDCG",
    "PontoROC",
    "RecomendadorColaborativo",
    "RegistroPredicao",
    "ResultadoAvaliacaoConhecimento",
    "ResultadoExperimento",
    "ResultadoRankScore",
    "ResumoBaseMovieLens",
    "ResumoClassificacao",
    "ResumoErro",
    "SESSOES_CONHECIMENTO_PADRAO",
    "SessaoConhecimento",
    "avaliar_classificacao",
    "avaliar_conhecimento_given_zero",
    "avaliar_recomendador",
    "baixar_movielens_1m",
    "calcular_acuracia",
    "calcular_auc_roc",
    "calcular_cobertura_catalogo",
    "calcular_cobertura_usuarios",
    "calcular_curva_roc_ranking",
    "calcular_dcg",
    "calcular_dcg_medio_usuarios",
    "calcular_desconto_posicao",
    "calcular_esparsidade",
    "calcular_f_measure",
    "calcular_fpr",
    "calcular_hit_rate",
    "calcular_idcg",
    "calcular_ils",
    "calcular_lift_index",
    "calcular_mae",
    "calcular_mse",
    "calcular_ndcg",
    "calcular_ndcg_medio_usuarios",
    "calcular_nmae",
    "calcular_precisao",
    "calcular_rank_score_half_life",
    "calcular_recall",
    "calcular_rmse",
    "calcular_taxa_erro",
    "carregar_catalogo_cameras",
    "carregar_movielens_1m",
    "carregar_predicoes_notas",
    "carregar_rankings_usuarios",
    "comparar_resultados_vizinhos",
    "detalhar_dcg_posicoes",
    "dividir_treinamento_teste",
    "exibir_experimento_movielens",
    "exibir_secao_classificacao",
    "exibir_secao_conhecimento",
    "exibir_secao_erros",
    "exibir_secao_ranking",
    "exibir_secao_roc",
    "recomendar_por_restricoes",
    "recomendar_por_similaridade",
    "resumir_base_movielens",
    "resumir_erros",
    "similaridade_entre_cameras",
]
