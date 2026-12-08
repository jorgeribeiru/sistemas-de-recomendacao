"""Ponto de entrada enxuto da Atividade 4 — roteiro completo de apresentação.

Execute na raiz do repositório:
  - Exemplos didáticos (Slides + Livro + Conhecimento):
      python atividade-4/main.py
  - Incluindo o Projeto MovieLens 1M (80% treino / 20% teste):
      python atividade-4/main.py --movielens --vizinhos 10 20 40
  - Caso sua rede/ambiente bloqueie a cadeia de certificados SSL do download:
      python atividade-4/main.py --movielens --sem-verificar-ssl
"""

import argparse
import sys

from avaliacao.apresentacao import (
    exibir_experimento_movielens,
    exibir_secao_classificacao,
    exibir_secao_conhecimento,
    exibir_secao_erros,
    exibir_secao_ranking,
    exibir_secao_roc,
)
from avaliacao.movielens import PASTA_MOVIELENS_1M, carregar_movielens_1m


def criar_parser() -> argparse.ArgumentParser:
    """Configura os argumentos de linha de comando para a apresentação."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--movielens",
        action="store_true",
        help="executa também o experimento real com a base MovieLens 1M",
    )
    parser.add_argument(
        "--vizinhos",
        type=int,
        nargs="+",
        default=[10, 20, 40],
        metavar="K",
        help="quantidades de vizinhos k para comparar (padrão: 10 20 40)",
    )
    parser.add_argument(
        "--limiar",
        type=float,
        default=4.0,
        help="nota mínima para considerar um filme relevante/recomendado (padrão: 4.0)",
    )
    parser.add_argument(
        "--semente",
        type=int,
        default=42,
        help="semente aleatória da divisão 80%% treino / 20%% teste (padrão: 42)",
    )
    parser.add_argument(
        "--sem-verificar-ssl",
        action="store_true",
        help="desabilita verificação TLS somente no download do MovieLens se o ambiente estiver sem CA",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Executa as 6 seções na ordem exata do roteiro de apresentação."""
    argumentos = criar_parser().parse_args([] if argv is None else argv)

    # 1. Classificação: Matriz de Confusão, Precision, Recall, F1, Acurácia (Slide 10)
    exibir_secao_classificacao()

    # 2. Erro de predição de notas: MAE, NMAE, MSE e RMSE (Slides 5–7; Livro Eq. 7.2–7.3)
    exibir_secao_erros()

    # 3. Ranking ponderado: DCG/NDCG (Slides 8–9) + Usuário 234 do Livro (Tabela 7.4)
    exibir_secao_ranking()

    # 4. Curva ROC e Área sob a Curva — AUC (Slide 9)
    exibir_secao_roc()

    # 5. Filtragem Baseada em Conhecimento sob protocolo Given 0 (Livro Cap. 4 e Cap. 7)
    exibir_secao_conhecimento()

    # 6. Projeto MovieLens 1M: download, split 80/20, Pearson k-NN e comparação de k
    if argumentos.movielens:
        return exibir_experimento_movielens(
            quantidades_vizinhos=argumentos.vizinhos,
            limite_relevancia=argumentos.limiar,
            semente=argumentos.semente,
            verificar_ssl=not argumentos.sem_verificar_ssl,
            pasta_dados=PASTA_MOVIELENS_1M,
            carregador=carregar_movielens_1m,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
