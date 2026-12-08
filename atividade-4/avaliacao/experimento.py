"""Passos 5, 6 e 7 do Projeto MovieLens 1M: teste nos 20%, métricas e comparação de k.

Este módulo orquestra a avaliação offline sobre a partição de teste (20%):
  - Passo 5: prevê a nota de cada registro de teste usando o modelo treinado nos 80%;
  - Passo 6: calcula Precision, Recall, MAE e MSE (além de F1, RMSE, NMAE, Acurácia,
             Taxa de Erro e Coberturas) reutilizando os módulos ``classificacao.py``
             e ``cobertura.py``;
  - Passo 7: compara vários valores de vizinhos ``k`` (ex.: 10, 20, 40) e destaca o
             melhor ``k`` em cada métrica.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import sqrt

from .classificacao import (
    MatrizConfusao,
    calcular_acuracia,
    calcular_f_measure,
    calcular_precisao,
    calcular_recall,
    calcular_taxa_erro,
)
from .cobertura import calcular_esparsidade
from .colaborativo import RecomendadorColaborativo
from .movielens import AvaliacaoFilme


@dataclass(frozen=True, slots=True)
class ResumoBaseMovieLens:
    """Caracterização da base de avaliações segundo o Livro (Tabela 7.2 e Eq. 7.1)."""

    total_avaliacoes: int
    total_treino: int
    total_teste: int
    usuarios_unicos: int
    filmes_unicos: int
    esparsidade: float

    @property
    def proporcao_treino(self) -> float:
        return self.total_treino / self.total_avaliacoes

    @property
    def proporcao_teste(self) -> float:
        return self.total_teste / self.total_avaliacoes


@dataclass(frozen=True, slots=True)
class ResultadoExperimento:
    """Consolida todas as métricas de um valor específico de vizinhos k."""

    vizinhos: int
    quantidade: int
    mae: float
    mse: float
    precisao: float
    recall: float
    verdadeiros_positivos: int
    falsos_positivos: int
    falsos_negativos: int
    verdadeiros_negativos: int = 0
    rmse: float = 0.0
    nmae: float = 0.0
    f1: float = 0.0
    acuracia: float = 0.0
    taxa_erro: float = 0.0
    cobertura_vizinhos: float = 0.0
    cobertura_usuarios: float = 0.0
    cobertura_catalogo: float = 0.0


def resumir_base_movielens(
    treinamento: Sequence[AvaliacaoFilme],
    teste: Sequence[AvaliacaoFilme],
) -> ResumoBaseMovieLens:
    """Calcula |U|, |I|, |R|, proporções 80/20 e esparsidade da base (Eq. 7.1)."""
    total = len(treinamento) + len(teste)
    if total == 0:
        raise ValueError("As bases de treinamento e teste estão vazias.")

    usuarios: set[str] = set()
    filmes: set[str] = set()
    for av in treinamento:
        usuarios.add(av.usuario)
        filmes.add(av.filme)
    for av in teste:
        usuarios.add(av.usuario)
        filmes.add(av.filme)

    esparsidade = calcular_esparsidade(total, len(usuarios), len(filmes))
    return ResumoBaseMovieLens(
        total_avaliacoes=total,
        total_treino=len(treinamento),
        total_teste=len(teste),
        usuarios_unicos=len(usuarios),
        filmes_unicos=len(filmes),
        esparsidade=esparsidade,
    )


def avaliar_recomendador(
    treinamento: Iterable[AvaliacaoFilme],
    teste: Iterable[AvaliacaoFilme],
    quantidades_vizinhos: Iterable[int] = (10, 20, 40),
    limite_relevancia: float = 4.0,
    min_comum: int = 2,
    nota_min: float = 1.0,
    nota_max: float = 5.0,
    mostrar_progresso: bool = True,
) -> list[ResultadoExperimento]:
    """Executa os Passos 4, 5 e 6 para todos os valores de k em uma única varredura.

    Critério de relevância (Livro Seção 7.4.1, p. 179):
      - Filme relevante: nota real >= ``limite_relevancia`` (padrão 4.0)
      - Filme recomendado: nota prevista >= ``limite_relevancia``
    """
    ks = sorted(set(quantidades_vizinhos))
    if not ks or any(k < 1 for k in ks):
        raise ValueError("Informe quantidades de vizinhos positivas.")
    if not nota_min <= limite_relevancia <= nota_max:
        raise ValueError(
            f"O limite de relevância deve estar entre {nota_min} e {nota_max}."
        )
    if nota_max <= nota_min:
        raise ValueError("nota_max deve ser maior que nota_min.")

    lista_treino = list(treinamento)
    avaliacao_teste = list(teste)
    if not avaliacao_teste:
        raise ValueError("A base de teste está vazia.")

    # Passo 4: treina o modelo colaborativo somente com os 80% de treinamento.
    recomendador = RecomendadorColaborativo(lista_treino, min_comum=min_comum)

    # Identifica o conjunto de usuários no teste e o catálogo completo para Ucov/Ccov.
    usuarios_teste: set[str] = set()
    catalogo_filmes: set[str] = set(recomendador.usuarios_por_filme.keys())
    for av in avaliacao_teste:
        usuarios_teste.add(av.usuario)
        catalogo_filmes.add(av.filme)

    acumulados = {
        k: {
            "erro_absoluto": 0.0,
            "erro_quadratico": 0.0,
            "vp": 0,
            "fp": 0,
            "fn": 0,
            "vn": 0,
            "com_vizinhos": 0,
            "usuarios_recomendados": set(),
            "filmes_recomendados": set(),
        }
        for k in ks
    }

    # Passo 5: percorre cada avaliação oculta dos 20% de teste e prevê a nota.
    for indice, avaliacao in enumerate(avaliacao_teste, start=1):
        previsoes = recomendador.prever_varios_k_detalhado(
            avaliacao.usuario, avaliacao.filme, ks
        )
        real_relevante = avaliacao.nota >= limite_relevancia

        for k, (previsto, usados) in previsoes.items():
            valores = acumulados[k]

            # Acumula erro absoluto (para MAE/NMAE) e erro quadrático (para MSE/RMSE).
            erro = avaliacao.nota - previsto
            valores["erro_absoluto"] += abs(erro)
            valores["erro_quadratico"] += erro**2
            if usados > 0:
                valores["com_vizinhos"] += 1

            # Classifica o registro na matriz de confusão (VP, FP, FN ou VN).
            previsto_relevante = previsto >= limite_relevancia
            if previsto_relevante:
                valores["usuarios_recomendados"].add(avaliacao.usuario)
                valores["filmes_recomendados"].add(avaliacao.filme)

            if previsto_relevante and real_relevante:
                valores["vp"] += 1
            elif previsto_relevante:
                valores["fp"] += 1
            elif real_relevante:
                valores["fn"] += 1
            else:
                valores["vn"] += 1

        if mostrar_progresso and indice % 50_000 == 0:
            print(
                f"  Registros de teste processados: {indice:,}/{len(avaliacao_teste):,}"
            )

    # Passo 6: consolida MAE, MSE, RMSE, NMAE, Precision, Recall, F1, Acurácia e Coberturas.
    total = len(avaliacao_teste)
    faixa_notas = nota_max - nota_min
    total_usuarios_teste = len(usuarios_teste)
    total_catalogo = len(catalogo_filmes)

    resultados: list[ResultadoExperimento] = []
    for k in ks:
        valores = acumulados[k]
        matriz = MatrizConfusao(
            vp=valores["vp"],
            fp=valores["fp"],
            fn=valores["fn"],
            vn=valores["vn"],
        )
        mae = valores["erro_absoluto"] / total
        mse = valores["erro_quadratico"] / total
        rmse = sqrt(mse)
        nmae = mae / faixa_notas
        precisao = (
            calcular_precisao(matriz.vp, matriz.fp)
            if matriz.total_recuperados > 0
            else 0.0
        )
        recall = (
            calcular_recall(matriz.vp, matriz.fn)
            if matriz.total_relevantes > 0
            else 0.0
        )
        f1 = calcular_f_measure(precisao, recall)
        acuracia = calcular_acuracia(matriz.vp, matriz.vn, matriz.fp, matriz.fn)
        taxa_erro = calcular_taxa_erro(matriz.vp, matriz.vn, matriz.fp, matriz.fn)

        resultados.append(
            ResultadoExperimento(
                vizinhos=k,
                quantidade=total,
                mae=mae,
                mse=mse,
                precisao=precisao,
                recall=recall,
                verdadeiros_positivos=matriz.vp,
                falsos_positivos=matriz.fp,
                falsos_negativos=matriz.fn,
                verdadeiros_negativos=matriz.vn,
                rmse=rmse,
                nmae=nmae,
                f1=f1,
                acuracia=acuracia,
                taxa_erro=taxa_erro,
                cobertura_vizinhos=valores["com_vizinhos"] / total,
                cobertura_usuarios=(
                    len(valores["usuarios_recomendados"]) / total_usuarios_teste
                    if total_usuarios_teste
                    else 0.0
                ),
                cobertura_catalogo=(
                    len(valores["filmes_recomendados"]) / total_catalogo
                    if total_catalogo
                    else 0.0
                ),
            )
        )
    return resultados


def comparar_resultados_vizinhos(
    resultados: Sequence[ResultadoExperimento],
) -> dict[str, ResultadoExperimento]:
    """Passo 7: aponta qual número de vizinhos k venceu em cada métrica avaliada."""
    if not resultados:
        raise ValueError("Informe ao menos um resultado para comparação.")
    return {
        "menor_mae": min(resultados, key=lambda r: (r.mae, r.vizinhos)),
        "menor_mse": min(resultados, key=lambda r: (r.mse, r.vizinhos)),
        "menor_rmse": min(resultados, key=lambda r: (r.rmse, r.vizinhos)),
        "maior_precisao": max(resultados, key=lambda r: (r.precisao, -r.vizinhos)),
        "maior_recall": max(resultados, key=lambda r: (r.recall, -r.vizinhos)),
        "maior_f1": max(resultados, key=lambda r: (r.f1, -r.vizinhos)),
    }


__all__ = [
    "ResultadoExperimento",
    "ResumoBaseMovieLens",
    "avaliar_recomendador",
    "comparar_resultados_vizinhos",
    "resumir_base_movielens",
]
