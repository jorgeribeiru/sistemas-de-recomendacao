"""Avaliação do recomendador colaborativo nos registros separados para teste."""

from dataclasses import dataclass
from collections.abc import Iterable

from .colaborativo import RecomendadorColaborativo
from .movielens import AvaliacaoFilme


@dataclass(frozen=True, slots=True)
class ResultadoExperimento:
    vizinhos: int
    quantidade: int
    mae: float
    mse: float
    precisao: float
    recall: float
    verdadeiros_positivos: int
    falsos_positivos: int
    falsos_negativos: int


def avaliar_recomendador(
    treinamento: Iterable[AvaliacaoFilme],
    teste: Iterable[AvaliacaoFilme],
    quantidades_vizinhos: Iterable[int] = (10, 20, 40),
    limite_relevancia: float = 4.0,
    min_comum: int = 2,
) -> list[ResultadoExperimento]:
    """Calcula MAE/MSE e Precision/Recall por limiar de relevância.

    Uma nota real ou prevista >= limite_relevancia conta como filme relevante.
    """
    ks = sorted(set(quantidades_vizinhos))
    if not ks or any(k < 1 for k in ks):
        raise ValueError("Informe quantidades de vizinhos positivas.")
    if not 1 <= limite_relevancia <= 5:
        raise ValueError("O limite de relevância deve estar entre 1 e 5.")

    avaliacao_teste = list(teste)
    if not avaliacao_teste:
        raise ValueError("A base de teste está vazia.")

    recomendador = RecomendadorColaborativo(treinamento, min_comum=min_comum)
    acumulados = {
        k: {
            "erro_absoluto": 0.0,
            "erro_quadratico": 0.0,
            "vp": 0,
            "fp": 0,
            "fn": 0,
        }
        for k in ks
    }

    for indice, avaliacao in enumerate(avaliacao_teste, start=1):
        previsoes = recomendador.prever_varios_k(
            avaliacao.usuario, avaliacao.filme, ks
        )
        real_relevante = avaliacao.nota >= limite_relevancia
        for k, previsto in previsoes.items():
            valores = acumulados[k]
            erro = avaliacao.nota - previsto
            valores["erro_absoluto"] += abs(erro)
            valores["erro_quadratico"] += erro**2
            previsto_relevante = previsto >= limite_relevancia
            if previsto_relevante and real_relevante:
                valores["vp"] += 1
            elif previsto_relevante:
                valores["fp"] += 1
            elif real_relevante:
                valores["fn"] += 1
        if indice % 50_000 == 0:
            print(f"  Registros de teste processados: {indice:,}/{len(avaliacao_teste):,}")

    total = len(avaliacao_teste)
    resultados = []
    for k in ks:
        valores = acumulados[k]
        vp, fp, fn = valores["vp"], valores["fp"], valores["fn"]
        resultados.append(
            ResultadoExperimento(
                vizinhos=k,
                quantidade=total,
                mae=valores["erro_absoluto"] / total,
                mse=valores["erro_quadratico"] / total,
                precisao=vp / (vp + fp) if vp + fp else 0.0,
                recall=vp / (vp + fn) if vp + fn else 0.0,
                verdadeiros_positivos=vp,
                falsos_positivos=fp,
                falsos_negativos=fn,
            )
        )
    return resultados


__all__ = ["ResultadoExperimento", "avaliar_recomendador"]
