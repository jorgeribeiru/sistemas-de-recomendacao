"""Métricas de ranking ponderado por posição (Slides 8–9 e Livro Seção 7.4.2).

Enquanto Precision e Recall tratam todos os itens recomendados com o mesmo peso,
as métricas deste módulo valorizam mais os acertos no topo da lista:
  - DCG / IDCG / NDCG (Slides 8 e 9)
  - Half-Life Utility Rank Score (Breese et al.; Livro Eq. 7.8–7.10)
  - Lift Index por decis (Ling & Li; Livro Eq. 7.11–7.12)
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, log2

# Re-exportação das métricas complementares para preservar compatibilidade de imports.
from .cobertura import (
    calcular_cobertura_catalogo,
    calcular_cobertura_usuarios,
    calcular_esparsidade,
    calcular_hit_rate,
    calcular_ils,
)


@dataclass(frozen=True)
class PassoDCG:
    """Memória de cálculo de uma posição p no ranking (conforme o Slide 8)."""

    posicao: int
    relevancia: float
    desconto: float
    ganho_descontado: float


def _validar_relevancias(
    relevancias: Sequence[float], k: int | None = None
) -> list[float]:
    """Recorta até a posição k (se informada) e garante valores finitos não negativos."""
    if k is not None and k < 1:
        raise ValueError("O corte k deve ser um inteiro positivo.")
    recorte = list(relevancias[:k] if k is not None else relevancias)
    if not recorte:
        raise ValueError("A lista de relevâncias não pode ser vazia.")
    if any(not isfinite(r) or r < 0 for r in recorte):
        raise ValueError("As relevâncias devem ser números finitos e não negativos.")
    return recorte


# ---------------------------------------------------------------------------
# 1. DCG, IDCG e NDCG (Slides 8 e 9)
# ---------------------------------------------------------------------------


def calcular_desconto_posicao(posicao: int) -> float:
    """Retorna o divisor posicional max(1, log2(p)) definido no Slide 8.

    - Posição 1 (log2(1) = 0) e posição 2 (log2(2) = 1): divisor = 1,0 (sem desconto).
    - A partir da posição 3: o divisor cresce com log2(p), reduzindo o ganho.
    """
    if posicao < 1:
        raise ValueError("A posição p no ranking deve começar em 1.")
    return max(1.0, log2(posicao))


def detalhar_dcg_posicoes(
    relevancias: Sequence[float], k: int | None = None
) -> list[PassoDCG]:
    """Calcula passo a passo o ganho descontado de cada posição (p = 1..P)."""
    recorte = _validar_relevancias(relevancias, k)
    passos: list[PassoDCG] = []
    for posicao, relevancia in enumerate(recorte, start=1):
        desconto = calcular_desconto_posicao(posicao)
        passos.append(
            PassoDCG(
                posicao=posicao,
                relevancia=relevancia,
                desconto=desconto,
                ganho_descontado=relevancia / desconto,
            )
        )
    return passos


def calcular_dcg(relevancias: Sequence[float], k: int | None = None) -> float:
    """Discounted Cumulative Gain: soma de w_p / max(1, log2(p)) até o corte k."""
    return sum(
        passo.ganho_descontado for passo in detalhar_dcg_posicoes(relevancias, k)
    )


def calcular_idcg(relevancias_ideais: Sequence[float], k: int | None = None) -> float:
    """Ideal DCG: maior DCG possível ao ordenar as relevâncias da maior para a menor."""
    if any(not isfinite(r) or r < 0 for r in relevancias_ideais):
        raise ValueError("As relevâncias ideais devem ser números finitos e não negativos.")
    ordenadas = sorted(relevancias_ideais, reverse=True)
    return calcular_dcg(ordenadas, k=k)


def calcular_ndcg(
    relevancias: Sequence[float],
    relevancias_ideais: Sequence[float] | None = None,
    k: int | None = None,
) -> float:
    """Normalized DCG (Slide 9): divide DCG por IDCG para obter escala [0, 1]."""
    dcg = calcular_dcg(relevancias, k=k)
    base_ideal = relevancias_ideais if relevancias_ideais is not None else relevancias
    idcg = calcular_idcg(base_ideal, k=k)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def calcular_dcg_medio_usuarios(
    rankings_por_usuario: Mapping[str, Sequence[float]], k: int | None = None
) -> float:
    """Média do DCG entre U usuários (somatório externo do Slide 8)."""
    if not rankings_por_usuario:
        raise ValueError("É necessário informar ao menos um usuário.")
    soma_dcg = sum(calcular_dcg(rel, k=k) for rel in rankings_por_usuario.values())
    return soma_dcg / len(rankings_por_usuario)


def calcular_ndcg_medio_usuarios(
    rankings_por_usuario: Mapping[str, Sequence[float]],
    ideais_por_usuario: Mapping[str, Sequence[float]] | None = None,
    k: int | None = None,
) -> float:
    """Média do NDCG entre U usuários."""
    if not rankings_por_usuario:
        raise ValueError("É necessário informar ao menos um usuário.")
    soma_ndcg = 0.0
    for usuario, rel in rankings_por_usuario.items():
        ideal = ideais_por_usuario[usuario] if ideais_por_usuario is not None else rel
        soma_ndcg += calcular_ndcg(rel, relevancias_ideais=ideal, k=k)
    return soma_ndcg / len(rankings_por_usuario)


# ---------------------------------------------------------------------------
# 2. Métricas de acurácia de ranking do livro (Cap. 7, Seção 7.4.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultadoRankScore:
    """Resultado do Half-Life Utility Rank Score (Breese et al.; Livro Eq. 7.8–7.10)."""

    rank_score: float
    rank_score_max: float
    normalizado: float


def calcular_rank_score_half_life(
    posicoes_acertos: Sequence[int],
    total_relevantes_teste: int,
    alfa: float = 10.0,
) -> ResultadoRankScore:
    """Half-Life Utility Rank Score (Breese et al.; Livro Eq. 7.8–7.10).

    Ideia: cada item relevante acertado na posição p contribui com utilidade
    1 / 2^((p - 1) / alfa). Na posição alfa + 1, a utilidade cai pela metade.
    Depois normalizamos dividindo pelo máximo possível (se todos os itens de
    teste ficassem nas primeiras posições 1, 2, ..., |testset_u|).
    """
    if not isfinite(alfa) or alfa <= 0:
        raise ValueError("O parâmetro de meia-vida alfa deve ser positivo e finito.")
    if total_relevantes_teste < 0:
        raise ValueError("total_relevantes_teste não pode ser negativo.")
    if any(p < 1 for p in posicoes_acertos):
        raise ValueError("As posições de acertos no ranking devem começar em 1.")
    if len(set(posicoes_acertos)) != len(posicoes_acertos):
        raise ValueError("As posições de acertos não devem conter duplicatas.")
    if len(posicoes_acertos) > total_relevantes_teste:
        raise ValueError(
            "O número de acertos não pode exceder total_relevantes_teste."
        )

    # Eq. 7.8: utilidade acumulada nas posições onde os acertos realmente ocorreram.
    rank_score = sum(1.0 / (2.0 ** ((pos - 1) / alfa)) for pos in posicoes_acertos)

    # Eq. 7.9: utilidade máxima se todos os relevantes ocupassem as primeiras posições.
    rank_score_max = sum(
        1.0 / (2.0 ** ((idx - 1) / alfa)) for idx in range(1, total_relevantes_teste + 1)
    )

    # Eq. 7.10: razão normalizada em [0, 1].
    normalizado = rank_score / rank_score_max if rank_score_max > 0 else 0.0
    return ResultadoRankScore(
        rank_score=rank_score,
        rank_score_max=rank_score_max,
        normalizado=normalizado,
    )


def calcular_lift_index(posicoes_acertos: Sequence[int], tamanho_lista: int) -> float:
    """Lift Index em 10 decis (Ling & Li; Livro Eq. 7.11–7.12).

    Divide a lista recomendada em 10 fatias iguais (decis) com pesos 1,0, 0,9,
    ..., 0,1 e calcula o peso médio dos acertos. Acertos no topo pesam mais.
    """
    if tamanho_lista < 1:
        raise ValueError("tamanho_lista deve ser um inteiro positivo.")
    if any(p < 1 or p > tamanho_lista for p in posicoes_acertos):
        raise ValueError("Cada posição de acerto deve estar entre 1 e tamanho_lista.")
    if len(set(posicoes_acertos)) != len(posicoes_acertos):
        raise ValueError("As posições de acertos não devem conter duplicatas.")
    if not posicoes_acertos:
        return 0.0

    soma_ponderada = 0.0
    for pos in posicoes_acertos:
        # Mapeia a posição 1..tamanho_lista para o decil 0..9.
        decil = min(9, ((pos - 1) * 10) // tamanho_lista)
        peso_decil = (10 - decil) / 10.0  # 1.0 no 1º decil até 0.1 no 10º decil
        soma_ponderada += peso_decil

    return soma_ponderada / len(posicoes_acertos)


__all__ = [
    "PassoDCG",
    "ResultadoRankScore",
    "calcular_cobertura_catalogo",
    "calcular_cobertura_usuarios",
    "calcular_dcg",
    "calcular_dcg_medio_usuarios",
    "calcular_desconto_posicao",
    "calcular_esparsidade",
    "calcular_hit_rate",
    "calcular_idcg",
    "calcular_ils",
    "calcular_lift_index",
    "calcular_ndcg",
    "calcular_ndcg_medio_usuarios",
    "calcular_rank_score_half_life",
    "detalhar_dcg_posicoes",
]
