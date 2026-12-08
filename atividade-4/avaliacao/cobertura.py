"""Métricas de base de dados, cobertura, acertos e diversidade (Livro Cap. 7).

Módulo dedicado às métricas complementares à acurácia apresentadas em
Jannach et al. (2011), Capítulo 7:
  - Esparsidade da matriz usuário-item (Eq. 7.1, p. 169)
  - Hit Rate — proporção de usuários com ao menos 1 acerto (Eq. 7.7, p. 181)
  - User Coverage / Ucov — fração de usuários atendidos (Eq. 7.13–7.14, p. 183)
  - Catalog Coverage / Ccov — fração do catálogo recomendada (Eq. 7.15, p. 183)
  - Intra-List Similarity / ILS — diversidade da lista (Eq. 7.16, p. 183)
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from math import isfinite


def calcular_esparsidade(
    num_avaliacoes: int, num_usuarios: int, num_itens: int
) -> float:
    """Calcula a esparsidade da matriz usuário-item (Livro Eq. 7.1).

    Fórmula:
        sparsity = 1 - |R| / (|I| * |U|)

    Quanto mais próxima de 1 (100%), mais células vazias existem na matriz
    (no MovieLens 1M, cerca de 95,5% a 95,8% das combinações não têm nota).
    """
    if num_usuarios <= 0 or num_itens <= 0:
        raise ValueError("Número de usuários e de itens devem ser positivos.")

    capacidade_total = num_usuarios * num_itens
    if num_avaliacoes < 0 or num_avaliacoes > capacidade_total:
        raise ValueError("num_avaliacoes deve estar entre 0 e |U| * |I|.")

    densidade = num_avaliacoes / capacidade_total
    return 1.0 - densidade


def calcular_hit_rate(acertos_por_usuario: Mapping[str, int]) -> float:
    """Calcula o Hit Rate médio (Livro Eq. 7.7).

    Para cada usuário u, vale 1 se houve pelo menos um item relevante
    recomendado (hits_u > 0) e 0 caso contrário. A métrica é a média entre
    todos os usuários avaliados.
    """
    if not acertos_por_usuario:
        raise ValueError("É necessário informar ao menos um usuário.")
    if any(acertos < 0 for acertos in acertos_por_usuario.values()):
        raise ValueError("A quantidade de acertos por usuário não pode ser negativa.")

    usuarios_com_acerto = sum(
        1 for acertos in acertos_por_usuario.values() if acertos > 0
    )
    return usuarios_com_acerto / len(acertos_por_usuario)


def calcular_cobertura_usuarios(
    recomendacoes_por_usuario: Mapping[str, Sequence[str]],
) -> float:
    """Calcula a Cobertura de Usuários — Ucov (Livro Eq. 7.13–7.14).

    Mede a fração de usuários que receberam uma lista de recomendação não vazia.
    É essencial em sistemas baseados em restrições, onde conflitos podem deixar
    usuários sem nenhuma recomendação.
    """
    if not recomendacoes_por_usuario:
        raise ValueError("É necessário informar ao menos um usuário.")

    usuarios_atendidos = sum(
        1 for lista in recomendacoes_por_usuario.values() if len(lista) > 0
    )
    return usuarios_atendidos / len(recomendacoes_por_usuario)


def calcular_cobertura_catalogo(
    recomendacoes_por_usuario: Mapping[str, Sequence[str]],
    catalogo: Iterable[str],
) -> float:
    """Calcula a Cobertura de Catálogo — Ccov (Livro Eq. 7.15).

    Mede qual fração de itens distintos do catálogo apareceu em pelo menos uma
    recomendação. Ajuda a detectar se o sistema só recomenda itens populares.
    """
    itens_catalogo = set(catalogo)
    if not itens_catalogo:
        raise ValueError("O catálogo não pode ser vazio.")

    # Reúne todos os itens recomendados ao menos uma vez em todas as sessões.
    itens_recomendados: set[str] = set()
    for lista in recomendacoes_por_usuario.values():
        itens_recomendados.update(lista)

    return len(itens_recomendados & itens_catalogo) / len(itens_catalogo)


def calcular_ils(
    itens_recomendados: Sequence[str],
    funcao_similaridade: Callable[[str, str], float],
) -> float:
    """Calcula a Intra-List Similarity — ILS (Ziegler et al.; Livro Eq. 7.16).

    Fórmula:
        ILS_u = (1 / 2) * soma_{i in rec} soma_{j in rec, j != i} sim(i, j)

    Quanto MENOR o valor de ILS, mais diversa é a lista recomendada (itens menos
    parecidos entre si).
    """
    n = len(itens_recomendados)
    if n < 2:
        return 0.0

    soma_similaridades = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                sim = funcao_similaridade(itens_recomendados[i], itens_recomendados[j])
                if not isfinite(sim):
                    raise ValueError("A similaridade entre itens deve ser finita.")
                soma_similaridades += sim

    return soma_similaridades / 2.0


__all__ = [
    "calcular_cobertura_catalogo",
    "calcular_cobertura_usuarios",
    "calcular_esparsidade",
    "calcular_hit_rate",
    "calcular_ils",
]
