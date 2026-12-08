"""Recomendação colaborativa por usuário, com Pearson e vizinhos mais próximos."""

from collections.abc import Iterable
from functools import lru_cache
from heapq import nlargest
from math import sqrt

from .movielens import AvaliacaoFilme


class RecomendadorColaborativo:
    """Prevê notas pela média do usuário e pelos desvios dos vizinhos positivos."""

    def __init__(self, treinamento: Iterable[AvaliacaoFilme], min_comum: int = 2):
        if min_comum < 2:
            raise ValueError("min_comum deve ser pelo menos 2.")
        self.min_comum = min_comum
        self.notas: dict[str, dict[str, float]] = {}
        self.usuarios_por_filme: dict[str, list[str]] = {}
        soma_notas = 0.0
        quantidade = 0

        for avaliacao in treinamento:
            linha = self.notas.setdefault(avaliacao.usuario, {})
            if avaliacao.filme in linha:
                raise ValueError(
                    f"Avaliação duplicada para usuário/filme: "
                    f"{avaliacao.usuario}/{avaliacao.filme}."
                )
            linha[avaliacao.filme] = avaliacao.nota
            self.usuarios_por_filme.setdefault(avaliacao.filme, []).append(
                avaliacao.usuario
            )
            soma_notas += avaliacao.nota
            quantidade += 1

        if quantidade == 0:
            raise ValueError("A base de treinamento está vazia.")
        self.medias_usuario = {
            usuario: sum(notas.values()) / len(notas)
            for usuario, notas in self.notas.items()
        }
        self.media_geral = soma_notas / quantidade

        # IDs ordenados deixam os empates de similaridade reprodutíveis.
        for usuarios in self.usuarios_por_filme.values():
            usuarios.sort()

    @lru_cache(maxsize=300_000)
    def _pearson_em_cache(self, usuario_a: str, usuario_b: str) -> float:
        """Calcula Pearson nos filmes avaliados em comum pelos dois usuários."""
        notas_a = self.notas[usuario_a]
        notas_b = self.notas[usuario_b]
        if len(notas_a) > len(notas_b):
            notas_a, notas_b = notas_b, notas_a
        em_comum = notas_a.keys() & notas_b.keys()
        if len(em_comum) < self.min_comum:
            return 0.0

        valores_a = [notas_a[filme] for filme in em_comum]
        valores_b = [notas_b[filme] for filme in em_comum]
        media_a = sum(valores_a) / len(valores_a)
        media_b = sum(valores_b) / len(valores_b)
        numerador = sum(
            (nota_a - media_a) * (nota_b - media_b)
            for nota_a, nota_b in zip(valores_a, valores_b)
        )
        soma_quadrados_a = sum((nota - media_a) ** 2 for nota in valores_a)
        soma_quadrados_b = sum((nota - media_b) ** 2 for nota in valores_b)
        denominador = sqrt(soma_quadrados_a * soma_quadrados_b)
        if denominador == 0:
            return 0.0
        return max(-1.0, min(1.0, numerador / denominador))

    def similaridade(self, usuario_a: str, usuario_b: str) -> float:
        """Consulta Pearson com cache simétrico para não repetir os cálculos."""
        if usuario_a == usuario_b:
            return 1.0
        primeiro, segundo = sorted((usuario_a, usuario_b))
        return self._pearson_em_cache(primeiro, segundo)

    def prever_varios_k(
        self, usuario: str, filme: str, quantidades_vizinhos: Iterable[int]
    ) -> dict[int, float]:
        """Calcula a mesma previsão para vários k, reaproveitando as similaridades."""
        ks = sorted(set(quantidades_vizinhos))
        if not ks or any(k < 1 for k in ks):
            raise ValueError("Informe quantidades de vizinhos positivas.")

        media_usuario = self.medias_usuario.get(usuario, self.media_geral)
        usuarios_do_filme = self.usuarios_por_filme.get(filme, ())
        candidatos = []
        if usuario in self.notas:
            for outro_usuario in usuarios_do_filme:
                if outro_usuario == usuario:
                    continue
                similaridade = self.similaridade(usuario, outro_usuario)
                if similaridade > 0:
                    candidatos.append((similaridade, outro_usuario))

        vizinhos = nlargest(ks[-1], candidatos, key=lambda item: item[0])
        previsoes = {}
        for k in ks:
            selecionados = vizinhos[:k]
            soma_similaridades = sum(sim for sim, _ in selecionados)
            if not soma_similaridades:
                previsao = media_usuario
            else:
                desvio_ponderado = sum(
                    sim
                    * (self.notas[outro][filme] - self.medias_usuario[outro])
                    for sim, outro in selecionados
                )
                previsao = media_usuario + desvio_ponderado / soma_similaridades
            previsoes[k] = max(1.0, min(5.0, previsao))
        return previsoes


__all__ = ["RecomendadorColaborativo"]
