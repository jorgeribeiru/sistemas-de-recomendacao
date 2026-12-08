"""Passos 3 e 4 do Projeto MovieLens 1M: recomendador colaborativo (User-Based k-NN).

Implementa o algoritmo clássico do Capítulo 2 do livro (Jannach et al., pp. 13–16):
  1. Treinamento (80%): constrói a matriz esparsa usuário -> {filme: nota},
     o índice invertido filme -> [usuários] e a média de notas de cada usuário.
  2. Similaridade (Eq. 2.1): correlação de Pearson entre dois usuários nos filmes
     avaliados em comum (varia de -1 a +1 e elimina o viés de usuários mais rigorosos
     ou mais generosos).
  3. Predição (Eq. 2.3): parte da média do usuário ativo e soma a média ponderada
     dos desvios dos k vizinhos positivos mais próximos:
         pred(a, p) = r_a + sum(sim(a, b) * (r_{b,p} - r_b)) / sum(sim(a, b))
"""

from collections.abc import Iterable
from functools import lru_cache
from heapq import nlargest
from math import sqrt

from .movielens import AvaliacaoFilme


class RecomendadorColaborativo:
    """Recomendador colaborativo baseado em usuários (Pearson + k vizinhos positivos)."""

    def __init__(self, treinamento: Iterable[AvaliacaoFilme], min_comum: int = 2):
        """Passo 4: treina o recomendador indexando somente os 80% de treinamento."""
        if min_comum < 2:
            raise ValueError("min_comum deve ser pelo menos 2.")

        self.min_comum = min_comum
        self.notas: dict[str, dict[str, float]] = {}
        self.usuarios_por_filme: dict[str, list[str]] = {}
        soma_notas = 0.0
        quantidade = 0

        # Constrói a matriz esparsa por usuário e o índice invertido por filme.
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

        # Pré-calcula a média r_u de cada usuário e a média global (fallback para cold-start).
        self.medias_usuario = {
            usuario: sum(notas.values()) / len(notas)
            for usuario, notas in self.notas.items()
        }
        self.media_geral = soma_notas / quantidade

        # Ordenar IDs garante desempate determinístico na escolha dos vizinhos.
        for usuarios in self.usuarios_por_filme.values():
            usuarios.sort()

    @lru_cache(maxsize=300_000)
    def _pearson_em_cache(self, usuario_a: str, usuario_b: str) -> float:
        """Calcula a correlação de Pearson (Eq. 2.1) nos filmes avaliados por ambos."""
        notas_a = self.notas[usuario_a]
        notas_b = self.notas[usuario_b]

        # Interseção partindo do usuário com menos filmes deixa a busca mais rápida.
        if len(notas_a) > len(notas_b):
            notas_a, notas_b = notas_b, notas_a
        em_comum = notas_a.keys() & notas_b.keys()
        if len(em_comum) < self.min_comum:
            return 0.0

        # Centraliza as notas pela média nos itens em comum para comparar o padrão de gosto.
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
        """Consulta Pearson aproveitando simetria: sim(a, b) == sim(b, a)."""
        if usuario_a == usuario_b:
            return 1.0
        primeiro, segundo = sorted((usuario_a, usuario_b))
        return self._pearson_em_cache(primeiro, segundo)

    def prever(self, usuario: str, filme: str, k: int) -> float:
        """Prevê a nota de um usuário para um filme usando até k vizinhos positivos."""
        return self.prever_varios_k(usuario, filme, (k,))[k]

    def prever_varios_k_detalhado(
        self, usuario: str, filme: str, quantidades_vizinhos: Iterable[int]
    ) -> dict[int, tuple[float, int]]:
        """Prevê a nota para vários valores de k reaproveitando as mesmas similaridades.

        Retorna ``{k: (nota_prevista, qtd_vizinhos_usados)}`` para medir também
        quantas previsões contaram com vizinhos reais vs. fallback na média.
        """
        ks = sorted(set(quantidades_vizinhos))
        if not ks or any(k < 1 for k in ks):
            raise ValueError("Informe quantidades de vizinhos positivas.")

        media_usuario = self.medias_usuario.get(usuario, self.media_geral)
        usuarios_do_filme = self.usuarios_por_filme.get(filme, ())

        # 1) Busca todos os vizinhos com similaridade de Pearson positiva que avaliaram o filme.
        candidatos: list[tuple[float, str]] = []
        if usuario in self.notas:
            for outro_usuario in usuarios_do_filme:
                if outro_usuario == usuario:
                    continue
                sim = self.similaridade(usuario, outro_usuario)
                if sim > 0:
                    candidatos.append((sim, outro_usuario))

        # 2) Seleciona os até max(k) vizinhos mais parecidos de uma única vez.
        vizinhos = nlargest(ks[-1], candidatos, key=lambda item: item[0])

        # 3) Aplica a Equação 2.3 do livro para cada k solicitado (ex.: 10, 20 e 40).
        previsoes: dict[int, tuple[float, int]] = {}
        for k in ks:
            selecionados = vizinhos[:k]
            soma_similaridades = sum(sim for sim, _ in selecionados)

            if not soma_similaridades:
                # Sem vizinho positivo disponível: recorre à média do próprio usuário.
                previsao = media_usuario
                usados = 0
            else:
                desvio_ponderado = sum(
                    sim * (self.notas[outro][filme] - self.medias_usuario[outro])
                    for sim, outro in selecionados
                )
                previsao = media_usuario + desvio_ponderado / soma_similaridades
                usados = len(selecionados)

            # Mantém a nota prevista dentro da escala válida do MovieLens [1, 5].
            previsoes[k] = (max(1.0, min(5.0, previsao)), usados)
        return previsoes

    def prever_varios_k(
        self, usuario: str, filme: str, quantidades_vizinhos: Iterable[int]
    ) -> dict[int, float]:
        """Calcula a mesma previsão para vários k, devolvendo apenas {k: nota_prevista}."""
        detalhes = self.prever_varios_k_detalhado(usuario, filme, quantidades_vizinhos)
        return {k: nota for k, (nota, _usados) in detalhes.items()}


__all__ = ["RecomendadorColaborativo"]
