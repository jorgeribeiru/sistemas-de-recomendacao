"""Métricas de classificação e recuperação de itens (Slides 2–4, 10; Livro Cap. 7).

Este módulo reúne a Matriz de Confusão e as cinco métricas clássicas de
classificação binária usadas para avaliar se um recomendador acertou os itens
relevantes para o usuário:
  - Acurácia e Taxa de Erro (Slides 2 e 4)
  - Precision / Precisão: "do que eu recomendei, quanto era relevante?" (Slides 3–4; Eq. 7.4)
  - Recall / Revocação:   "de tudo que era relevante, quanto eu recuperei?" (Slides 3–4; Eq. 7.5)
  - F-Measure (F1):       média harmônica entre Precision e Recall (Slide 3; Eq. 7.6)
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class MatrizConfusao:
    """Tabela 2x2 comparando o que o sistema recomendou com o que é relevante (Slide 4).

    +----------------+--------------------------+--------------------------+
    |                | Relevante                | Não relevante            |
    +----------------+--------------------------+--------------------------+
    | Recuperado     | Verdadeiro Positivo (VP) | Falso Positivo (FP)      |
    | Não recuperado | Falso Negativo (FN)      | Verdadeiro Negativo (VN) |
    +----------------+--------------------------+--------------------------+
    """

    vp: int  # Verdadeiro Positivo: recomendou e o usuário realmente gostou
    fp: int  # Falso Positivo: recomendou, mas não era relevante
    fn: int  # Falso Negativo: era relevante, mas o sistema deixou de fora
    vn: int = 0  # Verdadeiro Negativo: não era relevante e não foi recomendado

    def __post_init__(self) -> None:
        if any(valor < 0 for valor in (self.vp, self.fp, self.fn, self.vn)):
            raise ValueError("As contagens da matriz de confusão não podem ser negativas.")

    @property
    def total_recuperados(self) -> int:
        """Total de itens recomendados pelo sistema (VP + FP)."""
        return self.vp + self.fp

    @property
    def total_relevantes(self) -> int:
        """Total de itens realmente relevantes na base (VP + FN)."""
        return self.vp + self.fn

    @property
    def total_nao_relevantes(self) -> int:
        """Total de itens não relevantes na base (FP + VN)."""
        return self.fp + self.vn

    @property
    def total_documentos(self) -> int:
        """Tamanho total do universo avaliado (VP + VN + FP + FN)."""
        return self.vp + self.vn + self.fp + self.fn

    @classmethod
    def de_resultados_binarios(
        cls,
        relevancias_recuperadas: Sequence[int | bool],
        total_relevantes: int,
        total_catalogo: int | None = None,
    ) -> "MatrizConfusao":
        """Monta a matriz a partir de uma lista binária (1 = relevante, 0 = não relevante).

        Usado no Exercício do Slide 10, onde cada quadrado da figura é verde (1)
        ou vermelho (0) e conhecemos o total de relevantes na base (20).
        """
        for valor in relevancias_recuperadas:
            if valor not in (0, 1, False, True):
                raise ValueError("Os indicadores de relevância binária devem ser 0 ou 1.")

        # Conta acertos (VP) e erros de recomendação (FP) na lista retornada.
        vp = sum(1 for valor in relevancias_recuperadas if valor)
        fp = len(relevancias_recuperadas) - vp

        if total_relevantes < vp:
            raise ValueError(
                "total_relevantes não pode ser menor que os relevantes recuperados (VP)."
            )
        # O que era relevante e não apareceu na lista vira Falso Negativo (FN).
        fn = total_relevantes - vp

        # VN só existe quando conhecemos o tamanho completo do catálogo.
        if total_catalogo is None:
            vn = 0
        else:
            vn = total_catalogo - (vp + fp + fn)
            if vn < 0:
                raise ValueError(
                    "total_catalogo é insuficiente para acomodar VP + FP + FN."
                )
        return cls(vp=vp, fp=fp, fn=fn, vn=vn)

    @classmethod
    def de_conjuntos(
        cls,
        itens_recuperados: Iterable[str],
        itens_relevantes: Iterable[str],
        catalogo_completo: Iterable[str] | None = None,
    ) -> "MatrizConfusao":
        """Monta a matriz comparando conjuntos de IDs recomendados e relevantes."""
        rec = set(itens_recuperados)
        rel = set(itens_relevantes)

        vp = len(rec & rel)  # Interseção: recomendou e acertou
        fp = len(rec - rel)  # Recomendou, mas não estava nos relevantes
        fn = len(rel - rec)  # Era relevante, mas não foi recomendado

        if catalogo_completo is None:
            vn = 0
        else:
            cat = set(catalogo_completo)
            if not (rec <= cat and rel <= cat):
                raise ValueError(
                    "Itens recuperados e relevantes devem pertencer ao catálogo completo."
                )
            vn = len(cat - (rec | rel))
        return cls(vp=vp, fp=fp, fn=fn, vn=vn)


def calcular_acuracia(vp: int, vn: int, fp: int, fn: int) -> float:
    """Acurácia (Slides 2 e 4): (VP + VN) / (VP + VN + FP + FN)."""
    total = vp + vn + fp + fn
    if total <= 0:
        raise ValueError("O total de documentos deve ser maior que zero.")
    return (vp + vn) / total


def calcular_taxa_erro(vp: int, vn: int, fp: int, fn: int) -> float:
    """Taxa de Erro (Slides 2 e 4): (FP + FN) / (VP + VN + FP + FN) = 1 - Acurácia."""
    total = vp + vn + fp + fn
    if total <= 0:
        raise ValueError("O total de documentos deve ser maior que zero.")
    return (fp + fn) / total


def calcular_precisao(vp: int, fp: int) -> float:
    """Precision (Slides 3 e 4; Livro Eq. 7.4): VP / (VP + FP)."""
    recuperados = vp + fp
    if recuperados <= 0:
        raise ValueError(
            "Não é possível calcular Precision sem itens recuperados (VP + FP = 0)."
        )
    return vp / recuperados


def calcular_recall(vp: int, fn: int) -> float:
    """Recall (Slides 3 e 4; Livro Eq. 7.5): VP / (VP + FN)."""
    relevantes = vp + fn
    if relevantes <= 0:
        raise ValueError(
            "Não é possível calcular Recall sem itens relevantes (VP + FN = 0)."
        )
    return vp / relevantes


def calcular_f_measure(precisao: float, recall: float, beta: float = 1.0) -> float:
    """F-Measure (Slide 3; Livro Eq. 7.6): média harmônica entre Precision e Recall.

    Para beta = 1.0 (F1), a fórmula se simplifica para:
        F1 = 2 * (Precision * Recall) / (Precision + Recall)
    """
    if beta <= 0:
        raise ValueError("O parâmetro beta deve ser positivo.")
    if not (0.0 <= precisao <= 1.0 and 0.0 <= recall <= 1.0):
        raise ValueError("Precision e Recall devem estar no intervalo [0, 1].")

    denominador = (beta**2 * precisao) + recall
    if denominador == 0.0:
        return 0.0
    return (1.0 + beta**2) * (precisao * recall) / denominador


@dataclass(frozen=True)
class ResumoClassificacao:
    """Pacote consolidado com a matriz de confusão e suas métricas derivadas."""

    matriz: MatrizConfusao
    precisao: float
    recall: float
    f1: float
    acuracia: float | None = None
    taxa_erro: float | None = None


def avaliar_classificacao(
    matriz: MatrizConfusao, incluir_acuracia: bool = True
) -> ResumoClassificacao:
    """Calcula de uma vez Precision, Recall, F1 e (opcionalmente) Acurácia e Taxa de Erro."""
    precisao = calcular_precisao(matriz.vp, matriz.fp)
    recall = calcular_recall(matriz.vp, matriz.fn)
    f1 = calcular_f_measure(precisao, recall)
    acuracia = (
        calcular_acuracia(matriz.vp, matriz.vn, matriz.fp, matriz.fn)
        if incluir_acuracia
        else None
    )
    taxa_erro = (
        calcular_taxa_erro(matriz.vp, matriz.vn, matriz.fp, matriz.fn)
        if incluir_acuracia
        else None
    )
    return ResumoClassificacao(
        matriz=matriz,
        precisao=precisao,
        recall=recall,
        f1=f1,
        acuracia=acuracia,
        taxa_erro=taxa_erro,
    )
