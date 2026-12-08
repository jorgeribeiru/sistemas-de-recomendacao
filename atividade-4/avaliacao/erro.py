"""Métricas de erro de predição de notas (Slides 5–7; Livro Cap. 7, Eq. 7.2–7.3).

Avaliam o quão próxima a nota prevista pelo recomendador (y_hat) ficou da nota
real dada pelo usuário (y):
  - MAE  (Slide 5; Eq. 7.2): média dos erros absolutos |y - y_hat| (todos pesam igual).
  - NMAE (Livro Eq. 7.3):    MAE dividido pela amplitude da escala (r_max - r_min).
  - MSE  (Slide 6):          média dos erros ao quadrado (penaliza mais erros grandes).
  - RMSE (Slide 7):          raiz do MSE (volta para a mesma unidade da nota).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, sqrt


def _validar_pares(reais: Sequence[float], previstos: Sequence[float]) -> None:
    """Garante listas não vazias, de mesmo tamanho e sem NaN/infinito."""
    if len(reais) != len(previstos):
        raise ValueError("As listas de valores reais e previstos devem ter o mesmo tamanho.")
    if not reais:
        raise ValueError("É necessário informar ao menos um par de observações.")
    if any(not isfinite(v) for v in reais) or any(not isfinite(v) for v in previstos):
        raise ValueError("Todos os valores reais e previstos devem ser números finitos.")


def calcular_mae(reais: Sequence[float], previstos: Sequence[float]) -> float:
    """Mean Absolute Error (Slide 5; Livro Eq. 7.2): média de |y_i - y_hat_i|."""
    _validar_pares(reais, previstos)
    soma_erros_absolutos = sum(abs(y - y_hat) for y, y_hat in zip(reais, previstos))
    return soma_erros_absolutos / len(reais)


def calcular_nmae(
    reais: Sequence[float],
    previstos: Sequence[float],
    nota_min: float = 1.0,
    nota_max: float = 5.0,
) -> float:
    """Normalized MAE (Livro Eq. 7.3): MAE / (r_max - r_min).

    Como normaliza o erro pela largura da escala (ex.: 5 - 1 = 4 no MovieLens),
    permite comparar algoritmos avaliados em escalas diferentes (1..5 vs 1..10).
    """
    if not (isfinite(nota_min) and isfinite(nota_max)) or nota_max <= nota_min:
        raise ValueError("nota_max deve ser maior que nota_min e ambos devem ser finitos.")
    return calcular_mae(reais, previstos) / (nota_max - nota_min)


def calcular_mse(reais: Sequence[float], previstos: Sequence[float]) -> float:
    """Mean Square Error (Slide 6): média de (y_i - y_hat_i)^2.

    Ao elevar cada desvio ao quadrado, erros pequenos ficam ainda menores e
    erros grandes recebem penalidade muito maior.
    """
    _validar_pares(reais, previstos)
    soma_erros_quadrados = sum((y - y_hat) ** 2 for y, y_hat in zip(reais, previstos))
    return soma_erros_quadrados / len(reais)


def calcular_rmse(reais: Sequence[float], previstos: Sequence[float]) -> float:
    """Root Mean Square Error (Slide 7; Livro Seção 7.4.2): sqrt(MSE)."""
    return sqrt(calcular_mse(reais, previstos))


@dataclass(frozen=True)
class ResumoErro:
    """Agrupa MAE, NMAE, MSE, RMSE e o vetor de desvios individuais e_i = y_i - y_hat_i."""

    n: int
    mae: float
    mse: float
    rmse: float
    erros: tuple[float, ...]
    maior_erro_absoluto: float
    nmae: float | None = None


def resumir_erros(
    reais: Sequence[float],
    previstos: Sequence[float],
    nota_min: float = 1.0,
    nota_max: float = 5.0,
) -> ResumoErro:
    """Calcula todas as métricas de erro de uma vez para facilitar a comparação entre modelos."""
    _validar_pares(reais, previstos)
    if not (isfinite(nota_min) and isfinite(nota_max)) or nota_max <= nota_min:
        raise ValueError("nota_max deve ser maior que nota_min e ambos devem ser finitos.")

    erros = tuple(y - y_hat for y, y_hat in zip(reais, previstos))
    mae = calcular_mae(reais, previstos)
    nmae = mae / (nota_max - nota_min)
    mse = calcular_mse(reais, previstos)
    rmse = sqrt(mse)
    maior_abs = max(abs(erro) for erro in erros)
    return ResumoErro(
        n=len(reais),
        mae=mae,
        mse=mse,
        rmse=rmse,
        erros=erros,
        maior_erro_absoluto=maior_abs,
        nmae=nmae,
    )
