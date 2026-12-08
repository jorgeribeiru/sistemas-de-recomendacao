"""Download, leitura e divisão da base oficial MovieLens 1M."""

import random
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

URL_MOVIELENS_1M = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
PASTA_MOVIELENS_1M = Path(__file__).resolve().parent.parent / "data" / "ml-1m"


@dataclass(frozen=True, slots=True)
class AvaliacaoFilme:
    """Uma nota do MovieLens: usuário, filme e nota de 1 a 5."""

    usuario: str
    filme: str
    nota: float


def baixar_movielens_1m(destino: Path = PASTA_MOVIELENS_1M) -> None:
    """Baixa somente ratings.dat e o README, sem extrair arquivos arbitrários."""
    arquivos_necessarios = ("ratings.dat", "README")
    if all((destino / nome).is_file() for nome in arquivos_necessarios):
        print(f"MovieLens 1M já está disponível em {destino}.")
        return

    print(f"Baixando MovieLens 1M de {URL_MOVIELENS_1M} ...")
    with urlopen(URL_MOVIELENS_1M, timeout=60) as resposta:
        arquivo_zip = resposta.read()

    with ZipFile(BytesIO(arquivo_zip)) as arquivo:
        conteudos = {
            nome: arquivo.read(f"ml-1m/{nome}") for nome in arquivos_necessarios
        }

    destino.mkdir(parents=True, exist_ok=True)
    for nome, conteudo in conteudos.items():
        temporario = destino / f"{nome}.part"
        temporario.write_bytes(conteudo)
        temporario.replace(destino / nome)
    print(f"Base salva em {destino}. Consulte README para fonte e condições de uso.")


def carregar_movielens_1m(caminho: Path = PASTA_MOVIELENS_1M) -> list[AvaliacaoFilme]:
    """Lê ratings.dat, cujo separador oficial é `::`."""
    arquivo = caminho / "ratings.dat"
    avaliacoes = []
    with arquivo.open(encoding="utf-8") as entrada:
        for numero_linha, linha in enumerate(entrada, start=1):
            partes = linha.rstrip("\r\n").split("::")
            if len(partes) != 4:
                raise ValueError(f"ratings.dat, linha {numero_linha}: registro inválido.")
            usuario, filme, nota, _timestamp = partes
            try:
                valor = float(nota)
            except ValueError as exc:
                raise ValueError(
                    f"ratings.dat, linha {numero_linha}: nota inválida ({nota!r})."
                ) from exc
            if not 1 <= valor <= 5:
                raise ValueError(
                    f"ratings.dat, linha {numero_linha}: nota deve estar entre 1 e 5."
                )
            avaliacoes.append(
                AvaliacaoFilme(sys.intern(usuario), sys.intern(filme), valor)
            )
    if not avaliacoes:
        raise ValueError("A base MovieLens 1M está vazia.")
    return avaliacoes


def dividir_treinamento_teste(
    avaliacoes: list[AvaliacaoFilme], proporcao_teste: float = 0.2, semente: int = 42
) -> tuple[list[AvaliacaoFilme], list[AvaliacaoFilme]]:
    """Embaralha avaliações e devolve treino e teste com semente reproduzível."""
    if not 0 < proporcao_teste < 1:
        raise ValueError("A proporção de teste deve estar entre 0 e 1.")
    embaralhadas = avaliacoes.copy()
    random.Random(semente).shuffle(embaralhadas)
    tamanho_treino = int(len(embaralhadas) * (1 - proporcao_teste))
    treinamento = embaralhadas[:tamanho_treino]
    teste = embaralhadas[tamanho_treino:]
    # Agrupar o teste por usuário também permite reaproveitar Pearson entre filmes.
    teste.sort(key=lambda avaliacao: (avaliacao.usuario, avaliacao.filme))
    return treinamento, teste


__all__ = [
    "AvaliacaoFilme",
    "PASTA_MOVIELENS_1M",
    "URL_MOVIELENS_1M",
    "baixar_movielens_1m",
    "carregar_movielens_1m",
    "dividir_treinamento_teste",
]
