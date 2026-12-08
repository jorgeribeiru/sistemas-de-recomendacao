"""Passos 1 e 2 do Projeto MovieLens 1M: download, leitura e divisão 80% / 20%.

Este módulo cuida exclusivamente da preparação dos dados:
  - Passo 1: baixar o arquivo oficial ``ml-1m.zip`` do GroupLens (sem salvar no Git)
             e carregar as 1.000.209 avaliações de ``ratings.dat``;
  - Passo 2: embaralhar com semente fixa (42) e dividir em 80% treinamento e
             20% teste de forma 100% reproduzível.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import random
import shutil
import ssl
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

URL_MOVIELENS_1M = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
PASTA_MOVIELENS_1M = Path(__file__).resolve().parent.parent / "data" / "ml-1m"

# Caminhos comuns de pacotes de certificados CA em sistemas Linux/macOS.
_CAMINHOS_CA_SISTEMA = (
    Path("/etc/ssl/certs/ca-certificates.crt"),
    Path("/etc/pki/tls/certs/ca-bundle.crt"),
    Path("/etc/ssl/cert.pem"),
)


@dataclass(frozen=True, slots=True)
class AvaliacaoFilme:
    """Representa uma linha da base MovieLens: (usuário, filme, nota de 1 a 5)."""

    usuario: str
    filme: str
    nota: float


def _eh_erro_certificado_ssl(erro: BaseException) -> bool:
    """Identifica se um erro de rede ocorreu por falha na verificação do certificado SSL."""
    if isinstance(erro, ssl.SSLCertVerificationError):
        return True
    if isinstance(erro, URLError) and isinstance(
        erro.reason, ssl.SSLCertVerificationError
    ):
        return True
    return "CERTIFICATE_VERIFY_FAILED" in str(erro)


def _obter_bundles_ca_confiaveis() -> list[str]:
    """Localiza pacotes de certificados CA confiáveis disponíveis no ambiente (ex.: certifi)."""
    bundles: list[str] = []

    # 1) Tenta o pacote 'certifi', caso esteja instalado no ambiente Python.
    try:
        import certifi  # type: ignore[import-not-found]

        caminho_certifi = certifi.where()
        if caminho_certifi and Path(caminho_certifi).is_file():
            bundles.append(caminho_certifi)
    except ImportError:
        pass

    # 2) Acrescenta bundles padrão do sistema operacional (sem duplicar).
    for caminho in _CAMINHOS_CA_SISTEMA:
        if caminho.is_file() and str(caminho) not in bundles:
            bundles.append(str(caminho))

    return bundles


def _baixar_com_curl_seguro(url: str, timeout: int) -> bytes | None:
    """Fallback seguro via curl do sistema (usa os certificados nativos do SO, sem -k)."""
    executavel = shutil.which("curl")
    if not executavel:
        return None
    resultado = subprocess.run(
        [
            executavel,
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--max-time",
            str(timeout),
            url,
        ],
        capture_output=True,
        check=False,
    )
    if resultado.returncode == 0 and resultado.stdout:
        return resultado.stdout
    return None


def _baixar_zip_movielens(
    url: str = URL_MOVIELENS_1M,
    timeout: int = 60,
    verificar_ssl: bool = True,
) -> bytes:
    """Baixa o ZIP oficial do MovieLens lidando com certificados CA em diferentes SOs."""
    # Modo explícito sem verificação SSL (somente quando o usuário passa --sem-verificar-ssl).
    if not verificar_ssl:
        print(
            "Aviso: verificação de certificado SSL desabilitada por opção do usuário."
        )
        contexto_inseguro = ssl._create_unverified_context()
        with urlopen(url, timeout=timeout, context=contexto_inseguro) as resposta:
            return resposta.read()

    # Tentativa 1: contexto SSL padrão do Python (totalmente verificado).
    try:
        with urlopen(url, timeout=timeout) as resposta:
            return resposta.read()
    except (URLError, ssl.SSLError) as erro_inicial:
        if not _eh_erro_certificado_ssl(erro_inicial):
            raise

        # Tentativa 2: testa bundles CA confiáveis (certifi e CA do sistema operacional).
        ultimo_erro: BaseException = erro_inicial
        for cafile in _obter_bundles_ca_confiaveis():
            try:
                contexto = ssl.create_default_context(cafile=cafile)
                with urlopen(url, timeout=timeout, context=contexto) as resposta:
                    return resposta.read()
            except (URLError, ssl.SSLError) as erro_bundle:
                ultimo_erro = erro_bundle

        # Tentativa 3: curl nativo do sistema (usa o repositório de certificados do SO).
        conteudo_curl = _baixar_com_curl_seguro(url, timeout=timeout)
        if conteudo_curl is not None:
            return conteudo_curl

        # Nenhuma tentativa verificada funcionou: informa opções claras ao usuário.
        raise URLError(
            f"Falha ao verificar certificado SSL ({ultimo_erro}). "
            "Soluções: (1) instale/atualize certificados com 'pip install certifi', "
            "(2) baixe manualmente 'ml-1m.zip' e extraia 'ratings.dat' e 'README' em "
            f"'{PASTA_MOVIELENS_1M}', ou (3) execute novamente com '--sem-verificar-ssl'."
        ) from ultimo_erro


def baixar_movielens_1m(
    destino: Path = PASTA_MOVIELENS_1M,
    verificar_ssl: bool = True,
) -> None:
    """Passo 1: baixa somente ratings.dat e README do ZIP oficial, com escrita segura."""
    arquivos_necessarios = ("ratings.dat", "README")
    if all((destino / nome).is_file() for nome in arquivos_necessarios):
        print(f"MovieLens 1M já está disponível em {destino}.")
        return

    print(f"Baixando MovieLens 1M de {URL_MOVIELENS_1M} ...")
    arquivo_zip = _baixar_zip_movielens(
        URL_MOVIELENS_1M, timeout=60, verificar_ssl=verificar_ssl
    )

    # Lê apenas os arquivos esperados do ZIP (evita extrair caminhos arbitrários).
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
    """Lê ratings.dat (formato oficial: UserID::MovieID::Rating::Timestamp)."""
    arquivo = caminho / "ratings.dat"
    avaliacoes: list[AvaliacaoFilme] = []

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

            # sys.intern reutiliza a mesma string para IDs repetidos e economiza memória.
            avaliacoes.append(
                AvaliacaoFilme(sys.intern(usuario), sys.intern(filme), valor)
            )

    if not avaliacoes:
        raise ValueError("A base MovieLens 1M está vazia.")
    return avaliacoes


def dividir_treinamento_teste(
    avaliacoes: list[AvaliacaoFilme],
    proporcao_teste: float = 0.2,
    semente: int = 42,
) -> tuple[list[AvaliacaoFilme], list[AvaliacaoFilme]]:
    """Passo 2: embaralha as avaliações e separa 80% para treinamento e 20% para teste."""
    if not 0 < proporcao_teste < 1:
        raise ValueError("A proporção de teste deve estar entre 0 e 1.")

    embaralhadas = avaliacoes.copy()
    random.Random(semente).shuffle(embaralhadas)

    tamanho_treino = int(len(embaralhadas) * (1 - proporcao_teste))
    treinamento = embaralhadas[:tamanho_treino]
    teste = embaralhadas[tamanho_treino:]

    # Ordenar o teste por usuário melhora o reaproveitamento do cache de Pearson.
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
