"""Avaliação de Filtragem Baseada em Conhecimento no protocolo Given 0 (Livro Cap. 4 e Cap. 7).

Por que este módulo existe na Atividade 4?
  No Capítulo 7 (Seção 7.4.1, p. 179), o livro explica que recomendadores baseados
  em conhecimento (Cap. 4) não precisam de histórico prévio de notas do usuário:
  eles recebem requisitos explícitos e consultam o catálogo diretamente. Por isso,
  sua avaliação segue o protocolo *Given 0* (0 notas de treino para o usuário).

Aqui comparamos duas abordagens do Capítulo 4 sobre o catálogo de câmeras (P1–P8):
  1. Restrições conjuntivas (Constraint-Based): filtra só o que atende a tudo.
  2. Similaridade baseada em casos (Case-Based — LIB, MIB e CAT): ranqueia o Top-N
     mesmo quando os requisitos do usuário entram em conflito.
"""

from collections.abc import Sequence
import csv
from dataclasses import dataclass
from pathlib import Path

from .classificacao import (
    MatrizConfusao,
    calcular_acuracia,
    calcular_f_measure,
    calcular_precisao,
    calcular_recall,
    calcular_taxa_erro,
)
from .cobertura import (
    calcular_cobertura_catalogo,
    calcular_cobertura_usuarios,
    calcular_hit_rate,
    calcular_ils,
)
from .ranking import calcular_ndcg

PASTA_DADOS = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# 1. Estruturas de dados e carga do catálogo (Cap. 4, câmeras P1–P8)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Camera:
    """Item do catálogo de câmeras digitais (Livro Cap. 4, Tabela P1–P8)."""

    id: str
    price_eur: float
    mpix: float
    opt_zoom: float
    lcd_size: float
    movies: bool
    sound: bool
    waterproof: bool


@dataclass(frozen=True)
class SessaoConhecimento:
    """Requisitos explícitos de um cliente (Given 0) e gabarito de câmeras relevantes."""

    usuario: str
    descricao: str
    relevantes: tuple[str, ...]
    preco_max: float | None = None
    mpix_min: float | None = None
    zoom_min: float | None = None
    lcd_min: float | None = None
    movies: bool | None = None
    sound: bool | None = None
    waterproof: bool | None = None


@dataclass(frozen=True)
class ResultadoAvaliacaoConhecimento:
    """Resumo consolidado das métricas de classificação, ranking, cobertura e diversidade."""

    estrategia: str
    matriz: MatrizConfusao
    precisao: float
    recall: float
    f1: float
    acuracia: float
    taxa_erro: float
    hit_rate: float
    cobertura_usuarios: float
    cobertura_catalogo: float
    ndcg_medio: float
    ils_medio: float
    recomendacoes_por_usuario: dict[str, tuple[str, ...]]


def carregar_catalogo_cameras(caminho: Path | None = None) -> list[Camera]:
    """Lê o catálogo P1–P8 de data/cameras_conhecimento.csv sem dependências externas."""
    arquivo = caminho or (PASTA_DADOS / "cameras_conhecimento.csv")
    cameras: list[Camera] = []
    with arquivo.open(encoding="utf-8", newline="") as entrada:
        for linha in csv.DictReader(entrada):
            cameras.append(
                Camera(
                    id=linha["id"].strip(),
                    price_eur=float(linha["price_eur"]),
                    mpix=float(linha["mpix"]),
                    opt_zoom=float(linha["opt_zoom"]),
                    lcd_size=float(linha["lcd_size"]),
                    movies=linha["movies"].strip().lower() == "yes",
                    sound=linha["sound"].strip().lower() == "yes",
                    waterproof=linha["waterproof"].strip().lower() == "yes",
                )
            )
    if not cameras:
        raise ValueError(f"Catálogo de câmeras vazio em {arquivo}.")
    return cameras


# ---------------------------------------------------------------------------
# 2. Estratégia A: Filtragem baseada em restrições conjuntivas (Cap. 4.2–4.3)
# ---------------------------------------------------------------------------


def _satisfaz_restricoes(camera: Camera, sessao: SessaoConhecimento) -> bool:
    """Retorna True somente se a câmera atender a TODOS os requisitos informados."""
    if sessao.preco_max is not None and camera.price_eur > sessao.preco_max:
        return False
    if sessao.mpix_min is not None and camera.mpix < sessao.mpix_min:
        return False
    if sessao.zoom_min is not None and camera.opt_zoom < sessao.zoom_min:
        return False
    if sessao.lcd_min is not None and camera.lcd_size < sessao.lcd_min:
        return False
    if sessao.movies is not None and camera.movies != sessao.movies:
        return False
    if sessao.sound is not None and camera.sound != sessao.sound:
        return False
    if sessao.waterproof is not None and camera.waterproof != sessao.waterproof:
        return False
    return True


def recomendar_por_restricoes(
    catalogo: Sequence[Camera], sessao: SessaoConhecimento
) -> list[str]:
    """Filtra o catálogo por conjunção lógica (AND) e ordena por menor preço.

    Ponto didático: quando os requisitos são conflitantes (ex.: preço baixo +
    zoom alto + à prova d'água), a lista volta vazia — reduzindo Recall e Ucov.
    """
    compativeis = [cam for cam in catalogo if _satisfaz_restricoes(cam, sessao)]
    compativeis.sort(key=lambda cam: (cam.price_eur, cam.id))
    return [cam.id for cam in compativeis]


# ---------------------------------------------------------------------------
# 3. Estratégia B: Filtragem baseada em casos / similaridade (Cap. 4.4)
# ---------------------------------------------------------------------------


def _amplitude(valores: Sequence[float]) -> float:
    """Amplitude (max - min) usada para normalizar distâncias numéricas."""
    faixa = max(valores) - min(valores)
    return faixa if faixa > 0 else 1.0


def _sim_lib(valor: float, maximo_desejado: float, amplitude: float) -> float:
    """LIB (Less Is Better): vale 1 se estiver dentro do teto; decai se passar."""
    if valor <= maximo_desejado:
        return 1.0
    return max(0.0, 1.0 - (valor - maximo_desejado) / amplitude)


def _sim_mib(valor: float, minimo_desejado: float, amplitude: float) -> float:
    """MIB (More Is Better): vale 1 se atingir o mínimo; decai se ficar abaixo."""
    if valor >= minimo_desejado:
        return 1.0
    return max(0.0, 1.0 - (minimo_desejado - valor) / amplitude)


def _sim_cat(valor: bool, desejado: bool) -> float:
    """CAT (Categorical): 1 quando o atributo booleano coincide, 0 caso contrário."""
    return 1.0 if valor == desejado else 0.0


def recomendar_por_similaridade(
    catalogo: Sequence[Camera], sessao: SessaoConhecimento, top_n: int = 3
) -> list[tuple[str, float]]:
    """Ranqueia as câmeras pela média das similaridades locais LIB, MIB e CAT.

    Diferente das restrições rígidas, sempre devolve os ``top_n`` itens mais
    próximos dos requisitos, garantindo 100% de cobertura de usuários (Ucov).
    """
    if top_n < 1:
        raise ValueError("top_n deve ser um inteiro positivo.")
    if not catalogo:
        raise ValueError("O catálogo não pode ser vazio.")

    amp_preco = _amplitude([c.price_eur for c in catalogo])
    amp_mpix = _amplitude([c.mpix for c in catalogo])
    amp_zoom = _amplitude([c.opt_zoom for c in catalogo])
    amp_lcd = _amplitude([c.lcd_size for c in catalogo])

    pontuacoes: list[tuple[str, float, float]] = []
    for cam in catalogo:
        sims: list[float] = []
        if sessao.preco_max is not None:
            sims.append(_sim_lib(cam.price_eur, sessao.preco_max, amp_preco))
        if sessao.mpix_min is not None:
            sims.append(_sim_mib(cam.mpix, sessao.mpix_min, amp_mpix))
        if sessao.zoom_min is not None:
            sims.append(_sim_mib(cam.opt_zoom, sessao.zoom_min, amp_zoom))
        if sessao.lcd_min is not None:
            sims.append(_sim_mib(cam.lcd_size, sessao.lcd_min, amp_lcd))
        if sessao.movies is not None:
            sims.append(_sim_cat(cam.movies, sessao.movies))
        if sessao.sound is not None:
            sims.append(_sim_cat(cam.sound, sessao.sound))
        if sessao.waterproof is not None:
            sims.append(_sim_cat(cam.waterproof, sessao.waterproof))

        score = sum(sims) / len(sims) if sims else 1.0
        pontuacoes.append((cam.id, score, cam.price_eur))

    # Ordena por maior similaridade; em empate, prefere a câmera mais barata.
    pontuacoes.sort(key=lambda item: (-item[1], item[2], item[0]))
    return [(item_id, score) for item_id, score, _ in pontuacoes[:top_n]]


def similaridade_entre_cameras(
    cam_a: Camera,
    cam_b: Camera,
    amp_preco: float,
    amp_mpix: float,
    amp_zoom: float,
    amp_lcd: float,
) -> float:
    """Similaridade normalizada em [0, 1] entre duas câmeras (para o cálculo de ILS)."""
    componentes = [
        1.0 - abs(cam_a.price_eur - cam_b.price_eur) / amp_preco,
        1.0 - abs(cam_a.mpix - cam_b.mpix) / amp_mpix,
        1.0 - abs(cam_a.opt_zoom - cam_b.opt_zoom) / amp_zoom,
        1.0 - abs(cam_a.lcd_size - cam_b.lcd_size) / amp_lcd,
        1.0 if cam_a.movies == cam_b.movies else 0.0,
        1.0 if cam_a.sound == cam_b.sound else 0.0,
        1.0 if cam_a.waterproof == cam_b.waterproof else 0.0,
    ]
    return sum(componentes) / len(componentes)


# ---------------------------------------------------------------------------
# 4. Cenários didáticos e avaliação Given 0 (Cap. 7, Seção 7.4.1)
# ---------------------------------------------------------------------------


SESSOES_CONHECIMENTO_PADRAO: tuple[SessaoConhecimento, ...] = (
    SessaoConhecimento(
        usuario="u_economico",
        descricao="Econômica com vídeo e som (<= 190 EUR)",
        preco_max=190.0,
        movies=True,
        sound=True,
        relevantes=("P2", "P3", "P5"),
    ),
    SessaoConhecimento(
        usuario="u_viagem",
        descricao="Zoom >= 10x, à prova d'água e <= 180 EUR (conflito)",
        preco_max=180.0,
        zoom_min=10.0,
        waterproof=True,
        relevantes=("P4", "P8"),
    ),
    SessaoConhecimento(
        usuario="u_qualidade",
        descricao="Alta resolução (>= 9 MP), tela 3.0\" e <= 260 EUR",
        preco_max=260.0,
        mpix_min=9.0,
        lcd_min=3.0,
        relevantes=("P6", "P7", "P8"),
    ),
    SessaoConhecimento(
        usuario="u_aventura",
        descricao="À prova d'água, >= 8 MP e <= 200 EUR",
        preco_max=200.0,
        mpix_min=8.0,
        waterproof=True,
        relevantes=("P1", "P4"),
    ),
)


def avaliar_conhecimento_given_zero(
    catalogo: Sequence[Camera],
    sessoes: Sequence[SessaoConhecimento] = SESSOES_CONHECIMENTO_PADRAO,
    estrategia: str = "restricoes",
    top_n: int = 3,
) -> ResultadoAvaliacaoConhecimento:
    """Executa a avaliação Given 0 e consolida todas as métricas do Capítulo 7."""
    if estrategia not in ("restricoes", "similaridade"):
        raise ValueError("estrategia deve ser 'restricoes' ou 'similaridade'.")
    if not sessoes:
        raise ValueError("Informe ao menos uma sessão de avaliação.")

    ids_catalogo = [c.id for c in catalogo]
    mapa_cameras = {c.id: c for c in catalogo}
    amp_preco = _amplitude([c.price_eur for c in catalogo])
    amp_mpix = _amplitude([c.mpix for c in catalogo])
    amp_zoom = _amplitude([c.opt_zoom for c in catalogo])
    amp_lcd = _amplitude([c.lcd_size for c in catalogo])

    def _sim_ids(id_a: str, id_b: str) -> float:
        return similaridade_entre_cameras(
            mapa_cameras[id_a],
            mapa_cameras[id_b],
            amp_preco,
            amp_mpix,
            amp_zoom,
            amp_lcd,
        )

    vp_total = fp_total = fn_total = vn_total = 0
    acertos_por_usuario: dict[str, int] = {}
    recomendacoes_por_usuario: dict[str, tuple[str, ...]] = {}
    soma_ndcg = 0.0
    soma_ils = 0.0
    listas_nao_vazias = 0

    for sessao in sessoes:
        # Passo 1: gera a recomendação conforme a estratégia escolhida.
        if estrategia == "restricoes":
            recomendados = recomendar_por_restricoes(catalogo, sessao)
            nome_legivel = "Baseado em restrições (conjuntiva)"
        else:
            recomendados = [
                cam_id
                for cam_id, _ in recomendar_por_similaridade(
                    catalogo, sessao, top_n=top_n
                )
            ]
            nome_legivel = f"Baseado em casos / similaridade (Top-{top_n})"

        recomendacoes_por_usuario[sessao.usuario] = tuple(recomendados)

        # Passo 2: acumula a matriz de confusão (VP, FP, FN, VN) da sessão.
        matriz_u = MatrizConfusao.de_conjuntos(
            itens_recuperados=recomendados,
            itens_relevantes=sessao.relevantes,
            catalogo_completo=ids_catalogo,
        )
        vp_total += matriz_u.vp
        fp_total += matriz_u.fp
        fn_total += matriz_u.fn
        vn_total += matriz_u.vn
        acertos_por_usuario[sessao.usuario] = matriz_u.vp

        # Passo 3: calcula NDCG e ILS quando a recomendação não ficou vazia.
        if recomendados:
            relevancias_bin = [
                1.0 if item_id in sessao.relevantes else 0.0
                for item_id in recomendados
            ]
            ideal_bin = [1.0] * len(sessao.relevantes)
            soma_ndcg += calcular_ndcg(
                relevancias_bin,
                relevancias_ideais=ideal_bin,
                k=max(len(recomendados), len(ideal_bin)),
            )
            soma_ils += calcular_ils(recomendados, _sim_ids)
            listas_nao_vazias += 1

    # Passo 4: consolida todas as métricas globais (classificação + cobertura + ranking).
    matriz_agregada = MatrizConfusao(
        vp=vp_total, fp=fp_total, fn=fn_total, vn=vn_total
    )
    precisao = (
        calcular_precisao(vp_total, fp_total) if (vp_total + fp_total) > 0 else 0.0
    )
    recall = (
        calcular_recall(vp_total, fn_total) if (vp_total + fn_total) > 0 else 0.0
    )
    f1 = calcular_f_measure(precisao, recall)
    acuracia = calcular_acuracia(vp_total, vn_total, fp_total, fn_total)
    taxa_erro = calcular_taxa_erro(vp_total, vn_total, fp_total, fn_total)

    return ResultadoAvaliacaoConhecimento(
        estrategia=nome_legivel,
        matriz=matriz_agregada,
        precisao=precisao,
        recall=recall,
        f1=f1,
        acuracia=acuracia,
        taxa_erro=taxa_erro,
        hit_rate=calcular_hit_rate(acertos_por_usuario),
        cobertura_usuarios=calcular_cobertura_usuarios(recomendacoes_por_usuario),
        cobertura_catalogo=calcular_cobertura_catalogo(
            recomendacoes_por_usuario, ids_catalogo
        ),
        ndcg_medio=soma_ndcg / len(sessoes),
        ils_medio=soma_ils / listas_nao_vazias if listas_nao_vazias else 0.0,
        recomendacoes_por_usuario=recomendacoes_por_usuario,
    )


__all__ = [
    "Camera",
    "ResultadoAvaliacaoConhecimento",
    "SESSOES_CONHECIMENTO_PADRAO",
    "SessaoConhecimento",
    "avaliar_conhecimento_given_zero",
    "carregar_catalogo_cameras",
    "recomendar_por_restricoes",
    "recomendar_por_similaridade",
    "similaridade_entre_cameras",
]
