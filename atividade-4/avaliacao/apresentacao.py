"""Camada de apresentação no terminal (Atividade 4).

Este módulo isola toda a formatação de tabelas e textos exibidos no terminal,
mantendo ``main.py`` enxuto (apenas roteiro e CLI) e os módulos de cálculo puros
(sem ``print`` espalhado pelas fórmulas).
"""

from collections.abc import Callable
from pathlib import Path
from urllib.error import URLError
from zipfile import BadZipFile

from .classificacao import (
    MatrizConfusao,
    avaliar_classificacao,
    calcular_f_measure,
    calcular_precisao,
    calcular_recall,
)
from .conhecimento import (
    SESSOES_CONHECIMENTO_PADRAO,
    avaliar_conhecimento_given_zero,
    carregar_catalogo_cameras,
)
from .dados import carregar_predicoes_notas, carregar_rankings_usuarios
from .erro import resumir_erros
from .exemplos import (
    RANKING_SLIDE8,
    RECOMENDADOR_1_SLIDE10,
    RECOMENDADOR_2_SLIDE10,
    RECSET_USUARIO_234_LIVRO,
    TESTE_USUARIO_234_LIVRO,
    TOTAL_CATALOGO_SLIDE10,
    TOTAL_RELEVANTES_SLIDE10,
    TREINO_USUARIO_234_LIVRO,
)
from .experimento import (
    avaliar_recomendador,
    comparar_resultados_vizinhos,
    resumir_base_movielens,
)
from .movielens import (
    PASTA_MOVIELENS_1M,
    AvaliacaoFilme,
    baixar_movielens_1m,
    carregar_movielens_1m,
    dividir_treinamento_teste,
)
from .ranking import (
    calcular_dcg,
    calcular_dcg_medio_usuarios,
    calcular_idcg,
    calcular_lift_index,
    calcular_ndcg,
    calcular_ndcg_medio_usuarios,
    calcular_rank_score_half_life,
    detalhar_dcg_posicoes,
)
from .roc import calcular_auc_roc, calcular_curva_roc_ranking

SEPARADOR = "-" * 88


def _formatar_sequencia_slide10(sequencia: list[int]) -> str:
    """Converte [0, 1, ...] em '1:X 2:V ...' para leitura rápida na apresentação."""
    return " ".join(f"{i}:{'V' if v else 'X'}" for i, v in enumerate(sequencia, start=1))


def exibir_secao_classificacao() -> None:
    """Seção 1: Exercício do Slide 10 (Matriz de Confusão, Precision, Recall, F1 e Acurácia)."""
    print("=== 1. CLASSIFICAÇÃO E RECUPERAÇÃO (PRECISION, RECALL, F1 E ACURÁCIA)")
    print(
        f"Total de relevantes na base = {TOTAL_RELEVANTES_SLIDE10} | "
        f"Catálogo total ilustrativo (para VN/Acurácia) = {TOTAL_CATALOGO_SLIDE10}\n"
    )

    cenarios = [
        ("Recomendador 1 (Top-10)", RECOMENDADOR_1_SLIDE10),
        ("Recomendador 2 (Top-5)", RECOMENDADOR_2_SLIDE10),
    ]

    for nome, lista_binaria in cenarios:
        print(f"• {nome}: [{_formatar_sequencia_slide10(lista_binaria)}]")

    print(
        "\n"
        f"{'Sistema':<24} {'VP':>4} {'FP':>4} {'FN':>4} {'VN':>4} "
        f"{'Precision':>10} {'Recall':>9} {'F1':>9} {'Acurácia':>10} {'Taxa Erro':>10}"
    )
    print(SEPARADOR)

    for nome, lista_binaria in cenarios:
        matriz = MatrizConfusao.de_resultados_binarios(
            relevancias_recuperadas=lista_binaria,
            total_relevantes=TOTAL_RELEVANTES_SLIDE10,
            total_catalogo=TOTAL_CATALOGO_SLIDE10,
        )
        resumo = avaliar_classificacao(matriz, incluir_acuracia=True)
        print(
            f"{nome:<24} {matriz.vp:>4} {matriz.fp:>4} {matriz.fn:>4} {matriz.vn:>4} "
            f"{resumo.precisao * 100:>9.2f}% {resumo.recall * 100:>8.2f}% "
            f"{resumo.f1 * 100:>8.2f}% {(resumo.acuracia or 0.0) * 100:>9.2f}% "
            f"{(resumo.taxa_erro or 0.0) * 100:>9.2f}%"
        )
    print(SEPARADOR)


def exibir_secao_erros() -> None:
    """Seção 2: Slides 5–7 e Livro Eq. 7.2–7.3 (MAE, NMAE, MSE e RMSE)."""
    print("\n=== 2. MÉTRICAS DE ERRO DE PREDIÇÃO (MAE, NMAE, MSE E RMSE)")
    registros = carregar_predicoes_notas()
    reais = [r.nota_real for r in registros]
    prev_a = [r.modelo_a for r in registros]
    prev_b = [r.modelo_b for r in registros]

    print(
        f"{'Usuário':<8} {'Item':<5} {'Título':<20} {'Real':>6} "
        f"{'Mod. A':>8} {'|e_A|':>7} {'Mod. B':>8} {'|e_B|':>7}"
    )
    print(SEPARADOR)
    for r in registros:
        print(
            f"{r.user_id:<8} {r.item_id:<5} {r.title:<20} {r.nota_real:>6.2f} "
            f"{r.modelo_a:>8.2f} {abs(r.nota_real - r.modelo_a):>7.2f} "
            f"{r.modelo_b:>8.2f} {abs(r.nota_real - r.modelo_b):>7.2f}"
        )

    resumo_a = resumir_erros(reais, prev_a, nota_min=1.0, nota_max=5.0)
    resumo_b = resumir_erros(reais, prev_b, nota_min=1.0, nota_max=5.0)

    print("\nComparativo consolidado (n = 8 avaliações, escala 1..5):")
    print(
        f"{'Modelo':<28} {'MAE':>9} {'NMAE':>9} {'MSE':>9} {'RMSE':>9} {'Maior |e_i|':>13}"
    )
    print(SEPARADOR)
    print(
        f"{'Modelo A (erros leves)':<28} {resumo_a.mae:>9.4f} {(resumo_a.nmae or 0.0):>9.4f} "
        f"{resumo_a.mse:>9.4f} {resumo_a.rmse:>9.4f} {resumo_a.maior_erro_absoluto:>13.2f}"
    )
    print(
        f"{'Modelo B (erros grandes)':<28} {resumo_b.mae:>9.4f} {(resumo_b.nmae or 0.0):>9.4f} "
        f"{resumo_b.mse:>9.4f} {resumo_b.rmse:>9.4f} {resumo_b.maior_erro_absoluto:>13.2f}"
    )
    print(SEPARADOR)


def exibir_secao_ranking() -> None:
    """Seção 3: DCG/IDCG/NDCG (Slides 8–9) e Usuário 234 do Livro (Cap. 7, Tabela 7.4)."""
    print("\n=== 3. MÉTRICAS DE RANKING PONDERADO (DCG, IDCG, NDCG, RANK SCORE E LIFT)")
    print("A) Memória de cálculo do DCG — Relevâncias [3, 2, 3]:")
    passos = detalhar_dcg_posicoes(RANKING_SLIDE8)
    for passo in passos:
        print(
            f"   {passo.posicao}º lugar (p = {passo.posicao}): Relevância {passo.relevancia:.0f} "
            f"-> {passo.relevancia:.0f} / max(1, log2({passo.posicao})) "
            f"= {passo.relevancia:.0f} / {passo.desconto:.2f} = {passo.ganho_descontado:.2f}"
        )
    dcg_slide8 = calcular_dcg(RANKING_SLIDE8)
    idcg_slide8 = calcular_idcg(RANKING_SLIDE8)
    ndcg_slide8 = calcular_ndcg(RANKING_SLIDE8)
    print(
        f"   DCG = {dcg_slide8:.4f} | "
        f"IDCG [3, 3, 2] = {idcg_slide8:.4f} | NDCG = {ndcg_slide8:.4f}"
    )

    print("\nB) Avaliação multiusuário (data/rankings_usuarios.csv — Corte Top-5):")
    rankings_csv = carregar_rankings_usuarios()
    relevancias_por_usuario = {
        u: [item.relevancia_grau for item in itens] for u, itens in rankings_csv.items()
    }

    corte_k = 5
    print(f"{'Usuário':<10} {'Relevâncias Top-5':<24} {'DCG@5':>10} {'IDCG@5':>10} {'NDCG@5':>10}")
    print(SEPARADOR)
    for usuario, rel_completa in relevancias_por_usuario.items():
        top_k = [int(r) for r in rel_completa[:corte_k]]
        dcg_u = calcular_dcg(rel_completa, k=corte_k)
        idcg_u = calcular_idcg(rel_completa, k=corte_k)
        ndcg_u = calcular_ndcg(rel_completa, relevancias_ideais=rel_completa, k=corte_k)
        print(f"{usuario:<10} {str(top_k):<24} {dcg_u:>10.4f} {idcg_u:>10.4f} {ndcg_u:>10.4f}")

    dcg_medio = calcular_dcg_medio_usuarios(relevancias_por_usuario, k=corte_k)
    ndcg_medio = calcular_ndcg_medio_usuarios(
        relevancias_por_usuario, ideais_por_usuario=relevancias_por_usuario, k=corte_k
    )
    print(SEPARADOR)
    print(f"{'Média (U = 3 usuários)':<35} {dcg_medio:>10.4f} {'-':>10} {ndcg_medio:>10.4f}")

    print("\nC) Avaliação Top-N, Rank Score e Lift Index (Usuário 234 — 8 treino / 2 teste = 80%/20%):")
    scores_previstos = dict(RECSET_USUARIO_234_LIVRO)
    reais_234 = [TESTE_USUARIO_234_LIVRO[filme] for filme in TESTE_USUARIO_234_LIVRO]
    prev_234 = [scores_previstos[filme] for filme in TESTE_USUARIO_234_LIVRO]
    erro_234 = resumir_erros(reais_234, prev_234)
    print(
        f"   Treino: {len(TREINO_USUARIO_234_LIVRO)} notas | Teste: {TESTE_USUARIO_234_LIVRO} | "
        f"MAE = {erro_234.mae:.2f} | MSE = {erro_234.mse:.4f} | RMSE = {erro_234.rmse:.4f} | "
        f"NMAE = {(erro_234.nmae or 0.0):.4f}"
    )

    print("   Trade-off Precision x Recall ao variar o tamanho da lista recomendada:")
    relevantes_234 = set(TESTE_USUARIO_234_LIVRO.keys())
    for corte in (3, 5, 20):
        rec_corte = [filme for filme, _ in RECSET_USUARIO_234_LIVRO[:corte]]
        matriz = MatrizConfusao.de_conjuntos(rec_corte, relevantes_234)
        p = calcular_precisao(matriz.vp, matriz.fp)
        r = calcular_recall(matriz.vp, matriz.fn)
        f1 = calcular_f_measure(p, r)
        print(
            f"   • Top-{corte:<2}: acertos={matriz.vp}/{len(relevantes_234)} | "
            f"Precision={p * 100:6.2f}% | Recall={r * 100:6.2f}% | F1={f1 * 100:6.2f}%"
        )

    posicoes_acertos = [
        pos
        for pos, (filme, _score) in enumerate(RECSET_USUARIO_234_LIVRO, start=1)
        if filme in relevantes_234
    ]
    rank_score = calcular_rank_score_half_life(
        posicoes_acertos, total_relevantes_teste=len(relevantes_234), alfa=10.0
    )
    lift = calcular_lift_index(posicoes_acertos, tamanho_lista=len(RECSET_USUARIO_234_LIVRO))
    print(
        f"   Posições dos acertos (Top-20): {posicoes_acertos} | "
        f"Half-Life Rank Score (α=10) = {rank_score.rank_score:.2f} / "
        f"{rank_score.rank_score_max:.2f} = {rank_score.normalizado:.2f} | "
        f"Lift Index = {lift:.2f}"
    )

    print("\nD) Caso individual favorável — usuário 1 do MovieLens 1M (seed=42, k=40):")
    teste_usuario_1 = {"1287": 5.0, "150": 5.0, "2791": 4.0, "919": 4.0, "1022": 5.0}
    ranking_usuario_1 = [
        ("1287", 4.736),
        ("150", 4.590),
        ("2791", 4.590),
        ("919", 4.433),
        ("1022", 4.326),
    ]
    print("   48 avaliações no treino; 5 itens relevantes no teste.")
    print("   Filme: nota prevista / nota real")
    for filme, previsto in ranking_usuario_1:
        print(f"   • {filme}: {previsto:.3f} / {teste_usuario_1[filme]:.1f}")
    for corte in (3, 5):
        recomendados = [filme for filme, _ in ranking_usuario_1[:corte]]
        matriz_u1 = MatrizConfusao.de_conjuntos(
            recomendados, set(teste_usuario_1)
        )
        p_u1 = calcular_precisao(matriz_u1.vp, matriz_u1.fp)
        r_u1 = calcular_recall(matriz_u1.vp, matriz_u1.fn)
        f1_u1 = calcular_f_measure(p_u1, r_u1)
        print(
            f"   • Top-{corte}: Precision={p_u1:.0%} | "
            f"Recall={r_u1:.0%} | F1={f1_u1:.0%}"
        )
    print("   MAE=0.4742 | MSE=0.2455. Caso individual favorável; não representa a média geral.")
    print(SEPARADOR)


def exibir_secao_roc() -> None:
    """Seção 4: Curva ROC ponto a ponto e comparação de AUC-ROC (Slide 9)."""
    print("\n=== 4. CURVA ROC E ÁREA SOB A CURVA - AUC")
    rankings_csv = carregar_rankings_usuarios()

    itens_u1 = rankings_csv["u1"]
    pontos_u1 = calcular_curva_roc_ranking(
        relevantes_ordenados=[item.relevante_binario for item in itens_u1],
        scores_ordenados=[item.score_previsto for item in itens_u1],
    )
    auc_u1 = calcular_auc_roc(pontos_u1)

    print("A) Evolução da Curva ROC por corte/limiar para o perfil u1:")
    print(
        f"{'Corte k':>7} {'Limiar':>8} {'VP':>4} {'FP':>4} {'FN':>4} {'VN':>4} "
        f"{'FPR (1-Esp.)':>14} {'TPR (Recall)':>14}"
    )
    print(SEPARADOR)
    for p in pontos_u1:
        limiar_txt = "-" if p.limiar_score is None else f"{p.limiar_score:.2f}"
        print(
            f"{p.corte:>7} {limiar_txt:>8} {p.vp:>4} {p.fp:>4} {p.fn:>4} {p.vn:>4} "
            f"{p.fpr:>14.4f} {p.tpr:>14.4f}"
        )
    print(f"AUC-ROC (u1) = {auc_u1:.4f}")

    print("\nB) Comparação de AUC-ROC entre perfis de ranking:")
    descricoes = {
        "u1": "Bom recomendador (relevantes concentrados no topo)",
        "u2": "Recomendador perfeito (todos os relevantes antes dos não relevantes)",
        "u3": "Recomendador fraco (relevantes empurrados para o fim da lista)",
    }
    for usuario, itens in rankings_csv.items():
        pontos = calcular_curva_roc_ranking(
            relevantes_ordenados=[i.relevante_binario for i in itens],
            scores_ordenados=[i.score_previsto for i in itens],
        )
        auc = calcular_auc_roc(pontos)
        print(f"   • {usuario} — {descricoes[usuario]}: AUC = {auc:.4f}")
    print(SEPARADOR)


def exibir_secao_conhecimento() -> None:
    """Seção 5: Filtragem Baseada em Conhecimento sob o protocolo Given 0 (Cap. 4 e 7)."""
    print(
        "\n=== 5. AVALIAÇÃO DE FILTRAGEM BASEADA EM CONHECIMENTO (PROTOCOLO GIVEN 0)"
    )
    catalogo = carregar_catalogo_cameras()
    res_restricoes = avaliar_conhecimento_given_zero(
        catalogo, SESSOES_CONHECIMENTO_PADRAO, estrategia="restricoes"
    )
    res_similaridade = avaliar_conhecimento_given_zero(
        catalogo, SESSOES_CONHECIMENTO_PADRAO, estrategia="similaridade", top_n=3
    )

    print(
        f"Catálogo: {len(catalogo)} câmeras (P1–P8) | "
        f"Sessões avaliadas sob Given 0 (sem histórico de notas): "
        f"{len(SESSOES_CONHECIMENTO_PADRAO)}\n"
    )
    for sessao in SESSOES_CONHECIMENTO_PADRAO:
        rec_r = list(res_restricoes.recomendacoes_por_usuario[sessao.usuario])
        rec_s = list(res_similaridade.recomendacoes_por_usuario[sessao.usuario])
        print(
            f"• {sessao.usuario:<11} ({sessao.descricao})\n"
            f"    Relevantes: {list(sessao.relevantes)} | "
            f"Restrições: {rec_r or ['(vazio — conflito)']} | "
            f"Similaridade Top-3: {rec_s}"
        )

    print(
        "\n"
        f"{'Estratégia':<40} {'Prec.':>7} {'Rec.':>7} {'F1':>7} {'Acur.':>7} "
        f"{'HitR':>6} {'Ucov':>6} {'Ccov':>6} {'NDCG':>6} {'ILS':>6}"
    )
    print(SEPARADOR)
    for res in (res_restricoes, res_similaridade):
        print(
            f"{res.estrategia:<40} {res.precisao * 100:>6.1f}% {res.recall * 100:>6.1f}% "
            f"{res.f1 * 100:>6.1f}% {res.acuracia * 100:>6.1f}% "
            f"{res.hit_rate * 100:>5.0f}% {res.cobertura_usuarios * 100:>5.0f}% "
            f"{res.cobertura_catalogo * 100:>5.0f}% {res.ndcg_medio:>6.3f} {res.ils_medio:>6.3f}"
        )
    print(SEPARADOR)
    print(
        "Síntese: restrições conjuntivas alcançam alta precisão, mas falham em sessões com\n"
        "requisitos conflitantes (Ucov menor); a similaridade LIB/MIB/CAT garante 100% de\n"
        "cobertura de usuários e maior Recall/F1, evidenciando o trade-off entre precisão e cobertura."
    )
    print(SEPARADOR)


def exibir_experimento_movielens(
    quantidades_vizinhos: list[int],
    limite_relevancia: float = 4.0,
    semente: int = 42,
    verificar_ssl: bool = True,
    pasta_dados: Path = PASTA_MOVIELENS_1M,
    carregador: Callable[[], list[AvaliacaoFilme]] | None = None,
) -> int:
    """Seção 6: Executa e imprime os 7 passos do Projeto MovieLens 1M."""
    print("\n=== 6. PROJETO MOVIELENS 1M — RECOMENDADOR COLABORATIVO (80% TREINO / 20% TESTE)")
    arquivo_notas = pasta_dados / "ratings.dat"
    ler_base = carregador or (lambda: carregar_movielens_1m(pasta_dados))

    try:
        # Passo 1: baixar (se necessário) e carregar ratings.dat.
        print("Passo 1/7: Verificando/baixando a base oficial MovieLens 1M...")
        if not arquivo_notas.is_file():
            baixar_movielens_1m(destino=pasta_dados, verificar_ssl=verificar_ssl)
        avaliacoes = ler_base()

        # Passo 2: dividir em 80% treinamento e 20% teste e calcular esparsidade.
        print("Passo 2/7: Dividindo a base em 80% treinamento e 20% teste (semente fixa)...")
        treinamento, teste = dividir_treinamento_teste(
            avaliacoes, proporcao_teste=0.2, semente=semente
        )
        del avaliacoes
        resumo_base = resumir_base_movielens(treinamento, teste)

        print(
            f"   Registros: {resumo_base.total_avaliacoes:,} | "
            f"Usuários (|U|): {resumo_base.usuarios_unicos:,} | "
            f"Filmes (|I|): {resumo_base.filmes_unicos:,} | "
            f"Esparsidade: {resumo_base.esparsidade * 100:.2f}%"
        )
        print(
            f"   Treino: {resumo_base.total_treino:,} ({resumo_base.proporcao_treino:.0%}) | "
            f"Teste: {resumo_base.total_teste:,} ({resumo_base.proporcao_teste:.0%}) | "
            f"Semente: {semente}"
        )

        # Passos 3 a 7: treinar (80%), testar (20%), avaliar métricas e comparar k vizinhos.
        print(
            "Passos 3–7/7: Treinando colaborativo (Pearson) nos 80%, testando nos 20% e "
            f"comparando k = {sorted(set(quantidades_vizinhos))}..."
        )
        print(
            f"   Critério de relevância: nota real >= {limite_relevancia:.1f} "
            f"e previsão >= {limite_relevancia:.1f}."
        )
        print("   Calculando previsões; a base completa (1M) pode levar alguns minutos...\n")

        resultados = avaliar_recomendador(
            treinamento,
            teste,
            quantidades_vizinhos=quantidades_vizinhos,
            limite_relevancia=limite_relevancia,
        )
    except (OSError, URLError, BadZipFile, ValueError, KeyError) as erro:
        print(f"Não foi possível executar o experimento MovieLens: {erro}")
        return 2

    print(
        f"{'k':>5} {'Precision':>10} {'Recall':>10} {'F1':>9} "
        f"{'MAE':>9} {'MSE':>9} {'RMSE':>9} {'NMAE':>9} {'Acurácia':>10}"
    )
    print(SEPARADOR)
    for r in resultados:
        print(
            f"{r.vizinhos:>5} {r.precisao * 100:>9.2f}% {r.recall * 100:>9.2f}% "
            f"{r.f1 * 100:>8.2f}% {r.mae:>9.4f} {r.mse:>9.4f} {r.rmse:>9.4f} "
            f"{r.nmae:>9.4f} {r.acuracia * 100:>9.2f}%"
        )
    print(SEPARADOR)

    print("\nMatriz de confusão e cobertura por quantidade de vizinhos (k):")
    for r in resultados:
        print(
            f"  k={r.vizinhos:<3} | VP={r.verdadeiros_positivos:,} "
            f"FP={r.falsos_positivos:,} FN={r.falsos_negativos:,} VN={r.verdadeiros_negativos:,} | "
            f"Cob.Viz={r.cobertura_vizinhos * 100:.2f}% | "
            f"Ucov={r.cobertura_usuarios * 100:.2f}% | Ccov={r.cobertura_catalogo * 100:.2f}%"
        )

    melhores = comparar_resultados_vizinhos(resultados)
    print("\nComparativo entre quantidades de vizinhos (Passo 7):")
    print(
        f"  • Menor MAE:       k = {melhores['menor_mae'].vizinhos} ({melhores['menor_mae'].mae:.4f})\n"
        f"  • Menor MSE:       k = {melhores['menor_mse'].vizinhos} ({melhores['menor_mse'].mse:.4f})\n"
        f"  • Menor RMSE:      k = {melhores['menor_rmse'].vizinhos} ({melhores['menor_rmse'].rmse:.4f})\n"
        f"  • Maior Precision: k = {melhores['maior_precisao'].vizinhos} "
        f"({melhores['maior_precisao'].precisao * 100:.2f}%)\n"
        f"  • Maior Recall:    k = {melhores['maior_recall'].vizinhos} "
        f"({melhores['maior_recall'].recall * 100:.2f}%)\n"
        f"  • Maior F1:        k = {melhores['maior_f1'].vizinhos} "
        f"({melhores['maior_f1'].f1 * 100:.2f}%)"
    )
    ranking_taxa_erro = sorted(
        resultados, key=lambda resultado: (resultado.taxa_erro, resultado.vizinhos)
    )
    print("\nRanking por Taxa de Erro (menor é melhor):")
    print(f"  {'Pos.':>4} {'k':>5} {'Taxa Erro':>12} {'MAE':>10} {'MSE':>10}")
    for posicao, resultado in enumerate(ranking_taxa_erro, start=1):
        print(
            f"  {posicao:>4} {resultado.vizinhos:>5} "
            f"{resultado.taxa_erro:>11.2%} {resultado.mae:>10.4f} {resultado.mse:>10.4f}"
        )
    print("  Taxa de Erro = (FP + FN) / total de avaliações de teste.")
    print(f"\n{SEPARADOR}")
    print("LEITURA DOS RESULTADOS — QUANTIDADE DE VIZINHOS")
    print(SEPARADOR)
    print("k = máximo de usuários semelhantes usados em cada previsão.")
    print("As notas dos vizinhos são ponderadas pela similaridade de Pearson.")
    primeiro_k, ultimo_k = resultados[0], resultados[-1]
    if primeiro_k.vizinhos != ultimo_k.vizinhos:
        print(f"\nComparação: k={primeiro_k.vizinhos} → k={ultimo_k.vizinhos}")
        print(f"  {'Métrica':<12} {f'k={primeiro_k.vizinhos}':>10} {f'k={ultimo_k.vizinhos}':>10}")
        print(f"  {'Precision':<12} {primeiro_k.precisao:>9.2%} {ultimo_k.precisao:>9.2%}")
        print(f"  {'Recall':<12} {primeiro_k.recall:>9.2%} {ultimo_k.recall:>9.2%}")
        print(f"  {'F1':<12} {primeiro_k.f1:>9.2%} {ultimo_k.f1:>9.2%}")
        print(f"  {'MAE':<12} {primeiro_k.mae:>10.4f} {ultimo_k.mae:>10.4f}")
        print(f"  {'MSE':<12} {primeiro_k.mse:>10.4f} {ultimo_k.mse:>10.4f}")
        print(f"  {'Ucov':<12} {primeiro_k.cobertura_usuarios:>9.2%} {ultimo_k.cobertura_usuarios:>9.2%}")
        print(f"  {'Ccov':<12} {primeiro_k.cobertura_catalogo:>9.2%} {ultimo_k.cobertura_catalogo:>9.2%}")
        print(
            "\nInterpretação: compare a qualidade das previsões com a cobertura; "
            "o k preferível depende do objetivo do recomendador."
        )
    print(SEPARADOR)
    return 0


__all__ = [
    "SEPARADOR",
    "exibir_experimento_movielens",
    "exibir_secao_classificacao",
    "exibir_secao_conhecimento",
    "exibir_secao_erros",
    "exibir_secao_ranking",
    "exibir_secao_roc",
]
