"""Testes unitários das métricas de avaliação, conhecimento e experimento MovieLens (Atividade 4)."""

from contextlib import redirect_stdout
from io import BytesIO, StringIO
from math import log2, sqrt
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError
from zipfile import ZipFile

from avaliacao.classificacao import (
    MatrizConfusao,
    avaliar_classificacao,
    calcular_acuracia,
    calcular_f_measure,
    calcular_precisao,
    calcular_recall,
    calcular_taxa_erro,
)
from avaliacao.cobertura import (
    calcular_cobertura_catalogo,
    calcular_cobertura_usuarios,
    calcular_esparsidade,
    calcular_hit_rate,
    calcular_ils,
)
from avaliacao.colaborativo import RecomendadorColaborativo
from avaliacao.conhecimento import (
    SESSOES_CONHECIMENTO_PADRAO,
    avaliar_conhecimento_given_zero,
    carregar_catalogo_cameras,
    recomendar_por_restricoes,
    recomendar_por_similaridade,
)
from avaliacao.dados import carregar_predicoes_notas, carregar_rankings_usuarios
from avaliacao.erro import (
    calcular_mae,
    calcular_mse,
    calcular_nmae,
    calcular_rmse,
    resumir_erros,
)
from avaliacao.exemplos import (
    RANKING_SLIDE8,
    RECOMENDADOR_1_SLIDE10,
    RECOMENDADOR_2_SLIDE10,
    RECSET_USUARIO_234_LIVRO,
    TESTE_USUARIO_234_LIVRO,
    TOTAL_CATALOGO_SLIDE10,
    TOTAL_RELEVANTES_SLIDE10,
)
from avaliacao.experimento import (
    avaliar_recomendador,
    comparar_resultados_vizinhos,
    resumir_base_movielens,
)
from avaliacao.movielens import (
    AvaliacaoFilme,
    baixar_movielens_1m,
    carregar_movielens_1m,
    dividir_treinamento_teste,
)
from avaliacao.ranking import (
    calcular_dcg,
    calcular_dcg_medio_usuarios,
    calcular_idcg,
    calcular_lift_index,
    calcular_ndcg,
    calcular_ndcg_medio_usuarios,
    calcular_rank_score_half_life,
    detalhar_dcg_posicoes,
)
from avaliacao.roc import calcular_auc_roc, calcular_curva_roc_ranking
import main as script_principal


class ClassificacaoSlideTests(unittest.TestCase):
    def test_exercicio_slide10_recomendador_1(self) -> None:
        matriz = MatrizConfusao.de_resultados_binarios(
            RECOMENDADOR_1_SLIDE10,
            total_relevantes=TOTAL_RELEVANTES_SLIDE10,
            total_catalogo=TOTAL_CATALOGO_SLIDE10,
        )
        self.assertEqual((matriz.vp, matriz.fp, matriz.fn, matriz.vn), (5, 5, 15, 25))
        resumo = avaliar_classificacao(matriz)
        self.assertAlmostEqual(resumo.precisao, 0.50)
        self.assertAlmostEqual(resumo.recall, 0.25)
        self.assertAlmostEqual(resumo.f1, 1.0 / 3.0)
        self.assertAlmostEqual(resumo.acuracia or 0.0, 0.60)
        self.assertAlmostEqual(resumo.taxa_erro or 0.0, 0.40)

    def test_exercicio_slide10_recomendador_2(self) -> None:
        matriz = MatrizConfusao.de_resultados_binarios(
            RECOMENDADOR_2_SLIDE10,
            total_relevantes=TOTAL_RELEVANTES_SLIDE10,
            total_catalogo=TOTAL_CATALOGO_SLIDE10,
        )
        self.assertEqual((matriz.vp, matriz.fp, matriz.fn, matriz.vn), (3, 2, 17, 28))
        resumo = avaliar_classificacao(matriz)
        self.assertAlmostEqual(resumo.precisao, 0.60)
        self.assertAlmostEqual(resumo.recall, 0.15)
        self.assertAlmostEqual(resumo.f1, 0.24)
        self.assertAlmostEqual(
            (resumo.acuracia or 0.0) + (resumo.taxa_erro or 0.0), 1.0
        )

    def test_construcao_por_conjuntos_e_validacoes(self) -> None:
        matriz = MatrizConfusao.de_conjuntos(
            itens_recuperados=["m1", "m2", "m3"],
            itens_relevantes=["m2", "m3", "m4"],
            catalogo_completo=["m1", "m2", "m3", "m4", "m5"],
        )
        self.assertEqual((matriz.vp, matriz.fp, matriz.fn, matriz.vn), (2, 1, 1, 1))
        self.assertEqual(calcular_f_measure(0.0, 0.0), 0.0)

        with self.assertRaises(ValueError):
            calcular_precisao(0, 0)
        with self.assertRaises(ValueError):
            calcular_recall(0, 0)
        with self.assertRaises(ValueError):
            calcular_acuracia(0, 0, 0, 0)
        with self.assertRaises(ValueError):
            calcular_taxa_erro(0, 0, 0, 0)
        with self.assertRaises(ValueError):
            MatrizConfusao(-1, 0, 0, 0)


class ErroPredicaoTests(unittest.TestCase):
    def test_comparacao_mae_nmae_mse_rmse_base_csv(self) -> None:
        registros = carregar_predicoes_notas()
        reais = [r.nota_real for r in registros]
        prev_a = [r.modelo_a for r in registros]
        prev_b = [r.modelo_b for r in registros]

        self.assertAlmostEqual(calcular_mae(reais, prev_a), 0.50)
        self.assertAlmostEqual(calcular_mae(reais, prev_b), 0.50)
        self.assertAlmostEqual(calcular_nmae(reais, prev_a, 1.0, 5.0), 0.125)

        self.assertAlmostEqual(calcular_mse(reais, prev_a), 0.25)
        self.assertAlmostEqual(calcular_rmse(reais, prev_a), 0.50)

        self.assertAlmostEqual(calcular_mse(reais, prev_b), 1.00)
        self.assertAlmostEqual(calcular_rmse(reais, prev_b), 1.00)

        resumo_b = resumir_erros(reais, prev_b)
        self.assertEqual(resumo_b.n, 8)
        self.assertAlmostEqual(resumo_b.maior_erro_absoluto, 2.0)
        self.assertAlmostEqual(resumo_b.nmae or 0.0, 0.125)

    def test_validacao_entradas_invalidas(self) -> None:
        with self.assertRaises(ValueError):
            calcular_mae([], [])
        with self.assertRaises(ValueError):
            calcular_mse([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            calcular_rmse([float("nan")], [3.0])
        with self.assertRaises(ValueError):
            calcular_nmae([4.0], [3.5], nota_min=5.0, nota_max=5.0)


class RankingDCGELivroCap7Tests(unittest.TestCase):
    def test_exemplo_exato_slide8(self) -> None:
        passos = detalhar_dcg_posicoes(RANKING_SLIDE8)
        self.assertAlmostEqual(passos[0].ganho_descontado, 3.00)
        self.assertAlmostEqual(passos[1].ganho_descontado, 2.00)
        self.assertAlmostEqual(passos[2].ganho_descontado, 3.0 / log2(3))

        dcg = calcular_dcg(RANKING_SLIDE8)
        self.assertAlmostEqual(round(dcg, 2), 6.89)

        idcg = calcular_idcg(RANKING_SLIDE8)
        self.assertAlmostEqual(idcg, 3.0 + 3.0 + 2.0 / log2(3))
        self.assertAlmostEqual(calcular_ndcg(RANKING_SLIDE8), dcg / idcg)

    def test_ndcg_perfeito_nulo_e_multiusuario(self) -> None:
        self.assertAlmostEqual(calcular_ndcg([3, 3, 2, 1, 0]), 1.0)
        self.assertEqual(calcular_ndcg([0, 0, 0]), 0.0)

        rankings = {"u1": [3, 2, 3], "u2": [3, 3, 2]}
        dcg_medio = calcular_dcg_medio_usuarios(rankings)
        self.assertAlmostEqual(
            dcg_medio, (calcular_dcg([3, 2, 3]) + calcular_dcg([3, 3, 2])) / 2.0
        )
        ndcg_medio = calcular_ndcg_medio_usuarios(rankings)
        self.assertAlmostEqual(ndcg_medio, (calcular_ndcg([3, 2, 3]) + 1.0) / 2.0)

    def test_exemplo_usuario_234_capitulo_7_livro(self) -> None:
        # Tabela 7.4 e pp. 180-183: MAE = 0.65, Top-5 P=1/5 R=1/2, Top-20 P=1/10 R=1
        scores = dict(RECSET_USUARIO_234_LIVRO)
        reais = [TESTE_USUARIO_234_LIVRO[m] for m in TESTE_USUARIO_234_LIVRO]
        previstos = [scores[m] for m in TESTE_USUARIO_234_LIVRO]
        self.assertAlmostEqual(calcular_mae(reais, previstos), 0.65)

        relevantes = set(TESTE_USUARIO_234_LIVRO.keys())
        m_top3 = MatrizConfusao.de_conjuntos(
            [m for m, _ in RECSET_USUARIO_234_LIVRO[:3]], relevantes
        )
        self.assertAlmostEqual(calcular_precisao(m_top3.vp, m_top3.fp), 0.0)
        self.assertAlmostEqual(calcular_recall(m_top3.vp, m_top3.fn), 0.0)

        m_top5 = MatrizConfusao.de_conjuntos(
            [m for m, _ in RECSET_USUARIO_234_LIVRO[:5]], relevantes
        )
        self.assertAlmostEqual(calcular_precisao(m_top5.vp, m_top5.fp), 0.20)
        self.assertAlmostEqual(calcular_recall(m_top5.vp, m_top5.fn), 0.50)

        m_top20 = MatrizConfusao.de_conjuntos(
            [m for m, _ in RECSET_USUARIO_234_LIVRO[:20]], relevantes
        )
        self.assertAlmostEqual(calcular_precisao(m_top20.vp, m_top20.fp), 0.10)
        self.assertAlmostEqual(calcular_recall(m_top20.vp, m_top20.fn), 1.00)

        # Half-life utility rank score (Eq. 7.8–7.10): 1.08 / 1.93 = 0.56
        rs = calcular_rank_score_half_life([4, 20], total_relevantes_teste=2, alfa=10.0)
        self.assertAlmostEqual(round(rs.rank_score, 2), 1.08)
        self.assertAlmostEqual(round(rs.rank_score_max, 2), 1.93)
        self.assertAlmostEqual(round(rs.normalizado, 2), 0.56)

        # Lift Index (Eq. 7.11–7.12): (0.9 * 1 + 0.1 * 1) / 2 = 0.50
        self.assertAlmostEqual(calcular_lift_index([4, 20], tamanho_lista=20), 0.50)
        self.assertEqual(calcular_lift_index([], tamanho_lista=20), 0.0)

    def test_esparsidade_hit_rate_cobertura_e_ils(self) -> None:
        # Tabela 7.2 do livro: MovieLens 1M -> 6040 usuários, 3900 filmes, 1M notas (~0.9575)
        esp = calcular_esparsidade(1_000_209, 6_040, 3_900)
        self.assertAlmostEqual(esp, 0.9575, places=3)

        self.assertAlmostEqual(
            calcular_hit_rate({"u1": 2, "u2": 0, "u3": 1, "u4": 0}), 0.50
        )

        recs = {"u1": ["i1", "i2"], "u2": [], "u3": ["i2", "i3"]}
        self.assertAlmostEqual(calcular_cobertura_usuarios(recs), 2 / 3)
        self.assertAlmostEqual(
            calcular_cobertura_catalogo(recs, ["i1", "i2", "i3", "i4"]), 0.75
        )

        # ILS com 3 itens de similaridade constante 0.5: 3 pares * 0.5 = 1.5
        self.assertAlmostEqual(calcular_ils(["a", "b", "c"], lambda _x, _y: 0.5), 1.5)
        self.assertEqual(calcular_ils(["a"], lambda _x, _y: 1.0), 0.0)


class CurvaROCTests(unittest.TestCase):
    def test_auc_perfeito_aleatorio_e_usuarios_csv(self) -> None:
        pontos_perfeitos = calcular_curva_roc_ranking([1, 1, 1, 0, 0, 0])
        self.assertAlmostEqual(calcular_auc_roc(pontos_perfeitos), 1.0)

        pontos_invertidos = calcular_curva_roc_ranking([0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(calcular_auc_roc(pontos_invertidos), 0.0)

        pontos_empate = calcular_curva_roc_ranking(
            [1, 0, 1, 0], scores_ordenados=[0.5, 0.5, 0.5, 0.5]
        )
        self.assertAlmostEqual(calcular_auc_roc(pontos_empate), 0.5)

        rankings = carregar_rankings_usuarios()
        auc_u1 = calcular_auc_roc(
            calcular_curva_roc_ranking(
                [i.relevante_binario for i in rankings["u1"]],
                [i.score_previsto for i in rankings["u1"]],
            )
        )
        auc_u2 = calcular_auc_roc(
            calcular_curva_roc_ranking(
                [i.relevante_binario for i in rankings["u2"]],
                [i.score_previsto for i in rankings["u2"]],
            )
        )
        auc_u3 = calcular_auc_roc(
            calcular_curva_roc_ranking(
                [i.relevante_binario for i in rankings["u3"]],
                [i.score_previsto for i in rankings["u3"]],
            )
        )
        self.assertAlmostEqual(auc_u1, 0.8125)
        self.assertAlmostEqual(auc_u2, 1.0000)
        self.assertAlmostEqual(auc_u3, 0.3750)


class FiltragemConhecimentoGivenZeroTests(unittest.TestCase):
    def test_restricoes_vs_similaridade_no_catalogo_cameras(self) -> None:
        catalogo = carregar_catalogo_cameras()
        self.assertEqual(len(catalogo), 8)

        sessao_conflito = SESSOES_CONHECIMENTO_PADRAO[1]  # u_viagem
        self.assertEqual(recomendar_por_restricoes(catalogo, sessao_conflito), [])
        top_sim = recomendar_por_similaridade(catalogo, sessao_conflito, top_n=3)
        self.assertEqual(top_sim[0][0], "P4")

        res_r = avaliar_conhecimento_given_zero(
            catalogo, SESSOES_CONHECIMENTO_PADRAO, estrategia="restricoes"
        )
        res_s = avaliar_conhecimento_given_zero(
            catalogo, SESSOES_CONHECIMENTO_PADRAO, estrategia="similaridade", top_n=3
        )

        # Restrições têm precisão perfeita, mas perdem cobertura/recall na sessão conflitante
        self.assertAlmostEqual(res_r.precisao, 1.0)
        self.assertAlmostEqual(res_r.cobertura_usuarios, 0.75)
        self.assertAlmostEqual(res_r.hit_rate, 0.75)

        # Similaridade garante cobertura total de usuários, catálogo e recall 100%
        self.assertAlmostEqual(res_s.cobertura_usuarios, 1.0)
        self.assertAlmostEqual(res_s.cobertura_catalogo, 1.0)
        self.assertAlmostEqual(res_s.hit_rate, 1.0)
        self.assertAlmostEqual(res_s.recall, 1.0)
        self.assertGreater(res_s.f1, res_r.f1)
        self.assertGreater(res_s.ndcg_medio, res_r.ndcg_medio)


class MovieLensEColaborativoTests(unittest.TestCase):
    def test_carregar_movielens_e_divisao_80_20_reproduzivel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pasta = Path(tmpdir)
            linhas = [
                f"u{(i % 5) + 1}::m{(i % 10) + 1}::{(i % 5) + 1}::100000{i}\n"
                for i in range(50)
            ]
            (pasta / "ratings.dat").write_text("".join(linhas), encoding="utf-8")

            avaliacoes = carregar_movielens_1m(pasta)
            self.assertEqual(len(avaliacoes), 50)

            treino_1, teste_1 = dividir_treinamento_teste(avaliacoes, 0.2, semente=42)
            treino_2, teste_2 = dividir_treinamento_teste(avaliacoes, 0.2, semente=42)
            self.assertEqual(len(treino_1), 40)
            self.assertEqual(len(teste_1), 10)
            self.assertEqual(treino_1, treino_2)
            self.assertEqual(teste_1, teste_2)

            resumo = resumir_base_movielens(treino_1, teste_1)
            self.assertEqual(resumo.total_avaliacoes, 50)
            self.assertAlmostEqual(resumo.proporcao_treino, 0.80)
            self.assertAlmostEqual(resumo.proporcao_teste, 0.20)

    def test_carregar_movielens_rejeita_registro_invalido(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pasta = Path(tmpdir)
            (pasta / "ratings.dat").write_text("u1::m1::9::12345\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                carregar_movielens_1m(pasta)

    def test_download_movielens_recupera_de_erro_ssl_via_curl_seguro(self) -> None:
        buffer_zip = BytesIO()
        with ZipFile(buffer_zip, "w") as zf:
            zf.writestr("ml-1m/ratings.dat", "1::10::5::1000\n")
            zf.writestr("ml-1m/README", "MovieLens 1M README\n")
        bytes_zip = buffer_zip.getvalue()

        erro_ssl = URLError(ssl.SSLCertVerificationError("unable to get local issuer certificate"))
        with tempfile.TemporaryDirectory() as tmpdir:
            pasta = Path(tmpdir)
            with (
                patch("avaliacao.movielens.urlopen", side_effect=erro_ssl),
                patch("avaliacao.movielens._obter_bundles_ca_confiaveis", return_value=[]),
                patch("avaliacao.movielens._baixar_com_curl_seguro", return_value=bytes_zip),
            ):
                baixar_movielens_1m(destino=pasta)

            self.assertTrue((pasta / "ratings.dat").is_file())
            self.assertTrue((pasta / "README").is_file())
            avaliacoes = carregar_movielens_1m(pasta)
            self.assertEqual(len(avaliacoes), 1)

    def test_download_movielens_exibe_orientacao_quando_ssl_falha_em_todos_os_meios(self) -> None:
        erro_ssl = URLError(ssl.SSLCertVerificationError("unable to get local issuer certificate"))
        with tempfile.TemporaryDirectory() as tmpdir:
            pasta = Path(tmpdir)
            with (
                patch("avaliacao.movielens.urlopen", side_effect=erro_ssl),
                patch("avaliacao.movielens._obter_bundles_ca_confiaveis", return_value=[]),
                patch("avaliacao.movielens._baixar_com_curl_seguro", return_value=None),
                self.assertRaises(URLError) as ctx,
            ):
                baixar_movielens_1m(destino=pasta)

            self.assertIn("--sem-verificar-ssl", str(ctx.exception))

    def test_colaborativo_tabela_2_1_livro_alice(self) -> None:
        # Tabela 2.1 do Livro (Jannach et al., pp. 14-16)
        treino = [
            AvaliacaoFilme("Alice", "Item1", 5.0),
            AvaliacaoFilme("Alice", "Item2", 3.0),
            AvaliacaoFilme("Alice", "Item3", 4.0),
            AvaliacaoFilme("Alice", "Item4", 4.0),
            AvaliacaoFilme("User1", "Item1", 3.0),
            AvaliacaoFilme("User1", "Item2", 1.0),
            AvaliacaoFilme("User1", "Item3", 2.0),
            AvaliacaoFilme("User1", "Item4", 3.0),
            AvaliacaoFilme("User1", "Item5", 3.0),
            AvaliacaoFilme("User2", "Item1", 4.0),
            AvaliacaoFilme("User2", "Item2", 3.0),
            AvaliacaoFilme("User2", "Item3", 4.0),
            AvaliacaoFilme("User2", "Item4", 3.0),
            AvaliacaoFilme("User2", "Item5", 5.0),
            AvaliacaoFilme("User3", "Item1", 3.0),
            AvaliacaoFilme("User3", "Item2", 3.0),
            AvaliacaoFilme("User3", "Item3", 1.0),
            AvaliacaoFilme("User3", "Item4", 5.0),
            AvaliacaoFilme("User3", "Item5", 4.0),
            AvaliacaoFilme("User4", "Item1", 1.0),
            AvaliacaoFilme("User4", "Item2", 5.0),
            AvaliacaoFilme("User4", "Item3", 5.0),
            AvaliacaoFilme("User4", "Item4", 2.0),
            AvaliacaoFilme("User4", "Item5", 1.0),
        ]
        rec = RecomendadorColaborativo(treino, min_comum=2)
        self.assertAlmostEqual(rec.similaridade("Alice", "User1"), 0.8528, places=3)
        self.assertAlmostEqual(rec.similaridade("Alice", "User2"), 0.7071, places=3)
        self.assertAlmostEqual(rec.similaridade("Alice", "User3"), 0.0, places=4)
        self.assertLess(rec.similaridade("Alice", "User4"), -0.75)

        # Previsão com 2 vizinhos (User1 e User2) reproduz ~4.87 (Eq. 2.4 do livro)
        pred_k2 = rec.prever("Alice", "Item5", k=2)
        self.assertAlmostEqual(pred_k2, 4.87, places=2)

        # Com k=1 usa somente o vizinho mais próximo (User1): 4.0 + (3.0 - 2.4) = 4.6
        pred_k1 = rec.prever("Alice", "Item5", k=1)
        self.assertAlmostEqual(pred_k1, 4.60, places=2)

        # Filme desconhecido recorre à média do usuário (4.0)
        nota_fallback, vizinhos_usados = rec.prever_varios_k_detalhado(
            "Alice", "ItemInexistente", [2]
        )[2]
        self.assertAlmostEqual(nota_fallback, 4.0)
        self.assertEqual(vizinhos_usados, 0)

    def test_avaliar_recomendador_e_comparacao_de_vizinhos(self) -> None:
        treino = [
            AvaliacaoFilme("Alice", "i1", 5.0),
            AvaliacaoFilme("Alice", "i2", 3.0),
            AvaliacaoFilme("Alice", "i3", 4.0),
            AvaliacaoFilme("Alice", "i4", 4.0),
            AvaliacaoFilme("User1", "i1", 3.0),
            AvaliacaoFilme("User1", "i2", 1.0),
            AvaliacaoFilme("User1", "i3", 2.0),
            AvaliacaoFilme("User1", "i4", 3.0),
            AvaliacaoFilme("User1", "i5", 3.0),
            AvaliacaoFilme("User1", "i6", 1.0),
            AvaliacaoFilme("User2", "i1", 4.0),
            AvaliacaoFilme("User2", "i2", 3.0),
            AvaliacaoFilme("User2", "i3", 4.0),
            AvaliacaoFilme("User2", "i4", 3.0),
            AvaliacaoFilme("User2", "i5", 5.0),
            AvaliacaoFilme("User2", "i6", 2.0),
        ]
        teste = [
            AvaliacaoFilme("Alice", "i5", 5.0),
            AvaliacaoFilme("Alice", "i6", 2.0),
        ]

        resultados = avaliar_recomendador(
            treino,
            teste,
            quantidades_vizinhos=[1, 2],
            limite_relevancia=4.0,
            mostrar_progresso=False,
        )
        self.assertEqual([r.vizinhos for r in resultados], [1, 2])
        for res in resultados:
            self.assertEqual(res.quantidade, 2)
            self.assertAlmostEqual(res.rmse, sqrt(res.mse))
            self.assertAlmostEqual(res.nmae, res.mae / 4.0)
            self.assertEqual(
                res.verdadeiros_positivos
                + res.falsos_positivos
                + res.falsos_negativos
                + res.verdadeiros_negativos,
                2,
            )
            self.assertAlmostEqual(res.acuracia + res.taxa_erro, 1.0)
            self.assertAlmostEqual(res.cobertura_vizinhos, 1.0)
            self.assertAlmostEqual(res.cobertura_usuarios, 1.0)

        melhores = comparar_resultados_vizinhos(resultados)
        self.assertIn(melhores["menor_mae"].vizinhos, (1, 2))
        self.assertIn(melhores["maior_precisao"].vizinhos, (1, 2))


class MainExecucaoTests(unittest.TestCase):
    def test_main_executa_todas_as_secoes_sem_erros(self) -> None:
        saida = StringIO()
        with redirect_stdout(saida):
            codigo = script_principal.main()
        texto = saida.getvalue()
        self.assertEqual(codigo, 0)
        self.assertIn("Recomendador 1 (Top-10)", texto)
        self.assertIn("Modelo A (erros leves)", texto)
        self.assertIn("DCG = 6.8928", texto)
        self.assertIn("Half-Life Rank Score", texto)
        self.assertIn("AUC-ROC (u1) = 0.8125", texto)
        self.assertIn("FILTRAGEM BASEADA EM CONHECIMENTO", texto)

    def test_main_fluxo_movielens_com_base_local_temporaria(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pasta = Path(tmpdir)
            linhas = []
            for u in range(1, 7):
                for m in range(1, 9):
                    nota = ((u + m) % 5) + 1
                    linhas.append(f"{u}::{m}::{nota}::100000\n")
            (pasta / "ratings.dat").write_text("".join(linhas), encoding="utf-8")

            saida = StringIO()
            with (
                patch.object(script_principal, "PASTA_MOVIELENS_1M", pasta),
                patch.object(
                    script_principal,
                    "carregar_movielens_1m",
                    lambda: carregar_movielens_1m(pasta),
                ),
                redirect_stdout(saida),
            ):
                codigo = script_principal.main(["--movielens", "--vizinhos", "2", "4"])

            texto = saida.getvalue()
            self.assertEqual(codigo, 0)
            self.assertIn("PROJETO MOVIELENS 1M", texto)
            self.assertIn("Esparsidade:", texto)
            self.assertIn("Comparativo entre quantidades de vizinhos (Passo 7)", texto)


if __name__ == "__main__":
    unittest.main()
