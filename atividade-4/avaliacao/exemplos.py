"""Exemplos literais dos slides (MetricasDeAvaliacao.pdf) e do livro (Jannach et al.)."""

# Slide 8 — Exemplo passo a passo de DCG (1º lugar: 3, 2º lugar: 2, 3º lugar: 3)
RANKING_SLIDE8: list[float] = [3.0, 2.0, 3.0]

# Slide 10 — Exercícios de Precision e Recall
# Legenda do slide: "Total Relevantes = [quadrado verde] x 20"
TOTAL_RELEVANTES_SLIDE10: int = 20

# Catálogo total adotado para ilustrar também VN, Acurácia e Taxa de Erro (Slide 4).
# Nota: Precision, Recall e F1 independem deste valor (usam apenas VP, FP e FN).
TOTAL_CATALOGO_SLIDE10: int = 50

# Recomendador 1 (posições 1 a 10):
# Vermelho=0 (não relevante), Verde=1 (relevante)
# Posições verdes no slide: 2, 3, 7, 8 e 10 -> 5 relevantes em 10 recuperados
RECOMENDADOR_1_SLIDE10: list[int] = [0, 1, 1, 0, 0, 0, 1, 1, 0, 1]

# Recomendador 2 (posições 1 a 5):
# Posições verdes no slide: 2, 4 e 5 -> 3 relevantes em 5 recuperados
RECOMENDADOR_2_SLIDE10: list[int] = [0, 1, 0, 1, 1]

# Livro Capítulo 7 — Tabela 7.4 e Seção 7.4.2 (Usuário 234, pp. 178–183)
# 10 avaliações divididas em 80% treinamento (8 notas) e 20% teste (filmes 539 e 719).
TREINO_USUARIO_234_LIVRO: dict[str, float] = {
    "110": 5.0,
    "151": 5.0,
    "260": 3.0,
    "376": 5.0,
    "590": 5.0,
    "649": 1.0,
    "734": 3.0,
    "736": 2.0,
}
TESTE_USUARIO_234_LIVRO: dict[str, float] = {
    "539": 4.0,
    "719": 5.0,
}

# Lista recset_234 da p. 181 do livro: acertos na 4ª posição (539, 4.1) e na 20ª (719, 3.8).
RECSET_USUARIO_234_LIVRO: list[tuple[str, float]] = [
    ("912", 4.8),
    ("47", 4.5),
    ("263", 4.4),
    ("539", 4.1),
    ("348", 4.0),
    ("101", 3.99),
    ("102", 3.98),
    ("103", 3.97),
    ("104", 3.96),
    ("105", 3.95),
    ("106", 3.94),
    ("107", 3.93),
    ("108", 3.92),
    ("109", 3.91),
    ("111", 3.90),
    ("112", 3.89),
    ("113", 3.88),
    ("114", 3.87),
    ("115", 3.85),
    ("719", 3.8),
]
