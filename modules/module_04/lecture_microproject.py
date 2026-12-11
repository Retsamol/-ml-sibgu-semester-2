"""Заготовка для проекта «Выпустить фильтр для новой рассылки»."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


# Строка содержит ключ группы, метку и текст. Метка 1 означает рассылку.
train = [
    ("P1", 1, "claim prize now"), ("P1", 1, "claim your prize"),
    ("P2", 1, "free bonus today"), ("P2", 1, "get free bonus"),
    ("H1", 0, "order is ready"), ("H1", 0, "pickup your order"),
    ("H2", 0, "meeting starts now"), ("H2", 0, "meeting at noon"),
]
validation = [
    ("P3", 1, "prizes await"), ("P3", 1, "claaim prize now"),
    ("H3", 0, "order ready today"), ("H3", 0, "meet at noon"),
]
test = [
    ("P4", 1, "prizes nearby"), ("P4", 1, "fre bonus today"),
    ("H4", 0, "office meeting today"), ("H4", 0, "deliver package"),
]
transfer = ["zzzzzz"]
settings = {"слова": ("word", (1, 1)), "фрагменты": ("char_wb", (3, 5))}


def fit_filter(analyzer, ngram_range, rows):
    """Проверить структуру rows, обучить конвейер и вернуть его."""
    raise NotImplementedError("Выделите тексты и метки, соберите и обучите конвейер.")


# Убедитесь, что группы трёх частей попарно не пересекаются.
# Выберите фильтр по цене ошибок на validation. Затем откройте test.
