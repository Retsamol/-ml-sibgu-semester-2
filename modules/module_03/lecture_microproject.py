"""Заготовка для проекта «Выбрать модель для следующих часов»."""

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor


# Номер часа в смене и календарный тип смены.
X = [(i % 4, (i // 4) % 2) for i in range(20)]
y = [
    8, 12, 21, 18, 15, 25, 19, 9, 9, 13, 22, 18,
    16, 25, 18, 10, 9, 14, 29, 21,
]
blocks = [(8, 12), (12, 16)]
test_block = (16, 20)
models = {
    "медиана": DummyRegressor(strategy="median"),
    "дерево": DecisionTreeRegressor(max_depth=2, random_state=17),
    "лес": RandomForestRegressor(n_estimators=24, max_depth=2, random_state=17),
}


def predict_block(model, start, end):
    """Вернуть прогнозы для часов с номера start до end, не включая end."""
    candidate = clone(model)
    raise NotImplementedError("Обучите candidate на ранних часах и спрогнозируйте блок.")


# Рассчитайте mean_absolute_error для каждого кандидата в каждом блоке.
# После выбора кандидата сравните прогноз с фактами позднего блока.
