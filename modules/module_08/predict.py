"""Новый процесс читает доверенный конвейер и возвращает результат по ключу."""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def predict(model_path, input_path):
    frame = pd.read_csv(input_path)
    required = {"id", "km", "service"}
    if set(frame) != required:
        raise ValueError("Ожидаются столбцы id, km, service")
    if frame.empty or frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError("Нужен непустой пакет с уникальными ключами")
    distance = pd.to_numeric(frame["km"], errors="raise")
    if not np.isfinite(distance).all() or (distance < 0).any() or frame["service"].isna().any():
        raise ValueError("Проверьте расстояние и вид услуги")
    # Преподаватель передаёт путь только к собственному проверенному файлу.
    model = joblib.load(model_path)
    return pd.DataFrame({"id": frame["id"], "minutes": model.predict(frame[["km", "service"]])})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predict(args.model, args.input).to_csv(args.output, index=False)


if __name__ == "__main__":
    sys.stderr.reconfigure(encoding="utf-8")
    main()
