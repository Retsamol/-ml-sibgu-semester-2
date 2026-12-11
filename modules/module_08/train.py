"""Учебная демонстрация сохранения полного конвейера на условных заказах."""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.data)
    features = ["km", "service"]
    transformer = ColumnTransformer([
        ("km", "passthrough", ["km"]),
        ("service", OneHotEncoder(handle_unknown="ignore"), ["service"]),
    ])
    pipeline = make_pipeline(transformer, LinearRegression())
    pipeline.fit(table[features], table["minutes"])
    joblib.dump(pipeline, args.model)
    print(f"Обучающих заказов: {len(table)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
