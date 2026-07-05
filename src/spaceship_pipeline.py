"""Dependency-light baseline pipeline for Kaggle Spaceship Titanic."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "Transported"


def prepare(train: pd.DataFrame, test: pd.DataFrame):
    combined = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)
    ids = test["PassengerId"].copy()
    combined = combined.drop(columns=["PassengerId", "Name"], errors="ignore")
    for column in combined.select_dtypes(include="number"):
        combined[column] = combined[column].fillna(combined[column].median())
    for column in combined.select_dtypes(exclude="number"):
        combined[column] = combined[column].fillna("Unknown").astype(str)
    encoded = pd.get_dummies(combined, dtype=float)
    return encoded.iloc[: len(train)].to_numpy(float), encoded.iloc[len(train) :].to_numpy(float), ids


def centroid_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    mean, scale = x_train.mean(0), x_train.std(0)
    scale[scale == 0] = 1
    train_z, test_z = (x_train - mean) / scale, (x_test - mean) / scale
    negative, positive = train_z[~y_train].mean(0), train_z[y_train].mean(0)
    return np.sum((test_z - positive) ** 2, axis=1) < np.sum((test_z - negative) ** 2, axis=1)


def run(data_dir: Path, output: Path):
    train, test = pd.read_csv(data_dir / "train.csv"), pd.read_csv(data_dir / "test.csv")
    x_train, x_test, ids = prepare(train, test)
    prediction = centroid_predict(x_train, train[TARGET].astype(bool).to_numpy(), x_test)
    pd.DataFrame({"PassengerId": ids, TARGET: prediction}).to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate a Spaceship Titanic submission")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    run(args.data_dir, args.output)


if __name__ == "__main__":
    main()
