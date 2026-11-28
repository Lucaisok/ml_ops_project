from typing import cast

import pandas as pd
from sklearn.model_selection import train_test_split  # pyright: ignore[reportUnknownVariableType]

from src.config import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df["duration"] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    df = df[(df["duration"] >= 1) & (df["duration"] <= 60)]
    df = df[df["trip_distance"].between(0.1, 100)]
    df[["PULocationID", "DOLocationID"]] = df[["PULocationID", "DOLocationID"]].astype(
        str
    )
    df = df[FEATURES + [TARGET]]
    return df


SplitData = tuple[pd.DataFrame, pd.DataFrame, "pd.Series[float]", "pd.Series[float]"]


def split_data(df: pd.DataFrame) -> SplitData:
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    return cast(
        SplitData,
        train_test_split(X, y, random_state=RANDOM_STATE, test_size=TEST_SIZE),
    )
