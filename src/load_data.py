from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from src.config import COLOR, MONTH, YEAR

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_data(year: int = YEAR, month: int = MONTH, color: str = COLOR) -> pd.DataFrame:
    filename = f"{color}_tripdata_{year}-{month:02d}.parquet"
    data_path = DATA_DIR / filename
    data_path.parent.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        urlretrieve(
            f"https://d37ci6vzurychx.cloudfront.net/trip-data/{filename}",
            data_path,
        )

    return pd.read_parquet(data_path)
