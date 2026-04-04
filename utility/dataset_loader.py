import pandas as pd
from config.config import get_columns_valid_types


def load_dataset():
    df = pd.read_csv("./static/materials.csv",
                     encoding="windows-1251",
                     sep=';',
                     dtype=get_columns_valid_types(),
                     decimal=',')
    return df
