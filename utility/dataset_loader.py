import pandas as pd
from config.config import get_columns_valid_types


def get_dataset_names():
    dataset_names = ["Корпус", "Опорные подпятники", ]

    return dataset_names


def load_dataset(dataset_name):
    dataset_path = None

    # TODO: Убрать этот спагетти-код
    if dataset_name == "Корпус":
        dataset_path = "./static/materials.csv"
    elif dataset_name == "Опорные подпятники":
        dataset_path = "./static/Опорные подпятники.csv"
    elif dataset_name == "Чашки под регулировочные винты":
        dataset_path = "./static/чашки под регулировочные винты.csv"
    elif dataset_name == "Регулировочные подкладки":
        dataset_path = "./static/регулировочные подкладки.csv"
    elif dataset_name == "Накладки на опорные лапы":
        dataset_path = "./static/накладки на опорные лапы.csv"

    df = pd.read_csv(dataset_path,
                     encoding="windows-1251",
                     sep=';',
                     dtype=get_columns_valid_types(),
                     decimal=',')
    return df
