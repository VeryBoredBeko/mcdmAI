import pandas as pd
import numpy as np


def vector_normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Выполняет векторную нормализацию: x / sqrt(sum(x^2))
    для каждой колонки датафрейма.
    """
    # Создаем копию, чтобы не изменять оригинальный DF
    normalized_df = df.copy()

    # Применяем формулу: делим каждое значение на корень из суммы квадратов столбца
    # Используем linalg.norm для более быстрого расчета нормы
    for column in normalized_df.columns:
        norm = np.linalg.norm(normalized_df[column])
        if norm == 0:
            continue  # Пропускаем, чтобы избежать деления на ноль
        normalized_df[column] = normalized_df[column] / norm

    return normalized_df


def calculate_topsis(df_norm, weights_dict, directions_dict):
    """
    df_norm: уже нормализованный векторным способом DataFrame
    weights_dict: словарь {имя_колонки: значение_веса}
    directions_dict: словарь {имя_колонки: "max" или "min"}
    """
    # 1. Умножение нормализованной матрицы на веса
    # Превращаем веса в Series для удобного умножения по колонкам
    weights = pd.Series(weights_dict)
    weighted_df = df_norm * weights

    # 2. Определение идеального (V+) и анти-идеального (V-) решений
    ideal_best = []
    ideal_worst = []

    for col in df_norm.columns:
        if directions_dict[col] == 'max':
            ideal_best.append(weighted_df[col].max())
            ideal_worst.append(weighted_df[col].min())
        else:
            # Для затратных критериев (min) всё наоборот
            ideal_best.append(weighted_df[col].min())
            ideal_worst.append(weighted_df[col].max())

    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)

    # 3. Расчет расстояний до идеалов (Евклидова метрика)
    # Используем linalg.norm для каждой строки
    s_best = np.linalg.norm(weighted_df.values - ideal_best, axis=1)
    s_worst = np.linalg.norm(weighted_df.values - ideal_worst, axis=1)

    # 4. Расчет показателя относительной близости (Performance Score)
    # Формула: Pi = S_worst / (S_best + S_worst)
    performance_score = s_worst / (s_best + s_worst)

    return performance_score
