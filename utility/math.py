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


def calculate_critic_weights(df):
    """
    df: DataFrame, где строки - материалы, столбцы - критерии (только числа).
    Важно: данные должны быть предварительно нормализованы (от 0 до 1).
    """
    # 1. Рассчитываем стандартное отклонение (sigma) для каждого критерия
    # Это показывает, насколько сильно различаются материалы по данному признаку
    std_devs = df.std(axis=0)

    # 2. Строим корреляционную матрицу (R)
    # Это показывает, насколько критерии "дублируют" друг друга
    corr_matrix = df.corr()

    # 3. Считаем количество информации в каждом критерии (C)
    # Формула: C_j = sigma_j * sum(1 - r_jk)
    # Чем меньше критерий коррелирует с другими, тем больше уникальной информации он несет
    c_j = []
    for j in range(len(df.columns)):
        sum_rel = sum(1 - corr_matrix.iloc[j, :])
        c_j.append(std_devs.iloc[j] * sum_rel)

    # 4. Нормализуем веса, чтобы их сумма была равна 1
    weights = np.array(c_j) / sum(c_j)

    # Возвращаем словарь: Название критерия -> Его вес
    return dict(zip(df.columns, weights))


# --- Функция расчета TOPSIS ---
def run_topsis(df_norm, weights_dict, directions_dict):
    # Превращаем веса в Series для удобного матричного умножения
    weights = pd.Series(weights_dict)

    # 1. Построение взвешенной нормализованной матрицы
    v_matrix = df_norm * weights

    # 2. Определение идеального (V+) и анти-идеального (V-) решений
    ideal_best = []
    ideal_worst = []

    for col in df_norm.columns:
        if directions_dict[col] == 'max':
            ideal_best.append(v_matrix[col].max())
            ideal_worst.append(v_matrix[col].min())
        else:
            # Для критериев типа 'min' (например, вес или цена)
            ideal_best.append(v_matrix[col].min())
            ideal_worst.append(v_matrix[col].max())

    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)

    # 3. Расчет расстояний (Евклидова метрика)
    s_best = np.linalg.norm(v_matrix.values - ideal_best, axis=1)
    s_worst = np.linalg.norm(v_matrix.values - ideal_worst, axis=1)

    # 4. Расчет относительной близости к идеалу (Score)
    performance_score = s_worst / (s_best + s_worst)

    return performance_score
