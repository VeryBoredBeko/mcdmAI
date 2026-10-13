import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import shap


# =====================================================================
# 3. МОДИФИЦИРОВАННЫЙ МЕТОД TOPSIS С МАТРИЦЕЙ W_SHAP (N x M)
# =====================================================================

def modified_topsis(X_matrix, W_shap, is_benefit_criteria):
    """
    Выполняет модифицированный TOPSIS с использованием произведения Адамара
    R (N x M) (*) W_shap (N x M).

    :param X_matrix: Матрица альтернатив (N x M), numpy array
    :param W_shap: Динамическая матрица весов (N x M), numpy array
    :param is_benefit_criteria: Массив bool (True - чем больше тем лучше, False - чем меньше тем лучше)
    :return: Вектор индексов близости C_star (N,)
    """
    N, M = X_matrix.shape

    # Шаг 5.1: Векторная нормировка матрицы решений (R)
    norm_factors = np.sqrt(np.sum(X_matrix ** 2, axis=0))
    norm_factors[norm_factors == 0] = 1e-10
    R = X_matrix / norm_factors

    # Шаг 5.2: Поэлементное диначеское взвешивание (Произведение Адамара)
    # V_{ij} = R_{ij} * w_{ij}^{SHAP}
    V = R * W_shap

    # Шаг 5.3: Определение идеальных точек A+ и A-
    A_plus = np.zeros(M)
    A_minus = np.zeros(M)

    for j in range(M):
        if is_benefit_criteria[j]:
            A_plus[j] = np.max(V[:, j])
            A_minus[j] = np.min(V[:, j])
        else:
            A_plus[j] = np.min(V[:, j])
            A_minus[j] = np.max(V[:, j])

    # Шаг 5.4: Расчет Евклидовых расстояний S+ и S-
    S_plus = np.sqrt(np.sum((V - A_plus) ** 2, axis=1))
    S_minus = np.sqrt(np.sum((V - A_minus) ** 2, axis=1))

    # Шаг 5.5: Вычисление индекса относительной близости C*
    denominator = S_plus + S_minus
    denominator[denominator == 0] = 1e-10
    C_star = S_minus / denominator

    return C_star
