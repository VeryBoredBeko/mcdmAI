import joblib
import numpy as np
import pandas as pd
import shap


# def modified_topsis(X_matrix, W_shap, is_benefit_criteria):
#     """
#     Выполняет модифицированный TOPSIS с использованием произведения Адамара
#     R (N x M) (*) W_shap (N x M).
#
#     :param X_matrix: Матрица альтернатив (N x M), numpy array
#     :param W_shap: Динамическая матрица весов (N x M), numpy array
#     :param is_benefit_criteria: Массив bool (True - чем больше тем лучше, False - чем меньше тем лучше)
#     :return: Вектор индексов близости C_star (N,)
#     """
#     N, M = X_matrix.shape
#
#     # Шаг 5.1: Векторная нормировка матрицы решений (R)
#     norm_factors = np.sqrt(np.sum(X_matrix ** 2, axis=0))
#     norm_factors[norm_factors == 0] = 1e-10
#     R = X_matrix / norm_factors
#
#     # Шаг 5.2: Поэлементное диначеское взвешивание (Произведение Адамара)
#     # V_{ij} = R_{ij} * w_{ij}^{SHAP}
#     V = R * W_shap
#
#     # Шаг 5.3: Определение идеальных точек A+ и A-
#     A_plus = np.zeros(M)
#     A_minus = np.zeros(M)
#
#     for j in range(M):
#         if is_benefit_criteria[j]:
#             A_plus[j] = np.max(V[:, j])
#             A_minus[j] = np.min(V[:, j])
#         else:
#             A_plus[j] = np.min(V[:, j])
#             A_minus[j] = np.max(V[:, j])
#
#     # Шаг 5.4: Расчет Евклидовых расстояний S+ и S-
#     S_plus = np.sqrt(np.sum((V - A_plus) ** 2, axis=1))
#     S_minus = np.sqrt(np.sum((V - A_minus) ** 2, axis=1))
#
#     # Шаг 5.5: Вычисление индекса относительной близости C*
#     denominator = S_plus + S_minus
#     denominator[denominator == 0] = 1e-10
#     C_star = S_minus / denominator
#
#     return C_star


def topsis(df: pd.DataFrame, weights: list, impacts: list) -> pd.DataFrame:
    """
    Высчитывает стандартный рейтинг TOPSIS для заданной матрицы альтернатив.

    :param df: DataFrame, где строки — альтернативы, колонки — критерии (только числовые данные).
    :param weights: Список весов для каждого критерия (например, [0.2, 0.3, 0.5]).
    :param impacts: Список направлений оптимизации ('+' для максимизации, '-' для минимизации).
    :return: Исходный DataFrame с добавленными колонками 'TOPSIS_Score' и 'Rank'.
    """
    # 1. Валидация входных данных
    if len(weights) != df.shape[1] or len(impacts) != df.shape[1]:
        raise ValueError("Количество весов и направлений ('+'/-') должно совпадать с числом колонок в df.")

    if not all(impact in ['+', '-'] for impact in impacts):
        raise ValueError("Направления оптимизации (impacts) должны содержать только символы '+' или '-'.")

    # Работаем с копией данных
    data = df.copy().astype(float)
    matrix = data.values

    # 2. Нормализация векторным методом (Vector Normalization)
    # R_ij = x_ij / sqrt(sum(x_ij^2))
    norm_factors = np.sqrt(np.sum(matrix ** 2, axis=0))
    # Обработка деления на 0, если все значения в колонке равны 0
    norm_factors[norm_factors == 0] = 1e-9
    normalized_matrix = matrix / norm_factors

    # 3. Взвешивание нормализованной матрицы
    # V_ij = w_j * R_ij
    weights_arr = np.array(weights)
    weighted_matrix = normalized_matrix * weights_arr

    # 4. Определение идеального (A+) и наихудшего (A-) решений
    ideal_best = []
    ideal_worst = []

    for j in range(df.shape[1]):
        if impacts[j] == '+':
            ideal_best.append(np.max(weighted_matrix[:, j]))
            ideal_worst.append(np.min(weighted_matrix[:, j]))
        else:  # '-'
            ideal_best.append(np.min(weighted_matrix[:, j]))
            ideal_worst.append(np.max(weighted_matrix[:, j]))

    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)

    # 5. Расчет Евклидовых расстояний до A+ и A-
    d_best = np.sqrt(np.sum((weighted_matrix - ideal_best) ** 2, axis=1))
    d_worst = np.sqrt(np.sum((weighted_matrix - ideal_worst) ** 2, axis=1))

    # 6. Расчет близости к идеальному решению (Relative Closeness)
    # C_i = S_i- / (S_i+ + S_i-)
    # Избегаем деления на 0 при нулевых расстояниях
    denom = d_best + d_worst
    denom[denom == 0] = 1e-9
    scores = d_worst / denom

    # 7. Формирование итогового датасета
    result_df = df.copy()
    result_df['TOPSIS_Score'] = scores
    # Ранг 1 присваивается самому высокому значению Score
    result_df['Rank'] = result_df['TOPSIS_Score'].rank(ascending=False, method='min').astype(int)

    return result_df


def modified_topsis(X_matrix, W_shap, directions, is_benefit_criteria, penalty_factor=0.1):
    """
    Выполняет модифицированный TOPSIS с динамическими SHAP-весами и штрафом за несоответствие направлений.

    :param X_matrix: Матрица альтернатив (N x M), numpy array
    :param W_shap: Динамическая матрица абсолютных весов (N x M), numpy array
    :param directions: Матрица знаков/направлений SHAP (N x M), values in {-1, 0, 1}
    :param is_benefit_criteria: Массив bool размера (M,) (True - benefit, False - cost)
    :param penalty_factor: Множитель штрафа (0 <= penalty_factor <= 1).
                           Чем меньше значение, тем сильнее penalty снижает вес критерия.
    :return: Вектор индексов близости C_star (N,)
    """
    N, M = X_matrix.shape

    # 1. Векторная нормировка матрицы решений (R)
    norm_factors = np.sqrt(np.sum(X_matrix ** 2, axis=0))
    norm_factors[norm_factors == 0] = 1e-10
    R = X_matrix / norm_factors

    # 2. Определение матрицы согласованности (Alignment Matrix)
    # Переводим is_benefit_criteria из bool в {-1, +1}
    # True  => +1 (положительный критерий)
    # False => -1 (отрицательный критерий)
    criteria_direction = np.where(is_benefit_criteria, 1, -1)

    # Согласованность: если знаки directions и criteria_direction совпадают,
    # произведение даст +1 (согласовано). Если не совпадают — даст -1 (конфликт).
    alignment = directions * criteria_direction

    # 3. Расчет коэффициента штрафа P (N x M)
    # Если alignment == 1  -> Penalty = 1.0 (без изменений)
    # Если alignment == -1 -> Penalty = penalty_factor (штрафуем)
    # Если alignment == 0  -> Penalty = 1.0 (нейтрально)
    P = np.ones_like(W_shap)
    P[alignment < 0] = penalty_factor

    # 4. Взвешивание с учетом штрафа
    # V_{ij} = R_{ij} * W_{ij}^{SHAP} * P_{ij}
    V = R * W_shap * P

    # 5. Определение идеальных точек A+ и A-
    A_plus = np.zeros(M)
    A_minus = np.zeros(M)

    for j in range(M):
        if is_benefit_criteria[j]:
            A_plus[j] = np.max(V[:, j])
            A_minus[j] = np.min(V[:, j])
        else:
            A_plus[j] = np.min(V[:, j])
            A_minus[j] = np.max(V[:, j])

    # 6. Расчет Евклидовых расстояний S+ и S-
    S_plus = np.sqrt(np.sum((V - A_plus) ** 2, axis=1))
    S_minus = np.sqrt(np.sum((V - A_minus) ** 2, axis=1))

    # 7. Вычисление индекса относительной близости C*
    denominator = S_plus + S_minus
    denominator[denominator == 0] = 1e-10
    C_star = S_minus / denominator

    return C_star


def identify_local_shap_weights(rf_model, x):
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(x)

    # Приводим к 2D-массиву для целевого (позитивного) класса
    if isinstance(shap_values, list):
        raw_shap = shap_values[1]
    elif len(shap_values.shape) == 3:
        raw_shap = shap_values[:, :, 1]
    else:
        raw_shap = shap_values

    # Вычисление относительной величины (величина влияния)
    abs_shap = np.abs(raw_shap)
    row_sums = abs_shap.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1e-10
    w_shap = abs_shap / row_sums

    # Вычисление направления влияния:
    #  +1 — признак увеличивает предсказание
    #  -1 — признак уменьшает предсказание
    #   0 — признак не оказывает влияния
    directions = np.sign(raw_shap)

    return {
        "weights": w_shap,
        "directions": directions
    }


def load_model():
    # 1. Загрузка сохраненной модели из .pkl файла
    payload = joblib.load('rf_model_usable_as_frame.pkl')

    # Извлекаем саму модель из сохраненного словаря
    loaded_rf = payload['model']
    threshold = payload.get('threshold', 0.5)

    print(f"Модель успешно загружена для SHAP-анализа (порог: {threshold:.2f}).")

    return loaded_rf


def load_dataset():
    df = pd.read_csv('../../static/dataset_for_random_forest_upd.csv', sep=";")

    target_col = 'usable_as_frame'
    feature_col = ["tensile_strength_mpa", "young_modulus_gpa", "elongation_percent",
                   "poissons_ratio", "impact_toughness_jcm2", "density",
                   "thermal_resistance_c", "thermal_conductivity"]

    x = df[feature_col]

    return x


def main(client_accents, is_benefit, postfix):
    x = load_dataset()
    loaded_rf = load_model()
    result = identify_local_shap_weights(loaded_rf, x)

    abs_shap = result["weights"]
    directions = result["directions"]

    w_client = np.array([client_accents[col] for col in x.columns])

    raw_shap = abs_shap[:, :, 1] if abs_shap.ndim == 3 else abs_shap

    # Нормировка SHAP по строкам (относительная важность признаков ML)
    row_sums = raw_shap.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1e-10
    w_shap = raw_shap / row_sums

    # --- ГИБРИДИЗАЦИЯ: Умножаем 1D веса клиента на 2D матрицу W_shap ---
    # numpy автоматически применит broadcasting (1D вектор развернется по столбцам N x M)
    w_hybrid = w_shap * w_client

    # Построчная нормировка гибридной матрицы, чтобы сумма весов для каждого материала = 1.0
    hybrid_sums = w_hybrid.sum(axis=1, keepdims=True)
    hybrid_sums[hybrid_sums == 0] = 1e-10
    w_hybrid = w_hybrid / hybrid_sums

    # =====================================================================
    # 4. ВЫПОЛНЕНИЕ TOPSIS С ГИБРИДНЫМИ ВЕСАМИ
    # =====================================================================
    c_scores = modified_topsis(x.values, w_hybrid, directions=directions, is_benefit_criteria=is_benefit)

    results_df = x.copy()

    import pandas as pd

    # 1. Создаем DataFrame весов SHAP сразу всей матрицей (N x M)
    weight_cols = [f'w_{col}' for col in x.columns]
    shap_weights_df = pd.DataFrame(w_shap, columns=weight_cols, index=x.index)

    # 2. Формируем итоговый results_df (если он не был создан ранее, берем x)
    results_df = x.copy()

    # Добавляем сразу всю матрицу весов
    results_df[weight_cols] = shap_weights_df

    # Записываем результаты TOPSIS и рассчитываем ранг
    results_df['TOPSIS_Score (C*)'] = c_scores
    results_df['Rank'] = (
        results_df['TOPSIS_Score (C*)'].rank(ascending=False).astype(int)
    )

    # 3. Сортируем итоговую таблицу по рангу
    results_df = results_df.sort_values(by='Rank')

    # Синхронизируем порядок строк в отдельной таблице весов
    shap_weights_df = shap_weights_df.loc[results_df.index]

    # =====================================================================
    # 4. СОХРАНЕНИЕ В CSV-ФАЙЛЫ
    # =====================================================================
    # encoding='utf-8-sig' гарантирует корректное открытие кириллицы в Excel
    results_df.to_csv(f'topsis_full_results_{postfix}.csv', index=True, encoding='utf-8-sig')
    shap_weights_df.to_csv(
        f'shap_dynamic_weights_{postfix}.csv', index=True, encoding='utf-8-sig'
    )

    # =====================================================================
    # 5. ВЫВОД В КОНСОЛЬ
    # =====================================================================
    print('=== 1. ДИНАМИЧЕСКАЯ МАТРИЦА ВЕСОВ SHAP (W_SHAP N x M) ===')
    print(shap_weights_df.round(3))

    print('\n=== 2. ФИНАЛЬНЫЙ РЕЗУЛЬТАТ РАНЖИРОВАНИЯ TOPSIS ===')
    summary_cols = ['TOPSIS_Score (C*)', 'Rank']
    print(results_df[summary_cols].round(4))

    print(
        "\n[✓] Результаты сохранены в файлы: 'topsis_full_results.csv' и 'shap_dynamic_weights.csv'"
    )


# =====================================================================
# 5 ТЕСТ-КЕЙСОВ, АДАПТИРОВАННЫХ ПОД ВАШ МЕТОД main(accents, postfix)
# =====================================================================

test_cases = {
    # TC1: Высокодинамичное звено манипулятора (Приоритет: Плотность + Жесткость)
    "1": {
        "tensile_strength_mpa": 0.100,
        "young_modulus_gpa": 0.250,
        "elongation_percent": 0.030,
        "poissons_ratio": 0.020,
        "impact_toughness_jcm2": 0.050,
        "density": 0.450,
        "thermal_resistance_c": 0.050,
        "thermal_conductivity": 0.050,
    },
    # TC2: Силовая несущая рама (Приоритет: Прочность + Жесткость)
    "2": {
        "tensile_strength_mpa": 0.400,
        "young_modulus_gpa": 0.300,
        "elongation_percent": 0.050,
        "poissons_ratio": 0.030,
        "impact_toughness_jcm2": 0.070,
        "density": 0.100,
        "thermal_resistance_c": 0.025,
        "thermal_conductivity": 0.025,
    },
    # TC3: Ударно-нагруженный захват / Виброгашение (Приоритет: Вязкость + Пластичность)
    "3": {
        "tensile_strength_mpa": 0.150,
        "young_modulus_gpa": 0.080,
        "elongation_percent": 0.200,
        "poissons_ratio": 0.020,
        "impact_toughness_jcm2": 0.350,
        "density": 0.150,
        "thermal_resistance_c": 0.025,
        "thermal_conductivity": 0.025,
    },
    # TC4: Термонагруженный корпус редуктора (Приоритет: Теплостойкость + Теплоотвод)
    "4": {
        "tensile_strength_mpa": 0.100,
        "young_modulus_gpa": 0.080,
        "elongation_percent": 0.020,
        "poissons_ratio": 0.020,
        "impact_toughness_jcm2": 0.030,
        "density": 0.150,
        "thermal_resistance_c": 0.350,
        "thermal_conductivity": 0.250,
    },
    # TC5: Анализ чувствительности к шуму (Зашумление Базового ТЗ на ~10%)
    "5": {
        "tensile_strength_mpa": 0.275,
        "young_modulus_gpa": 0.180,
        "elongation_percent": 0.045,
        "poissons_ratio": 0.045,
        "impact_toughness_jcm2": 0.055,
        "density": 0.290,
        "thermal_resistance_c": 0.055,
        "thermal_conductivity": 0.055,
    },
}

# =====================================================================
# 3. НАПРАВЛЕНИЯ ОПТИМИЗАЦИИ (is_benefit)
# =====================================================================
# False = Cost (минимизируем), True = Benefit (максимизируем)
is_benefit = np.array([True, True, True, False, True, False, False, False])

# =====================================================================
# ИСПОЛНИТЕЛЬНЫЙ ЦИКЛ
# =====================================================================
if __name__ == "__main__":
    x = load_dataset()
    # weights = [0.100, 0.250, 0.030, 0.020, 0.050, 0.450, 0.050, 0.050]
    # impacts = ["+", "+", "+", "-", "+", "-", "-", "-"]
    # print(topsis(x, weights=weights, impacts=impacts))

    weights = [0.1, 0.25, 0.03, 0.02, 0.05, 0.45, 0.05, 0.05]
    impacts = ['+', '+', '-', '+', '-', '-', '+', '-']
    print(topsis(x, weights=weights, impacts=impacts))

    main(client_accents={
        "tensile_strength_mpa": 0.1,
        "young_modulus_gpa": 0.25,
        "elongation_percent": 0.03,
        "poissons_ratio": 0.02,
        "impact_toughness_jcm2": 0.05,
        "density": 0.45,
        "thermal_resistance_c": 0.05,
        "thermal_conductivity": 0.05,
    }, is_benefit=[True, True, False, True, False, False, True, False], postfix="_upd_mod_light_materials")

    # weights = [0.54, 0.13, 0.01, 0.00, 0.03, 0.00, 0.27, 0.02]
    # impacts = ['+', '+', '-', '+', '-', '+', '+', '-']
    # print(topsis(x, weights=weights, impacts=impacts))
    #
    # main(client_accents={
    #     "tensile_strength_mpa": 0.54,
    #     "young_modulus_gpa": 0.13,
    #     "elongation_percent": 0.01,
    #     "poissons_ratio": 0.00,
    #     "impact_toughness_jcm2": 0.003,
    #     "density": 0.00,
    #     "thermal_resistance_c": 0.27,
    #     "thermal_conductivity": 0.02,
    # }, is_benefit=[True, True, False, True, False, True, True, False], postfix="_upd_mod")

    # for postfix, client_accents in test_cases.items():
    #     print(f"[➔] Запуск расчета TOPSIS для Тест-Кейса №{postfix}...")
    #
    #     # Вызов вашего метода
    #     main(client_accents, is_benefit=is_benefit, postfix=postfix + "_upd")
    #
    #     # Сформирует в рабочей папке:
    #     # -> topsis_full_results_1.csv
    #     # -> topsis_full_results_2.csv
    #     # -> topsis_full_results_3.csv
    #     # -> topsis_full_results_4.csv
    #     # -> topsis_full_results_5.csv
    #
    # print(
    #     "\n[✓] Все 5 файлов успешно сгенерированы! Теперь можно запускать скрипт расчета корреляции Спирмена."
    # )
