import functools
import time

import joblib
import numpy as np
import pandas as pd
import shap
from config import load_target_config, apply_constraints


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


# Доля критериев с конфликтом SHAP-направления, выше которой материал считается
# нежелательным. 0.0 = любой конфликт. Меняется здесь, без правки сигнатуры.
CONFLICT_THRESHOLD = 0.0


# def modified_topsis(X_matrix, W_shap, directions, is_benefit_criteria, penalty_factor=0.1):
#     """
#     Выполняет модифицированный TOPSIS с динамическими SHAP-весами и штрафом за несоответствие направлений.
#
#     Штраф применяется к материалу целиком после расчета близости к идеалу, поэтому
#     материал с конфликтом направлений гарантированно оказывается ниже всех материалов без конфликта.
#
#     :param X_matrix: Матрица альтернатив (N x M), numpy array
#     :param W_shap: Динамическая матрица абсолютных весов (N x M), numpy array
#     :param directions: Матрица знаков/направлений SHAP (N x M), values in {-1, 0, 1}
#     :param is_benefit_criteria: Массив bool размера (M,) (True - benefit, False - cost)
#     :param penalty_factor: Множитель штрафа (0 <= penalty_factor <= 1).
#                            Чем меньше значение, тем ниже в шкале лежат нежелательные материалы.
#     :return: Вектор индексов близости C_star (N,). Материалы без конфликта лежат в [0.5, 1.0],
#              нежелательные в [0, 0.5). Порядок внутри каждой группы совпадает с обычным TOPSIS.
#     """
#     if not (0 <= penalty_factor <= 1):
#         raise ValueError("penalty_factor должен быть в диапазоне [0, 1]")
#
#     X_matrix = np.asarray(X_matrix, dtype=float)
#     W_shap = np.asarray(W_shap, dtype=float)
#     directions = np.asarray(directions)
#     is_benefit_criteria = np.asarray(is_benefit_criteria, dtype=bool)
#
#     N, M = X_matrix.shape
#     if W_shap.shape != (N, M) or directions.shape != (N, M):
#         raise ValueError(f"W_shap и directions должны иметь форму {(N, M)}, "
#                          f"получено {W_shap.shape} и {directions.shape}")
#     if is_benefit_criteria.shape != (M,):
#         raise ValueError(f"is_benefit_criteria должен иметь форму {(M,)}")
#
#     # 1. Векторная нормировка матрицы решений (R)
#     norm_factors = np.sqrt(np.sum(X_matrix ** 2, axis=0))
#     norm_factors[norm_factors == 0] = 1e-10
#     R = X_matrix / norm_factors
#
#     # 2. Матрица согласованности (Alignment Matrix)
#     # True => +1 (benefit), False => -1 (cost)
#     # alignment == +1 согласовано, -1 конфликт, 0 нейтрально
#     criteria_direction = np.where(is_benefit_criteria, 1, -1)
#     alignment = directions * criteria_direction
#
#     # 3. Взвешивание БЕЗ штрафа на уровне ячеек
#     # V_{ij} = R_{ij} * W_{ij}^{SHAP}
#     V = R * W_shap
#
#     # 4. Определение идеальных точек A+ и A-
#     A_plus = np.where(is_benefit_criteria, V.max(axis=0), V.min(axis=0))
#     A_minus = np.where(is_benefit_criteria, V.min(axis=0), V.max(axis=0))
#
#     # 5. Расчет Евклидовых расстояний S+ и S-
#     S_plus = np.sqrt(np.sum((V - A_plus) ** 2, axis=1))
#     S_minus = np.sqrt(np.sum((V - A_minus) ** 2, axis=1))
#
#     # 6. Индекс относительной близости C* (чистый TOPSIS)
#     denominator = S_plus + S_minus
#     denominator[denominator == 0] = 1e-10
#     C_raw = S_minus / denominator
#
#     # 7. Штраф на материал целиком
#     conflict_share = (alignment < 0).mean(axis=1)        # (N,)
#     bad = conflict_share > CONFLICT_THRESHOLD            # True = нежелательный материал
#
#     # Границы 0 и 1 слегка сдвигаются, чтобы при penalty_factor=0 не терялся порядок
#     # внутри нежелательной группы, а при penalty_factor=1 сохранялось строгое разделение.
#     pf = float(np.clip(penalty_factor, 1e-6, 1 - 1e-6))
#
#     # Две непересекающиеся полосы шкалы:
#     #   хорошие:       [0.5, 1.0]
#     #   нежелательные: [0, 0.5 * pf] < 0.5
#     C_star = np.where(bad, 0.5 * pf * C_raw, 0.5 + 0.5 * C_raw)
#
#     return C_star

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


def load_model(model_name):
    # 1. Загрузка сохраненной модели из .pkl файла
    payload = joblib.load("rf_model_usable_as_links_frame.pkl")

    # Извлекаем саму модель из сохраненного словаря
    loaded_rf = payload['model']
    threshold = payload.get('threshold', 0.5)

    print(f"Модель успешно загружена для SHAP-анализа (порог: {threshold:.2f}).")

    return loaded_rf


def load_dataset(target_col):
    df = pd.read_csv('../../static/links_materials_with_brand_names.csv', sep=";")

    # target_col = "usable_as_links_frame"
    feature_col = ["tensile_strength_mpa", "young_modulus_gpa", "fatigue_limit_mpa", "elongation_percent",
                   "poissons_ratio", "impact_toughness_jcm2", "breaking_stress_mpa", "flexural_strength_mpa", "density",
                   "torsional_strength_mpa", "thermal_resistance_c", "thermal_conductivity_wt_mK"]

    x = df[feature_col]

    return x


def main(target, model_name, client_accents, is_benefit, postfix, constraints=None):
    x = load_dataset(target_col=target)

    # hard constraints: отсеиваем неподходящие материалы ДО любых расчетов
    if constraints:
        x, constraints_report = apply_constraints(x, constraints)

    loaded_rf = load_model(model_name)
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
    results_df = results_df.sort_values(by="Rank")

    # # 3. Сортируем итоговую таблицу по рангу
    # results_df = results_df.sort_values(by='Rank').head(10)
    #
    # # Синхронизируем порядок строк в отдельной таблице весов
    # shap_weights_df = shap_weights_df.loc[results_df.index]

    # Полный датасет для сохранения: только индекс материала, ранг и TOPSIS-скор
    out_df = results_df[["Rank", "tensile_strength_mpa", "density", "young_modulus_gpa", "TOPSIS_Score (C*)"]]

    # Топ-10 только для просмотра и для таблицы SHAP-весов
    top10_df = out_df.head(10)
    shap_weights_df = shap_weights_df.loc[top10_df.index]

    # =====================================================================
    # 4. СОХРАНЕНИЕ В CSV-ФАЙЛЫ
    # =====================================================================
    # encoding='utf-8-sig' гарантирует корректное открытие кириллицы в Excel
    out_df.to_csv(f'topsis_full_results_{target}_{postfix}.csv', index=True, index_label="no", encoding='utf-8-sig')
    # shap_weights_df.to_csv(
    #     f'shap_dynamic_weights_{postfix}.csv', index=True, encoding='utf-8-sig'
    # )

    # # =====================================================================
    # # 5. ВЫВОД В КОНСОЛЬ
    # # =====================================================================
    # print('=== 1. ДИНАМИЧЕСКАЯ МАТРИЦА ВЕСОВ SHAP (W_SHAP N x M) ===')
    # print(shap_weights_df.round(3))
    #
    print('\n=== 2. ФИНАЛЬНЫЙ РЕЗУЛЬТАТ РАНЖИРОВАНИЯ TOPSIS ===')
    summary_cols = ['TOPSIS_Score (C*)', 'Rank']
    print(results_df[summary_cols].round(4))

    print(
        "\n[✓] Результаты сохранены в файлы: 'topsis_full_results.csv' и 'shap_dynamic_weights.csv'"
    )


timings = {}


def timeit(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        timings[kwargs.get("postfix", "")] = time.perf_counter() - start
        return result

    return wrapper


# =====================================================================
# ИСПОЛНИТЕЛЬНЫЙ ЦИКЛ
# =====================================================================
if __name__ == "__main__":
    target_col = "usable_as_links_threaded_bushings"

    cfg = load_target_config(target_col, path="test.yaml")
    test_cases, is_benefit, impacts = cfg.test_cases, cfg.is_benefit, cfg.impacts
    constraints = cfg.case_constraints

    first_case = next(iter(test_cases))
    weights = cfg.get_weights(first_case)

    x = load_dataset(target_col=target_col)
    x, _ = apply_constraints(x, constraints[first_case])

    # for test_case in test_cases:
    #     print(test_case[:20])
    #     weights = cfg.get_weights(test_case)
    #     result = topsis(x, weights=weights, impacts=impacts)
    #     result = result.sort_values(by="Rank")
    #     print(result)

    main = timeit(main)

    for postfix, client_accents in test_cases.items():
        main(target=target_col,
             model_name=target_col + "_model.pkl",
             client_accents=client_accents,
             is_benefit=is_benefit,
             postfix=postfix + "",
             constraints=constraints[postfix])

    print(timings)
    print(f"Среднее: {sum(timings.values()) / len(timings):.3f} сек")