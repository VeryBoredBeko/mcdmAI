import joblib
import numpy as np
import pandas as pd
import shap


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


# 1. Загрузка сохраненной модели из .pkl файла
payload = joblib.load('rf_model_usable_as_frame.pkl')

# Извлекаем саму модель из сохраненного словаря
loaded_rf = payload['model']
threshold = payload.get('threshold', 0.5)

print(f"Модель успешно загружена для SHAP-анализа (порог: {threshold:.2f}).")

# 1. Загрузка данных
df = pd.read_csv('../../static/dataset_for_random_forest_upd.csv', sep=";")

target_col = 'usable_as_frame'
feature_col = ["tensile_strength_mpa", "young_modulus_gpa", "elongation_percent",
               "poissons_ratio", "impact_toughness_jcm2", "density",
               "thermal_resistance_c", "thermal_conductivity"]

X = df[feature_col]

# 2. Инициализация TreeExplainer для загруженной модели и расчет SHAP-значений
explainer = shap.TreeExplainer(loaded_rf)
shap_explanation = explainer(X)
shap_values = explainer.shap_values(X)

# SHAP возвращает матрицу вкладов (N x M)
abs_shap = np.abs(shap_values)

# Нормировка по строкам: sum(w_ij) = 1 для каждой альтернативы i
row_sums = abs_shap.sum(axis=1, keepdims=True)

# Избегаем деления на ноль
row_sums[row_sums == 0] = 1e-10

W_shap = abs_shap / row_sums
W_shap = W_shap[:, :, 1]

is_benefit = np.array([False, True, True, False, False, False, False, False])

# 4. Выполнение модифицированного TOPSIS
c_scores = modified_topsis(X.values, W_shap, is_benefit)

# 5. Оформление результата в DataFrame
results_df = df.copy()

# Добавляем динамические веса в таблицу для наглядности
for idx, col in enumerate(X.columns):
    results_df[f'w_{col}'] = W_shap[:, idx]

    results_df['TOPSIS_Score (C*)'] = c_scores
    results_df['Rank'] = results_df['TOPSIS_Score (C*)'].rank(ascending=False).astype(int)

    # Сортируем по финальному рангу
    results_df = results_df.sort_values(by='Rank')

    # Вывод весовых коэффициентов SHAP
    print("=== 1. ДИНАМИЧЕСКАЯ МАТРИЦА ВЕСОВ SHAP (W_SHAP N x M) ===")
    shap_weights_df = pd.DataFrame(W_shap, columns=[f'w_{c}' for c in X.columns], index=X.index)
    print(shap_weights_df.round(3))

    print("\n=== 2. ФИНАЛЬНЫЙ РЕЗУЛЬТАТ РАНЖИРОВАНИЯ TOPSIS ===")
    summary_cols = ['TOPSIS_Score (C*)', 'Rank']
    print(results_df[summary_cols].round(4))

# 3. Извлечение SHAP-значений для положительного класса (1)
# Убеждаемся, что берем срезы для 3D-массивов (бинарная классификация в TreeExplainer)
if len(shap_explanation.shape) == 3:
    shap_values_target = shap_explanation[:, :, 1]
else:
    shap_values_target = shap_explanation

# # 4. Построение графика SHAP Beeswarm
# plt.figure(figsize=(10, 6))
# plt.title(f"SHAP Summary Plot для загруженной модели", fontsize=12, pad=15)
#
# # Отрисовка beeswarm
# shap.plots.beeswarm(shap_values_target, show=False)

for i in range(10):
    shap.plots.waterfall(shap_values_target[i])

# plt.tight_layout()
# plt.show()
#
# # 1. Извлечение SHAP-матрицы
# shap_mat = shap_values_target.values if hasattr(shap_values_target, 'values') else shap_values_target
# feature_names = X.columns.tolist()
#
# raw_importances = []
# directions_dict = {}
#
# # 2. Расчет сырой важности и направления для каждого признака
# for i, col in enumerate(feature_names):
#     feature_vals = X[col].values
#     shap_vals = shap_mat[:, i]
#
#     # Абсолютная важность признака
#     imp = np.mean(np.abs(shap_vals))
#     raw_importances.append(imp)
#
#     # Определение направления (max / min)
#     corr = np.corrcoef(feature_vals, shap_vals)[0, 1]
#     # Если рост признака увеличивает SHAP (класс 1), то 'max', иначе 'min'
#     directions_dict[col] = 'max' if corr >= 0 else 'min'
#
# # 3. Нормировка весов (чтобы сумма равнялась 1.0)
# total_importance = sum(raw_importances)
# normalized_weights = [imp / total_importance for imp in raw_importances]
#
# # Формируем словарь весов
# weights_dict = {
#     col: round(weight, 4)
#     for col, weight in zip(feature_names, normalized_weights)
# }
#
# # 4. Финальный структурированный формат для TOPSIS
# topsis_config = {
#     "weights": weights_dict,
#     "directions": directions_dict
# }
#
# # 5. Вывод в JSON
# json_output = json.dumps(topsis_config, indent=4, ensure_ascii=False)
# print(json_output)
#
# # Запись строки в файл
# with open('topsis_config.json', 'w', encoding='utf-8') as f:
#     f.write(json_output)
#
# print("Файл 'topsis_config.json' успешно сохранен!")
