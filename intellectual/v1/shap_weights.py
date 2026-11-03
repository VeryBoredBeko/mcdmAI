import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

# 1. Загрузка сохраненной модели из .pkl файла
payload = joblib.load('rf_model_usable_as_links_frame.pkl')

# Извлекаем саму модель из сохраненного словаря
loaded_rf = payload['model']
threshold = payload.get('threshold', 0.5)

print(f"Модель успешно загружена для SHAP-анализа (порог: {threshold:.2f}).")

# 1. Загрузка данных
df = pd.read_csv('../../static/links_materials_with_brand_names.csv', sep=";")

target_col = "usable_as_links_frame"
feature_col = ["tensile_strength_mpa", "young_modulus_gpa", "fatigue_limit_mpa", "elongation_percent",
               "poissons_ratio", "impact_toughness_jcm2", "breaking_stress_mpa", "flexural_strength_mpa", "density",
               "torsional_strength_mpa", "thermal_resistance_c", "thermal_conductivity_wt_mK"]

X = df[feature_col]

# 2. Инициализация TreeExplainer для загруженной модели и расчет SHAP-значений
explainer = shap.TreeExplainer(loaded_rf)
shap_explanation = explainer(X)
shap_values = explainer.shap_values(X)

# 3. Извлечение SHAP-значений для положительного класса (1)
# Убеждаемся, что берем срезы для 3D-массивов (бинарная классификация в TreeExplainer)
if len(shap_explanation.shape) == 3:
    shap_values_target = shap_explanation[:, :, 1]
else:
    shap_values_target = shap_explanation

# 4. Построение графика SHAP Beeswarm
# plt.figure(figsize=(10, 6))
# plt.title(f"SHAP Summary Plot для загруженной модели", fontsize=12, pad=15)

# beeswarm
shap.plots.beeswarm(shap_values_target, max_display=15, plot_size=(10, 6), show=False)
plt.tight_layout()
plt.show()

specific_indexes = [32, 41, 20, 2, 0, 1, 4, 18]
specific_indexes.sort()

# waterfall: каждый в своей фигуре
for i in specific_indexes:
    shap.plots.waterfall(shap_values_target[i], max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(10, 6)
    fig.subplots_adjust(left=0.35)   # место под длинные названия слева
    plt.title(f"Объект {i}")
    plt.show()
