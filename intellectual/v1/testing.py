import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

# 1. Загрузка данных
df = pd.read_csv('../../static/links_materials_with_brand_names.csv', sep=";")

target_col = "usable_as_links_frame"
feature_col = ["tensile_strength_mpa", "young_modulus_gpa", "fatigue_limit_mpa", "elongation_percent",
               "poissons_ratio", "impact_toughness_jcm2", "breaking_stress_mpa", "flexural_strength_mpa", "density",
               "torsional_strength_mpa", "thermal_resistance_c", "thermal_conductivity_wt_mK"]

X = df[feature_col]
y = df[target_col]

# 1. Загрузка сохраненного комплекта (модель + порог)
payload = joblib.load('rf_model_usable_as_links_frame.pkl')
loaded_rf_model = payload['model']
threshold = payload['threshold']

print(f"Модель успешно загружена.")
print(f"Применяемый оптимальный порог: {threshold:.2f}\n")

# 2. Получение предсказаний (замените X_test и y_test на ваши данные)
# Если отложенного теста нет, передайте исходные (X, y)
X_test_data = X  # Замените на X_test, если есть отложенная выборка
y_test_data = y  # Замените на y_test, если есть отложенная выборка

# Вычисление вероятностей для положительного класса (1)
probs = loaded_rf_model.predict_proba(X_test_data)[:, 1]

# Бинаризация предсказаний с учетом сохраненного порога
preds = (probs >= threshold).astype(int)

# 3. Расчет и вывод основных метрик
acc = accuracy_score(y_test_data, preds)
prec = precision_score(y_test_data, preds, zero_division=0)
rec = recall_score(y_test_data, preds, zero_division=0)
f1 = f1_score(y_test_data, preds, zero_division=0)
f05 = fbeta_score(y_test_data, preds, beta=0.5, zero_division=0)
roc_auc = roc_auc_score(y_test_data, probs)

print("=== РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ МОДЕЛИ ===")
print(f"Accuracy:    {acc:.4f}")
print(f"Precision:   {prec:.4f}")
print(f"Recall:      {rec:.4f}")
print(f"F1-Score:    {f1:.4f}")
print(f"F0.5-Score:  {f05:.4f}")
print(f"ROC-AUC:     {roc_auc:.4f}\n")

print("=== ПОДРОБНЫЙ ОТЧЕТ КЛАССИФИКАЦИИ ===")
print(classification_report(y_test_data, preds, target_names=['Не подходит (0)', 'Подходит (1)']))

# 4. Расчет и визуализация матрицы ошибок
cm = confusion_matrix(y_test_data, preds)

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Не подходит (0)', 'Подходит (1)']
)
disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')
plt.title(f"Матрица ошибок сохраненной модели (Порог = {threshold:.2f})")
plt.grid(False)
plt.show()