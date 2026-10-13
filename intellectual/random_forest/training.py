import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold

# 1. Загрузка данных
df = pd.read_csv('../../static/dataset_for_random_forest_upd.csv', sep=";")

target_col = 'usable_as_frame'
feature_col = ["tensile_strength_mpa", "young_modulus_gpa", "elongation_percent",
               "poissons_ratio", "impact_toughness_jcm2", "density",
               "thermal_resistance_c", "thermal_conductivity"]

# feature_col = ['Tensile_Strength_MPa',	'Youngs_Modulus_GPa',	'Ductility_%',	'Poissons_Ratio',
#                'Impact_Toughness_J/cm', 'Density_g/cm',	'Thermal_Resistance_C',	'Thermal_Conductivity']

X = df[feature_col]
y = df[target_col]

# 2. Настройка кросс-валидации (5 folds * 10 повторов)
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

# ==============================================================================
# 1. ОБНОВЛЕННЫЙ ЦИКЛ ОБУЧЕНИЯ (С Балансировкой Классов)
# ==============================================================================
# Переинициализируем массивы для OOF
oof_probs = np.zeros(len(df))
oof_counts = np.zeros(len(df))
acc_scores, f1_scores = [], []

for fold, (train_idx, val_idx) in enumerate(rskf.split(X, y), 1):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',  # <--- КЛЮЧЕВОЕ ИЗМЕНЕНИЕ: взвешивание редкого класса
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(X_train, y_train)

    val_probs = rf_model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)

    oof_probs[val_idx] += val_probs
    oof_counts[val_idx] += 1

    acc_scores.append(accuracy_score(y_val, val_preds))
    f1_scores.append(f1_score(y_val, val_preds, zero_division=0))

final_oof_probs = oof_probs / oof_counts

print("=== RANDOM FOREST (Class Weight Balanced, Порог 0.5) ===")
print(f"Средний Accuracy: {np.mean(acc_scores):.4f} (+/- {np.std(acc_scores):.4f})")
print(f"Средний F1-Score: {np.mean(f1_scores):.4f}")
print(f"Общий ROC-AUC (OOF): {roc_auc_score(y, final_oof_probs):.4f}\n")

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1. Превращаем усредненные OOF-вероятности в классы (порог 0.5)
final_oof_preds = (final_oof_probs >= 0.51).astype(int)

# 2. Считаем матрицу ошибок
cm = confusion_matrix(y, final_oof_preds)
print("Матрица ошибок (текстовый вид):")
print(cm)

# 3. Визуализируем матрицу ошибок
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=['Не подходит (0)', 'Подходит (1)'])

# Настройка графика
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')
plt.title("Матрица ошибок (OOF предсказания)")
plt.show()

# ==============================================================================
# 2. ОПТИМИЗАЦИЯ ПОРОГА ПО F0.5-SCORE (Фокус на Precision)
# ==============================================================================
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, fbeta_score

best_thresh = 0.5
best_f05 = 0.0
best_precision = 0.0
best_recall = 0.0

# ВАРИАНТ А: Оптимизация по F0.5-score (Штраф за False Positive)
for thresh in np.arange(0.01, 1.00, 0.01):
    preds = (final_oof_probs >= thresh).astype(int)

    # Считаем F0.5: beta=0.5 делает метрику более чувствительной к Precision
    current_f05 = fbeta_score(y, preds, beta=0.5, zero_division=0)

    if current_f05 > best_f05:
        best_f05 = current_f05
        best_thresh = thresh
        best_precision = precision_score(y, preds, zero_division=0)
        best_recall = recall_score(y, preds, zero_division=0)

# Применяем найденный оптимальный порог
final_preds_opt = (final_oof_probs >= best_thresh).astype(int)
best_acc = accuracy_score(y, final_preds_opt)

print("=== ПОСЛЕ ОПТИМИЗАЦИИ ПОРОГА ПО F0.5-SCORE ===")
print(f"Оптимальный порог:         {best_thresh:.2f}")
print(f"Максимальный F0.5-Score:   {best_f05:.4f}")
print(f"Precision при этом пороге: {best_precision:.4f}")
print(f"Recall при этом пороге:    {best_recall:.4f}")
print(f"Accuracy при этом пороге:  {best_acc:.4f}\n")

import joblib

# 1. Обучаем финальную модель на ВСЕМ датасете X и y
final_rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
final_rf_model.fit(X, y)

# 2. Упаковываем модель и оптимальный порог в один словарь
model_payload = {
    'model': final_rf_model,
    'threshold': best_thresh
}

# 3. Сохраняем в .pkl файл
joblib.dump(model_payload, 'rf_model_usable_as_frame.pkl')
# print("Модель и оптимальный порог успешно сохранены в файл 'random_forest_model.pkl'")

# # ==============================================================================
# # 3. ФИНАЛЬНАЯ МОДЕЛЬ ДЛЯ SHAP (Сохраняем class_weight)
# # ==============================================================================
# import shap
# import matplotlib.pyplot as plt
#
# # 1. Обучение финальной модели Random Forest
# final_rf = RandomForestClassifier(
#     n_estimators=100,
#     max_depth=3,
#     min_samples_split=4,
#     min_samples_leaf=2,
#     max_features='sqrt',
#     class_weight='balanced',
#     random_state=42,
#     n_jobs=-1
# )
# final_rf.fit(X, y)
#
# # 2. Инициализация TreeExplainer и расчет SHAP-значений
# explainer = shap.TreeExplainer(final_rf)
# shap_explanation = explainer(X)
#
# # 3. Извлечение SHAP-значений именно для целевого класса (1)
# if len(shap_explanation.shape) == 3:
#     shap_values_target = shap_explanation[:, :, 1]
# else:
#     shap_values_target = shap_explanation
#
# # 4. Построение графика SHAP Beeswarm
# plt.figure(figsize=(10, 6))
# plt.title(f"SHAP Summary Plot (Целевая переменная: {target_col})", fontsize=12, pad=15)
#
# # Oтрисовка beeswarm без автоматического вызова plt.show()
# shap.plots.beeswarm(shap_values_target, show=False)
#
# plt.tight_layout()
# plt.show()

