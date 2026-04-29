import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

# ==========================================
# 1. ЗАГРУЗКА ДАННЫХ
# ==========================================
# Замени 'data.csv' на свой путь к файлу
df = pd.read_csv("../static/multiobjectiveregressiondataset.csv",
                     encoding="windows-1251",
                     sep=';',
                     decimal=',')

# # Создаем пример данных для теста (удали этот блок, когда подставишь свой файл)
# data = {
#     'Марки': ['St-3', 'Ti-6Al-4V', 'Al-6061', 'Ceramic-X', 'Steel-High'],
#     'Прочность, МПа': [400, 900, 300, 200, 1200],
#     'Плотность г/см?': [7.8, 4.4, 2.7, 3.9, 7.9],
#     'Теплопроводность, Вт/(м·К)': [50, 6.7, 160, 3, 40],
#     'Специфика': ['Строительство', 'Авиакосмос', 'Транспорт', 'Изоляция', 'Инструмент']
# }
# df = pd.DataFrame(data)

# ==========================================
# 2. ПРЕДОБРАБОТКА
# ==========================================

# 1. Дропаем Марки (уникальные ID)
X = df.drop(columns=['Марки', 'Специфика'])
y = df['Специфика']

# 2. Кодируем целевую переменную (текст в числа для модели)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 3. Заполняем пропуски в числах (медиана)
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)
X_final = pd.DataFrame(X_imputed, columns=X.columns)

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_encoded, test_size=0.2, random_state=42
)

# ==========================================
# 3. ОБУЧЕНИЕ МОДЕЛИ
# ==========================================

clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
clf.fit(X_train, y_train)

print("Модель обучена. Точность на тесте:", clf.score(X_test, y_test))

# ==========================================
# 4. FEATURE IMPORTANCE (ОБЩАЯ)
# ==========================================

importances = clf.feature_importances_
std = np.std([tree.feature_importances_ for tree in clf.estimators_], axis=0)
forest_importances = pd.Series(importances, index=X_final.columns).sort_values(ascending=False)

print("\nОбщие веса признаков (для глобального TOPSIS):")
print(forest_importances)

# Визуализация
plt.figure(figsize=(10, 6))
forest_importances.plot.bar(yerr=std)
plt.title("Global Feature Importances (Random Forest)")
plt.ylabel("Mean decrease in impurity")
plt.tight_layout()
plt.show()

# ==========================================
# 5. SHAP VALUES (ДЛЯ КАЖДОЙ СПЕЦИФИКИ)
# ==========================================
import shap
import numpy as np

# 1. Создаем эксплейнер
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_final)

# 2. Проверяем размерность (фикс ошибки AssertionError)
# Если shap_values - это список, берем нужный индекс.
# Если это массив (новые версии), выбираем нужный срез.
class_to_show = 0
class_name = le.inverse_transform([class_to_show])[0]

if isinstance(shap_values, list):
    # Старый формат (list of arrays)
    current_shap_values = shap_values[class_to_show]
elif len(shap_values.shape) == 3:
    # Новый формат (3D array: [samples, features, classes] или [classes, samples, features])
    # Обычно в TreeExplainer для RF это [samples, features, classes]
    current_shap_values = shap_values[:, :, class_to_show]
else:
    current_shap_values = shap_values

print(f"\nАнализ SHAP для категории: {class_name}")

# 3. Визуализация (summary_plot теперь подхватит верные размерности)
shap.summary_plot(current_shap_values, X_final, plot_type="bar")

# 4. Извлечение весов для TOPSIS
# Считаем среднее абсолютное значение влияния каждого признака
weights_for_topsis = np.abs(current_shap_values).mean(axis=0)
weights_normalized = weights_for_topsis / np.sum(weights_for_topsis)

print(f"\nНормированные веса для TOPSIS ({class_name}):")
weights_dict = dict(zip(X_final.columns, weights_normalized))
for name, weight in sorted(weights_dict.items(), key=lambda x: x[1], reverse=True):
    print(f"{name}: {weight:.4f}")