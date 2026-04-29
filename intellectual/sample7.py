import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, classification_report


def run_loo_pipeline(file_path):
    print("--- 1. Загрузка и предобработка данных ---")
    df = pd.read_csv(file_path, encoding="windows-1251", sep=';', decimal=',')

    # Подготовка X и y
    X_raw = df.drop(columns=['Марки', 'Специфика'])
    y_raw = df['Специфика']

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X_raw)

    print(f"Всего данных: {len(X)} строк")

    # --- 2. Настройка LOO ---
    loo = LeaveOneOut()

    # Массивы для хранения предсказаний и истинных значений
    y_true = []
    y_pred = []

    print("\n--- 3. Обучение методом Leave-One-Out (это займет время) ---")

    # Цикл по всем разбиениям LOO
    for train_index, test_index in loo.split(X):
        # Разделяем данные
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        # Инициализация модели с балансировкой весов
        clf = RandomForestClassifier(
            n_estimators=50,
            max_depth=4,
            class_weight='balanced',
            random_state=42
        )

        # Обучение
        clf.fit(X_train, y_train)

        # Предсказание для ОДНОГО оставленного примера
        prediction = clf.predict(X_test)

        # Сохраняем результаты
        y_true.append(y_test[0])
        y_pred.append(prediction[0])

    # --- 4. Оценка итоговой точности ---
    print("\n--- 4. Итоговые результаты LOO ---")
    final_acc = accuracy_score(y_true, y_pred)
    print(f"Средняя точность (Accuracy) по LOO: {final_acc:.2%}")

    print("\nДетальный отчет (на основе всех предсказаний):")
    print(classification_report(y_true, y_pred, target_names=le.classes_))

    return clf, le

# Запуск
model, encoder = run_loo_pipeline('../static/silver_dataset.csv')