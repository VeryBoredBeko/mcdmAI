import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def run_full_pipeline(file_path):
    print("--- 1. Загрузка и предобработка данных ---")
    # Загружаем данные
    df = pd.read_csv(file_path, encoding="windows-1251", sep=';', decimal=',')

    # Разделяем признаки и целевую переменную
    # Убедитесь, что названия колонок точно совпадают с вашим CSV
    X_raw = df.drop(columns=['Марки', 'Специфика'])
    y_raw = df['Специфика']

    # Кодируем текстовые метки классов в числа
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)

    # Заполняем пропуски (медиана — безопасный выбор для инженерных данных)
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X_raw)
    X_final = pd.DataFrame(X_imputed, columns=X_raw.columns)

    print(f"Обработано строк: {X_final.shape[0]}")
    print(f"Обнаружено классов: {len(le.classes_)} ({', '.join(le.classes_)})")

    print("\n--- 2. Разделение на выборки (Train/Test) ---")
    # Выделяем 20% данных для финальной проверки
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print("\n--- 3. Обучение модели ---")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    print("\n--- 4. Оценка точности ---")
    # Предсказание
    y_pred = clf.predict(X_test)

    # Метрики
    acc = accuracy_score(y_test, y_pred)
    print(f"Точность (Accuracy) на тестовой выборке: {acc:.2%}")

    # Кросс-валидация для проверки стабильности
    cv_scores = cross_val_score(clf, X_final, y_encoded, cv=5)
    print(f"Средняя точность на кросс-валидации (5 фолдов): {cv_scores.mean():.2%}")

    print("\nДетальный отчет:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("\n--- 5. Визуализация ошибок ---")
    plot_confusion_matrix(y_test, y_pred, le.classes_)

    return clf, le, X_final


def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Матрица ошибок (Confusion Matrix)')
    plt.xlabel('Предсказано моделью')
    plt.ylabel('Реальность')
    plt.show()


# Запуск
if __name__ == "__main__":
    file_path = "../static/non_correlated_dataset.csv"
    model, encoder, features = run_full_pipeline(file_path)

    import joblib

    # Сохраняем модель, энкодер и импьютер
    joblib.dump(model, 'rf_model_materials.pkl')
    joblib.dump(encoder, 'label_encoder.pkl')