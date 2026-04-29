import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline


def run_svm_pipeline(file_path):
    print("--- 1. Загрузка и подготовка данных ---")
    df = pd.read_csv(file_path, encoding="windows-1251", sep=';', decimal=',')

    # Отделяем признаки от меток
    X_raw = df.drop(columns=['Марки', 'Специфика'])
    y_raw = df['Специфика']

    # Кодируем целевую переменную
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)

    # Заполнение пропусков
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X_raw)
    X_final = pd.DataFrame(X_imputed, columns=X_raw.columns)

    print(f"Классов для классификации: {len(le.classes_)}")

    print("\n--- 2. Разделение на выборки ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print("\n--- 3. Обучение SVM с масштабированием ---")
    # Создаем пайплайн: Стандартизация -> SVM
    # Используем ядро RBF (радиально-базисная функция) для нелинейных зависимостей
    svm_model = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42))
    ])

    svm_model.fit(X_train, y_train)

    print("\n--- 4. Оценка результатов ---")
    y_pred = svm_model.predict(X_test)

    # Метрики
    acc = accuracy_score(y_test, y_pred)
    print(f"Точность (Accuracy) SVM: {acc:.2%}")

    # Кросс-валидация
    cv_scores = cross_val_score(svm_model, X_final, y_encoded, cv=5)
    print(f"Средняя точность на кросс-валидации (5 фолдов): {cv_scores.mean():.2%}")

    print("\nДетальный отчет (SVM):")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("\n--- 5. Визуализация ошибок ---")
    plot_confusion_matrix(y_test, y_pred, le.classes_)

    return svm_model, le


def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=classes, yticklabels=classes)
    plt.title('Матрица ошибок (SVM Confusion Matrix)')
    plt.xlabel('Предсказано SVM')
    plt.ylabel('Реальность')
    plt.show()


# Запуск
if __name__ == "__main__":
    # Укажите ваш путь к файлу
    path = "../static/silver_dataset.csv"
    try:
        model, encoder = run_svm_pipeline(path)
    except FileNotFoundError:
        print(f"Файл не найден по пути: {path}")