import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from pathlib import Path
import streamlit as st

CURRENT_DIR = Path(__file__).parent


def explain_model_with_shap(model_path, encoder_path, X_data):
    """
    Загружает модель и визуализирует вклад признаков через SHAP.
    """
    try:
        # 1. Загрузка артефактов
        model = joblib.load(model_path)
        le = joblib.load(encoder_path)
        print(f"--- Модель загружена. Классы: {list(le.classes_)} ---")
    except FileNotFoundError as e:
        print(f"Ошибка: Файл не найден - {e}")
        return None

    # 2. Инициализация Explainer
    # Используем check_additivity=False, если возникнут проблемы с точностью округления float в лесу
    explainer = shap.TreeExplainer(model)

    # 3. Расчет SHAP значений
    # Для RandomForest это обычно список массивов (по одному на каждый класс)
    shap_values = explainer.shap_values(X_data)

    #
    # # 4. Визуализация
    # plt.figure(figsize=(12, 8))
    #
    # # Заголовок нужно добавлять через plt, но shap может перехватывать отрисовку
    # print("Генерация Summary Plot...")
    #
    # # Вариант А: Общая важность признаков (Bar plot для всех классов)
    # # Позволяет увидеть, какие параметры материала важнее всего в целом
    # shap.summary_plot(shap_values, X_data, plot_type="bar", show=False)
    # plt.title("Общая важность физико-механических признаков (SHAP)")
    # plt.show()
    #
    # # Вариант Б: Детальный разбор для конкретного класса (например, 'Корпус')
    # # Раскомментируйте, если хотите увидеть распределение (Beeswarm plot) для одного класса
    # class_idx = 0  # индекс класса из le.classes_
    # # Instead of indexing manually, let SHAP handle the slicing
    # shap.summary_plot(shap_values[:, :, class_idx], X_data)
    #
    # # This will show a bar chart where each bar is split into 3 colors (one per class)
    # shap.summary_plot(shap_values, X_data, class_names=le.classes_)
    #
    # shap.summary_plot(
    #     shap_values,
    #     X_data,
    #     class_names=le.classes_,  # This adds the legend with your 3 names
    #     plot_type="bar"  # Multi-class requires bar type for the legend to work well
    # )

    return shap_values, explainer


def prepare_data(file_path):
    """
    Загрузка и базовая очистка данных перед подачей в SHAP.
    """
    df = pd.read_csv(file_path, encoding="windows-1251", sep=';', decimal=',')

    # Удаляем нечисловые столбцы
    X_raw = df.drop(columns=['Марки', 'Специфика'], errors='ignore')

    # Заполнение пропусков (важно, чтобы стратегия совпадала с той, что была при обучении)
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X_raw)

    # Возвращаем DataFrame, чтобы сохранить имена колонок для графиков
    return pd.DataFrame(X_imputed, columns=X_raw.columns)


# --- Основной блок запуска ---
def render():
    DATA_PATH = CURRENT_DIR.parent / "static" / "non_correlated_dataset.csv"
    # DATA_PATH = "../static/non_correlated_dataset.csv"
    MODEL_PATH = CURRENT_DIR.parent / "intellectual" / 'rf_model_materials.pkl'
    ENCODER_PATH = CURRENT_DIR.parent / "intellectual" / 'label_encoder.pkl'

    # 1. Подготовка данных
    X_final = prepare_data(DATA_PATH)

    # import seaborn as sns
    # import matplotlib.pyplot as plt
    #
    # # 1. Calculate the Pearson correlation matrix
    # corr_matrix = X_final.corr()
    #
    # # 2. Plotting the Heatmap
    # plt.figure(figsize=(12, 10))
    # sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    # plt.title("Correlation Matrix of Material Properties")
    # plt.show()
    #
    # # 1. Identify and drop
    # upper = X_final.corr().where(np.triu(np.ones(X_final.corr().shape), k=1).astype(bool))
    # to_drop = [column for column in upper.columns if any(upper[column].abs() > 0.9)]
    # X_data_filtered = X_final.drop(columns=to_drop)
    #
    # # 2. Calculate new correlation matrix
    # filtered_corr = X_data_filtered.corr()
    #
    # # 3. Plot the second heatmap
    # plt.figure(figsize=(10, 8))
    # sns.heatmap(filtered_corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    # plt.title("Filtered Correlation Matrix (Features > 0.9 Removed)")
    # plt.show()
    #
    # print(f"Removed columns: {to_drop}")

    # 2. Объяснение модели
    shap_vals, explr = explain_model_with_shap(MODEL_PATH, ENCODER_PATH, X_final)

    # 1. Вызываем вашу функцию
    shap_vals, explr = explain_model_with_shap(MODEL_PATH, ENCODER_PATH, X_final)

    if shap_vals is not None:
        st.subheader("Анализ принятия решения моделью")

        # Создаем вкладки для чистоты интерфейса
        tab_graph, tab_data = st.tabs(["Визуализация", "Числовые веса"])

        with tab_graph:
            st.write("#### Влияние признаков на классы")
            # Создаем фигуру matplotlib для Streamlit
            fig = plt.figure(figsize=(10, 6))

            # Отрисовываем summary_plot
            # Если это RandomForest, shap_vals — список.
            # Передаем его целиком, чтобы увидеть распределение по всем материалам
            shap.summary_plot(shap_vals, X_final, plot_type="bar", show=False)

            st.pyplot(fig, clear_figure=True)

        with tab_data:
            st.write("#### Таблица значимости критериев")

            try:
                # 1. Извлекаем значения и приводим к одномерному вектору
                if isinstance(shap_vals, list):
                    # Если это список (многоклассовая модель), берем среднее по всем классам
                    # .flatten() или .mean(axis=0).reshape(-1) гарантирует 1D массив
                    vals = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
                else:
                    # Для бинарной классификации или регрессии
                    vals = np.abs(shap_vals).mean(axis=0)

                # 2. Убеждаемся, что vals — это плоский список чисел
                vals = np.array(vals).flatten()

                # 3. Создаем DataFrame
                importance_df = pd.DataFrame({
                    "Критерий выбора": X_final.columns.tolist(),
                    "Среднее влияние (SHAP)": vals
                }).sort_values(by="Среднее влияние (SHAP)", ascending=False)

                # 4. Отображение
                st.dataframe(
                    importance_df.style.background_gradient(cmap='YlGnBu'),
                    use_container_width=True
                )

            except Exception as e:
                st.error(f"Не удалось подготовить таблицу данных: {e}")
                # Технический вывод для отладки, если снова упадет
                # st.write(f"Форма данных: {np.shape(vals)}")