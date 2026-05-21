import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from pathlib import Path
import streamlit as st


CURRENT_DIR = Path(__file__).parent


def explain_model_with_shap(model_path, encoder_path, X_data, target_class):
    """
    Загружает модель и возвращает SHAP значения для конкретного класса.
    """
    try:
        # 1. Загрузка артефактов
        model = joblib.load(model_path)
        le = joblib.load(encoder_path)
        classes = list(le.classes_)
        print(f"--- Модель загружена. Доступные классы: {classes} ---")

        # Находим индекс выбранного класса
        if target_class not in classes:
            print(f"Ошибка: Класс '{target_class}' не найден в модели.")
            return None

        class_index = classes.index(target_class)

    except FileNotFoundError as e:
        print(f"Ошибка: Файл не найден - {e}")
        return None

    # 2. Инициализация Explainer
    explainer = shap.TreeExplainer(model)

    # 3. Расчет SHAP значений
    # shap_values будет списком матриц [матрица_класса_0, матрица_класса_1, ...]
    shap_values = explainer.shap_values(X_data)

    # 4. Извлекаем данные только для нужного класса
    # Для новых версий SHAP: массив имеет размерность (классы, объекты, признаки)
    if isinstance(shap_values, list):
        # Старый формат (список матриц)
        target_shap_values = shap_values[class_index]
    elif len(shap_values.shape) == 3:
        # Новый формат (3D массив: [классы, строки, колонки])
        target_shap_values = shap_values[class_index, :, :]
    else:
        # Бинарная классификация или регрессия (2D массив)
        target_shap_values = shap_values

    return target_shap_values, explainer


def translate_criteria(weights_dict):
    """
    Костыльный маппинг: ключи в точности как в твоем датасете -> English.
    """
    mapping = {
        "Прочность, МПа": "Tensile Strength, MPa",
        "Юнга, ГМодуль Па": "Young's Modulus, GPa",  # Оставил твое написание Юнга, ГМодуль Па
        "Предел усталости, МПа": "Fatigue Limit, MPa",
        "Пластичность, %": "Ductility, %",
        "Коэффициент Пуассона": "Poisson's Ratio",
        "Ударная вязкость, Дж/см?": "Impact Toughness, J/cm²",  # С вопросительным знаком, как в запросе
        "Плотность г/см?": "Density, g/cm³",  # С вопросительным знаком
        "Термостойкость,°C": "Thermal Resistance, °C",
        "Теплопроводность, Вт/(м·К)": "Thermal Conductivity, W/(m·K)"
    }

    # Создаем новый словарь с английскими ключами
    # .get(k, k) подстрахует: если ключ не найден, оставит русский оригинал
    return {mapping.get(k, k): v for k, v in weights_dict.items()}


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
    MODEL_PATH = CURRENT_DIR.parent / "intellectual" / 'rf_model_materials.pkl'
    ENCODER_PATH = CURRENT_DIR.parent / "intellectual" / 'label_encoder.pkl'

    # 1. Подготовка данных
    X_final = prepare_data(DATA_PATH)

    st.subheader("Historical Data-Driven Weights for TOPSIS")

    st.write("#### Criteria Importance Based on Historical Patterns")

    selected_class = st.selectbox("Select Material Class", joblib.load(ENCODER_PATH).classes_)
    shap_vals, explr = explain_model_with_shap(MODEL_PATH, ENCODER_PATH, X_final, selected_class)

    if shap_vals is not None:

        try:
            # 1. Извлекаем значения для выбранного класса и усредняем их
            if isinstance(shap_vals, list):
                # Старый формат: список матриц
                vals = np.abs(shap_vals[0]).mean(axis=0)
            else:
                # Проверяем: если колонок 3, а нам нужно 9 — значит усредняем по горизонтали (axis=1)
                if shap_vals.shape[1] != 9:
                    vals = np.abs(shap_vals).mean(axis=1)
                else:
                    vals = np.abs(shap_vals).mean(axis=0)

            # 2. Гарантируем плоский вектор (всегда 9 значений для выбранного класса)
            vals = np.array(vals).flatten()

            if vals.sum() != 0:
                vals = vals / vals.sum()

            # 3. Подготовка данных и перевод
            # Создаем временный словарь для перевода (Критерий -> Вес)
            raw_weights = dict(zip(X_final.columns.tolist(), vals))
            translated_weights = translate_criteria(raw_weights)

            # Создаем DataFrame на основе переведенных данных
            importance_df = pd.DataFrame({
                "Selection Criterion": list(translated_weights.keys()),
                "TOPSIS Weight": list(translated_weights.values())
            }).sort_values(by="TOPSIS Weight", ascending=False)

            # 4. Отображение
            st.subheader("Data-Driven TOPSIS Weights from Historical Patterns")
            st.write("#### Historical Feature Importance Table")

            st.dataframe(
                importance_df.style.format({"TOPSIS Weight": "{:.1%}"}).background_gradient(cmap='YlGnBu'),
                use_container_width=True
            )

            return translated_weights

        except Exception as e:
            st.error(f"Не удалось подготовить таблицу данных: {e}")
