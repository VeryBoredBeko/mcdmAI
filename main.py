import streamlit as st
import pandas as pd
import numpy as np


# --- ФУНКЦИИ МОДЕЛИ (TOPSIS) ---

def calculate_topsis(data, weights, impacts):
    # Нормализация
    norm_data = data / np.sqrt((data ** 2).sum(axis=0))
    # Умножение на веса
    weighted_data = norm_data * weights
    # Идеальные точки
    best_points = np.where(impacts == 1, np.max(weighted_data, axis=0), np.min(weighted_data, axis=0))
    worst_points = np.where(impacts == 1, np.min(weighted_data, axis=0), np.max(weighted_data, axis=0))
    # Расстояния
    dist_best = np.sqrt(((weighted_data - best_points) ** 2).sum(axis=1))
    dist_worst = np.sqrt(((weighted_data - worst_points) ** 2).sum(axis=1))
    return dist_worst / (dist_best + dist_worst)

# --- ИНТЕРФЕЙС ---

st.set_page_config(page_title="Material Selector AI", layout="wide")
st.title('Система подбора материалов на базе TOPSIS')

# Загрузка данных
df = pd.read_csv("./static/material.csv")


st.subheader("База характеристик материалов")
st.dataframe(df.style.highlight_max(axis=0, subset=['Sy', 'E']))

# Настройка весов
st.sidebar.header("Приоритеты критериев")
w_sy = st.sidebar.slider("Прочность (Sy)", 1, 10, 9)
w_e = st.sidebar.slider("Жесткость (E)", 1, 10, 7)
w_ro = st.sidebar.slider("Легкость (1/Ro)", 1, 10, 5)

# Расчет весов
weights = np.array([w_sy, w_e, w_ro])
weights = weights / weights.sum()

# Выбор узла
component = st.selectbox(
    "Выберите узел робота:",
    ("Силовые валы (Shafts)", "Плечо (Links)", "Основание (Base)", "Захват (Gripper)")
)

if st.button("Провести ранжирование"):
    # Критерии: Sy (max), E (max), Ro (min)
    matrix = df[['Sy', 'E', 'Ro']].values
    impacts = np.array([1, 1, -1])

    df['Score'] = calculate_topsis(matrix, weights, impacts)
    result = df.sort_values(by='Score', ascending=False)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.success(f"Рекомендация: {result.iloc[0]['Material']}")
        st.metric("Коэффициент близости", round(result.iloc[0]['Score'], 4))

    with col2:
        st.write("Топ-5 вариантов:")
        st.table(result[['Material', 'Score', 'Sy', 'Ro']].head(5))