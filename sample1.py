import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import export_text

# --- 1. Настройка страницы ---
st.set_page_config(page_title="MCDM Robot Material Selector", layout="wide")


# --- 2. Функции загрузки данных и модели ---
@st.cache_data
def get_synthetic_data():
    # Здесь загружается твой файл для обучения модели
    try:
        return pd.read_csv('./static/synthetic_robot_weights.csv')
    except:
        # Заглушка, если файла нет под рукой (для теста)
        return pd.DataFrame(np.random.rand(100, 10),
                            columns=['payload_kg', 'workspace_m', 'max_speed_ms', 'is_cobot', 'budget_level',
                                     'w_density', 'w_strength', 'w_thermal', 'w_elasticity', 'w_cost'])


@st.cache_resource
def train_model(df):
    X = df[['payload_kg', 'workspace_m', 'max_speed_ms', 'is_cobot', 'budget_level']]
    y = df[['w_density', 'w_strength', 'w_thermal', 'w_elasticity', 'w_cost']]
    model = DecisionTreeRegressor(max_depth=5, random_state=42)
    model.fit(X, y)
    return model


def get_materials_db():
    # Твой датасет материалов
    # Material, Su, Sy, E, G, mu, Ro, Use
    data = {
        'Material': ['ANSI Steel SAE 1015', 'Aluminum 6061-T6', 'Titanium Ti-6Al-4V', 'CFRP', 'Polycarbonate'],
        'Su': [421, 310, 950, 600, 70],  # Прочность
        'Sy': [314, 276, 880, 500, 60],  # Предел текучести
        'E': [207000, 68900, 113800, 150000, 2400],  # Упругость
        'Ro': [7860, 2700, 4430, 1600, 1200],  # Плотность
        'Cost_Index': [1, 3, 15, 20, 2]  # Гипотетическая стоимость
    }
    return pd.DataFrame(data)


# --- 3. Алгоритм TOPSIS ---
def calculate_topsis(data, weights, is_beneficial):
    # Нормализация (Vector Normalization)
    matrix = data.values.astype(float)
    norm_matrix = matrix / np.sqrt((matrix ** 2).sum(axis=0))

    # Взвешенная матрица
    weighted_matrix = norm_matrix * weights

    # Идеальные решения
    ideal_best = []
    ideal_worst = []
    for i in range(len(is_beneficial)):
        if is_beneficial[i]:  # Если Maximize
            ideal_best.append(weighted_matrix[:, i].max())
            ideal_worst.append(weighted_matrix[:, i].min())
        else:  # Если Minimize
            ideal_best.append(weighted_matrix[:, i].min())
            ideal_worst.append(weighted_matrix[:, i].max())

    # Расстояния
    s_best = np.sqrt(((weighted_matrix - ideal_best) ** 2).sum(axis=1))
    s_worst = np.sqrt(((weighted_matrix - ideal_worst) ** 2).sum(axis=1))

    # Относительная близость
    performance_score = s_worst / (s_best + s_worst)
    return performance_score


# --- 4. Основной интерфейс ---
st.title("🤖 Robot Part: Material Selection System")
st.markdown("Интеграция предсказания весов (ML) и многокритериального выбора (TOPSIS).")

# Инициализация данных
train_df = get_synthetic_data()
model = train_model(train_df)
materials_df = get_materials_db()

# Боковая панель
st.sidebar.header("⚙️ Параметры робота")
payload = st.sidebar.slider("Payload (Грузоподъемность), кг", 0.5, 200.0, 10.0)
workspace = st.sidebar.slider("Workspace (Радиус зоны), м", 0.3, 3.0, 1.2)
speed = st.sidebar.slider("Max Speed (Скорость), м/с", 0.1, 5.0, 1.0)
is_cobot = st.sidebar.selectbox("Тип робота", options=[0, 1],
                                format_func=lambda x: "Кобот" if x == 1 else "Промышленный")
budget = st.sidebar.select_slider("Бюджет", options=[1, 2, 3], value=2)

# --- ШАГ 1: ПРЕДСКАЗАНИЕ ВЕСОВ ---
input_data = np.array([[payload, workspace, speed, is_cobot, budget]])
predicted_weights = model.predict(input_data)[0]
# Порядок из модели: [Density, Strength, Thermal, Elasticity, Cost]

# --- ШАГ 2: ПОДГОТОВКА К TOPSIS ---
# Сопоставляем веса с колонками из датасета материалов
# Мы выберем: Ro (Density), Su (Strength), E (Elasticity), Cost_Index (Cost)
# Thermal пока пропустим, если его нет в БД материалов
topsis_columns = ['Ro', 'Su', 'E', 'Cost_Index']
topsis_weights = [predicted_weights[0], predicted_weights[1], predicted_weights[3], predicted_weights[4]]
# Направления: Ro (min=False), Su (max=True), E (max=True), Cost (min=False)
benefit_flags = [False, True, True, False]

# Расчет
scores = calculate_topsis(materials_df[topsis_columns], topsis_weights, benefit_flags)
materials_df['Score'] = scores
results = materials_df.sort_values(by='Score', ascending=False)

# --- ОТОБРАЖЕНИЕ РЕЗУЛЬТАТОВ ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📊 Веса критериев (от ML)")
    labels = ['Density', 'Strength', 'Elasticity', 'Cost']
    fig1, ax1 = plt.subplots()
    ax1.barh(labels, topsis_weights, color='skyblue')
    ax1.set_xlim(0, 1)
    st.pyplot(fig1)

    with st.expander("Посмотреть структуру дерева"):
        tree_rules = export_text(model, feature_names=['payload', 'space', 'speed', 'cobot', 'budget'])
        st.text(tree_rules[:300] + "...")

with col2:
    st.subheader("🏆 Рекомендованные материалы")
    st.dataframe(results[['Material', 'Score', 'Su', 'Ro']].style.highlight_max(subset=['Score'], color='#2ecc71'))

    # Визуализация лидерства
    st.bar_chart(results, x='Material', y='Score')

st.divider()
st.info(f"Лучший выбор для ваших параметров: **{results.iloc[0]['Material']}**")

#
# import streamlit as st
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.tree import DecisionTreeRegressor
#
#
# # --- 1. Функция генерации данных (та же, что и раньше) ---
# @st.cache_data  # Кэшируем, чтобы не перегенерировать при каждом сдвиге ползунка
# def get_data():
#
#     return pd.read_csv('./static/synthetic_robot_weights.csv')
#
#
# # --- 2. Обучение прозрачной модели ---
# @st.cache_resource
# def train_model(df):
#     X = df[['payload_kg', 'workspace_m', 'max_speed_ms', 'is_cobot', 'budget_level']]
#     y = df[['w_density', 'w_strength', 'w_thermal', 'w_elasticity', 'w_cost']]
#     model = DecisionTreeRegressor(max_depth=5, random_state=42)
#     model.fit(X, y)
#     return model
#
#
# # --- 3. Интерфейс Streamlit ---
# st.set_page_config(page_title="MCDM Weight Predictor", layout="wide")
#
# st.title("🤖 Robot Part: Weight Distribution Predictor")
# st.markdown("Этот инструмент предсказывает веса критериев для выбора материалов на основе параметров робота.")
#
# # Данные и модель
# df = pd.read_csv('./static/synthetic_robot_weights.csv')  # Генерируем чуть больше для точности
# model = train_model(df)
#
# # Боковая панель (Ввод данных)
# st.sidebar.header("Параметры робота")
# payload = st.sidebar.slider("Payload (Грузоподъемность), кг", 0.5, 200.0, 10.0)
# workspace = st.sidebar.slider("Workspace (Радиус зоны), м", 0.3, 3.0, 1.2)
# speed = st.sidebar.slider("Max Speed (Скорость), м/с", 0.1, 5.0, 1.0)
# is_cobot = st.sidebar.selectbox("Тип робота", options=[0, 1],
#                                 format_func=lambda x: "Кобот" if x == 1 else "Промышленный")
# budget = st.sidebar.select_slider("Бюджет", options=[1, 2, 3], value=2, help="1-Низкий, 3-Высокий")
#
# # Предсказание
# input_data = np.array([[payload, workspace, speed, is_cobot, budget]])
# predicted_weights = model.predict(input_data)[0]
# labels = ['Density', 'Strength', 'Thermal', 'Elasticity', 'Cost']
#
# # Визуализация результатов
# col1, col2 = st.columns([1, 1])
#
# with col1:
#     st.subheader("Распределение весов")
#     res_df = pd.DataFrame({'Критерий': labels, 'Вес': predicted_weights})
#     st.dataframe(res_df.style.highlight_max(axis=0), use_container_width=True)
#
#     # Проверка суммы
#     st.info(f"Сумма весов: {predicted_weights.sum():.4f}")
#
# with col2:
#     st.subheader("Визуализация")
#     fig, ax = plt.subplots(figsize=(8, 5))
#     colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#c2c2f0']
#     ax.bar(labels, predicted_weights, color=colors)
#     ax.set_ylim(0, 1.0)  # Фиксируем шкалу для наглядности
#     ax.set_ylabel("Важность (Weight)")
#     st.pyplot(fig)
#
# # Секция для Master's Thesis
# with st.expander("Посмотреть логику принятия решения (Прозрачность)"):
#     st.write("Коэффициенты модели или структура дерева позволяют понять, почему выбраны именно такие веса.")
#     # Для дерева можно вывести текстовое представление (первые уровни)
#     from sklearn.tree import export_text
#
#     tree_rules = export_text(model, feature_names=['payload', 'space', 'speed', 'cobot', 'budget'])
#     st.text(tree_rules[:500] + "...")  # Показываем начало дерева