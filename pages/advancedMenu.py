import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# --- 1. Настройка страницы ---
st.set_page_config(page_title="Material Intelligence Platform", layout="wide")

# Словари для кодирования (Label Encoding)
PART_MAP = {"Звено манипулятора": 0, "Захват (Gripper)": 1, "Рама/Основание": 2, "Шестерня": 3}
ENV_MAP = {"Стандарт": 0, "Агрессивная (Химия/Соль)": 1, "Высокие температуры": 2}
COMPLEXITY_MAP = {"Низкая": 0, "Средняя": 1, "Высокая": 2}


# --- 2. Данные и Модель ---

@st.cache_resource
def get_materials_db():
    # Расширенная БД материалов под новые критерии
    # Su: прочность, Ro: плотность, E: упругость, Corr: стойкость (1-10), Cost: индекс цены
    data = {
        'Material': ['Steel AISI 1045', 'Al 6061-T6', 'Ti-6Al-4V', 'CFRP (Carbon)', 'PEEK Polymer', 'Bronze QSn6.5'],
        'Su': [570, 310, 950, 600, 100, 450],
        'Ro': [7850, 2700, 4430, 1600, 1320, 8800],
        'E': [200000, 68900, 114000, 150000, 3600, 115000],
        'Corr': [3, 7, 10, 9, 10, 6],
        'Cost': [1.0, 3.5, 25.0, 45.0, 35.0, 8.0]
    }
    return pd.DataFrame(data)


@st.cache_resource
def train_intelligent_model():
    # Здесь мы имитируем обучение на твоем синтетическом датасете
    # В реальном проекте: df = pd.read_csv('your_synthesis_data.csv')

    # Генерация мини-выборки для "прогрева" модели
    X_train = []
    y_train = []
    for _ in range(500):
        p = np.random.randint(0, 4)
        e = np.random.randint(0, 3)
        b = np.random.uniform(10, 500)
        # Упрощенная логика весов для обучения
        w = [0.2, 0.2, 0.2, 0.2, 0.2]  # База
        if p == 0: w[2] += 0.3  # Звено -> Плотность
        if e == 1: w[3] += 0.4  # Агрессивная среда -> Коррозия
        if b < 50: w[1] += 0.4  # Дешево -> Стоимость

        X_train.append([p, e, b])
        y_train.append(w / np.sum(w))

    model = DecisionTreeRegressor(max_depth=7)
    model.fit(X_train, y_train)
    return model


# --- 3. Ядро MCDM (TOPSIS) ---
def calculate_topsis(data, weights):
    # Порядок критериев в data: [Su, Ro, E, Corr, Cost]
    # Направления: [Max, Min, Max, Max, Min]
    is_benefit = [True, False, True, True, False]

    matrix = data.values.astype(float)
    # Нормализация
    norm_matrix = matrix / np.sqrt((matrix ** 2).sum(axis=0))
    # Взвешивание
    weighted = norm_matrix * weights

    best = [weighted[:, i].max() if is_benefit[i] else weighted[:, i].min() for i in range(5)]
    worst = [weighted[:, i].min() if is_benefit[i] else weighted[:, i].max() for i in range(5)]

    d_best = np.sqrt(((weighted - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((weighted - worst) ** 2).sum(axis=1))

    return d_worst / (d_best + d_worst)


# --- 4. Интерфейс Streamlit ---
st.title("🧬 Intelligent Material Selection Platform")

# Sidebar: Ввод параметров
with st.sidebar:
    st.header("⚙️ Техническое задание")
    part_name = st.selectbox("Тип детали", list(PART_MAP.keys()))
    env_name = st.selectbox("Среда эксплуатации", list(ENV_MAP.keys()))
    budget = st.number_input("Лимит стоимости ($/кг)", 5.0, 1000.0, 50.0)

    st.divider()
    st.subheader("🛠 Дополнительные фильтры")
    complexity = st.select_slider("Сложность формы", options=list(COMPLEXITY_MAP.keys()))

# Инициализация
model = train_intelligent_model()
db = get_materials_db()

# ШАГ 1: ML Предсказание весов
# Готовим вектор признаков
features = [[PART_MAP[part_name], ENV_MAP[env_name], budget]]
predicted_w = model.predict(features)[0]

# ШАГ 2: Ранжирование TOPSIS
# Критерии: 'Su', 'Ro', 'E', 'Corr', 'Cost'
scores = calculate_topsis(db[['Su', 'Ro', 'E', 'Corr', 'Cost']], predicted_w)
db['Score'] = scores
results = db.sort_values('Score', ascending=False)

# --- Визуализация ---
c1, c2 = st.columns([1, 1.2])

with c1:
    st.subheader("🎯 Приоритеты критериев (ML)")
    # Красивый Radar Chart или Bar Chart
    w_df = pd.DataFrame({
        'Критерий': ['Прочность', 'Стоимость', 'Легкость', 'Стойкость', 'Жесткость'],
        'Вес': predicted_w
    })
    st.bar_chart(w_df, x='Критерий', y='Вес', color="#FF4B4B")

    st.info(f"""
    **Логика ИИ:** Для детали типа *{part_name}* в среде *{env_name}* наиболее важным критерием определен **{w_df.loc[w_df['Вес'].idxmax(), 'Критерий']}**.
    """)

with c2:
    st.subheader("🏆 Рейтинг материалов")
    st.dataframe(
        results[['Material', 'Score', 'Su', 'Cost']].style.background_gradient(subset=['Score'], cmap='YlGn'),
        use_container_width=True
    )

    best_mat = results.iloc[0]
    st.success(f"**Рекомендация:** Используйте **{best_mat['Material']}**")

# Дополнительно: Сравнение ТОП-3
st.divider()
st.subheader("📈 Сравнительный анализ лидеров")
st.line_chart(results.head(3).set_index('Material')[['Su', 'Corr', 'E']])

# import streamlit as st
#
# st.sidebar.title("Подбор материала детали")
#
# # Секция 1: Назначение детали
# with st.sidebar.expander("Назначение и геометрия", expanded=True):
#     part_type = st.selectbox("Тип детали",
#                              ["Звено манипулятора", "Захват (Gripper)", "Рама/Основание", "Шестерня"])
#     complexity = st.select_slider("Сложность формы", options=["Низкая", "Средняя", "Высокая"])
#
# # Секция 2: Физико-механические свойства (Критерии для MCDM)
# with st.sidebar.expander("Критерии выбора"):
#     # Важность критериев (Weights)
#     st.write("**Приоритеты (0-100%):**")
#     w_strength = st.slider("Прочность", 0, 100, 50)
#     w_cost = st.slider("Стоимость", 0, 100, 30)
#     w_weight = st.slider("Легкость", 0, 100, 20)
#
#     # Суммарная проверка весов может быть встроена в логику позже
#
# # Секция 3: Экономика
# with st.sidebar.expander("Экономические параметры"):
#     budget_limit = st.number_input("Лимит стоимости ($/кг)", 0.0, 1000.0, 50.0)
#     availability = st.checkbox("Только доступные на локальном рынке")
#
# if st.sidebar.button("Рассчитать оптимальный материал"):
#     st.write(f"Запуск алгоритма подбора для: {part_type}...")
#     # Здесь вызывается твой Python-скрипт с логикой гибридного MCDM-ML