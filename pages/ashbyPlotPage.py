import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# 1. Загрузка данных (Ваш пример)
# Material,Su,Sy,E,G,mu,Ro,Use
try:
    df = pd.read_csv("C:\\boreeBeko\mcdmAI\static\material.csv")
except:
    # Заглушка для теста
    df = pd.DataFrame({
        'Material': ['Steel 1015', 'Al 6061', 'Ti-6Al-4V', 'CFRP', 'Wood'],
        'Sy': [314, 276, 880, 600, 40],
        'Ro': [7860, 2700, 4430, 1600, 500]
    })

st.title("График Эшби (Matplotlib)")

# 2. Выбор параметров
options = {
    "Плотность (Ro), кг/м³": "Ro",
    "Предел текучести (Sy), МПа": "Sy",
    "Модуль Юнга (E), МПа": "E"
}

col1, col2 = st.columns(2)
x_key = col1.selectbox("Ось X", list(options.keys()), index=0)
y_key = col2.selectbox("Ось Y", list(options.keys()), index=1)

x_col = options[x_key]
y_col = options[y_key]

# 3. Построение графика
fig, ax = plt.subplots(figsize=(10, 6))

# Рисуем точки
ax.scatter(df[x_col], df[y_col], color='royalblue', s=100, edgecolors='black', alpha=0.7)

# Добавляем подписи названий материалов
for i, txt in enumerate(df['Material']):
    ax.annotate(txt, (df[x_col][i], df[y_col][i]), xytext=(5, 5), textcoords='offset points')

# --- СЕКРЕТ ЭШБИ: ЛОГАРИФМИЧЕСКАЯ ШКАЛА ---
ax.set_xscale('log')
ax.set_yscale('log')

# Настройка сетки (основная и вспомогательная для логов)
ax.grid(True, which="both", ls="-", alpha=0.5)

ax.set_xlabel(x_key)
ax.set_ylabel(y_key)
ax.set_title(f"Диаграмма выборки: {y_key} vs {x_key}")

# Отображаем в Streamlit
st.pyplot(fig)

# import pandas as pd
# import streamlit as st
#
# # 1. Загружаем данные
# materials_df = pd.read_csv("C:\\boreeBeko\mcdmAI\static\material.csv")
#
#
# st.title("Выбор материалов (График Эшби)")
#
# # 2. Словарь сопоставления
# options_map = {
#     "Предел текучести (Sy)": "Sy",
#     "Предел прочности (Su)": "Su",
#     "Плотность (Ro)": "Ro",
#     "Модуль Юнга (E)": "E",
#     "Цена": "Price"
# }
#
# # 3. Интерфейс выбора
# col1, col2 = st.columns(2)
#
# with col1:
#     label_a = st.selectbox("Ось X", list(options_map.keys()), index=0)
#     x_axis = options_map[label_a]
#
# with col2:
#     label_b = st.selectbox("Ось Y", list(options_map.keys()), index=2)
#     y_axis = options_map[label_b]
#
# # 4. Построение графика
# st.subheader(f"Зависимость: {label_b} от {label_a}")
#
# # Важно: для scatter_chart нужно указать колонки x и y
# st.scatter_chart(
#     materials_df,
#     x=x_axis,
#     y=y_axis,
#     color="Material", # Чтобы точки различались по материалам
#     use_container_width=True
# )
#
# # 5. Вывод таблицы для проверки
# if st.checkbox("Показать таблицу данных"):
#     st.write(materials_df)