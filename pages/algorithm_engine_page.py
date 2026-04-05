import streamlit as st
import pandas as pd
import numpy as np


# --- Функция расчета TOPSIS ---
def run_topsis(df_norm, weights_dict, directions_dict):
    # Превращаем веса в Series для удобного матричного умножения
    weights = pd.Series(weights_dict)

    # 1. Построение взвешенной нормализованной матрицы
    v_matrix = df_norm * weights

    # 2. Определение идеального (V+) и анти-идеального (V-) решений
    ideal_best = []
    ideal_worst = []

    for col in df_norm.columns:
        if directions_dict[col] == 'max':
            ideal_best.append(v_matrix[col].max())
            ideal_worst.append(v_matrix[col].min())
        else:
            # Для критериев типа 'min' (например, вес или цена)
            ideal_best.append(v_matrix[col].min())
            ideal_worst.append(v_matrix[col].max())

    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)

    # 3. Расчет расстояний (Евклидова метрика)
    s_best = np.linalg.norm(v_matrix.values - ideal_best, axis=1)
    s_worst = np.linalg.norm(v_matrix.values - ideal_worst, axis=1)

    # 4. Расчет относительной близости к идеалу (Score)
    performance_score = s_worst / (s_best + s_worst)

    return performance_score


# --- Основной интерфейс Streamlit ---
df = pd.DataFrame(st.session_state.get("filtered_df"))

st.header("Настройка алгоритма MCDM")

if not df.empty:
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

    selected_criteria = st.multiselect(
        "Выберите критерии для оценки:",
        options=numeric_cols,
        default=None,
        placeholder="Начните выбирать колонки..."
    )

    if selected_criteria:
        st.subheader("Определение весов и направлений")
        weights = {}
        directions = {}

        for col in selected_criteria:
            cols = st.columns([2, 2, 1])
            with cols[0]:
                st.write(f"**{col}**")
            with cols[1]:
                weights[col] = st.number_input(
                    f"Вес", min_value=0.0, max_value=1.0,
                    value=1.0 / len(selected_criteria),
                    step=0.01, key=f"weight_{col}"
                )
            with cols[2]:
                directions[col] = st.selectbox(
                    "Цель", options=["max", "min"], key=f"dir_{col}"
                )

        st.markdown("---")
        if st.button("Запустить расчет", key="main_run_btn", use_container_width=True):

            # 1. Подготовка данных
            df_selected = df[selected_criteria].copy()

            # 2. Векторная нормализация
            df_norm = df_selected / np.sqrt(np.square(df_selected).sum(axis=0))

            # 3. Валидация весов
            current_weights = list(weights.values())
            weights_sum = sum(current_weights)

            if not np.isclose(weights_sum, 1.0, atol=1e-5):
                st.error(f"Сумма весов должна быть равна 1.0. Текущая сумма: {weights_sum:.4f}")
            elif not all(np.isclose(np.sum(df_norm[col] ** 2), 1.0, atol=1e-5) for col in selected_criteria):
                st.error("Ошибка нормализации. Проверьте данные на наличие нулевых столбцов.")
            else:
                # 5. УСПЕХ: Запуск TOPSIS
                with st.spinner('Выполняется многокритериальный анализ...'):
                    scores = run_topsis(df_norm, weights, directions)

                st.success("Анализ завершен успешно!")

                # Создаем результирующую таблицу
                result_df = df.copy()
                result_df['TOPSIS_Score'] = scores

                # Сортируем: чем выше Score, тем лучше материал
                result_df = result_df.sort_values(by='TOPSIS_Score', ascending=False)

                # Вывод топ-вариантов
                st.subheader("Рекомендованные материалы")

                # Подсветка лучшего результата
                st.dataframe(result_df.style.background_gradient(subset=['TOPSIS_Score'], cmap='Greens'))

                # Визуализация разрыва между кандидатами
                st.subheader("Визуализация рейтинга")
                # Предполагаем, что первая колонка — это название материала
                label_col = df.columns[0]
                st.bar_chart(result_df.set_index(label_col)['TOPSIS_Score'].head(15))

    else:
        st.info("Выберите хотя бы один критерий выше, чтобы настроить веса.")
else:
    st.error("Датасет не найден. Вернитесь на шаг загрузки.")

# import streamlit as st
# import pandas as pd
# import numpy as np
#
# # import utility.math # Убедитесь, что путь корректен
#
# # 1. Загрузка данных
# df = pd.DataFrame(st.session_state.get("filtered_df"))
#
# st.header("Настройка алгоритма MCDM")
#
# if not df.empty:
#     # Предварительный просмотр нормализации (по желанию)
#     # df_numeric = df.select_dtypes(include=[np.number])
#     # normalized_df = utility.math.vector_normalize_df(df_numeric)
#
#     numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
#
#     selected_criteria = st.multiselect(
#         "Выберите критерии для оценки:",
#         options=numeric_cols,
#         default=None,
#         placeholder="Начните выбирать колонки..."
#     )
#
#     if selected_criteria:
#         st.subheader("Определение весов и направлений")
#
#         weights = {}
#         directions = {}
#
#         # СОБИРАЕМ ДАННЫЕ В ЦИКЛЕ
#         for col in selected_criteria:
#             cols = st.columns([2, 2, 1])
#             with cols[0]:
#                 st.write(f"**{col}**")
#             with cols[1]:
#                 weights[col] = st.number_input(
#                     f"Вес", min_value=0.0, max_value=1.0, value=1.0 / len(selected_criteria),
#                     step=0.01, key=f"weight_{col}"
#                 )
#             with cols[2]:
#                 directions[col] = st.selectbox(
#                     "Цель", options=["max", "min"], key=f"dir_{col}"
#                 )
#
#         # ВЫНОСИМ КНОПКУ ЗА ПРЕДЕЛЫ ЦИКЛА FOR
#         st.markdown("---")  # Разделительная линия для красоты
#         if st.button("Запустить расчет", key="main_run_btn", use_container_width=True):
#
#             # 1. Подготовка данных (только выбранные колонки)
#             df_selected = df[selected_criteria].copy()
#
#             # 2. Векторная нормализация
#             df_norm = df_selected / np.sqrt(np.square(df_selected).sum(axis=0))
#
#             # 3. Валидация весов
#             current_weights = list(weights.values())
#             weights_sum = sum(current_weights)
#
#             if not np.isclose(weights_sum, 1.0, atol=1e-5):
#                 st.error(f"Сумма весов должна быть равна 1.0. Текущая сумма: {weights_sum:.4f}")
#                 st.info("Совет: попробуйте сбалансировать значения так, чтобы в итоге получилась единица.")
#
#             # 4. Валидация нормализации
#             elif not all(np.isclose(np.sum(df_norm[col] ** 2), 1.0, atol=1e-5) for col in selected_criteria):
#                 st.error("Ошибка нормализации. Возможно, в данных есть колонки с нулевой вариативностью.")
#
#             else:
#                 st.dataframe(df_norm)
#                 # 5. УСПЕХ: Запуск TOPSIS
#                 st.success("Валидация пройдена! Алгоритм запущен.")
#
#                 # Пример дальнейшей логики:
#                 # v_matrix = df_norm * current_weights
#                 # results = run_topsis_logic(v_matrix, directions)
#                 # st.dataframe(results)
#
#     else:
#         st.info("Выберите хотя бы один критерий выше, чтобы настроить веса.")
# else:
#     st.error("Датасет не найден. Вернитесь на шаг загрузки.")