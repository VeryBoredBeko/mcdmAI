import streamlit as st
import pandas as pd
import numpy as np

import utility.math


def render_manual_assigner(numeric_cols, df):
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
                    scores = utility.math.run_topsis(df_norm, weights, directions)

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
