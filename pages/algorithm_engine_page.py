import streamlit as st
import pandas as pd
import numpy as np

# import utility.math # Убедитесь, что путь корректен

# 1. Загрузка данных
df = pd.DataFrame(st.session_state.get("filtered_df"))

st.header("Настройка алгоритма MCDM")

if not df.empty:
    # Предварительный просмотр нормализации (по желанию)
    # df_numeric = df.select_dtypes(include=[np.number])
    # normalized_df = utility.math.vector_normalize_df(df_numeric)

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

        # СОБИРАЕМ ДАННЫЕ В ЦИКЛЕ
        for col in selected_criteria:
            cols = st.columns([2, 2, 1])
            with cols[0]:
                st.write(f"**{col}**")
            with cols[1]:
                weights[col] = st.number_input(
                    f"Вес", min_value=0.0, max_value=1.0, value=1.0 / len(selected_criteria),
                    step=0.01, key=f"weight_{col}"
                )
            with cols[2]:
                directions[col] = st.selectbox(
                    "Цель", options=["max", "min"], key=f"dir_{col}"
                )

        # ВЫНОСИМ КНОПКУ ЗА ПРЕДЕЛЫ ЦИКЛА FOR
        st.markdown("---")  # Разделительная линия для красоты
        if st.button("Запустить расчет", key="main_run_btn", use_container_width=True):

            # 1. Подготовка данных (только выбранные колонки)
            df_selected = df[selected_criteria].copy()

            # 2. Векторная нормализация
            df_norm = df_selected / np.sqrt(np.square(df_selected).sum(axis=0))

            # 3. Валидация весов
            current_weights = list(weights.values())
            weights_sum = sum(current_weights)

            if not np.isclose(weights_sum, 1.0, atol=1e-5):
                st.error(f"Сумма весов должна быть равна 1.0. Текущая сумма: {weights_sum:.4f}")
                st.info("Совет: попробуйте сбалансировать значения так, чтобы в итоге получилась единица.")

            # 4. Валидация нормализации
            elif not all(np.isclose(np.sum(df_norm[col] ** 2), 1.0, atol=1e-5) for col in selected_criteria):
                st.error("Ошибка нормализации. Возможно, в данных есть колонки с нулевой вариативностью.")

            else:
                st.dataframe(df_norm)
                # 5. УСПЕХ: Запуск TOPSIS
                st.success("Валидация пройдена! Алгоритм запущен.")

                # Пример дальнейшей логики:
                # v_matrix = df_norm * current_weights
                # results = run_topsis_logic(v_matrix, directions)
                # st.dataframe(results)

    else:
        st.info("Выберите хотя бы один критерий выше, чтобы настроить веса.")
else:
    st.error("Датасет не найден. Вернитесь на шаг загрузки.")