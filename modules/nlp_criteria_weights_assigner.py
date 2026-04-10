import streamlit as st
import pandas as pd
# Импортируем функцию из нашего файла логики
from intellectual.model_v0 import get_semantic_weights


def render_nlp():
    st.set_page_config(page_title="Semantic Material Selector", layout="wide")

    st.title("Семантический анализ критериев выбора материалов")
    st.write("Введите описание требований к материалу, чтобы определить веса критериев.")

    # Поле ввода
    user_input = st.text_area(
        "Описание задачи (например, 'Нужен дешевый и очень прочный сплав'):",
        height=150
    )

    if st.button("Рассчитать веса"):
        if user_input.strip():
            with st.spinner("Анализируем текст..."):
                # Вызов логики
                weights = get_semantic_weights(user_input)

                # Отображение результатов
                st.subheader("Результаты анализа")

                # Превращаем в DataFrame для красивой таблицы или графика
                df_weights = pd.DataFrame(list(weights.items()), columns=['Критерий', 'Вес'])

                col1, col2 = st.columns(2)

                with col1:
                    st.dataframe(df_weights.style.highlight_max(axis=0))

                with col2:
                    st.bar_chart(df_weights.set_index('Критерий'))
        else:
            st.warning("Пожалуйста, введите текст для анализа.")
