from typing import Tuple, Any

import streamlit as st
import pandas as pd
from numpy import ndarray, dtype
from pandas import DataFrame, Series

import config.config

if "filtered_df" not in st.session_state:
    st.session_state.filtered_df = {}


# 1. Метод фильтрации (Скрининг)
def apply_material_screening(df: pd.DataFrame, context: dict) -> DataFrame | None | Any:
    """
    Принимает датафрейм и словарь контекста.
    Возвращает отфильтрованный результат на основе диапазонов min/max.
    """
    if not context or df is None:
        return df

    filtered_df = df.copy()

    # Проходим по категориям в контексте (economic, physics, и т.д.)
    for category, parameters in context.items():
        for param_name, bounds in parameters.items():

            if category in config.config.get_discrete_parameters_names():
                constraint_level_option = parameters.get("value")
                print(category, constraint_level_option)

                if constraint_level_option is not None:
                    filtered_df = filtered_df[filtered_df[category] == constraint_level_option]

            # Проверяем наличие колонки в DataFrame
            if category in filtered_df.columns:

                v_min = parameters.get("min")
                v_max = parameters.get("max")

                # Применяем фильтр по нижней границе (если не None и не 0)
                if v_min is not None and v_min != 0:
                    filtered_df = filtered_df[filtered_df[category] >= v_min]

                # Применяем фильтр по верхней границе
                if v_max is not None and v_max != 0:
                    filtered_df = filtered_df[filtered_df[category] <= v_max]
            else:
                # Вывод в лог, если колонка в БД называется иначе
                st.sidebar.info(f"Параметр '{param_name}' пропущен (нет в БД).")

    return filtered_df


# --- ОСНОВНОЙ ИНТЕРФЕЙС СТРАНИЦЫ ---

st.set_page_config(page_title="Результаты анализа", layout="wide")

st.title("Результаты скрининга материалов")

# 2. Извлекаем данные из Session State
# 'main_df' и 'app_context' должны быть положены туда на первой странице
df = st.session_state.get("main_df")
context = st.session_state.get("app_context")

if df is not None and context is not None:

    # Отображаем краткую сводку введенных требований (опционально)
    with st.expander("Показать примененные фильтры (JSON)"):
        st.json(context)

    # 3. Запуск фильтрации
    result_df = apply_material_screening(df, context)

    # 4. Визуализация статистики
    st.divider()
    m_col1, m_col2, m_col3 = st.columns(3)

    total_count = len(df)
    filtered_count = len(result_df)
    success_rate = (filtered_count / total_count) * 100 if total_count > 0 else 0

    m_col1.metric("Всего в базе", total_count)
    m_col2.metric("Прошли отбор", filtered_count)
    m_col3.metric("Эффективность", f"{success_rate:.1f}%")

    # 5. Вывод таблицы
    if not result_df.empty:
        st.subheader("Список подходящих материалов")
        st.dataframe(
            result_df,
            use_container_width=True,
            column_config={"Название": st.column_config.TextColumn("Наименование материала")}
        )
        if st.button("Нормализовать матрицу решений"):

            st.session_state.filtered_df.update(result_df)

            st.switch_page("pages/algorithm_engine_page.py")
    else:
        st.warning(
            "По вашим критериям не найдено ни одного совпадения. Попробуйте расширить диапазоны на главной странице.")
        if st.button("← Вернуться к вводу"):
            st.switch_page("main.py")  # Замените на имя вашего главного файла

else:
    # Обработка случая, если пользователь зашел на страницу напрямую
    st.error("Данные не найдены в текущей сессии.")
    st.info("Пожалуйста, вернитесь на главную страницу и загрузите данные.")
    if st.button("На главную"):
        st.switch_page("main.py")  # Замените на имя вашего главного файла
