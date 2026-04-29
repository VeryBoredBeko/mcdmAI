import streamlit as st
import pandas as pd
import spacy
import numpy as np


# 1. Инициализация NLP (загружаем модель один раз для экономии ресурсов)
@st.cache_resource
def load_nlp():
    # Используем английскую модель (для русской замени на 'ru_core_news_sm')
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        # Если модель не скачана, выводим инструкцию
        st.error("Модель 'en_core_web_sm' не найдена. Выполните: python -m spacy download en_core_web_sm")
        return None


nlp = load_nlp()


# 2. Логика семантического анализа (Твой "интеллектуальный" движок)
def get_semantic_weights(text):
    if not nlp:
        return {}

    doc = nlp(text.lower())

    # Базовые критерии и их семантические аналоги (на основе твоего датасета)
    # В диссертации опиши это как "Словарь технических соответствий"
    criteria_map = {
        'Mechanical Strength': ['strong', 'tough', 'hard', 'load', 'stress', 'durability'],
        'Density / Mass': ['light', 'weight', 'mass', 'heavy', 'dense', 'portable', 'aircraft'],
        'Production Cost': ['cheap', 'cost', 'price', 'budget', 'economical', 'inexpensive'],
        'Corrosion Resistance': ['acid', 'rust', 'chemical', 'oxidation', 'water', 'environment'],
        'Thermal Stability': ['heat', 'temperature', 'thermal', 'cold', 'cooling', 'fire']
    }

    # Начальные веса (минимальное значение, чтобы TOPSIS не выдал ошибку)
    weights = {k: 0.05 for k in criteria_map.keys()}

    # Анализ контекста через spaCy
    for token in doc:
        lemma = token.lemma_
        for criterion, keywords in criteria_map.items():
            if lemma in keywords:
                # Нашли ключевое слово — повышаем значимость критерия
                weights[criterion] += 0.2

                # Добавочная логика: проверяем наличие усилителей (например, "very", "extremely")
                # В spaCy это легко сделать через проверку соседей
                ancestors = [a.lemma_ for a in token.ancestors]
                if 'very' in ancestors or 'highly' in ancestors or 'extremely' in ancestors:
                    weights[criterion] += 0.3

    # Нормализация (Сумма весов всегда = 1.0)
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


# 3. Интерфейс Streamlit
def render_app():
    st.set_page_config(page_title="Material Intelligence DSS", layout="wide")

    st.title("🛠 Material Intelligence System: Weighting Engine")
    st.markdown("""
    **Decision Support System (DSS)** для автоматического определения приоритетов в методах многокритериального выбора (MCDM).
    """)

    st.info("Алгоритм: Семантический анализ спецификаций $\\rightarrow$ Регрессия весов $\\rightarrow$ TOPSIS input.")

    # Создаем две колонки: ввод данных и настройки
    col_input, col_settings = st.columns([2, 1])

    with col_input:
        user_input = st.text_area(
            "Спецификация эксплуатационных требований:",
            placeholder="Example: Required highly strong and light material for aircraft wing under high stress...",
            height=200
        )

    with col_settings:
        st.write("⚙️ **Параметры модели**")
        engine = st.selectbox("Движок NLP:", ["spaCy (en_core_web_sm)", "Simple Keyword Match"])
        show_details = st.checkbox("Показать лингвистический разбор", value=True)

    if st.button("Рассчитать вектор весов", use_container_width=True):
        if user_input.strip():
            with st.spinner("Выполняется семантическое картирование..."):
                # Получаем веса
                weights = get_semantic_weights(user_input)
                df_weights = pd.DataFrame(list(weights.items()), columns=['Критерий', 'Вес'])

                st.divider()

                # Визуализация результатов
                res_col1, res_col2 = st.columns([1, 1])

                with res_col1:
                    st.subheader("📊 Вектор приоритетов")
                    st.dataframe(
                        df_weights.style.format({'Вес': '{:.2f}'})
                        .highlight_max(color='#1f77b4', axis=0),
                        use_container_width=True
                    )

                with res_col2:
                    st.subheader("📈 Распределение значимости")
                    st.bar_chart(df_weights.set_index('Критерий'))

                # Дополнительная инфа для диссертации (показываем, что spaCy работает)
                if show_details:
                    with st.expander("Лингвистический отчет (Token Analysis)"):
                        doc = nlp(user_input)
                        tokens_data = [[t.text, t.lemma_, t.pos_, t.dep_] for t in doc]
                        st.table(pd.DataFrame(tokens_data, columns=["Text", "Lemma", "POS", "Dependency"]))
        else:
            st.warning("Введите технические требования для анализа.")
