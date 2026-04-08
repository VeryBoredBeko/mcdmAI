import streamlit as st
import pandas as pd
import numpy as np
import gensim.downloader as api
from natasha import Segmenter, MorphVocab, NewsEmbedding, NewsMorphTagger, Doc


# --- 1. ЗАГРУЗКА РЕСУРСОВ (Один раз за сессию) ---

@st.cache_resource
def load_nlp_models():
    # Загрузка Наташи
    segmenter = Segmenter()
    morph_vocab = MorphVocab()
    emb = NewsEmbedding()
    morph_tagger = NewsMorphTagger(emb)

    # Загрузка Word2Vec (та самая модель на 300-400 МБ в ОЗУ)
    # Используем облегченную версию или классическую ruscorpora
    model = api.load("word2vec-ruscorpora-300")

    return segmenter, morph_vocab, morph_tagger, model


segmenter, morph_vocab, morph_tagger, w2v_model = load_nlp_models()

# --- 2. ЛОГИКА СЕМАНТИЧЕСКОГО ПОИСКА ---

# Наши "якорные" критерии и их соответствие колонкам в БД
TARGET_CRITERIA = {
    'Price': 'цена_NOUN',
    'Strength': 'прочность_NOUN',
    'Density': 'плотность_NOUN',
    'Corrosion': 'коррозия_NOUN'
}


def get_semantic_weights(text):
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_morph(morph_tagger)

    scores = {key: 0.0 for key in TARGET_CRITERIA.keys()}

    # Список возможных тегов, которые любит модель ruscorpora
    tags = ['_NOUN', '_ADJ', '_VERB']

    for token in doc.tokens:
        token.lemmatize(morph_vocab)
        lemma = token.lemma

        # Пытаемся подобрать правильный тег для слова из текста
        word_in_model = None
        for tag in tags:
            if f"{lemma}{tag}" in w2v_model:
                word_in_model = f"{lemma}{tag}"
                break

        if word_in_model:
            for criterion, target_word in TARGET_CRITERIA.items():
                # Проверяем, есть ли наше целевое слово (напр. цена_NOUN) в модели
                if target_word in w2v_model:
                    similarity = w2v_model.similarity(word_in_model, target_word)

                    # Отладочный принт в консоль (увидишь при запуске streamlit)
                    print(f"Слово: {word_in_model}, Критерий: {target_word}, Сходство: {similarity:.4f}")

                    if similarity > 0.5:  # Понизил порог для теста
                        scores[criterion] = max(scores[criterion], similarity)
        else:
            print(f"Слово {lemma} не найдено в словаре модели с тегами {tags}")

    return scores

# --- 3. ИНТЕРФЕЙС STREAMLIT ---

st.title("💡 Интеллектуальный подбор материалов")

user_input = st.text_area("Опишите требования к детали:",
                          placeholder="Например: Нужен дешевый и легкий материал для корпуса...")

# Инициализируем веса в сессии, если их нет
if 'current_weights' not in st.session_state:
    st.session_state.current_weights = {k: 0.25 for k in TARGET_CRITERIA.keys()}

if st.button("Проанализировать ТЗ и настроить веса"):
    if user_input:
        with st.spinner('Анализирую семантику текста...'):
            suggested_scores = get_semantic_weights(user_input)

            # Если что-то нашли, обновляем веса
            if sum(suggested_scores.values()) > 0:
                # Нормализуем, чтобы сумма была 1
                total = sum(suggested_scores.values())
                new_weights = {k: v / total for k, v in suggested_scores.items()}
                st.session_state.current_weights = new_weights
                st.success("Веса настроены на основе анализа синонимов!")
            else:
                st.warning("Ключевые понятия не найдены. Попробуйте описать иначе.")

# --- 4. СЛАЙДЕРЫ (СВЯЗАННЫЕ С ИИ) ---

st.subheader("Настройка весов критериев")

col1, col2 = st.columns(2)
updated_weights = {}

with col1:
    # Явно приводим к float, чтобы избежать конфликта типов в слайдере
    price_val = float(st.session_state.current_weights.get('Price', 0.25))
    updated_weights['Price'] = st.slider("Цена", 0.0, 1.0, price_val)

    strength_val = float(st.session_state.current_weights.get('Strength', 0.25))
    updated_weights['Strength'] = st.slider("Прочность", 0.0, 1.0, strength_val)

with col2:
    density_val = float(st.session_state.current_weights.get('Density', 0.25))
    updated_weights['Density'] = st.slider("Плотность (Вес)", 0.0, 1.0, density_val)

    corrosion_val = float(st.session_state.current_weights.get('Corrosion', 0.25))
    updated_weights['Corrosion'] = st.slider("Коррозийная стойкость", 0.0, 1.0, corrosion_val)

# Сохраняем ручные правки обратно в сессию
st.session_state.current_weights = updated_weights

st.info("Теперь вы можете нажать кнопку расчета TOPSIS с этими весами.")