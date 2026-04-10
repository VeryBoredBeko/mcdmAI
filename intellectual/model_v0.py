import gensim.downloader as api
from natasha import Segmenter, MorphVocab, NewsEmbedding, NewsMorphTagger, Doc
import streamlit as st

import config.config

# Якорные критерии (вынесены в константы для удобства правки)
TARGET_CRITERIA = {
    'Price': 'цена_NOUN',
    'Strength': 'прочность_NOUN',
    'Density': 'плотность_NOUN',
    'Corrosion': 'коррозия_NOUN'
}


@st.cache_resource
def load_nlp_models():
    segmenter = Segmenter()
    morph_vocab = MorphVocab()
    emb = NewsEmbedding()
    morph_tagger = NewsMorphTagger(emb)

    # Загрузка Word2Vec
    model = api.load("word2vec-ruscorpora-300")

    return segmenter, morph_vocab, morph_tagger, model


def get_semantic_weights(text):
    """
    Вычисляет веса на основе колонок из справочника.
    """
    # Загружаем справочник и модели
    target_criteria = config.config.get_target_criteria()
    segmenter, morph_vocab, morph_tagger, w2v_model = load_nlp_models()

    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_morph(morph_tagger)

    # Итоговые веса для каждой колонки датасета
    final_scores = {column: 0.0 for column in target_criteria.keys()}
    tags = ['_NOUN', '_ADJ', '_VERB']

    for token in doc.tokens:
        token.lemmatize(morph_vocab)
        lemma = token.lemma

        # Поиск слова в модели
        word_in_model = None
        for tag in tags:
            if f"{lemma}{tag}" in w2v_model:
                word_in_model = f"{lemma}{tag}"
                break

        if word_in_model:
            for column, anchor in target_criteria.items():
                if anchor in w2v_model:
                    similarity = w2v_model.similarity(word_in_model, anchor)

                    if similarity > 0.45: # Порог чувствительности
                        final_scores[column] = max(final_scores[column], float(similarity))

    return final_scores