import pandas as pd
import spacy
import streamlit as st

import intellectual.shap_sample

import numpy as np

from utility.math import run_topsis


@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_lg")


nlp = load_nlp()

# Define Semantic Anchors with technical context
# Keys are your exact column names; Values are English semantic descriptors
# Updated anchors reflecting the dropped correlated columns
anchors = {
    "Прочность, МПа": nlp("ultimate strength mechanical resistance failure load limit"),
    "Юнга, ГМодуль Па": nlp("stiffness elastic modulus youngs rigid deformation resistance"),
    "Предел усталости, МПа": nlp("fatigue limit endurance cyclic loading failure durability"),
    "Пластичность, %": nlp("ductility elongation plastic deformation flexibility soft"),
    "Коэффициент Пуассона": nlp("poisson ratio lateral strain transverse deformation elasticity"),
    "Ударная вязкость, Дж/см?": nlp("impact toughness energy absorption fracture resistance shock"),
    "Плотность г/см?": nlp("density mass weight volume gravity lightweight heavy"),
    "Термостойкость,°C": nlp("heat resistance thermal stability temperature limit melting"),
    "Теплопроводность, Вт/(м·К)": nlp("thermal conductivity heat transfer cooling insulation energy")
}


# def extract_intelligent_weights(text):
#     doc = nlp(text.lower())
#     # Base importance for each criterion
#     scores = {k: 0.1 for k in anchors.keys()}  # Starting with a small baseline
#
#     # Define intensifiers
#     intensifiers = {
#         "extremely": 2.0, "highly": 1.5, "very": 1.3,
#         "slightly": 0.7, "less": 0.5, "not": 0.0
#     }
#
#     if not text.strip():
#         return {k: 1.0 / len(anchors) for k in anchors.keys()}
#
#     for criterion, anchor in anchors.items():
#         # Find the most relevant token for this criterion
#         max_sim = 0
#         target_token = None
#
#         for token in doc:
#             sim = token.similarity(anchor)
#             if sim > max_sim:
#                 max_sim = sim
#                 target_token = token
#
#         if max_sim > 0.5:  # Threshold for relevance
#             weight = max_sim
#             # Look at modifiers (adverbs) around the target word
#             # e.g., "EXTREMELY strong"
#             for child in target_token.children:
#                 if child.text in intensifiers:
#                     weight *= intensifiers[child.text]
#
#             # Check for negation in the sentence branch
#             if any(t.dep_ == "neg" or t.text == "not" for t in target_token.head.subtree):
#                 weight = 0.01  # Lower the weight significantly if negated
#
#             scores[criterion] = weight
#
#     # Normalize to sum = 1.0 (Standard for TOPSIS)
#     total = sum(scores.values())
#     return {k: v / total for k, v in scores.items()}


# def extract_intelligent_weights(text):
#     doc = nlp(text.lower())
#
#     # Base importance to ensure no weight is absolute zero unless negated
#     scores = {k: 0.00 for k in anchors.keys()}
#
#     intensifiers = {
#         "extremely": 2.0, "highly": 1.5, "very": 1.3,
#         "slightly": 0.7, "less": 0.5, "not": 0.0
#     }
#
#     if not text.strip():
#         return {k: 1.0 / len(anchors) for k in anchors.keys()}
#
#     # PRE-COMPUTE Anchor Vectors: Calling .vector once is much faster than
#     # repeated .similarity calls which re-processes the doc each time.
#     anchor_vectors = {k: anchor.vector for k, anchor in anchors.items()}
#
#     for token in doc:
#         # Ignore stop words and punctuation to save time
#         if token.is_stop or token.is_punct or not token.has_vector:
#             continue
#
#         for criterion, a_vec in anchor_vectors.items():
#             # Manual cosine similarity is faster for batch processing
#             # sim = np.dot(token.vector, a_vec) / (np.linalg.norm(token.vector) * np.linalg.norm(a_vec))
#             sim = token.similarity(anchors[criterion])
#
#             if sim > 0.73:  # Adjusted threshold for 'md' model
#                 weight = sim
#
#                 # Check neighbors for intensifiers
#                 for child in token.children:
#                     if child.text in intensifiers:
#                         weight *= intensifiers[child.text]
#
#                 # Contextual Negation check
#                 if any(t.dep_ == "neg" for t in token.ancestors):
#                     weight = 0.01
#
#                 # Take the maximum influence found in the text for this criterion
#                 scores[criterion] = max(scores[criterion], weight)
#
#     # Normalization for TOPSIS
#     total = sum(scores.values())
#     return {k: v / total for k, v in scores.items()}


def extract_intelligent_weights(text):
    # Локально определяем обновленную структуру анкоров (списки вместо длинных строк)
    # Это гарантирует, что сигнатура функции и её вызов снаружи останутся прежними.
    anchors_upgraded = {
        "Прочность, МПа": [nlp("strength"), nlp("resistance"), nlp("load limit"), nlp("mechanical resistance")],
        "Юнга, ГМодуль Па": [nlp("stiffness"), nlp("elastic modulus"), nlp("youngs"), nlp("rigid"),
                             nlp("deformation resistance")],
        "Предел усталости, МПа": [nlp("fatigue limit"), nlp("endurance"), nlp("cyclic loading"),
                                  nlp("failure durability")],
        "Пластичность, %": [nlp("ductility"), nlp("elongation"), nlp("plastic deformation"), nlp("flexibility"),
                            nlp("soft")],
        "Коэффициент Пуассона": [nlp("poisson ratio"), nlp("lateral strain"), nlp("transverse deformation"),
                                 nlp("elasticity")],
        "Ударная вязкость, Дж/см?": [nlp("impact toughness"), nlp("energy absorption"), nlp("fracture resistance"),
                                     nlp("shock")],
        "Плотность г/см?": [nlp("density"), nlp("mass"), nlp("weight"), nlp("volume"), nlp("gravity"),
                            nlp("lightweight"), nlp("heavy")],
        "Термостойкость,°C": [nlp("heat resistance"), nlp("thermal stability"), nlp("temperature limit"),
                              nlp("melting")],
        "Теплопроводность, Вт/(м·К)": [nlp("thermal conductivity"), nlp("heat transfer"), nlp("cooling"),
                                       nlp("insulation"), nlp("energy")]
    }

    doc = nlp(text.lower())

    # Базовая инициализация весов
    scores = {k: 0.00 for k in anchors_upgraded.keys()}

    intensifiers = {
        "extremely": 2.0, "highly": 1.5, "very": 1.3,
        "slightly": 0.7, "less": 0.5, "not": 0.0
    }

    if not text.strip():
        return {k: 1.0 / len(anchors_upgraded) for k in anchors_upgraded.keys()}

    # Очищаем текст от стоп-слов и пунктуации для ускорения прохода
    valid_tokens = [t for t in doc if not t.is_stop and not t.is_punct and t.has_vector]

    # Главный цикл: считаем веса для каждого критерия
    for criterion, anchor_list in anchors_upgraded.items():
        max_criterion_weight = 0.00

        for token in valid_tokens:
            # Вычисляем MaxSim (максимальное сходство токена со списком ключевых слов критерия)
            max_sim = 0.0
            for anchor in anchor_list:
                sim = token.similarity(anchor)
                if sim > max_sim:
                    max_sim = sim

            # Проверка порога для модели 'md' (0.70 — оптимально для точечных токенов)
            if max_sim > 0.8:
                weight = max_sim ** 3

                # Контекст: проверяем модификаторы-усилители
                for child in token.children:
                    if child.text in intensifiers:
                        weight *= intensifiers[child.text]

                # Контекст: проверка на отрицание (предки в дереве зависимостей)
                if any(t.dep_ == "neg" for t in token.ancestors):
                    weight = 0.01

                # # Находим самый сильный триггер в тексте для текущего критерия
                # if weight > max_criterion_weight:
                #     max_criterion_weight += weight

                # Просто плюсуем КАЖДЫЙ найденный триггер в общую сумму критерия
                max_criterion_weight += weight

        scores[criterion] = max_criterion_weight

    # Нормализация выходных данных для TOPSIS
    total = sum(scores.values())
    if total == 0:
        return {k: 1.0 / len(anchors_upgraded) for k in anchors_upgraded.keys()}

    return {k: v / total for k, v in scores.items()}


def translate_criteria(weights_dict):
    """
    Костыльный маппинг: ключи в точности как в твоем датасете -> English.
    """
    mapping = {
        "Прочность, МПа": "Tensile Strength, MPa",
        "Юнга, ГМодуль Па": "Young's Modulus, GPa",  # Оставил твое написание Юнга, ГМодуль Па
        "Предел усталости, МПа": "Fatigue Limit, MPa",
        "Пластичность, %": "Ductility, %",
        "Коэффициент Пуассона": "Poisson's Ratio",
        "Ударная вязкость, Дж/см?": "Impact Toughness, J/cm²",  # С вопросительным знаком, как в запросе
        "Плотность г/см?": "Density, g/cm³",  # С вопросительным знаком
        "Термостойкость,°C": "Thermal Resistance, °C",
        "Теплопроводность, Вт/(м·К)": "Thermal Conductivity, W/(m·K)"
    }

    # Создаем новый словарь с английскими ключами
    # .get(k, k) подстрахует: если ключ не найден, оставит русский оригинал
    return {mapping.get(k, k): v for k, v in weights_dict.items()}


def compute_hybrid_weights(shap_dict, nlp_dict):
    # 1. Получаем общий список критериев
    all_criteria = list(shap_dict.keys())

    # 2. Выполняем мультипликативный синтез
    # Мы умножаем историческую базу на веса из запроса
    hybrid_weights = {
        c: shap_dict.get(c, 0.0) * nlp_dict.get(c, 0.0)
        for c in all_criteria
    }

    # 3. Нормализация (сумма должна быть 1)
    total_val = sum(hybrid_weights.values())

    if total_val > 0:
        final_weights = {k: v / total_val for k, v in hybrid_weights.items()}
    else:
        # Если пересечений нет (произведение 0),
        # возвращаем SHAP как наиболее стабильный источник
        final_weights = shap_dict

    return final_weights


def merge_nlp_and_shap_weights(nlp_dict: dict, shap_dict: dict, method: str = "linear", alpha: float = 0.6) -> dict:
    """
    Объединяет словари весов NLP и SHAP одинаковой структуры.

    :param nlp_dict: Словарь {Критерий: Вес} из NLP-анализа ТЗ
    :param shap_dict: Словарь {Критерий: Вес} из SHAP-анализа моделей
    :param method: "linear" (фиксированный альфа) или "entropy" (динамический альфа)
    :param alpha: Вес для NLP (0.0 - 1.0) в линейном режиме
    :return: Словарь нормализованных объединенных весов для TOPSIS
    """
    # Собираем все уникальные ключи (критерии)
    all_criteria = list(set(nlp_dict.keys()).union(set(shap_dict.keys())))
    n_criteria = len(all_criteria)

    # Формируем синхронизированные массивы весов
    w_nlp = np.array([nlp_dict.get(k, 0.0) for k in all_criteria])
    w_shap = np.array([shap_dict.get(k, 0.0) for k in all_criteria])

    # Базовая нормализация входящих данных (на всякий случай)
    if w_nlp.sum() > 0: w_nlp /= w_nlp.sum()
    if w_shap.sum() > 0: w_shap /= w_shap.sum()

    # Переключение стратегий
    if method == "entropy":
        # Добавляем эпсилон, чтобы избежать log2(0)
        eps = 1e-9
        p = w_nlp + eps
        p /= p.sum()

        # Считаем нормализованную энтропию Шеннона
        entropy = -np.sum(p * np.log2(p))
        max_entropy = np.log2(n_criteria)
        h_norm = entropy / max_entropy if max_entropy > 0 else 1.0

        # Динамический альфа: низкая энтропия (четкое ТЗ) -> высокое доверие к NLP
        calculated_alpha = 1.0 - h_norm
        # Ограничиваем коридор (оставляем SHAP минимум 15% влияния для стабильности)
        alpha = np.clip(calculated_alpha, 0.0, 0.85)

    # Линейная комбинация весов
    w_combined = alpha * w_nlp + (1.0 - alpha) * w_shap

    # Финальная нормализация вектора для TOPSIS (сумма жестко = 1.0)
    total = w_combined.sum()
    if total > 0:
        w_combined /= total
    else:
        w_combined = np.ones(n_criteria) / n_criteria

    # Возвращаем готовый словарь
    return {all_criteria[i]: float(w_combined[i]) for i in range(n_criteria)}


def render_module(df):
    # 1. System capability notification
    st.info(
        "Technical Note: The semantic processing engine currently supports English-language engineering "
        "specifications exclusively.")

    # 2. Main Application Header
    st.title("Structural Material Requirement Processor")

    # 3. Requirement Input Field
    text_input = st.text_area(
        "Engineering Design Requirements & Structural Constraints:",
        placeholder="Specify mechanical, thermal, and physical priorities (e.g., 'Targeting high fatigue endurance "
                    "and impact toughness; thermal conductivity is a minor constraint.')",
        help="Enter natural language descriptions of the desired material performance characteristics."
    )

    if text_input:

        # 1. Получаем веса (на русском из модели/NLP)
        raw_weights = extract_intelligent_weights(text_input)

        # 2. Тот самый "костыль" для перевода
        final_weights = translate_criteria(raw_weights)

        col1, col2 = st.columns(2)

        with col1:
            st.write("### Calculated Weights")
            st.dataframe(pd.DataFrame(final_weights.items(), columns=['Criteria', 'Weight']))

        with col2:
            shap_weights = intellectual.shap_sample.render()

        # Reverse-engineering explanation
        # st.markdown("---")
        # st.write("**How the AI interpreted your prompt:**")
        # for crit, val in final_weights.items():
        #     if val > 0.3:
        #         st.success(f"High focus on **{crit}** detected.")

        # --- Вызов метода объединения ---
        # Убедитесь, что переменные nlp_weights (ваши final_weights из NLP),
        # shap_weights, method_key и alpha_val определены выше по коду.
        integrated_weights = merge_nlp_and_shap_weights(
            nlp_dict=final_weights,
            shap_dict=shap_weights,
            method="entropy"
        )

        # # Reverse-engineering explanation
        st.markdown("---")
        st.write("### How the AI Interpreted and Combined Your Requirements")

        # Сортируем веса по убыванию, чтобы пользователь сразу видел доминирующие критерии
        sorted_combined = sorted(integrated_weights.items(), key=lambda x: x[1], reverse=True)

        for crit, val in sorted_combined:
            # 1. Выделяем абсолютных лидеров финального взвешивания (критерии с весом > 18%)
            if val >= 0.18:
                st.success(f"**High System Priority:** **{crit}** is a dominant factor (Weight: {val:.1%}).")

            # 2. Выделяем важные параметры второго эшелона (от 10% до 18%)
            elif 0.10 <= val < 0.18:
                st.info(f"**Balanced Factor:** **{crit}** has a stable, moderate influence (Weight: {val:.1%}).")

            # 3. Подсвечиваем критерии, которые система полностью отсекла (0%)
            elif val == 0.0:
                st.markdown(f"*~~{crit}~~ has been completely excluded from ranking.*")

        # --- Дополнительный инсайт для диссертации (пояснение работы интегратора) ---
        st.caption(
            "The system balances your raw text requirements with historical machine learning models (SHAP) to ensure "
            "realistic material selection.")

        # Исходный список колонок на русском
        in_scope_columns = [
            "Прочность, МПа", "Юнга, ГМодуль Па", "Предел усталости, МПа",
            "Пластичность, %", "Коэффициент Пуассона", "Ударная вязкость, Дж/см?",
            "Плотность г/см?", "Термостойкость,°C", "Теплопроводность, Вт/(м·К)"
        ]

        # Название вашей текстовой колонки с марками материалов
        label_column = "Марки"

        # 1. Отбираем доступные физические параметры + гарантированно сохраняем колонку с Марками
        available_ru_cols = [col for col in in_scope_columns if col in df.columns]
        all_needed_cols = [label_column] + available_ru_cols if label_column in df.columns else available_ru_cols

        # Срезаем датафрейм, сохраняя и текстовые, и числовые данные
        df_filtered = df[all_needed_cols].copy()

        # 2. Для нормализации и TOPSIS берем ТОЛЬКО числовые колонки (без Марки)
        df_numeric = df_filtered[available_ru_cols].copy()
        df_norm = df_numeric / np.sqrt(np.square(df_numeric).sum(axis=0))

        # Твой эталонный маппинг
        mapping = {
            "Прочность, МПа": "Tensile Strength, MPa",
            "Юнга, ГМодуль Па": "Young's Modulus, GPa",
            "Предел усталости, МПа": "Fatigue Limit, MPa",
            "Пластичность, %": "Ductility, %",
            "Коэффициент Пуассона": "Poisson's Ratio",
            "Ударная вязкость, Дж/см?": "Impact Toughness, J/cm²",
            "Плотность г/см?": "Density, g/cm³",
            "Термостойкость,°C": "Thermal Resistance, °C",
            "Теплопроводность, Вт/(м·К)": "Thermal Conductivity, W/(m·K)"
        }

        # Переводим колонки нормализованного датафрейма на английский язык
        df_norm_eng = df_norm.rename(columns=mapping)

        # Превращаем sorted_combined в словарь весов и фильтруем строго по активным числовым колонкам
        raw_weights_dict = dict(sorted_combined)
        active_eng_cols = df_norm_eng.columns.tolist()
        weights = {col: raw_weights_dict.get(col, 0.0) for col in active_eng_cols}

        # Нормализуем веса, если их сумма отклонилась от 1.0
        weights_sum = sum(weights.values())
        if weights_sum > 0 and not np.isclose(weights_sum, 1.0, atol=1e-5):
            weights = {k: v / weights_sum for k, v in weights.items()}

        # Направления оптимизации
        default_directions = {
            "Tensile Strength, MPa": "max", "Young's Modulus, GPa": "max",
            "Fatigue Limit, MPa": "max", "Ductility, %": "max",
            "Poisson's Ratio": "max", "Impact Toughness, J/cm²": "max",
            "Density, g/cm³": "min", "Thermal Resistance, °C": "max",
            "Thermal Conductivity, W/(m·K)": "max"
        }
        directions = {col: default_directions.get(col, "max") for col in active_eng_cols}

        # 5. УСПЕХ: Запуск TOPSIS (тут по-прежнему только чистые числа на английском)
        with st.spinner('Выполняется многокритериальный анализ...'):
            scores = run_topsis(df_norm_eng, weights, directions)

        st.success("Анализ завершен успешно!")

        # Создаем результирующую таблицу на основе df_filtered (где колонка Марка ЖИВА)
        result_df = df_filtered.copy()
        result_df['TOPSIS_Score'] = scores
        result_df = result_df.sort_values(by='TOPSIS_Score', ascending=False)

        st.bar_chart(result_df.set_index(label_column)['TOPSIS_Score'].head(15))