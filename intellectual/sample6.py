import pandas as pd
import spacy
import streamlit as st

import intellectual.shap_sample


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


def render_module():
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
            intellectual.shap_sample.render()

        # Reverse-engineering explanation
        st.markdown("---")
        st.write("**How the AI interpreted your prompt:**")
        for crit, val in final_weights.items():
            if val > 0.3:
                st.success(f"High focus on **{crit}** detected.")
