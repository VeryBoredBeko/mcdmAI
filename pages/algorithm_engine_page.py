import streamlit as st
import pandas as pd
import numpy as np

import intellectual.sample6
import modules.nlp_criteria_weights_assigner
from modules import manual_criteria_weights_assigner, nlp_criteria_weights_assigner, spaCy_based_nlp_weights_assigner
from intellectual import sample6
import utility.math

# --- Основной интерфейс Streamlit ---
df = pd.DataFrame(st.session_state.get("filtered_df"))

st.header("Конфигурация модели принятия решений")
st.subheader("Определение весовых коэффициентов критериев")

st.markdown("""
    Назначьте относительную значимость для каждого параметра. 
    Данные веса будут использованы для построения нормализованной матрицы решений 
    и ранжирования альтернатив в соответствии с заданными приоритетами оптимизации.
""")

st.divider()

if not df.empty:
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

    option_map = {
        0: "Ручная конфигурация",
        1: "Синтез на основе спецификации",
        2: "Эмпирическая калибровка",
    }

    selection = st.segmented_control(
        "Выберите стратегию определения приоритетов:",
        options=option_map.keys(),
        format_func=lambda option: option_map[option],
        selection_mode="single",
    )

    if selection is not None:
        if option_map[selection] == "Ручная конфигурация":
            modules.manual_criteria_weights_assigner.render_manual_assigner(numeric_cols, df)
        elif option_map[selection] == "Синтез на основе спецификации":
            intellectual.sample6.render_module()
        elif option_map[selection] == "Regression":
            pass

else:
    st.error("Датасет не найден. Вернитесь на шаг загрузки.")