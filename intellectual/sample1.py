import streamlit as st
import pandas as pd
import numpy as np
import shap
import spacy
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

# Page Config
st.set_page_config(page_title="AI Material Weight Selector", layout="wide")


@st.cache_resource
def load_nlp():
    try:
        return spacy.load("en_core_web_md")
    except:
        return None


nlp = load_nlp()


# ==========================================
# 1. DATA LOADING & MODEL TRAINING
# ==========================================
@st.cache_data
def load_and_train():
    # Using your path
    df = pd.read_csv("./static/multiobjectiveregressiondataset.csv",
                     encoding="windows-1251", sep=';', decimal=',')

    # Drop IDs and Target for Features
    X_raw = df.drop(columns=['Марки', 'Специфика'])
    y_raw = df['Специфика']

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)

    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X_raw)
    X_final = pd.DataFrame(X_imputed, columns=X_raw.columns)

    # Random Forest Classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_final, y_encoded)

    return df, X_final, y_encoded, le, clf


df, X_final, y_encoded, le, clf = load_and_train()


# ==========================================
# 2. CORE LOGIC (SHAP + NLP)
# ==========================================

def get_shap_weights(target_spec):
    class_idx = list(le.classes_).index(target_spec)
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_final)

    # Handle SHAP output format variations
    if isinstance(shap_values, list):
        current_shap = shap_values[class_idx]
    elif len(shap_values.shape) == 3:
        current_shap = shap_values[:, :, class_idx]
    else:
        current_shap = shap_values

    # raw_weights = np.abs(current_shap).mean(axis=0)

    raw_weights = current_shap.mean(axis=0)
    return dict(zip(X_final.columns, raw_weights))


def adjust_with_nlp(base_weights, query):
    if not nlp or not query:
        return base_weights, []

    doc = nlp(query.lower())
    adjusted = base_weights.copy()

    # Mapping English keywords to your CSV columns
    keywords_map = {
        'Прочность, МПа': ['strength', 'strong', 'durable', 'tough', 'load', 'pressure'],
        'Плотность г/см?': ['light', 'weight', 'density', 'mass', 'lightweight', 'heavy'],
        'Теплопроводность, Вт/(м·К)': ['heat', 'thermal', 'temperature', 'hot', 'conductive'],
        'Пластичность, %': ['flexible', 'plasticity', 'ductile', 'bending', 'soft'],
        'Юнга, ГМодуль Па': ['stiffness', 'elasticity', 'rigid', 'young']
    }

    found_highlights = []
    for token in doc:
        for column, synonyms in keywords_map.items():
            if token.lemma_ in synonyms:
                adjusted[column] *= 2.5  # Weight boost
                if column not in found_highlights:
                    found_highlights.append(column)

    # Normalize back to sum = 1.0
    total = sum(adjusted.values())
    final_weights = {k: v / total for k, v in adjusted.items()}
    return final_weights, found_highlights


# ==========================================
# 3. STREAMLIT UI
# ==========================================

st.title("🧪 AI Multi-Criteria Weighting (SHAP + NLP)")
st.markdown("""
This app calculates **TOPSIS weights** by combining 
industrial standards (via SHAP analysis) and specific user requirements (via NLP).
""")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Industrial Context")
    selected_spec = st.selectbox("Select Application Area (Специфика):", le.classes_)

    st.header("2. Refine Requirements")
    user_query = st.text_area(
        "Describe your needs (e.g.: 'I need a lightweight material with high thermal conductivity')",
        placeholder="Type here...")

    if st.button("Generate Weights"):
        # 1. Get industrial baseline from SHAP
        base_w = get_shap_weights(selected_spec)

        st.json(base_w)

        # 2. Adjust based on English text input
        final_w, highlights = adjust_with_nlp(base_w, user_query)

        st.success("Weights calculated successfully!")
        if highlights:
            st.info(f"Detected emphasis on: {', '.join(highlights)}")

        # Display Results Table
        res_df = pd.DataFrame({
            'Criterion': final_w.keys(),
            'Weight (w_j)': final_w.values()
        }).sort_values(by='Weight (w_j)', ascending=False)

        st.table(res_df.style.format({'Weight (w_j)': '{:.4f}'}))

        st.session_state['results'] = res_df
        st.session_state['highlights'] = highlights

with col2:
    st.header("Weight Distribution")
    if 'results' in st.session_state:
        res_df = st.session_state['results']

        fig, ax = plt.subplots()
        # Highlight modified columns in a different color
        colors = ['#ff9900' if c in st.session_state['highlights'] else '#66b3ff' for c in res_df['Criterion']]
        ax.barh(res_df['Criterion'], res_df['Weight (w_j)'], color=colors)
        ax.set_xlabel('Significance (Weight)')
        ax.invert_yaxis()
        st.pyplot(fig)

        st.write("### TOPSIS Ready Vector:")
        st.code(list(res_df['Weight (w_j)'].values.round(4)))
    else:
        st.info("Configure settings and click 'Generate Weights' to view results.")
