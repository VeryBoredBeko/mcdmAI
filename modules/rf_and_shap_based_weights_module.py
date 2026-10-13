import json
from pathlib import Path
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = (
    BASE_DIR / ".." / "intellectual" / "random_forest" / "topsis_config.json"
)


# Cache the data loading step
@st.cache_data
def load_topsis_config(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    weights = data.get("weights", {})
    directions = data.get("directions", {})

    return pd.DataFrame(
        {
            "Признак": list(weights.keys()),
            "Вес (Importance)": list(weights.values()),
            "Направление (Direction)": [
                directions.get(k) for k in weights.keys()
            ],
        }
    )


def render():
    df_config = load_topsis_config(CONFIG_PATH)

    st.subheader("Параметры критериев TOPSIS")
    st.dataframe(df_config, use_container_width=True)