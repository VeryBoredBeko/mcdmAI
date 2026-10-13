import streamlit as st
import json

from utility.dataset_loader import load_dataset


@st.cache_data
def load_menu_config(filepath="menu_config.json"):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def render_module():
    df = None
    config = load_menu_config()

    # Текущий уровень вложенности словаря
    current_level = config

    # Храним выбранные ключи, чтобы определить, когда мы дошли до финала
    selected_path = []

    # Название (лейбл) для каждого следующего селектбокса
    labels = ["Тип конструкции", "Спецификация компонента", "Тип детали"]
    level_idx = 0

    while isinstance(current_level, dict) and len(current_level) > 0:
        # Динамически берем лейбл или создаем дефолтный, если вложенность глубже 3 уровней
        label = labels[level_idx] if level_idx < len(labels) else f"Уровень {level_idx + 1}"

        option = st.selectbox(
            label,
            options=list(current_level.keys()),
            index=None,
            placeholder="Выберите значение...",
            key=f"menu_level_{level_idx}"  # Уникальный ключ для Streamlit
        )

        if option is None:
            # Пользователь еще не выбрал текущий уровень, останавливаем отрисовку ниже
            break

        selected_path.append(option)
        current_level = current_level[option]
        level_idx += 1

    # Если мы вышли из цикла И current_level пустой (узел-лист) И путь не пустой
    # Значит пользователь дошел до самого конца ветки
    if (not current_level or len(current_level) == 0) and selected_path:
        # Загружаем датасет по имени последнего выбранного элемента
        final_selection = selected_path[-1]
        df = load_dataset(final_selection)

    return df