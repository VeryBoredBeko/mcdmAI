import streamlit as st

if "app_context" not in st.session_state:
    st.session_state.app_context = {}


def show_hard_constraints_inputs():
    st.set_page_config(layout="wide")

    st.title("Настройка жестких параметров")

    parameters = [
        {"label": "Биосовместимость",
         "options": ["Низкая", "Умеренная", "Условная", "Ограниченная", "Средняя", "Высокая"]},
        {"label": "Коррозионная стойкость", "options": ["Низкая", "Средняя", "Высокая"]},
        {"label": "Химическая стойкость к растворам, стерилизации",
         "options": ["Низкая", "Ограниченная", "Средняя", "Высокая"]},
        {"label": "Возможность стерилизации", "options": ["Условно", "Ограниченно", "Да"]},
        {"label": "Стабильность при длительных циклах нагрузки", "options": ["Средняя", "Хорошая", "Высокая"]},
        {"label": "Долговечность при эксплуатации", "options": ["Средняя", "Хорошая", "Высокая"]},
        {"label": "Износостойкость при реальных условиях", "options": ["Низкая", "Средняя", "Высокая"]}
    ]

    # 2. Создаем колонки
    col1, col2 = st.columns(2)

    # 3. Распределяем параметры по сетке 2x4
    results = {}  # Словарь для хранения выбранных значений

    for i, param in enumerate(parameters):
        # Выбираем колонку: левая для четных индексов, правая для нечетных
        target_col = col1 if i % 2 == 0 else col2

        with target_col:
            # Используем multiselect вместо selectbox
            res = st.multiselect(
                label=param["label"],
                options=param["options"],
                default=None,  # Здесь за выбор по умолчанию отвечает параметр default
                placeholder="Выберите значения...",
                key=f"select_{i}"
            )

            # Теперь res — это список, например: ["Значение 1", "Значение 3"]
            results[param["label"]] = {"values": res}

    return results


def range_input_block(label, key_prefix):
    """Функция для создания блока: Заголовок + 2 инпута (min/max)"""
    st.markdown(f"**{label}**")
    col_min, col_max = st.columns(2)
    with col_min:
        st.number_input("min", value=None, key=f"{key_prefix}_min", label_visibility="collapsed")
        st.caption("min")
    with col_max:
        st.number_input("max", value=None, key=f"{key_prefix}_max", label_visibility="collapsed")
        st.caption("max")


def show_hard_numeric_constraints():
    st.set_page_config(layout="wide")

    params = [
        "Прочность, МПа", "Юнга, ГМодуль Па", "Предел усталости, МПа",
        "Пластичность, %", "Коэффициент Пуассона", "Ударная вязкость, Дж/см?",
        "Нагрузка на разрыв, МПа", "Сопротивление изгибу, МПа", "Сопротивление кручению, МПа"
    ]

    results = {}

    with st.expander("Настройка диапазонов механических свойств", expanded=True):
        # Создаем основную сетку из 2 колонок
        main_col1, main_col2 = st.columns(2)

        for i, name in enumerate(params):
            # Выбираем, в какую основную колонку положить блок
            target_col = main_col1 if i % 2 == 0 else main_col2

            prefix = f"param_{i}"

            with target_col:
                # Создаем контейнер для визуального отделения блоков друг от друга
                with st.container():
                    range_input_block(name, key_prefix=prefix)
                    st.write(" ")  # Небольшой отступ между строками

                    # Собираем данные напрямую из session_state,
                    # куда их только что положил range_input_block
                    results[name] = {
                        "min": st.session_state.get(f"{prefix}_min"),
                        "max": st.session_state.get(f"{prefix}_max")
                    }
    return results


def show_physics_chemical_constraints():
    st.set_page_config(layout="wide")

    params = [
        "Плотность г/см?", "Термостойкость,°C", "Теплопроводность, Вт/(м·К)"
    ]

    results = {}

    with st.expander("Настройка диапазонов физико-химические свойства", expanded=True):
        # Создаем основную сетку из 2 колонок
        main_col1, main_col2 = st.columns(2)

        for i, name in enumerate(params):
            # Выбираем, в какую основную колонку положить блок
            target_col = main_col1 if i % 2 == 0 else main_col2
            prefix = f"physicochemical_{i}"  # Создаем префикс

            with target_col:
                # Создаем контейнер для визуального отделения блоков друг от друга
                with st.container():
                    range_input_block(name, key_prefix=prefix)
                    st.write(" ")  # Небольшой отступ между строками

                    # Собираем данные напрямую из session_state,
                    # куда их только что положил range_input_block
                    results[name] = {
                        "min": st.session_state.get(f"{prefix}_min"),
                        "max": st.session_state.get(f"{prefix}_max")
                    }
    return results


def show_economic_constraints():
    # st.set_page_config должна быть только ОДНА в самом начале main.py,
    # внутри функции она вызовет ошибку при повторном переключении.

    params = ["Стоимость, тг/кг"]
    results = {}  # Локальный словарь для сбора данных этой функции

    with st.expander("Настройка диапазонов экономических свойств", expanded=True):
        main_col1, main_col2 = st.columns(2)

        for i, name in enumerate(params):
            target_col = main_col1 if i % 2 == 0 else main_col2
            prefix = f"economical_{i}"  # Создаем префикс

            with target_col:
                range_input_block(name, key_prefix=prefix)

                # Собираем данные напрямую из session_state,
                # куда их только что положил range_input_block
                results[name] = {
                    "min": st.session_state.get(f"{prefix}_min"),
                    "max": st.session_state.get(f"{prefix}_max")
                }

    return results  # Возвращаем собранные данные
