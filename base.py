import streamlit as st
import pandas as pd

import utility.dataset_loader
from modules.hard_constraints_input_module import *


class BasePage:
    def __init__(self):
        self.df = None

    def render_base_page(self):
        option = st.selectbox(
            "Тип конструкции",
            ("Несущая (опорная) конструкция", "Манипулятор", "Приводная система"),
            index=None,
            placeholder="Выберите тип конструкции",
        )

        if option is not None:
            if option == "Несущая (опорная) конструкция":
                detail_option = st.selectbox(
                    "тип конструкции-детали",
                    ("Корпус", "Основание (станина, платформа)"),
                    index=None,
                    placeholder="Выберите деталь несущей (опорной) конструкции",
                )

                if detail_option is not None and detail_option == "Основание (станина, платформа)":
                    more_detail_option = st.selectbox(
                        "тип детали",
                        ("Опорные подпятники", "Чашки под регулировочные винты", "Регулировочные подкладки",
                         "Накладки на опорные лапы"),
                        index=None,
                        placeholder="Выберите деталь для основания (станины, платформы)",
                    )

                    if more_detail_option is not None:
                        self.df = utility.dataset_loader.load_dataset(more_detail_option)
                elif detail_option is not None:
                    self.df = utility.dataset_loader.load_dataset(detail_option)

        if self.df is not None:

            st.dataframe(self.df)

            st.title("Ввод параметров системы")

            # Вызываем функции и сохраняем их выхлоп в локальные переменные
            data_non_negotiable = show_hard_constraints_inputs()
            data_mechanical = show_hard_numeric_constraints()
            data_physicochemical = show_physics_chemical_constraints()
            data_economical = show_economic_constraints()

            # Кнопка перехода
            if st.button("Пройти этап скрининга"):

                # Объединяем всё в общий контекст Session State
                st.session_state.app_context.update(data_non_negotiable)
                st.session_state.app_context.update(data_economical)
                st.session_state.app_context.update(data_physicochemical)
                st.session_state.app_context.update(data_mechanical)

                st.session_state.main_df = self.df

                # Переходим на другую страницу
                st.switch_page("pages/results.py")


if __name__ == "__main__":
    page = BasePage()
    page.render_base_page()