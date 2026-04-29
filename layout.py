import streamlit as st

st.logo(
    image="images/icons/robotic-arm.png",
    icon_image="images/icons/robotic-arm.png",
    size="large"
)

pages = {
    "Основное": [
        st.Page("base.py", title="Базовая конфигурация"),
        st.Page("pages/results.py", title="Результаты расчетов"),
    ],
    "Инструменты": [
        st.Page("pages/advancedMenu.py", title="Расширенное меню"),
        st.Page("pages/algorithm_engine_page.py", title="Движок алгоритмов"),
        st.Page("pages/ashbyPlotPage.py", title="График Эшби"),
    ],
}

pg = st.navigation(pages)
pg.run()