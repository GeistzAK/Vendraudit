"""Vendraudit. Run from the repository folder with:  streamlit run app/Home.py"""

import streamlit as st

import common

st.set_page_config(page_title="Vendraudit", page_icon=str(common.ASSETS / "icon.svg"), layout="wide")
st.html(common.STYLE)
st.logo(str(common.ASSETS / "logo.svg"), size="large", icon_image=str(common.ASSETS / "icon.svg"))
st.navigation({
    "Review": [st.Page(f"screens/{common.PAGES[name][0]}", title=name, icon=common.PAGES[name][1], default=name == "Home")
               for name in ["Home", "Upload", "Run analysis", "Ranked list", "Item detail"]],
    "Team only": [st.Page(f"screens/{common.PAGES['Evaluation'][0]}", title="Evaluation", icon=common.PAGES["Evaluation"][1])],
}).run()
