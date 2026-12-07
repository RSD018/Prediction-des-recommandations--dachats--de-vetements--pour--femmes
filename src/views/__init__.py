"""Pages supplémentaires, affichées dans le même menu que les pages d'origine de app.py."""
import importlib

import streamlit as st

MODULES = ["dashboard", "roc_confusion", "analyse_avis", "comparaison_modeles", "prediction_lot", "explorateur_mots"]


def render_page(i: int) -> None:
    """Charge et affiche la i-ème page supplémentaire."""
    try:
        mod = importlib.import_module(f"views.{MODULES[i]}")
    except ModuleNotFoundError as e:
        if "plotly" in str(e):
            st.error("Cette page nécessite la bibliothèque Plotly. Installez-la avec : `pip install plotly`")
            return
        raise
    mod.render()
