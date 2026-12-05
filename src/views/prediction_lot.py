"""Vue 5 : prédiction par lot (téléversement d'un fichier CSV d'avis)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui_dark import GREEN, PINK, VIOLET, html_table, kpis, load_artifacts, md, section, page_header, show, style_fig, unit_score


def render():
    """Affiche la page (appelée depuis app.py)."""
    page_header("Prédiction par lot", "📂", "Téléversez un fichier CSV d'avis : le modèle prédit la recommandation de chaque ligne "
               "et vous exportez les résultats.")

    model, pre = load_artifacts()
    if model is None:
        st.error("Fichiers du modèle introuvables : vérifiez `models/best_model.pkl` et `models/preprocessor.pkl`.")
        return

    REQUIRED = ["Age", "Rating", "Positive Feedback Count", "Division Name", "Department Name", "Class Name", "Title", "Review Text"]

    section("1️⃣ Fichier d'entrée")
    md("Colonnes requises : " + "".join(f'<span class="chip">{c}</span>' for c in REQUIRED))
    template = pd.DataFrame([
        [30, 5, 2, "General", "Tops", "Knits", "Love it", "Soft, comfortable and true to size."],
        [45, 1, 0, "General", "Dresses", "Dresses", "Bad quality", "Poor quality, the fabric feels cheap. Returned it."],
        [38, 3, 1, "General Petite", "Bottoms", "Pants", "It's okay", "Nice color but a bit too tight at the waist."],
    ], columns=REQUIRED)
    st.download_button("⬇ Télécharger un fichier modèle", template.to_csv(index=False).encode("utf-8"), "modele_avis.csv", "text/csv")

    up = st.file_uploader("Déposez votre fichier CSV ici", type="csv")
    if up is None:
        md('<div class="glass" style="text-align:center">📄<br>En attente d\'un fichier… '
           "Vous pouvez aussi télécharger le fichier modèle ci-dessus pour l'essayer.</div>")
        return

    try:
        data = pd.read_csv(up)
    except Exception as e:  # fichier illisible
        st.error(f"Impossible de lire le fichier : {e}")
        return

    missing = [c for c in REQUIRED if c not in data.columns]
    if missing:
        st.error(f"Colonnes manquantes : {', '.join(missing)}")
        return

    data["Title"] = data["Title"].fillna("").astype(str)
    data["Review Text"] = data["Review Text"].fillna("").astype(str)

    with st.spinner("Analyse des avis…"):
        X = pre.transform(data[REQUIRED])
        p1, is_proba = unit_score(model, X)
        pred = model.predict(X)

    out = data.copy()
    out["Prédiction"] = np.where(pred == 1, "Recommandé", "Non recommandé")
    out["Score (%)"] = (p1 * 100).round(1)
    st.toast("Analyse terminée ✨")

    section("2️⃣ Résultats")
    kpis([
        dict(label="Avis analysés", value=len(out)),
        dict(label="Recommandés", value=(pred == 1).mean() * 100, decimals=1, suffix=" %"),
        dict(label="Non recommandés", value=(pred == 0).sum()),
        dict(label="Score moyen", value=float(p1.mean() * 100), decimals=1, suffix=" %"),
    ])

    a, b = st.columns([1, 1.3])
    with a:
        cnt = out["Prédiction"].value_counts()
        fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=0.6,
                               marker=dict(colors=[GREEN if l == "Recommandé" else PINK for l in cnt.index],
                                           line=dict(color="#0B0714", width=3))))
        show(style_fig(fig, 340, "Répartition des prédictions"), key="b_pie")
    with b:
        fig = go.Figure(go.Histogram(x=out["Score (%)"], nbinsx=25, marker_color=VIOLET))
        fig.update_xaxes(title="Score (%)")
        fig.update_yaxes(title="Avis")
        show(style_fig(fig, 340, "Distribution des scores"), key="b_hist")

    show_cols = ["Rating", "Department Name", "Title", "Review Text", "Prédiction", "Score (%)"]
    md(html_table(out[show_cols], max_rows=100, truncate=120))
    st.download_button("⬇ Télécharger les résultats (CSV)", out.to_csv(index=False).encode("utf-8"),
                       "resultats_predictions.csv", "text/csv")
