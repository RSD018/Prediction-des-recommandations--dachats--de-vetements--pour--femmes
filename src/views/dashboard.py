"""Vue 1 : tableau de bord interactif (filtres dynamiques, compteurs animés, graphiques Plotly)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui_dark import (AMBER, CYAN, GREEN, PINK, STATUT_COLORS, VIOLET, html_table, kpis, load_reviews,
                     md, section, page_header, show, style_fig)


def render():
    """Affiche la page (appelée depuis app.py)."""
    page_header("Dashboard interactif", "🌙", "Filtrez les avis et explorez le jeu de données en direct : "
               "les indicateurs et les graphiques se mettent à jour à chaque changement.")

    df = load_reviews()
    if df is None:
        st.warning("Fichier `data/processed/reviews_clean.csv` introuvable. Exécutez d'abord le notebook "
                   "`01_eda_and_cleaning.ipynb`.")
        return

    # ------------------------------------------------------------------ filtres
    section("🎛️ Filtres")
    f1, f2, f3 = st.columns([1.3, 1.2, 1])
    depts_all = sorted(df["Department Name"].unique())
    depts = f1.multiselect("Départements", depts_all, default=depts_all)
    age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
    ages = f2.slider("Tranche d'âge", age_min, age_max, (age_min, age_max))
    ratings = f3.multiselect("Notes", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])

    sub = df[df["Department Name"].isin(depts) & df["Age"].between(*ages) & df["Rating"].isin(ratings)].copy()
    if sub.empty:
        st.info("Aucun avis ne correspond à ces filtres.")
        return

    rate = sub["Recommended IND"].mean() * 100
    glob_rate = df["Recommended IND"].mean() * 100
    kpis([
        dict(label="Avis filtrés", value=len(sub)),
        dict(label="Taux de recommandation", value=rate, decimals=1, suffix=" %"),
        dict(label="Écart vs. moyenne globale", value=rate - glob_rate, decimals=1, suffix=" pts"),
        dict(label="Note moyenne", value=sub["Rating"].mean(), decimals=2),
        dict(label="Âge moyen", value=sub["Age"].mean(), decimals=1, suffix=" ans"),
    ])

    tabs = st.tabs(["Vue d'ensemble", "Produits", "Clientes", "Corrélations", "Explorer les avis"])

    # ------------------------------------------------------------------ 1. vue d'ensemble
    with tabs[0]:
        a, b = st.columns([1, 1.4])
        with a:
            cnt = sub["Statut"].value_counts().reset_index()
            cnt.columns = ["Statut", "Avis"]
            fig = go.Figure(go.Pie(labels=cnt["Statut"], values=cnt["Avis"], hole=0.62,
                                   marker=dict(colors=[STATUT_COLORS[s] for s in cnt["Statut"]],
                                               line=dict(color="#0B0714", width=3)),
                                   textinfo="percent", hovertemplate="%{label}<br>%{value} avis<extra></extra>"))
            fig.add_annotation(text=f"<b>{len(sub):,}</b><br>avis".replace(",", " "), showarrow=False,
                               font=dict(size=18, color="#fff"))
            show(style_fig(fig, 360, "Répartition de la cible"), key="d_pie")
        with b:
            h = sub.groupby(["Rating", "Statut"]).size().reset_index(name="Avis")
            fig = px.bar(h, x="Rating", y="Avis", color="Statut", barmode="group", color_discrete_map=STATUT_COLORS)
            fig.update_xaxes(dtick=1)
            show(style_fig(fig, 360, "Distribution des notes selon la recommandation"), key="d_rating")

    # ------------------------------------------------------------------ 2. produits
    with tabs[1]:
        a, b = st.columns(2)
        with a:
            g = sub.groupby("Department Name").agg(Taux=("Recommended IND", "mean"), Avis=("Recommended IND", "size")).reset_index()
            g["Taux"] = g["Taux"] * 100
            g = g.sort_values("Taux")
            fig = go.Figure(go.Bar(x=g["Taux"], y=g["Department Name"], orientation="h",
                                   marker=dict(color=g["Taux"], colorscale=[[0, VIOLET], [1, PINK]]),
                                   text=[f"{t:.1f} %" for t in g["Taux"]], textposition="outside",
                                   customdata=g["Avis"], hovertemplate="%{y}<br>%{x:.1f} % (%{customdata} avis)<extra></extra>"))
            fig.update_xaxes(range=[0, 105])
            show(style_fig(fig, 380, "Taux de recommandation par département"), key="d_dept")
        with b:
            g = sub.groupby(["Division Name", "Department Name", "Class Name"]).agg(
                Avis=("Recommended IND", "size"), Taux=("Recommended IND", "mean")).reset_index()
            g["Taux"] = g["Taux"] * 100
            fig = px.sunburst(g, path=["Division Name", "Department Name", "Class Name"], values="Avis", color="Taux",
                              color_continuous_scale=[[0, VIOLET], [1, PINK]], range_color=[60, 100])
            fig.update_traces(hovertemplate="%{label}<br>%{value} avis<br>taux : %{color:.1f} %<extra></extra>")
            show(style_fig(fig, 380, "Collection › Département › Catégorie (couleur = taux)"), key="d_sun")

    # ------------------------------------------------------------------ 3. clientes
    with tabs[2]:
        a, b = st.columns(2)
        with a:
            fig = px.histogram(sub, x="Age", color="Statut", nbins=40, barmode="overlay", opacity=0.75,
                               color_discrete_map=STATUT_COLORS)
            show(style_fig(fig, 360, "Âge des clientes"), key="d_age")
        with b:
            bins = [17, 25, 35, 45, 55, 65, 100]
            labels = ["18-25", "26-35", "36-45", "46-55", "56-65", "66+"]
            sub["Tranche"] = pd.cut(sub["Age"], bins=bins, labels=labels)
            g = sub.groupby("Tranche", observed=True).agg(Taux=("Recommended IND", "mean"), Note=("Rating", "mean"),
                                                         Avis=("Rating", "size")).reset_index()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=g["Tranche"].astype(str), y=g["Taux"] * 100, mode="lines+markers", name="Taux de recommandation (%)",
                                     line=dict(color=PINK, width=3), marker=dict(size=10)))
            fig.add_trace(go.Scatter(x=g["Tranche"].astype(str), y=g["Note"] * 20, mode="lines+markers", name="Note moyenne (× 20)",
                                     line=dict(color=CYAN, width=3, dash="dot"), marker=dict(size=9)))
            fig.update_yaxes(range=[60, 100])
            show(style_fig(fig, 360, "Recommandation et note selon la tranche d'âge"), key="d_tranche")

    # ------------------------------------------------------------------ 4. corrélations
    with tabs[3]:
        a, b = st.columns(2)
        with a:
            corr = sub[["Age", "Rating", "Positive Feedback Count", "Recommended IND"]].corr().round(2)
            fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, text=corr.values,
                                       texttemplate="%{text}", colorscale=[[0, VIOLET], [0.5, "#1B1230"], [1, PINK]]))
            show(style_fig(fig, 380, "Matrice de corrélation (Pearson)"), key="d_corr")
        with b:
            piv = sub.pivot_table(index="Department Name", columns="Rating", values="Recommended IND", aggfunc="mean") * 100
            fig = go.Figure(go.Heatmap(z=piv.values, x=[str(c) for c in piv.columns], y=piv.index, zmin=0, zmax=100,
                                       text=np.round(piv.values, 0), texttemplate="%{text}",
                                       colorscale=[[0, "#1B1230"], [0.5, VIOLET], [1, PINK]],
                                       hovertemplate="Note %{x}<br>%{y}<br>%{z:.1f} % recommandent<extra></extra>"))
            show(style_fig(fig, 380, "Taux de recommandation (%) : note × département"), key="d_piv")
        md('<div class="glass">💡 La <b>note</b> est la variable la plus liée à la recommandation (corrélation ≈ 0,79) ; '
           "l'âge et le nombre de votes « utile » sont presque indépendants de la cible.</div>")

    # ------------------------------------------------------------------ 5. explorer les avis
    with tabs[4]:
        q1, q2 = st.columns([2, 1])
        query = q1.text_input("Rechercher un mot dans les avis", "", placeholder="ex. : small, fabric, love…")
        only = q2.selectbox("Afficher", ["Tous", "Recommandés", "Non recommandés"])
        ex = sub
        if query.strip():
            ex = ex[ex["Review Text"].str.contains(query.strip(), case=False, regex=False)]
        if only != "Tous":
            ex = ex[ex["Statut"] == ("Recommandé" if only == "Recommandés" else "Non recommandé")]
        st.caption(f"{len(ex):,} avis correspondants (30 premiers affichés).".replace(",", " "))
        view = ex[["Age", "Rating", "Statut", "Department Name", "Title", "Review Text"]].head(30).rename(
            columns={"Department Name": "Département", "Review Text": "Avis"})
        md(html_table(view, truncate=180))
