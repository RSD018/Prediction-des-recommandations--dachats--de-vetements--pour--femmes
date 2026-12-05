"""Vue 4 : comparaison dynamique des modèles (radar, classement, compromis précision/rappel, podium)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui_dark import AMBER, CYAN, GREEN, PINK, VIOLET, html_table, load_metrics, md, section, page_header, show, style_fig


def render():
    """Affiche la page (appelée depuis app.py)."""
    page_header("Comparaison des modèles", "🏆", "Sélectionnez les modèles et la métrique de classement : "
               "radar, classement, compromis précision / rappel et podium se recalculent à chaque choix.")

    metrics, from_file = load_metrics()
    if not from_file:
        st.info("`evaluation_metrics.csv` introuvable : valeurs de secours du notebook 03 affichées.")

    all_cols = [c for c in metrics.columns if c != "Model"]
    metric_cols = [c for c in ("Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC") if c in all_cols] or all_cols

    section("🎛️ Sélection")
    c1, c2, c3 = st.columns([2, 1, 1])
    default_models = [m for m in metrics["Model"] if m != "Zero-R"]
    chosen = c1.multiselect("Modèles comparés", list(metrics["Model"]), default=default_models)
    rank_by = c2.selectbox("Classer selon", metric_cols, index=metric_cols.index("F1-Score") if "F1-Score" in metric_cols else 0)
    zoom = c3.slider("Zoom du radar (valeur minimale de l'axe)", 0.50, 0.95, 0.85, 0.05)

    df = metrics[metrics["Model"].isin(chosen)].copy()
    if df.empty:
        st.info("Sélectionnez au moins un modèle.")
        return
    df = df.sort_values(rank_by, ascending=False, na_position="last").reset_index(drop=True)

    # ------------------------------------------------------------------ podium
    section("🥇 Podium")
    medals = ["🥇", "🥈", "🥉"]
    pcols = st.columns(min(3, len(df)))
    for i, col in enumerate(pcols):
        r = df.iloc[i]
        col.markdown(
            f'<div class="glass podium"><div class="medal">{medals[i]}</div><div class="name">{r["Model"]}</div>'
            f'<div class="val">{rank_by} : {r[rank_by]:.4f}</div></div>', unsafe_allow_html=True)

    if len(df) >= 2 and pd.notna(df.iloc[0][rank_by]) and pd.notna(df.iloc[1][rank_by]):
        gap = df.iloc[0][rank_by] - df.iloc[1][rank_by]
        md(f'<div class="glass">📌 Selon <b>{rank_by}</b>, le meilleur modèle est <b>{df.iloc[0]["Model"]}</b> '
           f'({df.iloc[0][rank_by]:.4f}), devant <b>{df.iloc[1]["Model"]}</b> (écart de {gap:.4f}). '
           f'{"Cet écart est très faible : à lire avec prudence (un seul découpage train/test)." if gap < 0.005 else ""}</div>')

    # ------------------------------------------------------------------ graphiques
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        cats = [c for c in metric_cols if df[c].notna().all()] or metric_cols
        for _, r in df.iterrows():
            vals = [r[c] for c in cats]
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], name=r["Model"], fill="toself", opacity=0.55))
        fig.update_layout(polar=dict(bgcolor="rgba(255,255,255,.03)",
                                     radialaxis=dict(range=[zoom, 1.0], gridcolor="rgba(255,255,255,.12)", tickfont=dict(color="#A396C0")),
                                     angularaxis=dict(gridcolor="rgba(255,255,255,.12)")))
        show(style_fig(fig, 430, "Profil multicritère"), key="c_radar")
    with b:
        d2 = df.sort_values(rank_by, ascending=True)
        fig = go.Figure(go.Bar(x=d2[rank_by], y=d2["Model"], orientation="h",
                               marker=dict(color=d2[rank_by], colorscale=[[0, VIOLET], [1, PINK]]),
                               text=[f"{v:.4f}" if pd.notna(v) else "n/a" for v in d2[rank_by]], textposition="outside"))
        lo = float(np.nanmin(d2[rank_by])) if d2[rank_by].notna().any() else 0.0
        fig.update_xaxes(range=[max(0.0, lo - 0.03), 1.01])
        show(style_fig(fig, 430, f"Classement selon {rank_by}"), key="c_rank")

    if {"Precision", "Recall", "F1-Score"} <= set(df.columns):
        fig = go.Figure()
        for _, r in df.iterrows():
            fig.add_trace(go.Scatter(x=[r["Recall"]], y=[r["Precision"]], mode="markers+text", name=r["Model"],
                                     text=[r["Model"]], textposition="top center",
                                     marker=dict(size=max(10, (r["F1-Score"] - 0.8) * 220), opacity=0.8,
                                                 line=dict(color="#fff", width=1)),
                                     hovertemplate=f'{r["Model"]}<br>Rappel %{{x:.3f}}<br>Précision %{{y:.3f}}<extra></extra>'))
        fig.update_xaxes(title="Rappel (classe recommandé)")
        fig.update_yaxes(title="Précision (classe recommandé)")
        show(style_fig(fig, 420, "Compromis précision / rappel (taille = F1)"), key="c_bubble")

    # ------------------------------------------------------------------ tableau
    section("📋 Tableau détaillé")
    md(html_table(df, best_cols=metric_cols))
    st.download_button("⬇ Télécharger le tableau (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "comparaison_modeles.csv", "text/csv")
    md('<div class="glass">⚠️ Sur un jeu déséquilibré (82 % de recommandés), l\'accuracy et le F1 de la classe majoritaire '
       "sont flatteurs : le baseline Zero-R atteint déjà un F1 de 0,90. Pour juger un modèle, regardez aussi le rappel de la "
       "classe « non recommandé » (page ROC & Confusion).</div>")
