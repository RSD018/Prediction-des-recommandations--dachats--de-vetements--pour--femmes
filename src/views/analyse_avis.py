"""Vue 3 : analyse d'un avis en direct, avec explication de la prédiction par les mots du modèle."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui_dark import (AMBER, CYAN, DEPT_CLASSES, DIVISIONS, GREEN, PINK, VIOLET, highlight_review, load_artifacts,
                     md, review_word_weights, row_contributions, section, page_header, show, style_fig, unit_score)


def render():
    """Affiche la page (appelée depuis app.py)."""
    page_header("Analyse d'un avis", "🔎", "Saisissez un avis : la prédiction se met à jour, et le modèle montre "
               "quels mots, quelle note et quelle catégorie ont pesé dans sa décision.")

    model, pre = load_artifacts()
    if model is None:
        st.error("Fichiers du modèle introuvables : vérifiez `models/best_model.pkl` et `models/preprocessor.pkl`.")
        return

    PRESETS = {
        "😍 Avis enthousiaste": dict(age=29, fb=5, rating=5, title="Love it!",
                                     review="Beautiful dress, perfect fit and great quality. I get compliments every time I wear it!"),
        "😕 Avis mitigé": dict(age=41, fb=2, rating=3, title="It's okay",
                               review="The fabric is nice but the sizing runs a bit small. Not sure I would buy it again."),
        "😡 Avis déçu": dict(age=36, fb=8, rating=1, title="Disappointed",
                             review="Poor quality, the material feels cheap and it looks nothing like the picture. Returned it."),
    }
    for k, v in dict(age=33, fb=3, rating=5, title="I love it", review="Great quality and comfortable fit!").items():
        st.session_state.setdefault(k, v)


    def _apply(name):
        for k, v in PRESETS[name].items():
            st.session_state[k] = v


    section("⚡ Exemples rapides")
    cols = st.columns(len(PRESETS))
    for col, name in zip(cols, PRESETS):
        col.button(name, on_click=_apply, args=(name,), key=f"preset_{name}")

    section("📝 Fiche et avis")
    left, right = st.columns([1.1, 1])
    with left:
        c1, c2, c3 = st.columns(3)
        dept = c1.selectbox("Département", list(DEPT_CLASSES), key="dept")
        cls = c2.selectbox("Catégorie", DEPT_CLASSES[dept], key=f"cls_{dept}")
        div = c3.selectbox("Collection", DIVISIONS, key="div")
        a, b = st.columns(2)
        age = a.number_input("Âge", 18, 100, key="age")
        fb = b.number_input("Votes « utile »", 0, 500, key="fb")
        rating = st.select_slider("Note attribuée", options=[1, 2, 3, 4, 5], key="rating",
                                  format_func=lambda x: "★" * x + "☆" * (5 - x))
        title = st.text_input("Titre de l'avis", key="title")
        review = st.text_area("Texte de l'avis (en anglais)", key="review", height=120)


    def make_row(r=None):
        return pd.DataFrame([{"Age": age, "Rating": r if r is not None else rating, "Positive Feedback Count": fb,
                              "Division Name": div, "Department Name": dept, "Class Name": cls,
                              "Title": title, "Review Text": review}])


    with right:
        if not review.strip():
            md('<div class="glass" style="text-align:center">🧵<br>Saisissez le texte d\'un avis pour lancer l\'analyse.</div>')
            return
        X = pre.transform(make_row())
        p1, is_proba = unit_score(model, X)
        p1 = float(p1[0])
        pred = int(model.predict(X)[0])
        ok = pred == 1
        md(f'<div class="result {"ok" if ok else "no"}"><div style="font-size:2.4rem">{"💚" if ok else "💔"}</div>'
           f'<div class="big">{"Article recommandé" if ok else "Article non recommandé"}</div>'
           f'<div class="sub">Classe prédite : {pred}</div></div>')
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p1 * 100, number={"suffix": " %", "valueformat": ".1f", "font": {"color": "#fff"}},
            title={"text": "Probabilité de recommandation" if is_proba else "Indice de confiance (score du SVM)",
                   "font": {"size": 14, "color": "#A396C0"}},
            gauge={"axis": {"range": [0, 100], "tickcolor": "#A396C0"}, "bar": {"color": PINK},
                   "bgcolor": "rgba(255,255,255,.05)",
                   "steps": [{"range": [0, 50], "color": "rgba(255,77,141,.18)"}, {"range": [50, 100], "color": "rgba(52,211,153,.18)"}],
                   "threshold": {"line": {"color": "#fff", "width": 3}, "value": 50}}))
        show(style_fig(fig, 260), key="a_gauge")
        if not is_proba:
            st.caption("Le Linear SVC ne fournit pas de probabilité native : l'indice est une sigmoïde du score de décision.")

    # ------------------------------------------------------------------ explication
    contrib, decision = row_contributions(pre, model, make_row())
    section("🔬 Pourquoi cette prédiction ?")

    e1, e2 = st.columns([1.4, 1])
    with e1:
        top = pd.concat([contrib.nlargest(8, "contribution"), contrib.nsmallest(8, "contribution")]).drop_duplicates(["group", "feature"])
        top = top.sort_values("contribution")
        fig = go.Figure(go.Bar(
            x=top["contribution"], y=top["feature"] + "  · " + top["Origine"], orientation="h",
            marker_color=[GREEN if v > 0 else PINK for v in top["contribution"]],
            hovertemplate="%{y}<br>contribution : %{x:+.3f}<extra></extra>"))
        show(style_fig(fig, 460, "Variables qui pèsent le plus (vert : vers « recommandé », rose : vers « non recommandé »)"),
             key="a_contrib")
    with e2:
        grp = contrib.groupby("Origine")["contribution"].apply(lambda v: float(np.abs(v).sum())).reset_index()
        grp.columns = ["Origine", "Poids"]
        fig = go.Figure(go.Pie(labels=grp["Origine"], values=grp["Poids"], hole=0.6,
                               marker=dict(colors=[PINK, VIOLET, CYAN, AMBER], line=dict(color="#0B0714", width=3)),
                               textinfo="percent", hovertemplate="%{label}<br>poids absolu %{value:.2f}<extra></extra>"))
        show(style_fig(fig, 460, "Répartition de l'influence"), key="a_groups")

    md("<b>Avis surligné</b> : les mots verts poussent le modèle vers « recommandé », les mots roses vers « non recommandé » "
       "(l'intensité reflète le poids du mot).")
    md(f'<div class="glass reviewbox">{highlight_review(review, review_word_weights())}</div>')

    # ------------------------------------------------------------------ sensibilité à la note
    section("🎚️ Et si la note changeait ?")
    scores = [float(unit_score(model, pre.transform(make_row(r)))[0][0]) for r in range(1, 6)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1, 2, 3, 4, 5], y=[v * 100 for v in scores], mode="lines+markers", name="Score",
                             line=dict(color=PINK, width=4), marker=dict(size=11),
                             fill="tozeroy", fillcolor="rgba(255,77,141,.10)"))
    fig.add_trace(go.Scatter(x=[rating], y=[scores[rating - 1] * 100], mode="markers", name="Note actuelle",
                             marker=dict(symbol="star", size=20, color=AMBER, line=dict(color="#fff", width=1.5))))
    fig.add_hline(y=50, line_dash="dash", line_color="#7F7399")
    fig.update_xaxes(title="Note attribuée", dtick=1)
    fig.update_yaxes(title="Score de recommandation (%)", range=[0, 100])
    show(style_fig(fig, 340, "Même texte, notes de 1 à 5"), key="a_whatif")
    md('<div class="glass">💡 Cette courbe illustre le poids de la <b>note</b> dans le modèle : à texte identique, '
       "le score bascule nettement selon la note.</div>")
