"""Page 6 : explorateur des mots du modèle (mots les plus polarisants, recherche d'un mot, carte arborescente)."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui_dark import (GREEN, PINK, VIOLET, esc, footer, kpis, load_artifacts, load_reviews, md, section, setup_page, show,
                     style_fig, word_table)

setup_page("Explorateur de mots", "🧠", "Quels mots font basculer le modèle vers « recommandé » ou « non recommandé » ? "
           "Explorez les poids du modèle et testez n'importe quel mot.")

model, pre = load_artifacts()
if model is None:
    st.error("Fichiers du modèle introuvables : vérifiez `models/best_model.pkl` et `models/preprocessor.pkl`.")
    st.stop()

wt = word_table()
text_wt = wt[wt["group"].isin(["review_tfidf", "title_tfidf"])].copy()
text_wt["Source"] = text_wt["group"].map({"review_tfidf": "Texte de l'avis", "title_tfidf": "Titre"})
text_wt["Type"] = np.where(text_wt["feature"].str.contains(" "), "Bigramme", "Mot")

section("🎛️ Réglages")
c1, c2, c3 = st.columns(3)
source = c1.selectbox("Source", ["Texte de l'avis", "Titre", "Les deux"])
kind = c2.selectbox("Type", ["Mots seuls", "Bigrammes (2 mots)", "Tous"])
topn = c3.slider("Nombre de mots affichés par côté", 5, 30, 15)

f = text_wt
if source != "Les deux":
    f = f[f["Source"] == source]
if kind == "Mots seuls":
    f = f[f["Type"] == "Mot"]
elif kind == "Bigrammes (2 mots)":
    f = f[f["Type"] == "Bigramme"]

pos = f.nlargest(topn, "weight")
neg = f.nsmallest(topn, "weight")

kpis([
    dict(label="Variables textuelles", value=len(text_wt)),
    dict(label="Poids positifs", value=int((text_wt["weight"] > 0).sum())),
    dict(label="Poids négatifs", value=int((text_wt["weight"] < 0).sum())),
    dict(label="Poids maximal", value=float(text_wt["weight"].max()), decimals=2),
    dict(label="Poids minimal", value=float(text_wt["weight"].min()), decimals=2),
])

tabs = st.tabs(["Mots les plus polarisants", "Carte des mots", "Tester un mot"])

with tabs[0]:
    a, b = st.columns(2)
    with a:
        p = pos.sort_values("weight")
        fig = go.Figure(go.Bar(x=p["weight"], y=p["feature"], orientation="h", marker_color=GREEN,
                               hovertemplate="%{y}<br>poids %{x:+.3f}<extra></extra>"))
        show(style_fig(fig, 150 + 22 * len(p), "Poussent vers « recommandé »"), key="w_pos")
    with b:
        n = neg.sort_values("weight", ascending=False)
        fig = go.Figure(go.Bar(x=n["weight"], y=n["feature"], orientation="h", marker_color=PINK,
                               hovertemplate="%{y}<br>poids %{x:+.3f}<extra></extra>"))
        show(style_fig(fig, 150 + 22 * len(n), "Poussent vers « non recommandé »"), key="w_neg")

with tabs[1]:
    both = pd.concat([pos, neg]).copy()
    both["Poids absolu"] = both["weight"].abs()
    both = both.sort_values("Poids absolu", ascending=False).drop_duplicates("feature")
    both["Sens"] = np.where(both["weight"] > 0, "Recommandé", "Non recommandé")
    fig = px.treemap(both, path=["Sens", "feature"], values="Poids absolu", color="weight",
                     color_continuous_scale=[[0, PINK], [0.5, "#1B1230"], [1, GREEN]], color_continuous_midpoint=0)
    fig.update_traces(hovertemplate="%{label}<br>poids absolu %{value:.2f}<extra></extra>", textfont=dict(size=15))
    show(style_fig(fig, 520, "Carte des mots (taille = importance, couleur = sens)"), key="w_tree")

with tabs[2]:
    word = st.text_input("Mot ou expression à tester", "", placeholder="ex. : small, disappointed, love, runs small").strip().lower()
    if not word:
        md('<div class="glass" style="text-align:center">🔎<br>Saisissez un mot (en anglais) pour voir son poids dans le modèle.</div>')
    else:
        hit = text_wt[text_wt["feature"] == word]
        if hit.empty:
            st.info(f"« {word} » ne fait pas partie du vocabulaire du modèle (mots les plus fréquents uniquement, "
                    "stop-words anglais exclus).")
        else:
            rows = []
            for _, r in hit.iterrows():
                rank = int((text_wt["weight"] < r["weight"]).sum()) + 1
                rows.append((r["Source"], float(r["weight"]), rank))
            for src, w, rank in rows:
                sens = "vers « recommandé »" if w > 0 else "vers « non recommandé »"
                md(f'<div class="glass">Dans <b>{esc(src)}</b>, « <b>{esc(word)}</b> » pèse <b>{w:+.3f}</b> '
                   f'et pousse {sens} (rang {rank} sur {len(text_wt)} variables textuelles, du plus négatif au plus positif).</div>')

        df = load_reviews()
        if df is not None:
            mask = df["Review Text"].str.lower().str.contains(r"\b" + re.escape(word) + r"\b", regex=True)
            n = int(mask.sum())
            if n:
                rate = df.loc[mask, "Recommended IND"].mean() * 100
                kpis([
                    dict(label="Avis contenant le mot", value=n),
                    dict(label="Taux de recommandation", value=rate, decimals=1, suffix=" %"),
                    dict(label="Moyenne globale", value=df["Recommended IND"].mean() * 100, decimals=1, suffix=" %"),
                    dict(label="Note moyenne de ces avis", value=df.loc[mask, "Rating"].mean(), decimals=2),
                ])
                section("Exemples d'avis")
                for _, r in df[mask].head(6).iterrows():
                    txt = esc(str(r["Review Text"])[:260])
                    txt = re.sub(f"({re.escape(esc(word))})", r'<mark style="background:rgba(255,77,141,.45);color:#fff;border-radius:4px;padding:0 3px">\1</mark>',
                                 txt, flags=re.I)
                    stars = "★" * int(r["Rating"]) + "☆" * (5 - int(r["Rating"]))
                    md(f'<div class="glass"><span style="color:#FBBF24">{stars}</span> &nbsp;'
                       f'<span class="chip">{esc(r["Statut"])}</span><br>{txt}…</div>')
            else:
                st.caption("Aucun avis du jeu de données ne contient exactement ce mot.")

footer()
