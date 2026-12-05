"""Vue 6 : explorateur des mots du modèle (mots les plus polarisants, recherche d'un mot, carte arborescente)."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui_dark import (GREEN, PINK, VIOLET, esc, kpis, load_artifacts, load_reviews, md, section, page_header, show,
                     style_fig, word_table)


def layout_cloud(words, weights, width=900, height=520, min_size=16, max_size=64):
    """Place les mots en spirale, sans chevauchement. Retourne (x, y, tailles en px)."""
    w_abs = np.abs(np.asarray(weights, dtype=float))
    lo, hi = float(w_abs.min()), float(w_abs.max())
    sizes = [min_size + (max_size - min_size) * ((a - lo) / (hi - lo) if hi > lo else 1.0) for a in w_abs]
    order = sorted(range(len(words)), key=lambda i: -w_abs[i])
    placed, pos = [], {}
    cx, cy = width / 2, height / 2
    for i in order:
        w = len(words[i]) * sizes[i] * 0.62 + 10
        h = sizes[i] * 1.3
        angle, radius = 0.0, 0.0
        while True:
            x, y = cx + radius * np.cos(angle) * 1.7, cy + radius * np.sin(angle)
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            if not any(box[0] < b[2] and box[2] > b[0] and box[1] < b[3] and box[3] > b[1] for b in placed) or radius > 3000:
                placed.append(box)
                pos[i] = (x, y)
                break
            angle += 0.3
            radius += 0.8
    return [pos[i][0] for i in range(len(words))], [pos[i][1] for i in range(len(words))], sizes


def render():
    """Affiche la page (appelée depuis app.py)."""
    page_header("Explorateur de mots", "🧠", "Quels mots font basculer le modèle vers « recommandé » ou « non recommandé » ? "
               "Explorez les poids du modèle et testez n'importe quel mot.")

    model, pre = load_artifacts()
    if model is None:
        st.error("Fichiers du modèle introuvables : vérifiez `models/best_model.pkl` et `models/preprocessor.pkl`.")
        return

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

    tabs = st.tabs(["Mots les plus polarisants", "Nuage de mots", "Tester un mot"])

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
        both = both.drop_duplicates("feature").reset_index(drop=True)
        xs, ys, sizes = layout_cloud(list(both["feature"]), list(both["weight"]))
        colors = [GREEN if w > 0 else PINK for w in both["weight"]]
        fig = go.Figure(go.Scatter(
            x=xs, y=ys, mode="text", text=list(both["feature"]),
            textfont=dict(size=sizes, color=colors, family="Space Grotesk, Inter, sans-serif"),
            hovertext=[f"{f} : {w:+.3f}" for f, w in zip(both["feature"], both["weight"])], hoverinfo="text"))
        fig.update_xaxes(visible=False, range=[0, 900])
        fig.update_yaxes(visible=False, range=[520, 0])
        show(style_fig(fig, 520, "Nuage de mots (taille = importance, vert : « recommandé », rose : « non recommandé »)"), key="w_cloud")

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
