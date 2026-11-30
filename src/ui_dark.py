"""
ui_dark.py : thème sombre, composants visuels et chargeurs partagés par les pages
supplémentaires de l'application (dossier src/pages/).

Ce module est NOUVEAU : il ne modifie ni app.py ni les notebooks.
"""
import html as _html
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ------------------------------------------------------------------ chemins
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
PROC_DIR = ROOT / "data" / "processed"
DATA_PATH = PROC_DIR / "reviews_clean.csv"

# ------------------------------------------------------------------ palette
PINK, VIOLET, CYAN, GREEN, RED, AMBER = "#FF4D8D", "#8B5CF6", "#22D3EE", "#34D399", "#F87171", "#FBBF24"
TEXT, MUTED = "#EDE7F6", "#A396C0"
STATUT_COLORS = {"Recommandé": GREEN, "Non recommandé": PINK}

DEPT_CLASSES = {
    "Dresses": ["Dresses"],
    "Tops": ["Knits", "Blouses", "Sweaters", "Fine gauge"],
    "Bottoms": ["Pants", "Jeans", "Skirts", "Shorts", "Casual bottoms"],
    "Jackets": ["Jackets", "Outerwear"],
    "Intimate": ["Lounge", "Sleep", "Swim", "Intimates", "Legwear", "Layering", "Chemises"],
    "Trend": ["Trend"],
}
DIVISIONS = ["General", "General Petite", "Initmates"]  # « Initmates » : orthographe du jeu de données

GROUP_LABELS = {"num": "Âge / note / votes", "cat": "Catégorie du produit",
                "title_tfidf": "Titre de l'avis", "review_tfidf": "Texte de l'avis"}

# Valeurs de secours (fichier evaluation_metrics.csv du notebook 03) si le CSV est introuvable
DEFAULT_METRICS = pd.DataFrame([
    ["Linear SVC", 0.9378, 0.9607, 0.9637, 0.9622, 0.9775],
    ["Random Forest", 0.9342, 0.9501, 0.9710, 0.9604, 0.9723],
    ["Decision Tree", 0.9301, 0.9846, 0.9295, 0.9563, 0.9684],
    ["k-NN", 0.9186, 0.9266, 0.9785, 0.9519, 0.9642],
    ["Multinomial NB", 0.9052, 0.9399, 0.9451, 0.9425, 0.9784],
    ["Zero-R", 0.8223, 0.8223, 1.0, 0.9025, np.nan],
], columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])

# ------------------------------------------------------------------ style (CSS)
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background:
  radial-gradient(1100px 620px at 10% -6%, rgba(139,92,246,.30), transparent 60%),
  radial-gradient(900px 560px at 96% 6%, rgba(255,77,141,.22), transparent 55%),
  radial-gradient(900px 620px at 55% 108%, rgba(34,211,238,.12), transparent 60%), #0B0714; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 1.4rem; max-width: 1280px; animation: fadeUp .6s ease both; }
@keyframes fadeUp { from {opacity:0; transform:translateY(14px);} to {opacity:1; transform:none;} }
@keyframes shift { 0% {background-position:0% 50%;} 50% {background-position:100% 50%;} 100% {background-position:0% 50%;} }
@keyframes glow { 0%,100% {box-shadow:0 0 0 rgba(255,77,141,0);} 50% {box-shadow:0 0 28px rgba(255,77,141,.35);} }

.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp small, .stApp div[data-testid="stMarkdownContainer"] { color: #EDE7F6; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: 'Space Grotesk', sans-serif; color: #F7F2FF; letter-spacing: .2px; }
.stApp [data-testid="stCaptionContainer"], .stApp .stCaption { color: #A396C0; }

section[data-testid="stSidebar"] { background: rgba(14,8,28,.94); border-right: 1px solid rgba(255,255,255,.07); }
section[data-testid="stSidebar"] * { color: #EDE7F6; }

.stApp [data-baseweb="input"], .stApp [data-baseweb="textarea"], .stApp [data-baseweb="select"] > div {
  background: rgba(255,255,255,.06) !important; border-color: rgba(255,255,255,.14) !important; border-radius: 12px !important; }
.stApp input, .stApp textarea { color: #F7F2FF !important; -webkit-text-fill-color: #F7F2FF !important; }
div[data-baseweb="popover"] > div, div[data-baseweb="popover"] ul { background: #1B1230 !important; }
div[data-baseweb="popover"] li { color: #EDE7F6 !important; }
.stApp [data-baseweb="tag"] { background: rgba(255,77,141,.25) !important; }
.stApp .stSlider [role="slider"] { background: #FF4D8D !important; box-shadow: 0 0 0 4px rgba(255,77,141,.25); }
.stApp [data-testid="stSliderThumbValue"], .stApp [data-testid="stTickBarMin"], .stApp [data-testid="stTickBarMax"] { color: #EDE7F6 !important; }

.stApp .stButton > button, .stApp .stDownloadButton > button {
  background: linear-gradient(90deg, #FF4D8D, #8B5CF6); color: #fff; border: none; border-radius: 999px;
  padding: .55rem 1.3rem; font-weight: 600; box-shadow: 0 8px 22px rgba(139,92,246,.35); transition: all .2s ease; }
.stApp .stButton > button:hover, .stApp .stDownloadButton > button:hover { transform: translateY(-2px); box-shadow: 0 12px 28px rgba(255,77,141,.45); color: #fff; }
.stApp .stButton > button p, .stApp .stDownloadButton > button p { color: #fff; }

.stApp button[data-baseweb="tab"] { color: #A396C0; font-weight: 600; }
.stApp button[data-baseweb="tab"][aria-selected="true"] { color: #FF4D8D; }
.stApp div[data-baseweb="tab-highlight"] { background: #FF4D8D; }
.stApp div[data-baseweb="tab-border"] { background: rgba(255,255,255,.08); }
.stApp [data-testid="stExpander"], .stApp [data-testid="stFileUploaderDropzone"], .stApp [data-testid="stAlert"] {
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09); border-radius: 16px; }

.stApp .hero { padding: 26px 32px; border-radius: 22px; margin-bottom: 20px; border: 1px solid rgba(255,255,255,.14);
  background: linear-gradient(120deg, rgba(139,92,246,.42), rgba(255,77,141,.34), rgba(34,211,238,.22));
  background-size: 220% 220%; animation: shift 9s ease infinite; box-shadow: 0 18px 50px rgba(139,92,246,.25); }
.stApp .hero .tag { display: inline-block; font-size: .72rem; letter-spacing: 2.5px; padding: 4px 14px; border-radius: 30px;
  background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); margin-bottom: 10px; color: #fff; }
.stApp .hero h1 { margin: 0 0 6px 0; font-size: 2rem; color: #fff; }
.stApp .hero p { margin: 0; color: rgba(255,255,255,.86); }
.stApp .glass { background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09); border-radius: 18px;
  padding: 18px 20px; margin-bottom: 14px; backdrop-filter: blur(10px); transition: all .25s ease; }
.stApp .glass:hover { transform: translateY(-3px); border-color: rgba(255,77,141,.55); box-shadow: 0 14px 34px rgba(0,0,0,.35); }
.stApp .sec { font-family: 'Space Grotesk', sans-serif; font-size: 1.25rem; font-weight: 700; margin: 18px 0 12px 0; padding-bottom: 8px;
  background: linear-gradient(90deg, #FF4D8D, rgba(255,77,141,0)) bottom left / 100% 2px no-repeat; color: #F7F2FF; }
.stApp .chip { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: .78rem; margin: 2px 4px 2px 0;
  background: rgba(139,92,246,.25); border: 1px solid rgba(139,92,246,.5); color: #E6DCFF; }
.stApp .result { border-radius: 20px; padding: 22px; text-align: center; border: 1px solid; animation: fadeUp .5s ease both; }
.stApp .result.ok { background: linear-gradient(135deg, rgba(52,211,153,.18), rgba(34,211,238,.10)); border-color: rgba(52,211,153,.6); animation: glow 3s ease infinite; }
.stApp .result.no { background: linear-gradient(135deg, rgba(255,77,141,.20), rgba(248,113,113,.10)); border-color: rgba(255,77,141,.65); animation: glow 3s ease infinite; }
.stApp .result .big { font-family: 'Space Grotesk', sans-serif; font-size: 1.6rem; font-weight: 700; color: #fff; }
.stApp .result .sub { color: rgba(255,255,255,.8); }
.stApp .hl { padding: 1px 3px; border-radius: 5px; }
.stApp .reviewbox { line-height: 2; font-size: 1.02rem; }
.stApp .tblwrap { overflow-x: auto; border-radius: 14px; border: 1px solid rgba(255,255,255,.09); margin-bottom: 12px; }
.stApp table.tbl { width: 100%; border-collapse: collapse; font-size: .88rem; }
.stApp table.tbl th { background: rgba(139,92,246,.28); color: #fff; text-align: left; padding: 9px 12px; position: sticky; top: 0; }
.stApp table.tbl td { padding: 8px 12px; border-top: 1px solid rgba(255,255,255,.06); color: #EDE7F6; }
.stApp table.tbl tr:hover td { background: rgba(255,255,255,.05); }
.stApp table.tbl td.best { color: #34D399; font-weight: 700; }
.stApp .podium { text-align: center; }
.stApp .podium .medal { font-size: 2rem; }
.stApp .podium .name { font-family: 'Space Grotesk', sans-serif; font-size: 1.15rem; font-weight: 700; color: #fff; }
.stApp .podium .val { color: #FF4D8D; font-weight: 700; }
.stApp .foot { text-align: center; color: #A396C0; font-size: .78rem; letter-spacing: 3px; margin: 40px 0 6px 0; padding-top: 14px; border-top: 1px solid rgba(255,255,255,.08); }
</style>
"""


# ------------------------------------------------------------------ utilitaires HTML
def esc(s) -> str:
    return _html.escape(str(s))


def flat(s: str) -> str:
    """Aplatit le HTML pour que Markdown ne l'interprète pas comme du code."""
    return " ".join(line.strip() for line in s.strip().splitlines() if line.strip())


def md(s: str) -> None:
    st.markdown(flat(s), unsafe_allow_html=True)


def section(title: str) -> None:
    md(f'<div class="sec">{esc(title)}</div>')


def glass(inner: str) -> None:
    md(f'<div class="glass">{inner}</div>')


def setup_page(title: str, icon: str, subtitle: str, tag: str = "DATA MINING · STREAMLIT") -> None:
    """À appeler en premier dans chaque page : configuration, thème sombre et bandeau d'en-tête."""
    st.set_page_config(page_title=f"{title} · Recommandations d'achats", page_icon=icon,
                       layout="wide", initial_sidebar_state="expanded")
    md(CSS)
    md(f'<div class="hero"><div class="tag">{esc(tag)}</div><h1>{icon} {esc(title)}</h1><p>{esc(subtitle)}</p></div>')


def footer() -> None:
    md('<div class="foot">✦ PRÉDICTION DES RECOMMANDATIONS D\'ACHATS · PAGES SUPPLÉMENTAIRES ✦</div>')


def kpis(items, height: int = 120) -> None:
    """Cartes d'indicateurs avec compteur animé (JavaScript).
    items : liste de dict(label, value[, decimals, prefix, suffix]) ou dict(label, text)."""
    cards = ""
    for i, it in enumerate(items):
        if "text" in it:
            val = f'<div class="v txt">{esc(it["text"])}</div>'
        else:
            val = (f'<div class="v" data-to="{float(it["value"])}" data-dec="{int(it.get("decimals", 0))}" '
                   f'data-pre="{esc(it.get("prefix", ""))}" data-suf="{esc(it.get("suffix", ""))}">0</div>')
        cards += f'<div class="k" style="animation-delay:{i * 0.08:.2f}s">{val}<div class="l">{esc(it["label"])}</div></div>'
    page = """
    <style>
      body { margin:0; font-family: 'Inter', sans-serif; background: transparent; }
      .row { display:flex; gap:14px; flex-wrap:wrap; }
      .k { flex:1; min-width:150px; padding:16px 14px; text-align:center; border-radius:18px;
           background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.12);
           border-top:3px solid #FF4D8D; color:#EDE7F6; opacity:0; transform:translateY(10px);
           animation: up .6s ease forwards; }
      .k:hover { border-color:#FF4D8D; background: rgba(255,255,255,.09); }
      .v { font-size:1.7rem; font-weight:700; color:#fff; font-family:'Space Grotesk', sans-serif; }
      .v.txt { font-size:1.25rem; padding-top:6px; }
      .l { margin-top:4px; font-size:.8rem; color:#A396C0; font-weight:600; letter-spacing:.4px; }
      @keyframes up { to { opacity:1; transform:none; } }
    </style>
    <div class="row">__CARDS__</div>
    <script>
      document.querySelectorAll('.v[data-to]').forEach(function(el){
        var to = parseFloat(el.dataset.to), dec = parseInt(el.dataset.dec), pre = el.dataset.pre, suf = el.dataset.suf;
        var t0 = null, dur = 900;
        function fmt(v){ return pre + v.toLocaleString('fr-FR', {minimumFractionDigits: dec, maximumFractionDigits: dec}) + suf; }
        function step(ts){
          if (t0 === null) t0 = ts;
          var p = Math.min((ts - t0) / dur, 1), e = 1 - Math.pow(1 - p, 3);
          el.textContent = fmt(to * e);
          if (p < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
      });
    </script>
    """.replace("__CARDS__", cards)
    components.html(page, height=height)


def style_fig(fig, height: int = 380, title: str = None):
    """Habille une figure Plotly aux couleurs du thème sombre."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, sans-serif"),
        margin=dict(l=10, r=10, t=56 if title else 20, b=10),
        legend=dict(orientation="h", y=-0.2, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#1B1230", font_color=TEXT, bordercolor=PINK),
        colorway=[PINK, VIOLET, CYAN, GREEN, AMBER, RED],
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=16, color=TEXT)))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.14)", linecolor="rgba(255,255,255,.14)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.14)", linecolor="rgba(255,255,255,.14)")
    return fig


def show(fig, key=None) -> None:
    """Affiche une figure Plotly pleine largeur (compatible anciennes et nouvelles versions de Streamlit)."""
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=cfg, key=key)


def html_table(df: pd.DataFrame, best_cols=None, max_rows: int = 100, decimals: int = 4, truncate: int = 140) -> str:
    best = {c: df[c].max() for c in (best_cols or []) if c in df.columns}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.head(max_rows).iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                s = "—" if pd.isna(v) else f"{v:.{decimals}f}"
            else:
                s = str(v)
                s = s if len(s) <= truncate else s[:truncate] + "…"
            cls = ' class="best"' if (c in best and v == best[c]) else ""
            tds.append(f"<td{cls}>{esc(s)}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="tblwrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


# ------------------------------------------------------------------ chargeurs
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Retourne (modèle, préprocesseur) ou (None, None) si les fichiers .pkl sont absents."""
    mp, pp = MODELS_DIR / "best_model.pkl", MODELS_DIR / "preprocessor.pkl"
    if mp.exists() and pp.exists():
        return joblib.load(mp), joblib.load(pp)
    return None, None


@st.cache_data(show_spinner=False)
def load_reviews():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, keep_default_na=False)
        df["Statut"] = df["Recommended IND"].map({1: "Recommandé", 0: "Non recommandé"})
        return df
    return None


@st.cache_data(show_spinner=False)
def load_metrics():
    """Tableau des métriques du notebook 03 (evaluation_metrics.csv), sinon valeurs de secours."""
    for p in (ROOT / "notebooks" / "evaluation_metrics.csv", MODELS_DIR / "evaluation_metrics.csv",
              PROC_DIR / "evaluation_metrics.csv", ROOT / "evaluation_metrics.csv"):
        if p.exists():
            df = pd.read_csv(p)
            for c in df.columns[1:]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            return df, True
    return DEFAULT_METRICS.copy(), False


@st.cache_data(show_spinner=False)
def load_scores():
    """Scores de test de chaque modèle (générés par src/export_scores.py)."""
    p = MODELS_DIR / "test_scores.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    names = [str(n) for n in z["names"]]
    return {"y": z["y_true"].astype(int), "scores": {n: z[f"s{i}"].astype(float) for i, n in enumerate(names)}}


# ------------------------------------------------------------------ modèle : scores et explications
def unit_score(model, X):
    """Score dans [0, 1]. Pour un SVM linéaire : sigmoïde du score de décision (seuil 0,5 = frontière du SVM)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], True
    d = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-d)), False


@st.cache_resource(show_spinner=False)
def word_table() -> pd.DataFrame:
    """Poids de chaque variable du modèle linéaire : colonnes feature, group, weight."""
    model, pre = load_artifacts()
    names = pre.get_feature_names_out()
    coef = np.asarray(model.coef_).ravel()
    group = [n.split("__", 1)[0] for n in names]
    feat = [n.split("__", 1)[1] if "__" in n else n for n in names]
    return pd.DataFrame({"feature": feat, "group": group, "weight": coef})


def row_contributions(pre, model, row_df: pd.DataFrame):
    """Contribution de chaque variable (valeur × poids) pour un avis. Retourne (DataFrame, score de décision)."""
    X = pre.transform(row_df)
    x = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    coef = np.asarray(model.coef_).ravel()
    c = x * coef
    names = pre.get_feature_names_out()
    nz = np.nonzero(c)[0]
    df = pd.DataFrame({
        "group": [names[i].split("__", 1)[0] for i in nz],
        "feature": [names[i].split("__", 1)[1] if "__" in names[i] else names[i] for i in nz],
        "contribution": c[nz],
    })
    df["Origine"] = df["group"].map(GROUP_LABELS).fillna(df["group"])
    decision = float(c.sum() + float(np.asarray(model.intercept_).ravel()[0]))
    return df, decision


@st.cache_resource(show_spinner=False)
def review_word_weights() -> dict:
    """Dictionnaire mot -> poids pour les unigrammes du texte (sert à surligner l'avis)."""
    wt = word_table()
    sub = wt[(wt["group"] == "review_tfidf") & (~wt["feature"].str.contains(" "))]
    return dict(zip(sub["feature"], sub["weight"]))


def highlight_review(text: str, weights: dict, scale: float = None) -> str:
    """Surligne les mots de l'avis : vert = pousse vers « recommandé », rose = vers « non recommandé »."""
    if scale is None:
        vals = np.abs(np.array(list(weights.values()))) if weights else np.array([1.0])
        scale = float(np.percentile(vals, 99)) or 1.0
    out = []
    for tok in re.findall(r"[A-Za-z']+|[^A-Za-z']+", text):
        w = weights.get(tok.lower())
        if w is None or abs(w) < 0.05 * scale:
            out.append(esc(tok))
            continue
        a = min(abs(w) / scale, 1.0) * 0.55 + 0.12
        col = f"rgba(52,211,153,{a:.2f})" if w > 0 else f"rgba(255,77,141,{a:.2f})"
        out.append(f'<span class="hl" style="background:{col}" title="poids : {w:+.2f}">{esc(tok)}</span>')
    return "".join(out)
