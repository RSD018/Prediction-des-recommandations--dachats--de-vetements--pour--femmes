"""Vue 2 : courbes ROC et matrices de confusion interactives (seuil de décision réglable en direct)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from ui_dark import AMBER, CYAN, GREEN, PINK, VIOLET, kpis, load_scores, md, section, page_header, show, style_fig


def render():
    """Affiche la page (appelée depuis app.py)."""
    page_header("ROC & Matrices de confusion", "📉", "Choisissez un modèle, déplacez le seuil de décision et "
               "observez en direct la matrice de confusion, les métriques et le point de fonctionnement sur la courbe ROC.")

    data = load_scores()
    if data is None:
        st.warning("Les scores de test des modèles ne sont pas encore exportés. Lancez une seule fois, depuis la racine du "
                   "projet, la commande suivante (elle ré-entraîne les modèles avec leurs hyperparamètres retenus) :")
        st.code("python src/export_scores.py", language="bash")
        st.caption("Elle crée le fichier `models/test_scores.npz`, lu ensuite par cette page.")
        return

    y, S = data["y"], data["scores"]
    names = list(S)


    # ------------------------------------------------------------------ calculs
    def confusion(s, t):
        p = (s >= t).astype(int)
        tp = int(((p == 1) & (y == 1)).sum())
        tn = int(((p == 0) & (y == 0)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        return tn, fp, fn, tp


    def metrics(tn, fp, fn, tp):
        n = tn + fp + fn + tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        prec0 = tn / (tn + fn) if tn + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f10 = 2 * prec0 * spec / (prec0 + spec) if prec0 + spec else 0.0
        den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = ((tp * tn) - (fp * fn)) / den if den else 0.0
        return dict(acc=(tp + tn) / n, prec=prec, rec=rec, spec=spec, f1=f1, f10=f10, macro=(f1 + f10) / 2, mcc=mcc)


    # ------------------------------------------------------------------ commandes
    section("🎚️ Réglages")
    c1, c2 = st.columns([1, 1.4])
    default_idx = names.index("Linear SVC") if "Linear SVC" in names else 0
    model = c1.selectbox("Modèle analysé", names, index=default_idx)
    shown = c2.multiselect("Modèles affichés sur la courbe ROC", names, default=names)

    st.session_state.setdefault("thr", 0.5)
    thr = st.slider("Seuil de décision : probabilité minimale pour prédire « recommandé »", 0.05, 0.95, step=0.01, key="thr")

    s = S[model]
    tn, fp, fn, tp = confusion(s, thr)
    m = metrics(tn, fp, fn, tp)
    fpr_all, tpr_all, _ = roc_curve(y, s)
    roc_auc = auc(fpr_all, tpr_all)

    kpis([
        dict(label="Accuracy", value=m["acc"] * 100, decimals=1, suffix=" %"),
        dict(label="F1 (classe recommandé)", value=m["f1"] * 100, decimals=1, suffix=" %"),
        dict(label="Rappel classe non recommandé", value=m["spec"] * 100, decimals=1, suffix=" %"),
        dict(label="F1 macro", value=m["macro"] * 100, decimals=1, suffix=" %"),
        dict(label="MCC", value=m["mcc"], decimals=3),
        dict(label="ROC-AUC", value=roc_auc, decimals=4),
    ])

    # ------------------------------------------------------------------ matrice + ROC
    left, right = st.columns(2)
    with left:
        z = [[tn, fp], [fn, tp]]
        row_tot = [tn + fp, fn + tp]
        text = [[f"<b>{z[i][j]:,}</b><br>{(z[i][j] / row_tot[i] * 100 if row_tot[i] else 0):.1f} % de la ligne".replace(",", " ")
                 for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(
            z=z, x=["Prédit : non recommandé", "Prédit : recommandé"], y=["Réel : non recommandé", "Réel : recommandé"],
            text=text, texttemplate="%{text}", showscale=False, xgap=4, ygap=4,
            colorscale=[[0, "#1B1230"], [1, PINK]], hovertemplate="%{y}<br>%{x}<br>%{z} avis<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        show(style_fig(fig, 400, f"Matrice de confusion : {model} (seuil {thr:.2f})"), key="roc_cm")

    with right:
        fig = go.Figure()
        for nm in shown:
            f_, t_, _ = roc_curve(y, S[nm])
            fig.add_trace(go.Scatter(x=f_, y=t_, mode="lines", name=f"{nm} (AUC {auc(f_, t_):.3f})",
                                     line=dict(width=4 if nm == model else 2), opacity=1.0 if nm == model else 0.55))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hasard", line=dict(color="#7F7399", dash="dash")))
        fpr_t = fp / (fp + tn) if fp + tn else 0.0
        tpr_t = tp / (tp + fn) if tp + fn else 0.0
        fig.add_trace(go.Scatter(x=[fpr_t], y=[tpr_t], mode="markers", name="Seuil courant",
                                 marker=dict(symbol="star", size=18, color=AMBER, line=dict(color="#fff", width=1.5)),
                                 hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra>seuil courant</extra>"))
        fig.update_xaxes(title="Taux de faux positifs")
        fig.update_yaxes(title="Taux de vrais positifs")
        show(style_fig(fig, 400, "Courbes ROC"), key="roc_curves")

    # ------------------------------------------------------------------ onglets d'analyse
    ths = np.linspace(0.02, 0.98, 97)
    sweep = [metrics(*confusion(s, t)) for t in ths]

    tabs = st.tabs(["Balayage du seuil", "Précision-Rappel", "Coût métier", "Comparer les modèles"])

    with tabs[0]:
        fig = go.Figure()
        for key, label, col in (("prec", "Précision (recommandé)", CYAN), ("rec", "Rappel (recommandé)", GREEN),
                                ("f1", "F1 (recommandé)", PINK), ("spec", "Rappel (non recommandé)", VIOLET),
                                ("macro", "F1 macro", AMBER)):
            fig.add_trace(go.Scatter(x=ths, y=[d[key] for d in sweep], mode="lines", name=label, line=dict(color=col, width=3)))
        fig.add_vline(x=thr, line_dash="dash", line_color="#fff")
        fig.update_xaxes(title="Seuil de décision")
        show(style_fig(fig, 400, "Évolution des métriques selon le seuil"), key="roc_sweep")
        md('<div class="glass">💡 Abaisser le seuil augmente le rappel de la classe « recommandé » mais laisse passer plus '
           "d'avis négatifs ; l'augmenter détecte mieux les avis non recommandés, au prix de fausses alertes.</div>")

    with tabs[1]:
        prec_c, rec_c, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec_c, y=prec_c, mode="lines", name=f"{model} (AP {ap:.3f})", line=dict(color=PINK, width=4)))
        fig.add_trace(go.Scatter(x=[m["rec"]], y=[m["prec"]], mode="markers", name="Seuil courant",
                                 marker=dict(symbol="star", size=18, color=AMBER, line=dict(color="#fff", width=1.5))))
        fig.update_xaxes(title="Rappel")
        fig.update_yaxes(title="Précision")
        show(style_fig(fig, 400, "Courbe précision-rappel"), key="roc_pr")

    with tabs[2]:
        st.caption("Donnez un coût à chaque type d'erreur : la page calcule le seuil qui minimise le coût total.")
        k1, k2 = st.columns(2)
        cost_fp = k1.slider("Coût d'un mécontentement non détecté (avis négatif prédit « recommandé »)", 1, 20, 5)
        cost_fn = k2.slider("Coût d'une fausse alerte (avis positif prédit « non recommandé »)", 1, 20, 1)
        costs = []
        for t in ths:
            _tn, _fp, _fn, _tp = confusion(s, t)
            costs.append(_fp * cost_fp + _fn * cost_fn)
        t_opt = float(ths[int(np.argmin(costs))])
        fig = go.Figure(go.Scatter(x=ths, y=costs, mode="lines", line=dict(color=CYAN, width=3), fill="tozeroy",
                                   fillcolor="rgba(34,211,238,.12)", name="Coût total"))
        fig.add_vline(x=thr, line_dash="dash", line_color="#fff")
        fig.add_vline(x=t_opt, line_dash="dot", line_color=AMBER)
        fig.update_xaxes(title="Seuil de décision")
        fig.update_yaxes(title="Coût total")
        show(style_fig(fig, 380, f"Coût total (optimum : seuil {t_opt:.2f})"), key="roc_cost")

        def _apply(v):
            st.session_state["thr"] = round(min(0.95, max(0.05, float(v))), 2)

        st.button(f"Appliquer le seuil optimal ({t_opt:.2f})", on_click=_apply, args=(t_opt,), key="apply_opt")

    with tabs[3]:
        rows = []
        for nm in names:
            a = metrics(*confusion(S[nm], thr))
            f_, t_, _ = roc_curve(y, S[nm])
            rows.append((nm, a["acc"], a["f1"], a["spec"], a["macro"], auc(f_, t_)))
        rows.sort(key=lambda r: -r[4])
        fig = go.Figure()
        for label, idx, col in (("Accuracy", 1, CYAN), ("F1 (recommandé)", 2, PINK), ("Rappel (non recommandé)", 3, VIOLET),
                                ("F1 macro", 4, AMBER)):
            fig.add_trace(go.Bar(x=[r[0] for r in rows], y=[r[idx] for r in rows], name=label, marker_color=col))
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, 1.05])
        show(style_fig(fig, 400, f"Modèles comparés au seuil {thr:.2f}"), key="roc_cmp")
