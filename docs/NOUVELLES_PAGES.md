# Pages supplémentaires et thème sombre de l'application

Toutes les pages sont désormais dans **le même menu latéral** de `src/app.py`, avec le même en-tête et le même style.

## Menu (16 pages)
Pages d'origine : Accueil, Prédiction en Direct, Performance des Modèles, Statistiques du Dataset, Découvertes Clés, Tests d'hypothèses.
Pages ajoutées : Dashboard Interactif, ROC & Confusion, Analyse d'un Avis, Comparaison des Modèles, Prédiction par Lot, Explorateur de Mots.
Pages d'ensemble et d'analyse : Ensemble Learning (avant les pages ajoutées), Analyse des erreurs, Recommandation Hybride.
Puis : À propos.

## Fichiers
| Fichier | Rôle |
|---|---|
| `src/ui_dark.py` | Thème sombre, animations, composants (compteurs animés, tableaux, graphiques Plotly) |
| `src/views/*.py` | Une vue par page ajoutée (fonction `render()` appelée par `app.py`) |
| `src/export_scores.py` | Génère `models/test_scores.npz` pour la page ROC & Confusion |
| `.streamlit/config.toml` | Thème Streamlit sombre |
| `src/app.py` | Menu étendu, tableaux et graphiques sombres, appel du thème |

## Installation
```bash
pip install plotly
python src/export_scores.py
streamlit run src/app.py
```

## Fichiers utilisés
`models/best_model.pkl`, `models/preprocessor.pkl`, `data/processed/reviews_clean.csv`, `notebooks/evaluation_metrics.csv`, `models/test_scores.npz`.

## Limites
- Le Linear SVC ne fournit pas de probabilités natives : les scores affichés sont une sigmoïde du score de décision.
- L'explication par les mots décrit le fonctionnement du modèle et non une relation de cause à effet.
- Le modèle n'a appris que sur des avis en anglais.
