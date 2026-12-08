# Projet LaTeX — Rapport Data Mining

Le document LaTeX initial a été organisé en plusieurs fichiers afin de faciliter
la lecture, la modification et le travail collaboratif. Le contenu du rapport
a été conservé ; seules les parties ont été déplacées dans des fichiers séparés.

## Structure

```text
projet_latex_data_mining/
├── main.tex
├── preambule.tex
├── frontmatter/
│   └── pages_initiales.tex
├── chapitres/
│   ├── 01_introduction.tex
│   ├── 02_cadre_theorique.tex
│   ├── 03_jeu_de_donnees.tex
│   ├── 04_organisation_projet.tex
│   ├── 05_exploration_nettoyage.tex
│   ├── 06_pretraitement.tex
│   ├── 07_modelisation.tex
│   ├── 08_resultats_evaluation.tex
│   ├── 09_application_streamlit.tex
│   ├── 10_discussion_perspectives.tex
│   ├── 11_conclusion.tex
│   └── references.tex
└── annexes/
    ├── A1_reproduction.tex
    ├── A2_derivation_metriques.tex
    └── A3_glossaire.tex
```

## Compilation

Placez-vous dans le dossier du projet, puis exécutez :

```bash
pdflatex main.tex
pdflatex main.tex
```

Ou, si `latexmk` est installé :

```bash
latexmk -pdf main.tex
```

La compilation doit être lancée depuis le dossier qui contient `main.tex`.
Les fichiers auxiliaires (`.aux`, `.toc`, `.lof`, `.lot`, `.out`, `.log`, PDF)
seront générés dans ce dossier.

## Overleaf

1. Créez un nouveau projet Overleaf.
2. Importez le ZIP complet.
3. Vérifiez que `main.tex` est le document principal (Menu → Main document).
4. Compilez avec pdfLaTeX.

## Remarque

Le rapport original est autonome : les figures sont dessinées avec TikZ/pgfplots.
Il n'y avait donc pas de dossier d'images externe à déplacer. Les données,
notebooks et scripts Python cités dans le rapport ne sont pas inclus dans le
fichier source LaTeX fourni ; ce ZIP contient uniquement le projet du rapport.


## Mise à jour après audit du dépôt GitHub

Trois chapitres ont été ajoutés à partir des notebooks et exports du dépôt :
- `12_ensemble_learning.tex` : AdaBoost, XGBoost, Soft Voting et Gradient Boosting ;
- `13_analyse_erreurs.tex` : matrices de confusion exactes, métriques par classe et diagnostic des erreurs ;
- `14_nlp_recommandation_hybride.tex` : représentations textuelles, extraction de taille, sentiment et prototype de recommandation hybride.

Le chapitre Streamlit a été actualisé pour décrire les dix pages principales de `src/app.py`. La discussion, la conclusion et l'annexe de reproduction ont également été révisées. Les figures expérimentales utiles ont été copiées dans `figures/`.

Les résultats NLP du nouveau chapitre sont repris du fichier `reports/nlp_hybrid_results.csv` fourni dans l'archive du dépôt. Ils peuvent différer légèrement des valeurs arrondies présentées dans le README GitHub ; le rapport privilégie ici le tableau CSV exporté.


## État de compilation de cette version

Le fichier `main.tex` a été compilé avec pdfLaTeX en plusieurs passes. La compilation finale s'est terminée avec le code retour 0 ; les références croisées et les étiquettes de tableaux ont été résolues. Les avertissements typographiques mineurs de la police Times peuvent encore apparaître, mais ils ne bloquent pas la génération du PDF.
