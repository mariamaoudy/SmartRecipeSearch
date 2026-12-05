
# SmartRecipeSearch

## Présentation du projet

SmartRecipeSearch est une application intelligente de recherche
et de gestion de recettes culinaires combinant une base de
données NoSQL, la recherche vectorielle et le Machine Learning.

L'objectif est de permettre aux utilisateurs de rechercher
des recettes selon leur signification sémantique et de prédire
leur catégorie de durée de préparation.

## Fonctionnalités

- Recherche sémantique de recettes.
- Filtrage selon le nombre de portions.
- Affichage du score de similarité.
- Ajout de recettes avec détection des doublons.
- Consultation des recettes.
- Modification des recettes.
- Suppression des recettes.
- Recalcul des embeddings après modification.
- Prédiction de la catégorie de durée.
- Interface utilisateur interactive avec Streamlit.

## Technologies utilisées

- Python
- MongoDB Atlas
- MongoDB Compass
- Atlas Vector Search
- Sentence Transformers
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Streamlit
- Git et GitHub

## Jeu de données

Le projet utilise le dataset Food.com Recipes with Search Terms
and Tags, disponible sur Kaggle.

- Nombre initial de recettes : 494 963
- Échantillon sélectionné : 8 000 recettes
- Nombre de recettes utilisées pour le ML : 7 528
- Nombre de dimensions des embeddings : 384
- Modèle d'encodage : all-MiniLM-L6-v2

Le nettoyage consiste notamment à supprimer les descriptions
manquantes ou vides et les identifiants dupliqués.

Un échantillonnage aléatoire avec une graine fixe permet
de sélectionner les 8 000 recettes.

## Recherche vectorielle

Les descriptions des recettes sont transformées en vecteurs
de 384 dimensions avec Sentence Transformers.

Les embeddings sont enregistrés dans MongoDB Atlas.

La recherche repose sur la similarité cosinus et permet
de retrouver des recettes sémantiquement proches de la
requête de l'utilisateur.

Un filtre supplémentaire permet de sélectionner les recettes
selon le nombre de portions.

La configuration de l'index est disponible dans le fichier
`vector_index.json`.

## Machine Learning

Trois modèles de classification ont été entraînés et optimisés :

- Random Forest
- XGBoost
- Neural Network

Une Baseline fondée sur la classe majoritaire est également
utilisée comme référence.

La classification distingue deux catégories :

- Classe 1 : recette rapide (30 minutes ou moins).
- Classe 0 : recette non rapide.

Les classes sont construites à partir des tags de durée
du dataset. Les recettes dont les tags de durée sont absents
ou ambigus sont exclues de la classification.

### Répartition des données

| Ensemble | Nombre de recettes |
|---|---:|
| Entraînement | 5 269 |
| Validation | 1 129 |
| Test | 1 130 |
| Total | 7 528 |

### Résultats sur les données de test

| Modèle | Accuracy | F1 macro |
|---|---:|---:|
| Baseline | 55,84 % | 35,83 % |
| Random Forest | 61,95 % | 60,50 % |
| XGBoost | 62,57 % | 62,06 % |
| Neural Network | 62,92 % | 61,85 % |

XGBoost a été retenu pour son F1 macro sur les données
de validation.

### Graphiques

![Accuracy](results/accuracy.png)

![F1 macro](results/f1_macro.png)

## Analyse statistique Bootstrap

Une analyse Bootstrap avec des intervalles de confiance
à 95 % a été réalisée pour comparer les performances.

Les trois modèles présentent une amélioration statistiquement
significative par rapport à la Baseline.

Cependant, les différences entre les trois modèles ne sont
pas statistiquement significatives.

## Installation

Cloner le dépôt :

```bash
git clone https://github.com/mariamaoudy/SmartRecipeSearch.git
cd SmartRecipeSearch
```

Créer un environnement virtuel :

```bash
python3 -m venv venv
source venv/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

## Configuration de MongoDB

Créer un cluster MongoDB Atlas et configurer les accès.

Créer la base de données et la collection suivantes :

- Base de données : smart_recipe
- Collection : recipes
- Index vectoriel : vector_index

Copier le fichier de configuration :

```bash
cp .env.example .env
```

Renseigner les informations de connexion MongoDB dans
le fichier `.env`.

Ce fichier contient des informations confidentielles et
ne doit pas être publié sur GitHub.

## Préparation des données

Créer le dossier data :

```bash
mkdir -p data
```

Télécharger le dataset original depuis Kaggle et placer
le fichier `recipes_w_search_terms.csv` dans le dossier data.

Exécuter le nettoyage :

```bash
python clean_data.py
```

Importer le fichier `data/recipes_clean.csv` dans la
collection recipes avec MongoDB Compass.

Générer les embeddings :

```bash
python generate_embeddings.py
```

Créer ensuite un index de type Vector Search nommé
`vector_index` dans MongoDB Atlas en utilisant la configuration
du fichier `vector_index.json`.

Attendre que l'index soit prêt et interrogeable.

## Reproduction des expériences ML

Préparer les données de classification :

```bash
python prepare_ml.py
```

Entraîner les trois modèles :

```bash
python train_random_forest.py
python train_xgboost.py
python train_neural_network.py
```

Évaluer les modèles :

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python evaluate_models.py
```

Exécuter l'analyse statistique :

```bash
python bootstrap_analysis.py
```

Générer les graphiques :

```bash
python plot_results.py
```

Les modèles optimisés sont également disponibles dans
le dossier models.

## Lancement de l'application

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m streamlit run app.py
```

L'application est accessible à l'adresse :

http://localhost:8501

## Structure du projet

```text
SmartRecipeSearch/
├── data/
├── models/
├── results/
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── analyze_tags.py
├── app.py
├── bootstrap_analysis.py
├── clean_data.py
├── connection.py
├── crud.py
├── evaluate_models.py
├── explore_data.py
├── generate_embeddings.py
├── plot_results.py
├── prepare_ml.py
├── requirements.txt
├── test_crud.py
├── train_neural_network.py
├── train_random_forest.py
├── train_xgboost.py
├── vector_index.json
├── vector_search.py
└── README.md
```

Le dossier data, l'environnement virtuel et le fichier
.env sont exclus du dépôt GitHub.

## Limites du projet

- La prédiction repose uniquement sur la description.
- Le modèle prédit une catégorie et non une durée exacte.
- Les catégories de durée proviennent des tags du dataset.
- Les prédictions peuvent être incorrectes.
- La recherche dépend de la qualité des descriptions.
- La détection des doublons par similarité peut produire
  des faux positifs.
- L'actualisation de l'index vectoriel peut prendre du temps.
- Une connexion Internet est nécessaire pour MongoDB Atlas.

## Conclusion

SmartRecipeSearch combine une base de données NoSQL,
la recherche vectorielle et le Machine Learning pour
proposer une application intelligente de gestion et
de recherche de recettes culinaires.
