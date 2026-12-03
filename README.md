# SmartRecipeSearch

## Présentation du projet

SmartRecipeSearch est une application intelligente de recherche
et de gestion de recettes culinaires utilisant MongoDB Atlas,
la recherche vectorielle et le Machine Learning.

## Fonctionnalités

- Recherche sémantique de recettes.
- Filtrage par nombre de portions.
- Ajout, consultation, modification et suppression de recettes.
- Génération automatique des embeddings.
- Détection des doublons.
- Prédiction de la catégorie de durée des recettes.
- Interface web interactive avec Streamlit.

## Technologies utilisées

- Python
- MongoDB Atlas
- MongoDB Compass
- Sentence Transformers
- Scikit-learn
- XGBoost
- PyTorch
- Streamlit
- Pandas
- NumPy
- Matplotlib

## Jeu de données

Le projet utilise le dataset Food.com Recipes with Search Terms
and Tags, disponible sur Kaggle.

- Nombre initial de recettes : 494 963
- Échantillon sélectionné : 8 000 recettes
- Nombre de recettes utilisées pour le ML : 7 528
- Dimensions des embeddings : 384
- Modèle d'encodage : all-MiniLM-L6-v2

## Machine Learning

Trois modèles de classification ont été entraînés et évalués :

- Random Forest
- XGBoost
- Neural Network

La classification distingue deux catégories :

- Classe 1 : recette rapide (30 minutes ou moins).
- Classe 0 : recette non rapide.

### Résultats sur les données de test

| Modèle | Accuracy | F1 macro |
|---|---:|---:|
| Baseline | 55,84 % | 35,83 % |
| Random Forest | 61,95 % | 60,50 % |
| XGBoost | 62,57 % | 62,06 % |
| Neural Network | 62,83 % | 62,05 % |

XGBoost a été retenu pour son F1 macro sur les données
de validation.

Une analyse Bootstrap a également été réalisée.
Les différences entre les trois modèles ne sont pas
statistiquement significatives.

## Installation

Créer un environnement virtuel :

```bash
python3 -m venv venv
source venv/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

Configurer la connexion MongoDB dans un fichier .env.

## Lancement de l'application

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m streamlit run app.py
```

## Limites

- La prédiction repose uniquement sur la description.
- Le modèle prédit une catégorie et non une durée exacte.
- Les catégories de durée proviennent des tags du dataset.
- Les prédictions peuvent être incorrectes.

## Conclusion

SmartRecipeSearch combine une base de données NoSQL,
la recherche vectorielle et le Machine Learning pour
proposer une application intelligente de gestion
et de recherche de recettes culinaires.
