import numpy as np
import ast

from connection import collection
from sklearn.model_selection import train_test_split
from collections import Counter

# Tags des recettes rapides
quick_tags = {
    "15-minutes-or-less",
    "30-minutes-or-less"
}

# Tags des recettes non rapides
slow_tags = {
    "60-minutes-or-less",
    "4-hours-or-less"
}

duration_tags = quick_tags | slow_tags

# Recuperation des recettes depuis MongoDB
recipes = list(collection.find(
    {},
    {"_id": 1, "embedding": 1, "tags": 1}
))

recipes.sort(key=lambda r: r["_id"])

X = []
y = []
excluded = 0

# Construction de la variable cible
for recipe in recipes:

    tags = recipe.get("tags") or []

    if isinstance(tags, str):
        tags = ast.literal_eval(tags)

    found = set(tags) & duration_tags

    # Exclusion des recettes ambigues
    if len(found) != 1:
        excluded += 1
        continue

    # Recuperation du vecteur
    X.append(recipe["embedding"])

    # Attribution de la classe
    if found & quick_tags:
        y.append(1)
    else:
        y.append(0)

# Conversion en tableaux NumPy
X = np.array(X)
y = np.array(y)

print("Nombre total de recettes :", len(recipes))
print("Recettes exclues :", excluded)
print("Recettes retenues :", len(y))
print("Distribution des classes :", Counter(y))
print("Dimensions de X :", X.shape)
print("Dimensions de y :", y.shape)

# Decoupage : 70 % entrainement et 30 % temporaire
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Decoupage : 15 % validation et 15 % test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nEntrainement :", X_train.shape)
print("Validation :", X_val.shape)
print("Test :", X_test.shape)

# Modele de reference : classe majoritaire
majority_class = Counter(y_train).most_common(1)[0][0]

baseline_accuracy = np.mean(y_val == majority_class)

print("Classe majoritaire :", majority_class)
print("Accuracy de reference (validation) :", baseline_accuracy)

# Sauvegarde des donnees
np.savez(
    "data/ml_classification.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test
)

print("\nPreparation des donnees terminee !")