import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix

# Chargement des donnees
data = np.load("data/ml_classification.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

# Creation du modele
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Entrainement
print("Entrainement en cours...")

model.fit(X_train, y_train)

# Predictions sur la validation
y_pred = model.predict(X_val)

# Evaluation du modele
accuracy = accuracy_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred, average="macro")

print("\nResultats Random Forest Classifier :")
print("Accuracy :", accuracy)
print("F1 macro :", f1)

print("\nMatrice de confusion :")
print(confusion_matrix(y_val, y_pred))

# Sauvegarde du modele
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_optimized.pkl"
)

print("\nModele sauvegarde avec succes !")