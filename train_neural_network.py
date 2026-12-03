import numpy as np
import joblib
import os

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix

# Chargement des donnees
data = np.load("data/ml_classification.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

# Creation du reseau de neurones
model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation="relu",
    solver="adam",
    alpha=0.01,
    batch_size=64,
    learning_rate_init=0.0005,
    max_iter=300,
    early_stopping=True,
    n_iter_no_change=20,
    random_state=42
)

# Entrainement
print("Entrainement en cours...")

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_val)

# Evaluation
print("\nResultats Neural Network :")
print("Accuracy :", accuracy_score(y_val, y_pred))
print("F1 macro :", f1_score(
    y_val, y_pred, average="macro"
))

print("\nMatrice de confusion :")
print(confusion_matrix(y_val, y_pred))

# Sauvegarde
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/neural_network_optimized.pkl")

print("\nModele sauvegarde avec succes !")