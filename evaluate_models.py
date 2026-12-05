import numpy as np
import joblib

from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix

# Chargement des donnees
data = np.load("data/ml_classification.npz")

X_test = data["X_test"]
y_test = data["y_test"]
y_train = data["y_train"]

# Modele de reference
majority_class = Counter(y_train).most_common(1)[0][0]

predictions = {
    "Baseline": np.full(len(y_test), majority_class)
}

# Chargement des modeles retenus
models = {
    "Random Forest": joblib.load(
        "models/random_forest_optimized.pkl"
    ),
    "XGBoost": joblib.load(
        "models/xgboost_optimized.pkl"
    ),
    "Neural Network": joblib.load(
        "models/neural_network_optimized.pkl"
    )
}

# Predictions sur le test
for name, model in models.items():
    predictions[name] = model.predict(X_test)

# Evaluation finale
for name, y_pred in predictions.items():

    print("\nModele :", name)

    print("Accuracy :", accuracy_score(y_test, y_pred))

    print("F1 macro :", f1_score(
        y_test, y_pred, average="macro"
    ))

    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))

# Sauvegarde des predictions pour le bootstrap
np.savez(
    "data/test_predictions.npz",
    y_test=y_test,
    baseline=predictions["Baseline"],
    random_forest=predictions["Random Forest"],
    xgboost=predictions["XGBoost"],
    neural_network=predictions["Neural Network"]
)

print("\nEvaluation finale terminee !")