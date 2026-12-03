import numpy as np

from sklearn.metrics import accuracy_score, f1_score
from itertools import combinations

# Chargement des predictions
data = np.load("data/test_predictions.npz")

y_test = data["y_test"]

predictions = {
    "Baseline": data["baseline"],
    "Random Forest": data["random_forest"],
    "XGBoost": data["xgboost"],
    "Neural Network": data["neural_network"]
}

# Parametres du bootstrap
n_bootstrap = 10000
n = len(y_test)

rng = np.random.default_rng(42)

# Comparaison de deux modeles
def paired_bootstrap(pred_a, pred_b):

    accuracy_diffs = []
    f1_diffs = []

    for _ in range(n_bootstrap):

        indices = rng.integers(0, n, size=n)

        y = y_test[indices]
        a = pred_a[indices]
        b = pred_b[indices]

        accuracy_diffs.append(
            accuracy_score(y, a)
            - accuracy_score(y, b)
        )

        f1_diffs.append(
            f1_score(y, a, average="macro")
            - f1_score(y, b, average="macro")
        )

    return (
        np.percentile(accuracy_diffs, [2.5, 97.5]),
        np.percentile(f1_diffs, [2.5, 97.5])
    )

# Comparaison de toutes les paires
for name_b, name_a in combinations(predictions, 2):

    print("\nComparaison :", name_a, "-", name_b)

    a = predictions[name_a]
    b = predictions[name_b]

    acc_gain = (
        accuracy_score(y_test, a)
        - accuracy_score(y_test, b)
    )

    f1_gain = (
        f1_score(y_test, a, average="macro")
        - f1_score(y_test, b, average="macro")
    )

    acc_ci, f1_ci = paired_bootstrap(a, b)

    print("Gain Accuracy :", round(acc_gain, 4))
    print("IC 95 % Accuracy :", acc_ci)

    print("Gain F1 macro :", round(f1_gain, 4))
    print("IC 95 % F1 macro :", f1_ci)

print("\nAnalyse bootstrap terminee !")