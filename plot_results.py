import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.metrics import accuracy_score, f1_score

data = np.load("data/test_predictions.npz")

y_test = data["y_test"]

predictions = {
    "Baseline": data["baseline"],
    "Random Forest": data["random_forest"],
    "XGBoost": data["xgboost"],
    "Neural Network": data["neural_network"]
}

names = list(predictions.keys())

accuracy = [
    accuracy_score(y_test, p)
    for p in predictions.values()
]

f1 = [
    f1_score(y_test, p, average="macro")
    for p in predictions.values()
]

os.makedirs("results", exist_ok=True)

# Graphique Accuracy
plt.figure(figsize=(9, 5))
bars = plt.bar(names, accuracy)
plt.bar_label(bars, fmt="%.4f")
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Comparaison des modeles - Accuracy")
plt.tight_layout()
plt.savefig("results/accuracy.png", dpi=300)
plt.close()

# Graphique F1 macro
plt.figure(figsize=(9, 5))
bars = plt.bar(names, f1)
plt.bar_label(bars, fmt="%.4f")
plt.ylim(0, 1)
plt.ylabel("F1 macro")
plt.title("Comparaison des modeles - F1 macro")
plt.tight_layout()
plt.savefig("results/f1_macro.png", dpi=300)
plt.close()

print("Graphiques sauvegardes avec succes !")