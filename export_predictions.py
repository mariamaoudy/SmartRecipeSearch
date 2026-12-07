import numpy as np
import pandas as pd

# Charger les prédictions enregistrées
data = np.load("data/test_predictions.npz")

# Construire le tableau des prédictions
df = pd.DataFrame({
    "Observation": range(1, len(data["y_test"]) + 1),
    "Classe_reelle": data["y_test"],
    "Baseline": data["baseline"],
    "Random_Forest": data["random_forest"],
    "XGBoost": data["xgboost"],
    "Neural_Network": data["neural_network"]
})

# Exporter le tableau au format CSV
df.to_csv("results/test_predictions.csv", index=False)

# Vérifier le résultat
print(df.head(10))
print("\nNombre d'observations :", len(df))
print("Nombre de colonnes :", len(df.columns))
print("Exportation réussie !")