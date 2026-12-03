import numpy as np
import joblib
import os

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix

# Chargement des donnees
data = np.load("data/ml_classification.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

# Creation du modele
model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=1.26,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# Entrainement
print("Entrainement en cours...")

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_val)

# Evaluation
print("\nResultats XGBoost Classifier :")
print("Accuracy :", accuracy_score(y_val, y_pred))
print("F1 macro :", f1_score(
    y_val, y_pred, average="macro"
))

print("\nMatrice de confusion :")
print(confusion_matrix(y_val, y_pred))

# Sauvegarde
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/xgboost_optimized.pkl")

print("\nModele sauvegarde avec succes !")