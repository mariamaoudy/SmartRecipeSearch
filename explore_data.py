import pandas as pd
df= pd.read_csv("data/recipes_w_search_terms.csv")
print("Les colonnes:")
print(df.columns.tolist())

print("\n Les dimensions:")
print(df.shape)

print("\nLes types de données:")
print(df.dtypes)

print("\nLes valeurs manquantes:")
print(df.isnull().sum())

#analyse aprofondie des descriptions

print("\n--- Analyse des descriptions---")
n=len(df)
manquantes= df["description"].isna().sum()
print(f"Descriptions manquantes:{manquantes} sur {n}({manquantes/ n:.1%})")

#detecter les descriptions vides ou manquantes
descriptions=df["description"].fillna("").str.strip()
vides= (descriptions == "").sum()
print("Descriptions vides ou manquantes:",vides)

#longueur des descriptions non vides
longueurs= descriptions[ descriptions!= ""].str.len()
print("\n Statistiques de longueurs:")
print(longueurs.describe())

