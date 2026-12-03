import pandas as pd
#charger les donnees
df= pd.read_csv("data/recipes_w_search_terms.csv")
print("avant nettoyage:", len(df))

#supprimer les descriptions manquantes
df= df.dropna(subset=["description"])

#supprimer les espaces inutiles
df["description"]= df["description"].str.strip()

#supprimer les descriptions vides
df=df[df["description"]!=""]

#supprimer les identifiants en double
df=df.drop_duplicates(subset=["id"])
print("Apres le nettoyage:",len(df))

#selectionner les 8000 recettes aleatoirement 
df=df.sample(n=8000, random_state=42)

#reinitialiser les indices
df=df.reset_index(drop=True)
#enregistrer notre echantillon
df.to_csv("data/recipes_clean.csv", index=False)
print("Dimensions finales:", df.shape)
print("Nettoyage et echantillonnage terminés!")
