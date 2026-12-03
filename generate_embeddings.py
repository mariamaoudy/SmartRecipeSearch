from sentence_transformers import SentenceTransformer
from connection import collection
from pymongo import UpdateOne

# Charger le modele
model = SentenceTransformer("all-MiniLM-L6-v2")

# Recuperer les recettes non vectorisees
recipes = list(collection.find(
    {"embedding": {"$exists": False}},
    {"description": 1}
))

print("Recettes a vectoriser :", len(recipes))

# Traiter les recettes par groupes de 100
batch_size = 100

for i in range(0, len(recipes), batch_size):

    batch = recipes[i:i + batch_size]

    descriptions = [recipe["description"] for recipe in batch]

    # Generer les vecteurs
    embeddings = model.encode(descriptions)

    operations = []

    for recipe, embedding in zip(batch, embeddings):

        operations.append(
            UpdateOne(
                {"_id": recipe["_id"]},
                {"$set": {"embedding": embedding.tolist()}}
            )
        )

    # Enregistrer les vecteurs dans MongoDB
    collection.bulk_write(operations)

    print(f"Progression : {i + len(batch)}/{len(recipes)}")

print("Vectorisation terminee !")