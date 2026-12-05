from sentence_transformers import SentenceTransformer
from connection import collection

# Charger le modele
model = SentenceTransformer("all-MiniLM-L6-v2")


def search_recipes(query, servings=None, limit=5):

    # Verifier la recherche
    if not query.strip():
        raise ValueError("Recherche obligatoire.")

    # Transformer la recherche en vecteur
    query_vector = model.encode(query).tolist()

    # Configuration de la recherche vectorielle
    vector_search = {
        "index": "vector_index",
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": limit * 20,
        "limit": limit
    }

    # Ajouter le filtre par portions si necessaire
    if servings is not None:
        servings = int(servings)

        if servings <= 0:
            raise ValueError("Nombre de portions invalide.")

        vector_search["filter"] = {
            "servings": servings
        }

    # Construire le pipeline
    pipeline = [
        {
            "$vectorSearch": vector_search
        },
        {
            "$project": {
                "_id": 1,
                "name": 1,
                "description": 1,
                "servings": 1,
                "steps":1,
                "ingredients":1,
                "score": {
                    "$meta": "vectorSearchScore"
                }
            }
        }
    ]

    results= list(collection.aggregate(pipeline))
    return[
        recipe for recipe in results
        if recipe["score"]>= 0.70
    ]


# Tester la recherche dans le terminal
if __name__ == "__main__":

    query = input("Quelle recette recherchez-vous ? ")

    portions = input(
        "Nombre de portions (Entree pour ignorer) : "
    )

    servings = int(portions) if portions.strip() else None

    results = search_recipes(query, servings)

    for recipe in results:
        print("\nNom :", recipe["name"])
        print("Description :", recipe["description"])
        print("Portions :", recipe.get("servings"))
        print("Score :", round(recipe["score"], 4))