from bson import ObjectId
from bson.errors import InvalidId
from connection import collection
from sentence_transformers import SentenceTransformer

#charger le modele
model= SentenceTransformer("all-MiniLM-L6-v2")

def find_similar_recipes(embedding):

    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "embedding",
                "queryVector": embedding,
                "numCandidates": 100,
                "limit": 3
            }
        },
        {
            "$project": {
                "name": 1,
                "description": 1,
                "score": {
                    "$meta": "vectorSearchScore"
                }
            }
        }
    ]

    results = list(collection.aggregate(pipeline))
    return results

def check_duplicate(embedding, threshold=0.95):
    results = find_similar_recipes(embedding)

    if results and results[0]["score"] >= threshold:
        return results[0]

    return None

#fonction pour ajouter une recette
def add_recipe(recipe, allow_duplicate=False):

    recipe = recipe.copy()

    # Validation du nom
    if not recipe.get("name", "").strip():
        raise ValueError("Le nom est obligatoire.")

    # Validation de la description
    if not recipe.get("description", "").strip():
        raise ValueError("La description est obligatoire.")

    # Validation des portions
    try:
        recipe["servings"] = int(recipe.get("servings", 0))
    except (ValueError, TypeError):
        raise ValueError("Nombre de portions invalide.")

    if recipe["servings"] <= 0:
        raise ValueError("Les portions doivent etre positives.")

    # Generation du vecteur
    embedding = model.encode(
        recipe["description"]
    ).tolist()

    # Verification des doublons potentiels
    duplicate = check_duplicate(embedding)

    if duplicate and not allow_duplicate:
        raise ValueError(
            f"Recette similaire existante : "
            f"{duplicate['name']}"
        )

    # Ajout du vecteur
    recipe["embedding"] = embedding

    # Insertion dans MongoDB
    result = collection.insert_one(recipe)

    print("Recette ajoutee avec succes !")

    return result.inserted_id

# fonction pour rechercher une recette avec id
def get_recipe(recipe_id):

    try:
        recipe_id = ObjectId(recipe_id)

    except (InvalidId, TypeError):
        return None

    recipe = collection.find_one(
        {"_id": recipe_id},
        {"embedding": 0}
    )

    return recipe
def get_recipes_by_servings(servings, limit=10):

    servings = int(servings)

    if servings <= 0:
        raise ValueError("Nombre de portions invalide.")

    recipes = collection.find(
        {"servings": servings},
        {"embedding": 0}
    ).limit(limit)

    return list(recipes)

# Fonction pour modifier une recette
def update_recipe(recipe_id, updates):

    # Verifier l'identifiant
    try:
        recipe_id = ObjectId(recipe_id)
    except (InvalidId, TypeError):
        return False

    updates = dict(updates)

    # Verifier les champs autorises
    allowed_fields = [
        "name", "description", "ingredients",
        "servings", "steps", "tags"
    ]

    if not updates or any(
        field not in allowed_fields for field in updates
    ):
        raise ValueError("Modification invalide.")

    # Verifier le nombre de portions
    if "servings" in updates:
        updates["servings"] = int(updates["servings"])

        if updates["servings"] <= 0:
            raise ValueError("Nombre de portions invalide.")

    # Recalculer le vecteur si la description change
    if "description" in updates:

        description = updates["description"].strip()

        if not description:
            raise ValueError("Description obligatoire.")

        updates["description"] = description
        embedding = model.encode(description)
        updates["embedding"] = embedding.tolist()

    # Modifier la recette dans MongoDB
    result = collection.update_one(
        {"_id": recipe_id},
        {"$set": updates}
    )

    return result.matched_count > 0

#fonction pour supprimer une recette
def delete_recipe(recipe_id):

    # Verifier la validite de l'identifiant
    try:
        recipe_id = ObjectId(recipe_id)

    except (InvalidId, TypeError):
        return False

    # Supprimer la recette dans MongoDB
    result = collection.delete_one(
        {"_id": recipe_id}
    )

    return result.deleted_count > 0

