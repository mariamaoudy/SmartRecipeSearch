import time
from crud import add_recipe, update_recipe, delete_recipe
from vector_search import search_recipes
from connection import collection

query = "Spicy chicken with mango and coconut sauce"

recipe = {
    "name": "TEST Actualisation Index",
    "description": query,
    "ingredients": ["chicken", "mango", "coconut"],
    "steps": ["Mix and cook"],
    "servings": 4
}


def find_score():
    results = search_recipes(query, limit=5)

    for result in results:
        if str(result["_id"]) == str(recipe_id):
            return result["score"]

    return None


def wait_for_index(condition, start):
    while time.perf_counter() - start < 120:
        score = find_score()
        elapsed = time.perf_counter() - start

        print(f"Temps : {elapsed:.2f} s | Score : {score}")

        if condition(score):
            print(f"Changement observé après {elapsed:.2f} s")
            return

        time.sleep(1)

    print("Changement non observé après 120 secondes.")


initial_count = collection.count_documents({})
recipe_id = add_recipe(recipe, allow_duplicate=True)

try:
    print("\n=== 1. AJOUT ===")
    print("Identifiant :", recipe_id)

    wait_for_index(
        lambda score: score is not None,
        time.perf_counter()
    )

    initial_score = find_score()
    print("Score initial :", initial_score)

    if initial_score is None:
        raise RuntimeError("Recette absente de l'index.")

    print("\n=== 2. MODIFICATION ===")

    start = time.perf_counter()

    update_recipe(str(recipe_id), {
        "description": "Chocolate cake with vanilla frosting"
    })

    wait_for_index(
        lambda score: score is None
        or abs(score - initial_score) > 0.01,
        start
    )    
    query = "Chocolate cake with vanilla frosting"

    print("\n=== RECHERCHE APRES MODIFICATION ===")

    wait_for_index(
        lambda score: score is not None,
        time.perf_counter()
    )

    score_before_delete = find_score()
    print("Score avant suppression :", score_before_delete)

    if score_before_delete is None:
        raise RuntimeError("Recette absente avant suppression.")

    

    print("\n=== 3. SUPPRESSION ===")

    start = time.perf_counter()
    delete_recipe(str(recipe_id))

    wait_for_index(
        lambda score: score is None,
        start
    )

    print("Document supprimé de MongoDB :",
          collection.find_one({"_id": recipe_id}) is None)

finally:
    collection.delete_one({"_id": recipe_id})

    print("\n=== 4. VERIFICATION FINALE ===")
    print("Nombre initial :", initial_count)
    print("Nombre final :", collection.count_documents({}))