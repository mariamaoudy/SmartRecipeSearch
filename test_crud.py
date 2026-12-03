from crud import add_recipe, get_recipe, delete_recipe
from connection import collection

recipe = {
    "name": "Test Delete SmartRecipe",
    "description": "A blueberry and coconut salad with cinnamon.",
    "ingredients": ["blueberry", "coconut", "cinnamon"],
    "servings": 2,
    "steps": ["Mix ingredients", "Serve"]
}

recipe_id = None

try:
    # TEST 1 : Ajouter une recette temporaire
    recipe_id = add_recipe(recipe)

    print("\nNombre de recettes avant suppression :",
          collection.count_documents({}))

    # TEST 2 : Supprimer la recette
    print("Suppression reussie :",
          delete_recipe(str(recipe_id)))

    # TEST 3 : Verifier que la recette a disparu
    print("Recherche apres suppression :",
          get_recipe(str(recipe_id)))

    # TEST 4 : Supprimer une recette inexistante
    print("Deuxieme suppression :",
          delete_recipe(str(recipe_id)))

    # TEST 5 : Identifiant invalide
    print("Identifiant invalide :",
          delete_recipe("abc"))

finally:
    if recipe_id is not None:
        collection.delete_one({"_id": recipe_id})

    print("Nombre de recettes restantes :",
          collection.count_documents({}))