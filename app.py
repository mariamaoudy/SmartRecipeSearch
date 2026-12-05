import joblib 
import ast 
from sentence_transformers import SentenceTransformer
from connection import collection 
import re 
from crud import add_recipe, get_recipe, update_recipe, delete_recipe
import streamlit as st
from vector_search import search_recipes
# Configuration de la page
st.set_page_config(
    page_title="SmartRecipeSearch",
    page_icon="🍽️",
    layout="wide"
)
@st.cache_resource
def load_models():

    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    classifier = joblib.load(
        "models/xgboost_optimized.pkl"
    )

    return encoder, classifier

# Titre de l'application
st.title("🍽️ SmartRecipeSearch")

st.write("Votre moteur de recherche intelligent de recettes")

# Menu de navigation
menu = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Recherche de recettes",
        "Ajouter une recette",
        "Consulter une recette",
        "Modifier une recette",
        "Supprimer une recette",
        "Prédiction de durée"
    ]
)
def format_list(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value

    if isinstance(value, list):
        return "\n".join(str(item) for item in value)

    return str(value) if value is not None else ""
# Page d'accueil
if menu == "Accueil":

    st.header("Bienvenue dans votre cuisine intelligente")

    st.markdown(
        "Découvrez de nouvelles recettes grâce "
        "à l'intelligence artificielle."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Recettes disponibles",
                collection.count_documents({}))

    col2.metric("Dimensions vectorielles", 384)

    col3.metric("Modèles ML évalués", 3)

    st.divider()

    st.subheader("Explorez nos fonctionnalités")

    st.markdown("""
    ### 🔍 Recherche intelligente
    Trouvez des recettes selon vos envies.

    ### 📖 Gestion des recettes
    Ajoutez, consultez, modifiez et supprimez vos recettes.

    ### ⏱️ Prédiction de durée
    Estimez la rapidité d'une recette grâce à XGBoost.
    """)

    st.divider()

    st.caption(
        "SmartRecipeSearch | MongoDB Atlas • "
        "Machine Learning • Streamlit"
    )
elif menu == "Recherche de recettes":

    st.header("Recherche intelligente de recettes")

    # Vérifier la disponibilité de l'index vectoriel
    try:
        indexes = list(
            collection.list_search_indexes("vector_index")
        )

        available = any(
            index.get("queryable", False)
            for index in indexes
        )

    except Exception:
        available = False

    if available:
        st.success("Recherche vectorielle disponible")
    else:
        st.error("Recherche vectorielle indisponible")

    st.caption("Seuil de pertinence : 0,70")

    query = st.text_input(
        "Quelle recette recherchez-vous ?"
    )

    servings = st.number_input(
        "Nombre de portions (0 pour ignorer)",
        min_value=0,
        value=0,
        step=1
    )

    # Conserver les résultats
    if "search_results" not in st.session_state:
        st.session_state.search_results = None

    if st.button("Rechercher", disabled=not available):

        st.session_state.search_results = None

        if not query.strip():
            st.warning("Veuillez saisir une recherche.")

        else:
            try:
                with st.spinner("Recherche en cours..."):
                    st.session_state.search_results = search_recipes(
                        query,
                        servings if servings > 0 else None
                    )

            except Exception:
                st.error("Impossible d'effectuer la recherche.")

    results = st.session_state.search_results

    if results is not None:

        if results:

            st.success(f"{len(results)} recettes pertinentes trouvées")

            for recipe in results:

                with st.container(border=True):

                    st.subheader(recipe["name"])
                    st.write(recipe["description"])

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Portions",
                        recipe["servings"]
                    )

                    col2.metric(
                        "Score de similarité",
                        f'{recipe["score"]:.2%}'
                    )

                    st.progress(float(recipe["score"]))

            st.divider()

            # Sélectionner une fiche
            st.subheader("Consulter une fiche complète")

            selected = st.selectbox(
                "Sélectionnez une recette",
                options=results,
                format_func=lambda r: (
                    f'{r["name"]} - {r["_id"]}'
                )
            )

            with st.container(border=True):

                st.subheader(selected["name"])

                st.markdown("**Description**")
                st.write(selected["description"])

                st.markdown("**Nombre de portions**")
                st.write(selected["servings"])

                st.markdown("**Ingrédients**")
                st.write(selected.get("ingredients", "Non disponibles"))

                st.markdown("**Étapes de préparation**")
                st.write(selected.get("steps", "Non disponibles"))

                st.metric(
                    "Score de similarité",
                    f'{selected["score"]:.2%}'
                )

        else:
            st.warning("Aucune recette pertinente trouvée.") 

elif menu == "Ajouter une recette":

    st.header("Ajouter une nouvelle recette")

    name = st.text_input("Nom de la recette")

    description = st.text_area("Description")

    ingredients = st.text_area(
        "Ingredients",
        placeholder="un ingredient par ligne")

    steps = st.text_area(
        "Etapes de preparation",
         placeholder="une etape par ligne ")

    servings = st.number_input(
        "Nombre de portions",
        min_value=1,
        value=4,
        step=1
    )

    if st.button("Ajouter la recette"):

        if not name.strip() or not description.strip():
            st.warning("Le nom et la description sont obligatoires.")

        else:
            recipe = {
                "name": name,
                "description": description,
                "ingredients": [
                            item.strip()
                            for item in ingredients.splitlines()
                            if item.strip()
                        ],
                "steps": [
                         step.strip()
                         for step in steps.splitlines()
                         if step .strip()
                        ],
                "servings": servings
            }

            try:
                with st.spinner("Ajout en cours..."):
                    result = add_recipe(recipe)

                if result:
                    st.success("Recette ajoutee avec succes !")
                else:
                    st.warning("La recette n'a pas ete ajoutee.")

            except Exception as e:
                st.error(str(e))

elif menu == "Consulter une recette":

    st.header("Consulter une recette")

    query = st.text_input("Rechercher une recette")

    if query.strip():
        vector_results= search_recipes(query.strip(),limit=20)
        name_results = list(collection.find({
            "name": {
                "$regex": re.escape(query.strip()),
                "$options": "i"
            }
        }).limit(20))
        results= name_results if name_results else vector_results

        if not results:
           results = search_recipes(query.strip(), limit=20)

        if results:

            selected = st.selectbox(
                "Selectionner une recette",
                options=results,
                format_func=lambda recipe: recipe["name"]
            )

            if st.button("Consulter"):

                recipe = get_recipe(str(selected["_id"]))

                if recipe:

                    st.subheader(recipe["name"])

                    st.write("Description :", recipe["description"])

                    st.write("Portions :", recipe["servings"])

                    st.markdown("### Ingrédients")

                for item in format_list(recipe.get("ingredients", "")).splitlines():
                 st.markdown(f"- {item}")

                st.markdown("### Préparation")

                for i, step in enumerate(
                format_list(recipe.get("steps", "")).splitlines(), 1
                ):
                  st.markdown(f"{i}. {step}")

            else:
                    st.error("Recette introuvable.")

        else:
            st.warning("Aucune recette trouvee.")



elif menu == "Modifier une recette":

    st.header("Modifier une recette")

    query = st.text_input("Rechercher une recette")

    if query.strip():

        vector_results= search_recipes(query.strip(),limit=20)
        name_results = list(collection.find({
            "name": {
                "$regex": re.escape(query.strip()),
                "$options": "i"
            }
        }).limit(20))
        results= name_results if name_results else vector_results

        if not results:
                results = search_recipes(query.strip(), limit=20)
        if results:

            selected = st.selectbox(
                "Selectionner une recette",
                options=results,
                format_func=lambda recipe: recipe["name"]
            )
            selected=get_recipe(str(selected["_id"]))
            with st.form(key=str(selected["_id"])):

                name = st.text_input(
                    "Nom", value=selected["name"]
                )

                description = st.text_area(
                    "Description",
                    value=selected["description"]
                )

                ingredients = st.text_area(
                    "Ingredients",
                    value=format_list(selected.get("ingredients", "")),
                    height=200
                )

                steps = st.text_area(
                    "Preparation",
                    value=format_list(selected.get("steps", "")),
                    height=300
                )

                servings = st.number_input(
                    "Nombre de portions",
                    min_value=1,
                    value=int(selected["servings"]),
                    step=1
                )

                if st.form_submit_button("Enregistrer"):

                    updates = {
                        "name": name,
                        "description": description,
                        "ingredients": [
                            item.strip()
                                for item in ingredients.splitlines()
                                if item.strip()
                        ],
                        "steps": [step.strip()
                                  for step in steps.splitlines()
                                  if steps.strip()
                        ],
                        "servings": servings
                    }

                    if not name.strip() or not description.strip():
                        st.warning("Nom et description obligatoires.")

                    elif update_recipe(str(selected["_id"]), updates):
                        st.success("Recette modifiee avec succes !")

                    else:
                        st.warning("Aucune modification effectuee.")

        else:
            st.warning("Aucune recette trouvee.")



elif menu == "Supprimer une recette":

    st.header("Supprimer une recette")

    query = st.text_input("Rechercher une recette")

    if query.strip():
        vector_results= search_recipes(query.strip(),limit=20)
        name_results = list(collection.find({
            "name": {
                "$regex": re.escape(query.strip()),
                "$options": "i"
            }
        }).limit(20))
        results= name_results if name_results else vector_results
        if results:

            selected = st.selectbox(
                "Selectionner une recette",
                options=results,
                format_func=lambda recipe: recipe["name"]
            )

            st.write("Nom :", selected["name"])
            st.write("Description :", selected["description"])
            st.write("Portions :", selected["servings"])

            confirm = st.checkbox(
                "Je confirme la suppression de cette recette"
            )

            if st.button("Supprimer", disabled=not confirm):

                if delete_recipe(str(selected["_id"])):
                    st.success("Recette supprimee avec succes !")

                else:
                    st.error("Echec de la suppression.")

        else:
            st.warning("Aucune recette trouvee.")


elif menu == "Prédiction de durée":

    st.header("Prediction de duree")

    st.write(
        "Estimez si une recette est rapide "
        "a partir de sa description."
    )

    description = st.text_area(
        "Description de la recette"
    )

    if st.button("Predire la duree"):

        if not description.strip():

            st.warning("Veuillez saisir une description.")

        else:

            with st.spinner("Prediction en cours..."):

                encoder, classifier = load_models()

                embedding = encoder.encode(
                    [description.strip()]
                )

                prediction = classifier.predict(embedding)[0]

            if prediction == 1:

                st.success(
                    "Recette rapide : 30 minutes ou moins."
                )

            else:

                st.info(
                    "Recette non rapide: probablement plus de 30 minutes."
                )

            st.caption("Modele utilise : XGBoost")

            st.caption(
                "Cette prediction reste une estimation."
            )
else:
    st.header(menu)