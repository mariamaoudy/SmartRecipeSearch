from pymongo import MongoClient
from dotenv import load_dotenv
import os

#charger les variables d'environnement
load_dotenv()

#recuperer la chaine de connexion
uri= os.getenv("MONGO_URI")

#connexion a MongoDB Atlas
client=MongoClient(uri)

#selectionner la base de données
db=client["smart_recipe"]

#selectionner la collection 
collection=db["recipes"]

#tester la collection
client.admin.command("ping")
print("connexion MongoDb reussie!")

#compter les recettes
print("Nombre de recettes:", collection.count_documents({}))