import os
import pickle

# Dossier contenant les fichiers
dossier = "classificateur"

# Vérifie que le dossier existe
if not os.path.exists(dossier):
    print(f"Le dossier '{dossier}' n'existe pas.")
else:
    # Parcours tous les fichiers du dossier
    for fichier in os.listdir(dossier):
        chemin_fichier = os.path.join(dossier, fichier)
        
        # Vérifie que c'est bien un fichier .pkl
        if os.path.isfile(chemin_fichier) and fichier.endswith(".pkl"):
            # Lecture du tableau depuis le fichier
            with open(chemin_fichier, "rb") as f:
                classifieur = pickle.load(f)
            
            # Affichage
            print(f"Nom du fichier : {fichier}")
            print("Paramètres du classificateur :")
            for param in classifieur:
                print(f"- {param}")
            print("-" * 40)  # séparateur pour plus de clarté