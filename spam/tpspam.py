import numpy as np
import os
import math
import string 
import pickle
import uuid
from os import listdir
from os.path import isfile, join

def lireMail(fichier, dictionnaire):
	""" 
	Lire un fichier et retourner un vecteur de booléens en fonctions du dictionnaire
	"""
	f = open(fichier, "r",encoding="ascii", errors="surrogateescape") # On ouvre le fichier
	mots = f.read().split(" ") # On parse le fichier 
	# Utilisation du site https://blog.stephane-robert.info/docs/developper/programmation/python/traitement-texte/ pour 'parser' les mails
	mot_formates = []
	for m in mots:
		m = m.upper()# Les mots du dictionnaire sont en MAJ, donc on met les mots du mails en MAJ aussi 
		m = m.replace("\n", " ").replace("\t", " ")  # On remplace les retours à la ligne et les tabulations par des espaces
		m = m.translate(str.maketrans("", "", string.punctuation)) # On enlève la ponctuation pour ne pas avoir de problème avec les mots 
		mot_formates.append(m)

	mots = mot_formates

	x = [False] * len(dictionnaire) # Création d'un tableau contenant que des False de longueur taille du dictionnaire
	
	x = np.isin(dictionnaire, mots) # On regarde si chaque mot du dictionnaire est dans le mail, si oui le False devient True 

	f.close() # Fermeture du fichier 
	return x

def charge_dico(fichier):
	f = open(fichier, "r") # On ouvre le fichier 
	mots = f.read().split("\n") # On parse le fichier 
	mots_plus_3_lettres = []
	for m in mots: # On supprime les mots qui ont moins de 3 caractères 
		if len(m) >= 3:
			mots_plus_3_lettres.append(m)
	mots = mots_plus_3_lettres
	print("Chargé " + str(len(mots)) + " mots dans le dictionnaire")
	f.close()
	return mots[:-1]

def apprendBinomial(dossier, fichiers, dictionnaire):
	"""
	Fonction d'apprentissage d'une loi binomiale a partir des fichiers d'un dossier
	Retourne un vecteur b de paramètres 	
	"""
	eps = 1 # epsilon pour le lissage

	nb_mots = len(dictionnaire) # Initialisation du nombre de mots que contient le dictionnaire
	nb_apparition = np.zeros(nb_mots) # Initialisation d'un tableau d'apparition de chaque mots du mail
	nb_mails = len(fichiers) # Nmbre de mail dans le repertoire

	for fichier in fichiers: # Pour chaque mail dans le repertoire 
		mail = os.path.join(dossier, fichier) # On ouvre le mail
		res = lireMail(mail, dictionnaire) # On utilise la fonction lireMail pour récupérer si un mot est dans le mail ou non 
		nb_apparition += res # On ajoute le résultat de lireMail dans le nombre d'apparition

	b = (nb_apparition + eps) / (nb_mails + 2*eps) # Formule de la probabilité avec le lissage ( ϵ = 1)

	return b, nb_apparition


#implemenetation de la prediction selon la formule du cour slide 127
#calcul des proba a priori 
#on utilise les log pour cette propriete : log(x*y) = log(x) + log(y)
#car si on suit la formule comme le dit l'énoncer on multiplie enormement de nombre entre 0 et 1 
# #se qui aura pour resulta un reel avec enormement de chiffre apres la virgule 
# on a rajouté eps pour eviter log(0) qui n'existe pas comme ça quand bspam[j] ou bham[j] vaut zero il est remplacer par notre epsilon pour eviter le fameux log(0)
def prediction(x, Pspam, Pham, bspam, bham):
	"""
		Prédit si un mail représenté par un vecteur booléen x est un spam
		à partir du modèle de paramètres Pspam, Pham, bspam, bham.
		Retourne True ou False.
		
	"""

	eps = 1e-6

	Log_Pspam = np.log(Pspam)
	Log_Pham = np.log(Pham)

	for j in range(len(x)):
		if x[j]:
			Log_Pspam += np.log(max(bspam[j], eps))
			Log_Pham += np.log(max(bham[j], eps))
		else :
			Log_Pspam += np.log(max(1 - bspam[j], eps))
			Log_Pham += np.log(max(1 - bham[j], eps))

	isSpam = Log_Pspam > Log_Pham # Comparaison des log, si Log_Pspam est > alors c'est un spam

	max_log = max(Log_Pham, Log_Pspam)

	Pspam_x = np.exp(Log_Pspam - max_log)
	Pham_x = np.exp(Log_Pham - max_log)
	s = Pham_x + Pspam_x
	Pspam_x /= s
	Pham_x /= s

	return isSpam, Pspam_x,  Pham_x
	
def test(dossier, isSpam, Pspam, Pham, bspam, bham):
	"""
		Test le classifieur de paramètres Pspam, Pham, bspam, bham 
		sur tous les fichiers d'un dossier étiquetés 
		comme SPAM si isSpam et HAM sinon
		
		Retourne le taux d'erreur 
	"""
	nb_erreur = 0
	fichiers = os.listdir(dossier)
	nb_mails = len(fichiers)
	dictionnaire_path = os.path.join(base_path, "dictionnaire1000en.txt")
	d = charge_dico(dictionnaire_path)
	numero = 0
	for fichier in fichiers:
		chemin_fichier = os.path.join(dossier, fichier)
		y = lireMail(chemin_fichier,d)
		isSpam_x, Pspam_x, Pham_x = prediction(y,Pspam,Pham,bspam,bham)
		if isSpam_x != isSpam:
			nb_erreur += 1 
			identite = "HAM"
		else:
			identite = "SPAM"
		
		#print("SPAM numéro " + str(numero) + " P(Y=SPAM | X=x) = " + str(Pspam_x) + " , P(Y=HAM | X=x) = " + str(Pham_x) + "\n => identifié comme " + identite)
		numero += 1
	return nb_erreur/nb_mails  



def testClassificateur(dossier, isSpam, classificateur):
	"""
		Test le classifieur de paramètres Pspam, Pham, bspam, bham 
		sur tous les fichiers d'un dossier étiquetés 
		comme SPAM si isSpam et HAM sinon
		
		Retourne le taux d'erreur 
	"""
	nb_erreur = 0
	fichiers = os.listdir(dossier)
	nb_mails = len(fichiers)
	dictionnaire_path = os.path.join(base_path, "dictionnaire1000en.txt")
	d = charge_dico(dictionnaire_path)
	numero = 0
	for fichier in fichiers:
		chemin_fichier = os.path.join(dossier, fichier)
		y = lireMail(chemin_fichier,d)
		Pspam =  classificateur["nspam"] / (classificateur["nspam"] + classificateur["nham"])
		Pham = classificateur["nham"] / (classificateur["nspam"] + classificateur["nham"])

		isSpam_x, Pspam_x, Pham_x = prediction(y,Pspam,Pham,classificateur["bspam"],classificateur["bham"])
		if isSpam_x != isSpam:
			nb_erreur += 1 
			identite = "HAM"
		else:
			identite = "SPAM"
		
		print("SPAM numéro " + str(numero) + " P(Y=SPAM | X=x) = " + str(Pspam_x) + " , P(Y=HAM | X=x) = " + str(Pham_x) + "\n => identifié comme " + identite)
		numero += 1
	return nb_erreur/nb_mails  
#le parametre vecteur doit etre le retour de la fonction lire_mail avec le nouveau
def maj_classificateur(classificateur,vecteur,isSpam):
	if isSpam:
		classificateur["count_spam"] += vecteur
		classificateur["nspam"] += 1
	else:
		classificateur["count_ham"] += vecteur
		classificateur["nham"] += 1

	eps = 1

	classificateur["bspam"] = (classificateur["count_spam"] + eps) / (classificateur["nspam"] + 2*eps)
	classificateur["bham"] = (classificateur["count_ham"] + eps) / (classificateur["nham"] + 2*eps)

	return classificateur

############ programme principal ############

base_path = os.path.dirname(os.path.abspath(__file__))

dossier_spams = os.path.join(base_path, "baseapp", "spam")
dossier_hams = os.path.join(base_path, "baseapp", "ham")
dictionnaire_path = os.path.join(base_path, "dictionnaire1000en.txt")

fichiersspams = os.listdir(dossier_spams)
fichiershams = os.listdir(dossier_hams)

mSpam = len(fichiersspams)
mHam = len(fichiershams)

# Chargement du dictionnaire:
dictionnaire = charge_dico(dictionnaire_path)
bob = lireMail(os.path.join(dossier_hams, "0.txt"), dictionnaire)


# Apprentissage des bspam et bham:
print("apprentissage de bspam...")
bspam, nb_apparition_spam = apprendBinomial(dossier_spams, fichiersspams, dictionnaire)
print("apprentissage de bham...")
bham, nb_apparition_ham = apprendBinomial(dossier_hams, fichiershams, dictionnaire)

# Calcul des probabilités a priori Pspam et Pham:
nb_mails = mSpam + mHam
Pspam = mSpam / nb_mails
Pham =  1 - Pspam

#enregistrement du classificateur 
classifieur = {
    "bspam": bspam,
    "bham": bham,
    "nspam": mSpam,
    "nham": mHam,
	"count_spam": nb_apparition_spam,
    "count_ham": nb_apparition_ham
}
os.mkdir("classificateur") if not os.path.exists("classificateur") else None
identifiant = str(uuid.uuid4())
chemin_fichier = os.path.join("classificateur", f"classifieur_{identifiant}.pkl")
with open(chemin_fichier, "wb") as f:
    pickle.dump(classifieur, f)

print("Proba spam : " + str(Pspam))
print("Proba ham : " + str(Pham))
print("Somme : " + str(Pspam + Pham))

#Calcul des erreurs avec la fonction test():
#prediction inclue dans le main 
print("\n===== TEST PREDICTION =====")

# Exemple : tester un mail ham
fichier_test = os.path.join(dossier_hams, fichiershams[0])

# Lire le mail → vecteur
x = lireMail(fichier_test, dictionnaire)

# Prédiction
isSpam = prediction(x, Pspam, Pham, bspam, bham)

# Affichage
print("Fichier testé :", fichier_test)

if isSpam:
    print(" Classé SPAM")
else:
    print(" Classé HAM")

#appelle des test sur un apprentissage 
print("\n===== TEST de test avec taux d'erreur =====")

dossier_test_ham = os.path.join(base_path, "basetest", "ham")
dossier_test_spam = os.path.join(base_path, "basetest", "spam")

fichier_TEST_spams = os.listdir(dossier_test_spam)
fichier_TEST_hams = os.listdir(dossier_test_ham)

mSpam_test = len(fichier_TEST_spams)
mHam_test = len(fichier_TEST_hams)

nb_mails_test = mSpam_test + mHam_test

erreur_ham = test(dossier_test_ham, False, Pspam, Pham, bspam, bham)

erreur_spam = test(dossier_test_spam, True, Pspam, Pham, bspam, bham)

erreur_globale = (erreur_spam +erreur_ham)/2

print("Erreur de test sur " + str(mSpam_test) + " SPAM : "  + str(erreur_ham*100) + "%")
print("Erreur de test sur  " + str(mHam_test) + " HAM : " +str(erreur_spam*100)+ "%")
print("Erreur de test global sur " + str(nb_mails_test) + " mails : "+ str(erreur_globale*100)+ "%")
