import numpy as np
import os
import math
import string 
import pickle
import uuid
import re
import sys
from os import listdir
from os.path import isfile, join

def lireMail(fichier, dictionnaire):
	""" 
	Lire un fichier et retourner un vecteur de booléens en fonctions du dictionnaire
	"""
	f = open(fichier, "r",encoding="ascii", errors="surrogateescape") # On ouvre le fichier
	mots = f.read() 
	# On parse le fichier 
	mots = mots.replace("\n", " ").replace("\t", " ") # On remplace les retours à la ligne et les tabulations par des espaces
	mots = mots.split()
	# Utilisation du site https://blog.stephane-robert.info/docs/developper/programmation/python/traitement-texte/ pour 'parser' les mails
	mot_formates = []
	for m in mots:
		m = m.upper()# Les mots du dictionnaire sont en MAJ, donc on met les mots du mails en MAJ aussi 
		m = m.translate(str.maketrans("", "", string.punctuation)) # On enlève la ponctuation pour ne pas avoir de problème avec les mots 		
		if m != "" and m != " ":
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
	nb_mails = len(fichiers) # Nombre de mail dans le répertoire

	for fichier in fichiers: # Pour chaque mail dans le repertoire 
		mail = os.path.join(dossier, fichier) # On ouvre le mail
		res = lireMail(mail, dictionnaire) # On utilise la fonction lireMail pour récupérer si un mot est dans le mail ou non 
		nb_apparition += res # On ajoute le résultat de lireMail dans le nombre d'apparition

	b = (nb_apparition + eps) / (nb_mails + 2*eps) # Formule de la probabilité avec le lissage ( ϵ = 1)

	return b, nb_apparition

 
def prediction(x, Pspam, Pham, bspam, bham):
	"""
		Prédit si un mail représenté par un vecteur booléen x est un spam
		à partir du modèle de paramètres Pspam, Pham, bspam, bham.
		Retourne True ou False.
		
	"""
	# Version sans l'utilisation des propriétés du logarithme

	# PX_x_spam = 1
	# PX_x_ham = 1
	# for i in range(len(x)):
	# 	if x[i] == 1:
	# 		PX_x_spam *= bspam[i]
	# 		PX_x_ham *= bham[i]
	# 	else:
	# 		PX_x_spam *= ( 1 - bspam[i])
	# 		PX_x_ham *= ( 1 - bham[i])

	# proba_totale = (Pspam * PX_x_spam) + (Pham * PX_x_ham)

	# Pspam_x = ( Pspam * PX_x_spam) / (proba_totale)
	# Pham_x = ( Pham * PX_x_ham ) / (proba_totale)

	# isSpam = Pspam_x > Pham_x

	# Calcul des probabilités a priori en logarithmes, cela permet d'éviter les problèmes numériques
	Pspam_log = np.log2(Pspam)  # Log de la probabilité a priori d'être spam
	Pham_log = np.log2(Pham)    # Log de la probabilité a priori d'être ham

	# Initialisation des sommes logarithmiques des probabilités conditionnelles
	PX_x_spam = 0  
	PX_x_ham = 0   

	# Boucle sur chaque mot du dictionnaire
	for i in range(len(x)):
		if x[i] == 1:  # Si le mot i est présent dans le mail
			PX_x_spam += np.log2(bspam[i])  # On ajoute log(P(mot_i | spam))
			PX_x_ham += np.log2(bham[i])    # On ajoute log(P(mot_i | ham))
		else:  # Si le mot i est absent
			PX_x_spam += np.log2(1 - bspam[i])  # On ajoute log(1 - P(mot_i | spam))
			PX_x_ham += np.log2(1 - bham[i])    # On ajoute log(1 - P(mot_i | ham))

	# On additionne les logs a priori et conditionnels
	Pspam_log += PX_x_spam  
	Pham_log += PX_x_ham    

	# On retourne si le mail est un spam si log P(spam|x) > log P(ham|x)
	isSpam = Pspam_log > Pham_log

	# Comme nous traitons des log de probabilités et non plus juste des probabilités nous devons convertir puis normaliser les logarithmes
	# Conversion des logs en probabilités normalisées (pour éviter exp() trop petit)
	max_log = max(Pspam_log, Pham_log)  # Soustraire le max pour la stabilité numérique
	Pspam_x = np.exp(Pspam_log - max_log)  # P(spam|x) 
	Pham_x = np.exp(Pham_log - max_log)    # P(ham|x) 

	# Normalisation pour obtenir des probabilités
	normalisation = Pspam_x + Pham_x
	Pspam_x /= normalisation
	Pham_x /= normalisation

	return isSpam, Pspam_x, Pham_x
	
def test(dossier, isSpam, Pspam, Pham, bspam, bham):
	"""
		Test le classifieur de paramètres Pspam, Pham, bspam, bham 
		sur tous les fichiers d'un dossier étiquetés 
		comme SPAM si isSpam et HAM sinon
		
		Retourne le taux d'erreur 
	"""
	nb_erreur = 0 # Compteur pour le nombre d'erreur, quand le mail est un Ham
	fichiers = os.listdir(dossier)
	nb_mails = len(fichiers) # Numéro du mail 
	dictionnaire_path = os.path.join(base_path, "dictionnaire1000en.txt")
	d = charge_dico(dictionnaire_path)
	numero = 0
	for fichier in fichiers:
		chemin_fichier = os.path.join(dossier, fichier)
		y = lireMail(chemin_fichier,d)
		isSpam_x, Pspam_x, Pham_x = prediction(y,Pspam,Pham,bspam,bham)
		# Si la mail n'est pas un spam alors on augmente le compteur d'erreur de 1 et la mail est donc identifié comme un Ham
		if isSpam_x != isSpam:
			nb_erreur += 1 
			identite = "HAM"
			print("SPAM numéro " + str(numero) + "(" + str(fichier) +")" + " P(Y=SPAM | X=x) = " + str(Pspam_x) + " , P(Y=HAM | X=x) = " + str(Pham_x) + "\n => identifié comme " + identite + " *** erreur ***")

		else:
			# Si le mail est un spam, alors on affiche pas d'erreur 
			identite = "SPAM"
			print("SPAM numéro " + str(numero) + "(" + str(fichier) +")" + "P(Y=SPAM | X=x) = " + str(Pspam_x) + " , P(Y=HAM | X=x) = " + str(Pham_x) + "\n => identifié comme " + identite)

		numero += 1
	# Le taux erreur = nombre erreur / nombre de mail 
	return nb_erreur/nb_mails  



def testClassificateur(dossier, isSpam, classificateur):
	"""
		Test le classifieur de paramètres Pspam, Pham, bspam, bham 
		sur tous les fichiers d'un dossier étiquetés 
		comme SPAM si isSpam et HAM sinon
		
		Retourne le taux d'erreur 
	"""
	nb_erreur = 0 # Compteur pour le nombre d'erreur, quand le mail est un Ham 
	fichiers = os.listdir(dossier)
	nb_mails = len(fichiers)
	dictionnaire_path = os.path.join(base_path, "dictionnaire1000en.txt")
	d = charge_dico(dictionnaire_path)
	numero = 0 # Numéro du mail 
	for fichier in fichiers:
		chemin_fichier = os.path.join(dossier, fichier)
		y = lireMail(chemin_fichier,d)
		# On récupère les probabilités à priori dans le classifieur 
		Pspam =  classificateur["mSpam"] / (classificateur["mSpam"] + classificateur["mHam"]) 
		Pham = classificateur["mHam"] / (classificateur["mSpam"] + classificateur["mHam"])
		# Appel à la fonction prediction pour savoir si le mail est un spam et récupérer les probabilités 
		isSpam_x, Pspam_x, Pham_x = prediction(y,Pspam,Pham,classificateur["bspam"],classificateur["bham"])
		# Si la mail n'est pas un spam alors on augmente le compteur d'erreur de 1 et la mail est donc identifié comme un Ham
		if isSpam_x != isSpam:
			nb_erreur += 1 
			identite = "HAM"
			print("SPAM numéro " + str(numero) + "(" + str(fichier) +")" + " P(Y=SPAM | X=x) = " + str(Pspam_x) + " , P(Y=HAM | X=x) = " + str(Pham_x) + "\n => identifié comme " + identite + " *** erreur ***")
		else:
			# Si le mail est un spam, alors on affiche pas d'erreur 
			identite = "SPAM"
			print("SPAM numéro " + str(numero) + "(" + str(fichier) +")" + "P(Y=SPAM | X=x) = " + str(Pspam_x) + " , P(Y=HAM | X=x) = " + str(Pham_x) + "\n => identifié comme " + identite)
		numero += 1
	# Le taux erreur = nombre erreur / nombre de mail 
	return nb_erreur/nb_mails  


def majApprentissage(classifieur, fichier, isSpam):
	"""
		Mise à jour du classifieur si un fichier de mail a été ajouté à
		un des répertoire de test
		
	"""

	dictionnaire = classifieur["dictionnaire"]
	mail = lireMail(fichier, dictionnaire)
	eps = 1

	# Si le mail ajouté est un Spam 
	if isSpam:
		classifieur["mSpam"] += 1
		nb_mail = classifieur["mSpam"]
		nb_apparition_spam = classifieur["nb_apparition_Spam"]

		for i in range(len(dictionnaire)):
			nb_apparition_spam[i] += mail[i]
		
		
		b = (nb_apparition_spam + eps) / (nb_mail + 2*eps)
		classifieur["bspam"] = b

	else:
		classifieur["mHam"] += 1
		nb_mail = classifieur["mHam"]
		nb_apparition_ham = classifieur["nb_apparition_Ham"]

		for i in range(len(dictionnaire)):
			nb_apparition_ham[i] += mail[i]
		
		
		b = (nb_apparition_ham + eps) / (nb_mail + 2*eps)
		classifieur["bham"] = b
	
	nb_mails = classifieur["mSpam"] + classifieur["mHam"]
	classifieur["Pspam"] =  classifieur["mSpam"] / nb_mails
	classifieur["Pham"] =  classifieur["mHam"] / nb_mails


############ programme principal ############
# Fichier de sauvegarde du classifieur
fichier = sys.argv[1]

# Condition d'exécution selon si le fichier de sauvegarde existe ou non
# Si non on effectue l'apprentissage 
# Si oui, on charge le classifieur 
if not os.path.exists(fichier):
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

	# Apprentissage des bspam et bham:
	print("apprentissage de bspam...")
	bspam, nb_apparition_spam = apprendBinomial(dossier_spams, fichiersspams, dictionnaire)
	print("apprentissage de bham...")
	bham, nb_apparition_ham = apprendBinomial(dossier_hams, fichiershams, dictionnaire)

	# Calcul des probabilités a priori Pspam et Pham:
	nb_mails = mSpam + mHam
	Pspam = mSpam / nb_mails
	Pham =  1 - Pspam

	# Appelle des test sur un apprentissage (sans le classifieur)
	print("\n===== TEST de test avec taux d'erreur =====")

	dossier_test_ham = os.path.join(base_path, "basetest", "ham")
	dossier_test_spam = os.path.join(base_path, "basetest", "spam")

	fichier_TEST_spams = os.listdir(dossier_test_spam)
	fichier_TEST_hams = os.listdir(dossier_test_ham)

	mSpam_test = len(fichier_TEST_spams)
	mHam_test = len(fichier_TEST_hams)

	nb_mails_test = mSpam_test + mHam_test

	# Classifieur 
	classifieur = {
		"bspam": bspam,
		"bham": bham,
		"mSpam": mSpam,
		"mHam": mHam,
		"mSpam_test": mSpam_test,
		"mHam_test": mHam_test,
		"nb_mails": nb_mails,
		"Pspam": Pspam,
		"Pham": Pham,
		"dictionnaire": dictionnaire,
		"nb_apparition_Spam": nb_apparition_spam,
		"nb_apparition_Ham": nb_apparition_ham
	}

	# Sauvegarde du classifieur dans le fichier 
	with open(fichier, 'wb') as file:
		pickle.dump(classifieur, file)	

	erreur_ham = test(dossier_test_ham, False, Pspam, Pham, bspam, bham)
	erreur_spam = test(dossier_test_spam, True, Pspam, Pham, bspam, bham)
	erreur_globale = (erreur_spam*mSpam_test + erreur_ham*mHam_test)/(nb_mails_test)
	
	print("Erreur de test sur " + str(mSpam_test) + " SPAM : "  + str(erreur_spam*100) + "%")
	print("Erreur de test sur  " + str(mHam_test) + " HAM : " +str(erreur_ham*100)+ "%")
	print("Erreur de test global sur " + str(nb_mails_test) + " mails : "+ str(erreur_globale*100)+ "%")

else:
	# Appelle des test sur un apprentissage  (avec le classifieur)
	print("\n===== TEST de test avec taux d'erreur =====")
	with open(fichier, 'rb') as file:
			classifieur = pickle.load(file)
	base_path = os.path.dirname(os.path.abspath(__file__))

	dossier_spams = os.path.join(base_path, "baseapp", "spam")
	dossier_hams = os.path.join(base_path, "baseapp", "ham")

	fichiersspams = os.listdir(dossier_spams)
	fichiershams = os.listdir(dossier_hams)

	dossier_test_ham = os.path.join(base_path, "basetest", "ham")
	dossier_test_spam = os.path.join(base_path, "basetest", "spam")

	fichier_TEST_spams = os.listdir(dossier_test_spam)
	fichier_TEST_hams = os.listdir(dossier_test_ham)

	mSpam = len(fichiersspams)
	mHam = len(fichiershams)

	nb_fichier_apprentissage = mSpam + mHam

	mSpam_test = len(fichier_TEST_spams)
	mHam_test = len(fichier_TEST_hams)

	nb_fichier_test = mSpam_test + mHam_test

	apprentissage_mail_Spam = classifieur["mSpam"]
	apprentissage_mail_Ham = classifieur["mHam"]

	fichier_TEST_spams.sort()
	dernier_fichier_Spam = os.path.join(dossier_test_spam, fichier_TEST_spams[-1])

	fichier_TEST_hams.sort()
	dernier_fichier_Ham = os.path.join(dossier_test_ham, fichier_TEST_hams[-1])

	# Test pour voir si un mail a été rajouté dans un des répertoires d'apprentissage 
	if nb_fichier_apprentissage != 2500: # Si oui, on regarde dans quel répertoire puis on apelle la fonction de mise à jour du classifieur avec le dernier mail du répertoire 
		if mSpam != apprentissage_mail_Spam: 
			majApprentissage(classifieur, dernier_fichier_Spam, True) 

		elif mHam != apprentissage_mail_Ham:
			majApprentissage(classifieur,dernier_fichier_Ham, False)
	
	# On ouvre le classifieur 
	with open(fichier, 'wb') as file:
		pickle.dump(classifieur, file)
	# On utilise le classifieur pour les tests 
	erreur_ham = testClassificateur(dossier_test_ham, False, classifieur)
	erreur_spam = testClassificateur(dossier_test_spam, True, classifieur)	

	# Le taux erreur global est la moyenne entre le taux de test sur les spam et le taux erreur de test sur les ham
	erreur_globale = (erreur_spam +erreur_ham)/2

	print("\n===== TEST de testClassificateur avec taux d'erreur =====")
	print("Erreur de test sur " + str(mSpam_test) + " SPAM : "  + str(erreur_spam*100) + "%")
	print("Erreur de test sur  " + str(mHam_test) + " HAM : " +str(erreur_ham*100)+ "%")
	print("Erreur de test global sur " + str(nb_fichier_test) + " mails : "+ str(erreur_globale*100)+ "%")
