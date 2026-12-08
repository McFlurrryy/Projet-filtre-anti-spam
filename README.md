#  Filtre Anti-Spam — Classifieur Naïf de Bayes

Projet réalisé dans le cadre du cours d'**Intelligence Artificielle (M1 Informatique)**.  
L'objectif est de concevoir et d'implémenter un filtre anti-spam en Python basé sur un **classifieur naïf de Bayes** et un **modèle binomial de textes**.

---

##  Fonctionnalités

- **Modélisation en sac de mots (Bag-of-Words)** : représentation des e-mails sous forme de vecteurs binaires (présence/absence des mots du dictionnaire, insensible à la casse, exclusion des mots de moins de 3 lettres).
- **Apprentissage optimisé en mémoire** : calcul des paramètres du modèle binomial en parcourant les fichiers un par un sans charger toute la base en mémoire, avec vectorisation **NumPy**.
- **Lissage des paramètres** : utilisation d'un lissage ($\epsilon = 1$) pour éviter le surapprentissage et les probabilités nulles.
- **Stabilité numérique** : calcul des prédictions et des probabilités *a posteriori* $P(Y=\text{SPAM} \mid X=x)$ et $P(Y=\text{HAM} \mid X=x)$ conçu pour limiter les erreurs de précision machine (*underflow*).
- **Persistance du modèle** : sauvegarde et chargement des paramètres du classifieur via le module `pickle`.
- **Apprentissage en ligne (Online Learning)** : mise à jour incrémentale des paramètres du classifieur à partir d'un nouveau message sans ré-entraîner le modèle sur l'ensemble de la base.

---

##  Structure du projet

```text
.
├── tpspam.py                # Script principal contenant le classifieur et les tests
├── dictionnaire1000en.txt   # Dictionnaire des 1000 mots anglais les plus courants
├── baseapp/                 # Base d'apprentissage
│   ├── spam/                # 500 e-mails de type SPAM (X.txt)
│   └── ham/                 # 2500 e-mails de type HAM (X.txt)
└── basetest/                # Base de test
    ├── spam/                # 500 e-mails de type SPAM (X.txt)
    └── ham/                 # 500 e-mails de type HAM (X.txt)

# Cloner le dépôt
git clone [https://github.com/votre-utilisateur/filtre-anti-spam.git](https://github.com/votre-utilisateur/filtre-anti-spam.git)
cd filtre-anti-spam

# Installer les dépendances
pip install numpy

# Lancer le projet
python tpspam.py

# Exemples de sorties 
SPAM numéro 0 : P(Y=SPAM | X=x) = 9.956780e-01, P(Y=HAM | X=x) = 4.321999e-03 => identifié comme un SPAM
SPAM numéro 1 : P(Y=SPAM | X=x) = 4.956780e-01, P(Y=HAM | X=x) = 5.043220e-01 => identifié comme un HAM *** erreur ***

Erreur de test sur 300 SPAM : 24%
Erreur de test sur 300 HAM  : 12%
Erreur de test globale sur 600 mails : 18%
