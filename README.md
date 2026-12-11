# HuffPost Insight : thèmes et tonalité de l'actualité (2012-2022)

Projet de Web Mining, ISE3 option Data Science & Marketing, ISSEA-CEMAC (2026). Travail de groupe (Groupe 3).

## Objectif

Repérer automatiquement les grands thèmes traités par le HuffPost et mesurer la tonalité des articles, sur près de 209 000 titres et résumés publiés entre 2012 et 2022 (base publique *News Category Dataset*, Kaggle).

## Méthode

1. **Prétraitement des textes** : nettoyage, suppression des mots vides, lemmatisation (NLTK).
2. **Thèmes** : pondération TF-IDF puis factorisation en matrices non négatives (NMF), 10 thèmes retenus.
3. **Tonalité** : score VADER (compound) de chaque article, classé en négatif, neutre ou positif.
4. **Tableau de bord** : application Streamlit pour explorer les résultats.

## Principaux résultats

- 10 thèmes, du plus fréquent (célébrités, mode, mariages : 13 % des articles) au moins fréquent (société, LGBT, débats : 7 %).
- Cohérence C_v moyenne de 0,52 ; thèmes bien séparés (similarité moyenne de 0,07, silhouette de 0,50 contre -0,02 pour un découpage aléatoire).
- Tonalité : 50 % des articles positifs, 34 % négatifs, 16 % neutres.

## Le tableau de bord

Six pages : vue d'ensemble, un thème à la loupe, sentiments par thème, qualité des thèmes, exploration des articles, analyse d'un texte saisi par l'utilisateur.

```bash
pip install -r requirements.txt
streamlit run app_fusion.py
```

## Contenu du dépôt

- `app_fusion.py` : application Streamlit
- `dashboard/` : résultats précalculés (échantillon d'articles, fiches des thèmes, métriques, modèle)
- `requirements.txt` : versions des librairies

## Ma contribution

Prétraitement des textes (nettoyage, lemmatisation) en amont de la modélisation.

Orest MAMBOUKOU
