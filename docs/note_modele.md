# Note de modèle : détection de fraude par carte

Destinataires : métiers et conformité. Projet personnel sur des données simulées, sans déploiement.

**Usage.** Le modèle donne à chaque paiement une probabilité de fraude. Une alerte part vers un analyste quand
probabilité x montant dépasse le coût d'un contrôle (5 $, hypothèse). Il ne bloque aucun paiement seul.

**Résultat.** Sur quatre mois jamais vus (351 054 paiements, 1 276 fraudes), il détecte 96 % des fraudes, et 52 % des
alertes sont de vraies fraudes. Les règles simples en détectent 70 %, avec 17 % d'alertes justifiées. Coût total :
14 038 $ contre 56 421 $.

**Pourquoi une alerte ?** Les variables qui pèsent le plus : le montant, le plus gros achat et le total de la carte
sur 24 h, l'heure de nuit, et l'écart avec les dépenses habituelles dans la même catégorie.

**Ce que le modèle ne sait pas faire**
- Suivre un changement de méthode : si les fraudeurs réduisent les montants de 70 %, la détection tombe à 29 %.
- Se surveiller seul : dans ce cas, l'indicateur de dérive habituel (PSI) reste à 0,09, loin du seuil d'alarme de 0,25.
- Promettre ces scores en réel : sur 284 807 paiements européens réels, la même méthode détecte 38 % des fraudes et fait
  jeu égal avec une régression logistique.

**Suivi recommandé**
1. Taux de détection et précision par semaine, sur les fraudes confirmées : c'est la seule mesure fiable.
2. Taux d'alerte par jour : il baisse quand la fraude change (de 0,67 % à 0,42 % dans l'essai).
3. Un échantillon aléatoire de paiements non signalés à contrôler, pour voir les fraudes que le modèle rate.
4. Le PSI reste utile pour les pannes de données, pas pour les nouvelles fraudes.

**Recette.** Sept critères fixés avant le test, sept atteints. Détail dans le [README](../README.md#acceptance-criteria).
