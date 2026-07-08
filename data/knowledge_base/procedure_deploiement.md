# Procédure de déploiement en production

## Prérequis

Avant tout déploiement en production, l'application doit avoir passé avec
succès la suite de tests automatisés en environnement de staging, et avoir
reçu une validation écrite du responsable technique (Tech Lead).

## Étapes du déploiement

1. Créer une branche de release à partir de `main` (ex: `release/2.4.0`).
2. Exécuter la pipeline CI complète (tests unitaires, tests d'intégration,
   scan de sécurité SAST).
3. Générer le changelog automatiquement à partir des commits conventionnels.
4. Déployer d'abord sur l'environnement de pré-production (canary).
5. Surveiller les métriques pendant 30 minutes minimum (taux d'erreur,
   latence P95, utilisation CPU/mémoire).
6. Si les métriques sont stables, déployer sur l'ensemble du parc de
   production via un déploiement progressif (rolling update).

## Rollback

En cas d'anomalie détectée après déploiement, un rollback automatique est
déclenché si le taux d'erreur dépasse 5% sur une fenêtre de 5 minutes.
Le rollback manuel reste possible à tout moment via le pipeline de
déploiement, en sélectionnant la version stable précédente.

## Fenêtres de déploiement

Les déploiements en production sont interdits le vendredi après 16h ainsi
que la veille des jours fériés, sauf correctif critique de sécurité.
