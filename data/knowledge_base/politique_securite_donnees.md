# Politique de sécurité des données

## Classification des données

Les données de l'entreprise sont classées en quatre niveaux : publiques,
internes, confidentielles et strictement confidentielles. Chaque niveau
impose des règles de stockage, de partage et de chiffrement spécifiques.

## Chiffrement

Toutes les données confidentielles et strictement confidentielles doivent
être chiffrées au repos (AES-256) et en transit (TLS 1.2 minimum). Les clés
de chiffrement sont gérées via le coffre-fort centralisé (KMS) et renouvelées
tous les 90 jours.

## Accès aux données

L'accès aux données suit le principe du moindre privilège. Toute demande
d'accès à des données confidentielles doit être approuvée par le
propriétaire de la donnée (data owner) et est journalisée pendant 12 mois.

## Notification d'incident

Tout incident de sécurité impliquant une fuite potentielle de données doit
être signalé à l'équipe sécurité (security@entreprise.example) dans un délai
maximum de 4 heures après détection, conformément aux obligations RGPD de
notification sous 72 heures à l'autorité de contrôle.

## Suppression des données

Les données personnelles des utilisateurs inactifs depuis plus de 3 ans sont
automatiquement anonymisées ou supprimées, sauf obligation légale de
conservation plus longue.
