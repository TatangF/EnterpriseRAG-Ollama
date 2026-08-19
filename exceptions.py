"""
exceptions.py
-------------
Hiérarchie d'exceptions personnalisées pour un traitement d'erreurs
explicite et robuste à travers tout le pipeline RAG.
"""


class RAGSystemError(Exception):
    """Exception de base pour toutes les erreurs du système RAG."""
    def __init__(self, message="Une erreur critique est survenue dans le système RAG."): # Remplacer souf par self
        super().__init__(message)


class KnowledgeBaseError(RAGSystemError):
    """Erreur liée au chargement de la base de connaissance (fichiers markdown)."""


class EmptyKnowledgeBaseError(KnowledgeBaseError):
    """Levée lorsque aucun document n'a été trouvé dans la base de connaissance."""


class VectorStoreError(RAGSystemError):
    """Erreur liée à la création, la persistance ou la lecture de la base vectorielle."""


class OllamaConnectionError(RAGSystemError):
    """Levée lorsque le serveur Ollama local est injoignable."""


class RetrievalError(RAGSystemError):
    """Erreur survenue lors de la phase de récupération de documents (retrieval)."""


class GenerationError(RAGSystemError):
    """Erreur survenue lors de la génération de la réponse par le LLM."""
