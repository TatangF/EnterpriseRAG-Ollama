"""
vectorstore.py
--------------
Création et chargement de la base vectorielle Chroma, avec les embeddings
générés localement via Ollama (aucun appel à une API propriétaire).
"""

import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from config import RAGSettings
from exceptions import OllamaConnectionError, VectorStoreError

logger = logging.getLogger(__name__)


def build_embeddings(settings: RAGSettings) -> OllamaEmbeddings:
    """Instancie le modèle d'embeddings Ollama."""
    try:
        return OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )
    except Exception as exc:  # pragma: no cover - dépend de l'environnement local
        raise OllamaConnectionError(
            f"Impossible d'initialiser les embeddings Ollama ('{settings.embedding_model}'). "
            "Vérifiez qu'Ollama est démarré (`ollama serve`) et que le modèle est bien "
            f"téléchargé (`ollama pull {settings.embedding_model}`)."
        ) from exc


def build_vectorstore(
    chunks: list[Document],
    settings: RAGSettings,
    persist: bool = True,
) -> Chroma:
    """
    Construit (ou reconstruit) la base vectorielle Chroma à partir des chunks fournis.

    Raises:
        VectorStoreError: en cas d'échec de création/persistance de l'index.
        OllamaConnectionError: si le serveur d'embeddings Ollama est injoignable.
    """
    embeddings = build_embeddings(settings)
    persist_directory = str(settings.vectorstore_dir) if persist else None

    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_directory,
        )
    except Exception as exc:
        raise VectorStoreError(f"Échec de la construction de la base vectorielle Chroma : {exc}") from exc

    logger.info(
        "Base vectorielle construite avec %d chunks (persistée: %s).",
        len(chunks),
        persist,
    )
    return vectorstore


def load_existing_vectorstore(settings: RAGSettings) -> Chroma:
    """Recharge une base vectorielle Chroma déjà persistée sur disque."""
    persist_path = Path(settings.vectorstore_dir)
    if not persist_path.exists():
        raise VectorStoreError(
            f"Aucune base vectorielle trouvée dans '{persist_path}'. "
            "Lancez d'abord l'indexation (build_vectorstore)."
        )

    embeddings = build_embeddings(settings)
    try:
        return Chroma(
            persist_directory=str(persist_path),
            embedding_function=embeddings,
        )
    except Exception as exc:
        raise VectorStoreError(f"Échec du rechargement de la base vectorielle : {exc}") from exc
