"""
ingestion.py
------------
Chargement et découpage (chunking) des documents markdown de la base
de connaissance d'entreprise.
"""

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownTextSplitter

from config import RAGSettings
from exceptions import EmptyKnowledgeBaseError, KnowledgeBaseError

logger = logging.getLogger(__name__)


def load_markdown_documents(knowledge_base_dir: Path) -> list[Document]:
    """
    Charge tous les fichiers .md d'un répertoire (récursivement) en objets Document.

    Raises:
        KnowledgeBaseError: si le répertoire n'existe pas ou n'est pas lisible.
        EmptyKnowledgeBaseError: si aucun fichier markdown n'est trouvé.
    """
    if not knowledge_base_dir.exists():
        raise KnowledgeBaseError(f"Le répertoire '{knowledge_base_dir}' n'existe pas.")
    if not knowledge_base_dir.is_dir():
        raise KnowledgeBaseError(f"'{knowledge_base_dir}' n'est pas un répertoire.")

    md_files = sorted(knowledge_base_dir.rglob("*.md"))
    if not md_files:
        raise EmptyKnowledgeBaseError(
            f"Aucun fichier .md trouvé dans '{knowledge_base_dir}'. "
            "Ajoutez au moins un document avant de lancer le pipeline."
        )

    documents: list[Document] = []
    for file_path in md_files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Impossible de lire %s (%s) — fichier ignoré.", file_path, exc)
            continue

        if not text.strip():
            logger.warning("Fichier vide ignoré : %s", file_path)
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={"source": str(file_path.relative_to(knowledge_base_dir))},
            )
        )

    if not documents:
        raise EmptyKnowledgeBaseError(
            f"Tous les fichiers markdown de '{knowledge_base_dir}' sont vides ou illisibles."
        )

    logger.info("%d document(s) markdown chargé(s) depuis '%s'.", len(documents), knowledge_base_dir)
    return documents


def split_documents(documents: list[Document], settings: RAGSettings) -> list[Document]:
    """Découpe les documents en chunks adaptés à la taille de contexte du LLM."""
    splitter = MarkdownTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(documents)

    # On numérote chaque chunk au sein de son document source, utile pour la traçabilité.
    counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        counters[source] = counters.get(source, -1) + 1
        chunk.metadata["chunk_index"] = counters[source]

    logger.info("%d chunk(s) générés à partir de %d document(s).", len(chunks), len(documents))
    return chunks
