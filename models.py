"""
models.py
---------
Schémas Pydantic utilisés pour typer les échanges entre les différents
composants du pipeline (entrée utilisateur, documents source, réponse finale).
"""

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class SearchType(str, Enum):
    SIMILARITY = "similarity"
    MMR = "mmr"


class RAGQuery(BaseModel):
    """Requête envoyée au pipeline RAG."""

    question: str = Field(..., min_length=1, description="Question posée par l'utilisateur.")
    top_k: int = Field(default=4, gt=0, le=20, description="Nombre de documents à récupérer.")

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("La question ne peut pas être vide ou composée uniquement d'espaces.")
        return v.strip()


class SourceDocument(BaseModel):
    """Représentation typée d'un extrait de document source utilisé pour la réponse."""

    content: str = Field(..., description="Contenu textuel de l'extrait.")
    source: str = Field(..., description="Chemin ou nom du fichier source.")
    chunk_index: int | None = Field(default=None, description="Index du chunk dans le document d'origine.")


class RAGResponse(BaseModel):
    """Réponse structurée renvoyée par le pipeline RAG."""

    question: str
    answer: str
    sources: list[SourceDocument] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    model_used: str

    def format_for_cli(self) -> str:
        """Formate la réponse pour un affichage lisible en ligne de commande."""
        lines = [
            f"Question : {self.question}",
            f"Réponse  : {self.answer}",
            "",
            "Sources utilisées :",
        ]
        if not self.sources:
            lines.append("  (aucune source trouvée)")
        for i, src in enumerate(self.sources, start=1):
            lines.append(f"  [{i}] {src.source} (chunk #{src.chunk_index})")
        return "\n".join(lines)
