"""
config.py
---------
Configuration centralisée du pipeline RAG, typée avec Pydantic.
Toutes les valeurs sont surchargeables via variables d'environnement
(fichier .env pris en charge automatiquement).
"""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RAGSettings(BaseSettings):
    """Paramètres de configuration du pipeline RAG."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Chemins ---
    knowledge_base_dir: Path = Field(
        default=Path("data/knowledge_base"),
        description="Répertoire contenant les fichiers markdown de la base de connaissance.",
    )
    vectorstore_dir: Path = Field(
        default=Path("data/chroma_db"),
        description="Répertoire de persistance de la base vectorielle Chroma.",
    )

    # --- Modèles Ollama (open-source, exécution locale) ---
    llm_model: str = Field(default="llama3.2", description="Modèle LLM Ollama utilisé pour la génération.")
    embedding_model: str = Field(
        default="nomic-embed-text",
        description="Modèle d'embedding Ollama utilisé pour la vectorisation.",
    )
    ollama_base_url: str = Field(default="http://localhost:11434", description="URL du serveur Ollama local.")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # --- Découpage des documents ---
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)

    # --- Récupération (retrieval) ---
    retriever_k: int = Field(default=4, gt=0, description="Nombre de documents pertinents à récupérer.")
    search_type: str = Field(default="mmr", description="Type de recherche: 'similarity' ou 'mmr'.")

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_smaller_than_chunk(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size")
        if chunk_size is not None and v >= chunk_size:
            raise ValueError("chunk_overlap doit être strictement inférieur à chunk_size.")
        return v

    @field_validator("search_type")
    @classmethod
    def validate_search_type(cls, v: str) -> str:
        allowed = {"similarity", "mmr"}
        if v not in allowed:
            raise ValueError(f"search_type doit être l'un de {allowed}, reçu: {v}")
        return v


settings = RAGSettings()
