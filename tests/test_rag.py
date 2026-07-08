"""
tests/test_rag.py
------------------
Suite de tests pytest.

- Les tests d'ingestion et de modèles Pydantic sont purement locaux (pas de
  dépendance externe).
- Les tests impliquant Ollama/Chroma sont mockés pour pouvoir tourner en CI
  sans serveur Ollama disponible.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RAGSettings  # noqa: E402
from exceptions import EmptyKnowledgeBaseError, KnowledgeBaseError  # noqa: E402
from ingestion import load_markdown_documents, split_documents  # noqa: E402
from models import RAGQuery, RAGResponse, SourceDocument  # noqa: E402


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def settings() -> RAGSettings:
    return RAGSettings(chunk_size=200, chunk_overlap=20)


@pytest.fixture
def temp_knowledge_base(tmp_path: Path) -> Path:
    kb_dir = tmp_path / "knowledge_base"
    kb_dir.mkdir()
    (kb_dir / "doc1.md").write_text(
        "# Titre\n\n" + ("Ceci est une phrase de test. " * 40),
        encoding="utf-8",
    )
    (kb_dir / "doc2.md").write_text("# Autre document\n\nContenu court.", encoding="utf-8")
    return kb_dir


# --------------------------------------------------------------------------
# Tests : config.py
# --------------------------------------------------------------------------

class TestRAGSettings:
    def test_default_settings_are_valid(self):
        s = RAGSettings()
        assert s.chunk_overlap < s.chunk_size
        assert s.search_type in {"similarity", "mmr"}

    def test_invalid_overlap_raises(self):
        with pytest.raises(ValueError):
            RAGSettings(chunk_size=100, chunk_overlap=100)

    def test_invalid_search_type_raises(self):
        with pytest.raises(ValueError):
            RAGSettings(search_type="invalid_type")


# --------------------------------------------------------------------------
# Tests : models.py
# --------------------------------------------------------------------------

class TestModels:
    def test_rag_query_strips_whitespace(self):
        q = RAGQuery(question="  Quelle est la politique de congés ?  ")
        assert q.question == "Quelle est la politique de congés ?"

    def test_rag_query_rejects_blank_question(self):
        with pytest.raises(ValueError):
            RAGQuery(question="   ")

    def test_rag_response_format_for_cli(self):
        response = RAGResponse(
            question="Q ?",
            answer="R.",
            sources=[SourceDocument(content="...", source="doc1.md", chunk_index=0)],
            model_used="llama3.2",
        )
        formatted = response.format_for_cli()
        assert "doc1.md" in formatted
        assert "Q ?" in formatted

    def test_rag_response_no_sources(self):
        response = RAGResponse(question="Q ?", answer="R.", sources=[], model_used="llama3.2")
        assert "aucune source" in response.format_for_cli()


# --------------------------------------------------------------------------
# Tests : ingestion.py
# --------------------------------------------------------------------------

class TestIngestion:
    def test_load_markdown_documents_success(self, temp_knowledge_base: Path):
        docs = load_markdown_documents(temp_knowledge_base)
        assert len(docs) == 2
        sources = {d.metadata["source"] for d in docs}
        assert sources == {"doc1.md", "doc2.md"}

    def test_load_missing_directory_raises(self, tmp_path: Path):
        with pytest.raises(KnowledgeBaseError):
            load_markdown_documents(tmp_path / "does_not_exist")

    def test_load_empty_directory_raises(self, tmp_path: Path):
        empty_dir = tmp_path / "empty_kb"
        empty_dir.mkdir()
        with pytest.raises(EmptyKnowledgeBaseError):
            load_markdown_documents(empty_dir)

    def test_split_documents_produces_chunk_index(self, temp_knowledge_base: Path, settings: RAGSettings):
        docs = load_markdown_documents(temp_knowledge_base)
        chunks = split_documents(docs, settings)
        assert len(chunks) >= len(docs)
        for chunk in chunks:
            assert "chunk_index" in chunk.metadata
            assert isinstance(chunk.metadata["chunk_index"], int)


# --------------------------------------------------------------------------
# Tests : agent.py (mocké, sans dépendance à Ollama réel)
# --------------------------------------------------------------------------

class TestAgent:
    def test_agent_routes_to_known_tool(self):
        from agent import RAGAgent

        fake_pipeline = MagicMock()
        fake_pipeline.query.return_value = RAGResponse(
            question="Q ?",
            answer="Réponse simulée.",
            sources=[],
            model_used="llama3.2",
        )

        agent = RAGAgent(fake_pipeline)
        result = agent.run("Quelle est la politique de congés ?")

        assert result.success is True
        assert "Réponse simulée" in result.content

    def test_agent_unknown_tool_returns_error(self):
        from agent import RAGAgent

        agent = RAGAgent(MagicMock())
        result = agent.run("question", tool_name="outil_inexistant")

        assert result.success is False
        assert "Outil inconnu" in result.error

    def test_agent_handles_pipeline_exception_gracefully(self):
        from agent import RAGAgent
        from exceptions import RetrievalError

        fake_pipeline = MagicMock()
        fake_pipeline.query.side_effect = RetrievalError("Erreur simulée de retrieval")

        agent = RAGAgent(fake_pipeline)
        result = agent.run("Une question ?")

        assert result.success is False
        assert "Erreur simulée" in result.error


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
