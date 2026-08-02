"""
rag_chain.py
------------
Construction de la chaîne RAG avec LCEL : retriever -> prompt -> LLM -> parsing.
Le LLM utilisé est un modèle open-source exécuté localement via Ollama.
"""

import logging

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_ollama import OllamaLLM

from config import RAGSettings
from exceptions import GenerationError, OllamaConnectionError, RetrievalError
from models import RAGQuery, RAGResponse, SourceDocument

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """Tu es un assistant d'entreprise expert, chargé de répondre \
uniquement à partir du contexte fourni ci-dessous.

Règles strictes :
- Si la réponse ne se trouve pas dans le contexte, dis clairement que \
l'information n'est pas disponible dans la base de connaissance.
- Ne fabrique jamais d'information.
- Réponds en français, de manière claire et concise.

Contexte :
{context}

Question : {question}

Réponse :"""


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_llm(settings: RAGSettings) -> OllamaLLM:
    try:
        return OllamaLLM(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
        )
    except Exception as exc:  # pragma: no cover - dépend de l'environnement local
        raise OllamaConnectionError(
            f"Impossible d'initialiser le LLM Ollama ('{settings.llm_model}'). "
            "Vérifiez qu'Ollama est démarré (`ollama serve`) et que le modèle est bien "
            f"téléchargé (`ollama pull {settings.llm_model}`)."
        ) from exc


class RAGPipeline:
    """Encapsule le retriever, le prompt, le LLM et l'exposition d'une API typée."""

    def __init__(self, vectorstore: Chroma, settings: RAGSettings):
        self.settings = settings
        self.llm = build_llm(settings)
        self.retriever = vectorstore.as_retriever(
            search_type=settings.search_type,
            search_kwargs={"k": settings.retriever_k},
        )
        self.prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

        # Chaîne LCEL : on garde les documents source à part pour pouvoir
        # les restituer dans la réponse typée (RAGResponse).
        self._chain = RunnableParallel(
            {
                "context": self.retriever | _format_docs,
                "question": RunnablePassthrough(),
                "source_docs": self.retriever,
            }
        ).assign(
            answer=(
                {"context": lambda x: x["context"], "question": lambda x: x["question"]}
                | self.prompt
                | self.llm
                | StrOutputParser() 
            ) # # Pipeline LCEL principal de génération de la réponse.
        )

    def query(self, rag_query: RAGQuery) -> RAGResponse:
        """Exécute la chaîne RAG pour une requête typée et renvoie une réponse typée."""
        try:
            result = self._chain.invoke(rag_query.question)
        except OllamaConnectionError:
            raise
        except Exception as exc:
            raise GenerationError(f"Échec lors de la génération de la réponse : {exc}") from exc

        try:
            sources = [
                SourceDocument(
                    content=doc.page_content,
                    source=doc.metadata.get("source", "inconnu"),
                    chunk_index=doc.metadata.get("chunk_index"),
                )
                for doc in result.get("source_docs", [])
            ]
        except Exception as exc:
            raise RetrievalError(f"Échec lors du formatage des documents récupérés : {exc}") from exc

        return RAGResponse(
            question=rag_query.question,
            answer=result["answer"].strip(),
            sources=sources,
            model_used=self.settings.llm_model,
        )
