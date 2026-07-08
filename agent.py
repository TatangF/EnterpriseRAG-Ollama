"""
agent.py
--------
Structuration d'une architecture d'agent : le pipeline RAG est exposé comme
un "outil" (tool) typé avec Pydantic, que l'agent peut invoquer pour répondre
aux questions de l'utilisateur portant sur la base de connaissance interne.

Cette structure est volontairement simple mais extensible : on peut ajouter
d'autres outils (ex: recherche web, calculatrice, appel API interne) sans
modifier la logique de routage de l'agent.
"""

import logging
from typing import Callable

from pydantic import BaseModel, Field

from exceptions import RAGSystemError
from models import RAGQuery, RAGResponse
from rag_chain import RAGPipeline

logger = logging.getLogger(__name__)


class ToolInput(BaseModel):
    """Entrée typée standard pour un outil de l'agent."""

    query: str = Field(..., min_length=1, description="Requête en langage naturel à traiter.")


class ToolOutput(BaseModel):
    """Sortie typée standard renvoyée par un outil de l'agent."""

    success: bool
    content: str
    error: str | None = None


class Tool(BaseModel):
    """Représentation typée d'un outil disponible pour l'agent."""

    model_config = {"arbitrary_types_allowed": True}

    name: str
    description: str
    handler: Callable[[ToolInput], ToolOutput]


class KnowledgeBaseTool:
    """Outil qui interroge la base de connaissance interne via le pipeline RAG."""

    name = "knowledge_base_search"
    description = (
        "Recherche une information dans la base de connaissance markdown de "
        "l'entreprise et renvoie une réponse sourcée."
    )

    def __init__(self, rag_pipeline: RAGPipeline):
        self._pipeline = rag_pipeline

    def __call__(self, tool_input: ToolInput) -> ToolOutput:
        try:
            rag_query = RAGQuery(question=tool_input.query)
            response: RAGResponse = self._pipeline.query(rag_query)
            return ToolOutput(success=True, content=response.format_for_cli())
        except RAGSystemError as exc:
            logger.error("Erreur métier lors de l'appel de l'outil %s : %s", self.name, exc)
            return ToolOutput(success=False, content="", error=str(exc))
        except Exception as exc:  # garde-fou ultime : l'agent ne doit jamais crasher
            logger.exception("Erreur inattendue dans l'outil %s", self.name)
            return ToolOutput(success=False, content="", error=f"Erreur inattendue : {exc}")


class RAGAgent:
    """
    Agent minimaliste orchestrant un ou plusieurs outils.

    Pour ce cas d'usage, un seul outil est enregistré (recherche RAG), mais
    l'architecture par registre (`self._tools`) permet d'en ajouter d'autres
    sans toucher à `run()`.
    """

    def __init__(self, rag_pipeline: RAGPipeline):
        knowledge_tool = KnowledgeBaseTool(rag_pipeline)
        self._tools: dict[str, Tool] = {
            knowledge_tool.name: Tool(
                name=knowledge_tool.name,
                description=knowledge_tool.description,
                handler=knowledge_tool,
            )
        }

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def run(self, user_query: str, tool_name: str = "knowledge_base_search") -> ToolOutput:
        """
        Route la requête utilisateur vers l'outil demandé.

        Dans une version plus avancée, ce routage serait délégué à un LLM
        (tool-calling natif via `bind_tools`). Il est ici explicite pour
        garder l'exemple lisible et déterministe.
        """
        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolOutput(
                success=False,
                content="",
                error=f"Outil inconnu : '{tool_name}'. Outils disponibles : {self.list_tools()}",
            )

        tool_input = ToolInput(query=user_query)
        return tool.handler(tool_input)
