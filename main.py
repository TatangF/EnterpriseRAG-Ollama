"""
main.py
-------
Point d'entrée CLI : indexe la base de connaissance markdown puis lance
une boucle de questions/réponses via l'agent RAG.

Usage :
    python main.py                  # indexe + boucle interactive
    python main.py --rebuild-index  # force la réindexation complète
"""

import argparse
import logging
import sys

from agent import RAGAgent
from config import settings
from exceptions import RAGSystemError
from ingestion import load_markdown_documents, split_documents
from rag_chain import RAGPipeline
from vectorstore import build_vectorstore, load_existing_vectorstore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("main")


def initialize_pipeline(rebuild_index: bool) -> RAGPipeline:
    """Construit ou recharge la base vectorielle, puis instancie le pipeline RAG."""
    if rebuild_index or not settings.vectorstore_dir.exists():
        logger.info("Indexation de la base de connaissance depuis '%s'...", settings.knowledge_base_dir)
        documents = load_markdown_documents(settings.knowledge_base_dir)
        chunks = split_documents(documents, settings)
        vectorstore = build_vectorstore(chunks, settings)
    else:
        logger.info("Chargement de la base vectorielle existante depuis '%s'...", settings.vectorstore_dir)
        vectorstore = load_existing_vectorstore(settings)

    return RAGPipeline(vectorstore, settings)


def interactive_loop(agent: RAGAgent) -> None:
    print("\n=== Assistant RAG (base de connaissance interne) ===")
    print("Tapez votre question, ou 'exit' / 'quit' pour arrêter.\n")

    while True:
        try:
            user_input = input("Question > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFin de session.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Fin de session.")
            break

        result = agent.run(user_input)
        if result.success:
            print(f"\n{result.content}\n")
        else:
            print(f"\n[Erreur] {result.error}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pipeline RAG local basé sur LangChain + Ollama.")
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force la réindexation complète de la base de connaissance.",
    )
    args = parser.parse_args()

    try:
        pipeline = initialize_pipeline(rebuild_index=args.rebuild_index)
    except RAGSystemError as exc:
        logger.error("Échec de l'initialisation du pipeline : %s", exc)
        return 1
    except Exception:
        logger.exception("Erreur inattendue lors de l'initialisation.")
        return 1

    agent = RAGAgent(pipeline)
    interactive_loop(agent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
