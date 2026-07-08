# EnterpriseRAG-Ollama — RAG 100% local avec LangChain + Ollama

Pipeline RAG (Retrieval-Augmented Generation) de bout en bout sur une base
de connaissance markdown d'entreprise, construit avec **LangChain** et un
LLM **open-source exécuté localement via Ollama** (aucune donnée n'est
envoyée à une API externe).

Le projet illustre une architecture RAG production-ready pensée pour être
portée rapidement sur n'importe quelle plateforme cloud : la logique du
pipeline (chargement, découpage, indexation, retrieval, génération, agent)
est isolée du provider LLM et de l'environnement d'exécution, avec typage
strict et gestion d'erreurs explicite.

> 🔒 **Zéro fuite de données** — le LLM et les embeddings tournent en local
> via Ollama : aucun document, aucune requête n'est envoyée à un tiers.
> Argument clé pour tout contexte où la confidentialité des données métier
> (RH, sécurité, déploiement) est critique.

## Architecture

```
rag_system/
├── config.py         # Configuration typée (Pydantic Settings)
├── models.py          # Schémas Pydantic (RAGQuery, RAGResponse, SourceDocument...)
├── exceptions.py       # Hiérarchie d'exceptions personnalisées
├── ingestion.py        # Chargement + découpage des fichiers markdown
├── vectorstore.py       # Construction / rechargement de la base Chroma (embeddings Ollama)
├── rag_chain.py        # Chaîne RAG en LCEL (retriever -> prompt -> LLM)
├── agent.py           # Architecture d'agent : le RAG exposé comme un "outil" typé
├── main.py            # Point d'entrée CLI interactif
├── data/knowledge_base/  # Documents markdown d'exemple (RH, déploiement, sécurité)
└── tests/test_rag.py    # Suite de tests pytest (mocks pour Ollama/Chroma)
```

### Choix de conception (pertinents pour le test)

- **Typage Pydantic strict** : chaque frontière du pipeline (requête,
  réponse, document source, configuration) est un modèle Pydantic validé,
  pas un simple dict.
- **Gestion d'exceptions robuste** : hiérarchie d'exceptions métier
  (`KnowledgeBaseError`, `OllamaConnectionError`, `RetrievalError`,
  `GenerationError`...) plutôt que des `except Exception` génériques
  silencieux ; chaque erreur porte un message actionnable.
- **Architecture d'agent extensible** : le RAG est encapsulé comme un
  `Tool` avec entrée/sortie typées. Ajouter un second outil (recherche web,
  appel API interne, etc.) ne modifie pas la logique de routage de l'agent.
- **100% open-source / local** : LLM et embeddings via Ollama
  (`llama3.2` + `nomic-embed-text`), stockage vectoriel via Chroma en local.
- **Testabilité** : les tests d'ingestion et de modèles tournent sans aucune
  dépendance externe ; les tests d'agent mockent le pipeline pour ne pas
  nécessiter un serveur Ollama actif en CI.

## Prérequis

1. **Python 3.11+**
2. **Ollama** installé et lancé : https://ollama.com/download
3. Télécharger les modèles nécessaires :

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

4. Vérifier qu'Ollama tourne bien :

```bash
ollama serve   # si ce n'est pas déjà un service actif
curl http://localhost:11434/api/tags
```

## Installation

```bash
cd rag_system
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # optionnel, pour personnaliser la config
```

## Utilisation

### 1. Lancer le pipeline en mode interactif (indexe automatiquement au premier lancement)

```bash
python main.py
```

```
Question > Combien de jours de congés exceptionnels pour un mariage ?
```

### 2. Forcer une réindexation complète (après avoir modifié les .md)

```bash
python main.py --rebuild-index
```

### 3. Lancer les tests

```bash
pytest tests/ -v
```

## Ajouter vos propres documents

Déposez simplement vos fichiers `.md` dans `data/knowledge_base/`
(sous-dossiers acceptés), puis relancez avec `--rebuild-index`.

## Pistes d'évolution

- Remplacer le routage explicite de `RAGAgent.run()` par du *tool-calling*
  natif du LLM (`llm.bind_tools(...)`) pour un routage multi-outils dynamique.
- Ajouter un mécanisme de citation des sources dans la réponse générée
  (prompt engineering ou structured output).
- Ajouter un cache de requêtes et une évaluation automatique (RAGAS) de la
  qualité des réponses (fidélité, pertinence du contexte).

## Licence

Ce projet est distribué sous licence MIT — voir [LICENSE](LICENSE).

## Auteur

**Ferol Tatang** — Ingénieur Data & IA (LLMOps, Agents IA & RAG)
[GitHub](https://github.com/TatangF) · [LinkedIn](https://www.linkedin.com/in/ferol-tatang)

