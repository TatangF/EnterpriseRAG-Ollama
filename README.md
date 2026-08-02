# EnterpriseRAG-Ollama — Fully Local RAG Pipeline with LangChain + Ollama

An end-to-end Retrieval-Augmented Generation (RAG) pipeline built on top of
an internal markdown knowledge base, using **LangChain** orchestration with
an **open-source LLM served locally via Ollama**. No document content and
no query ever leaves the local machine.

The project demonstrates a production-oriented RAG architecture designed
for rapid portability across cloud environments: the pipeline logic
(loading, chunking, indexing, retrieval, generation, agent routing) is
fully decoupled from the LLM provider and the runtime environment, with
strict typing and explicit error handling throughout.

> **Zero data leakage.** Both the LLM and the embedding model run locally
> through Ollama  no document and no query is ever sent to a third party.
> This is a key differentiator for any context where confidentiality of
> business data (HR, security, regulated environments) is a hard
> requirement.

## Architecture

```
rag_system/
├── config.py            # Typed configuration (Pydantic Settings)
├── models.py             # Pydantic schemas (RAGQuery, RAGResponse, SourceDocument...)
├── exceptions.py          # Custom exception hierarchy
├── ingestion.py           # Loading and chunking of markdown files
├── vectorstore.py          # Chroma vector store build / reload (Ollama embeddings)
├── rag_chain.py           # RAG chain in LCEL (retriever -> prompt -> LLM)
├── agent.py              # Agent architecture: RAG exposed as a typed "tool"
├── main.py               # Interactive CLI entry point
├── data/knowledge_base/     # Example markdown documents (HR, deployment, security)
└── tests/test_rag.py        # Pytest suite (mocks for Ollama/Chroma)
```

### Design decisions

- **Strict Pydantic typing.** Every boundary of the pipeline  query,
  response, source document, configuration  is a validated Pydantic
  model, not a plain dict. This removes an entire class of runtime errors
  and makes the pipeline's contracts explicit and self-documenting.
- **Robust exception handling.** A dedicated business-exception hierarchy
  (`KnowledgeBaseError`, `OllamaConnectionError`, `RetrievalError`,
  `GenerationError`, ...) replaces generic, silent `except Exception`
  blocks. Every failure carries an actionable message, which matters in
  production when the LLM backend, the vector store, or the knowledge base
  can each fail independently and for different reasons.
- **Extensible agent architecture.** RAG is encapsulated as a `Tool` with
  a typed input/output contract. Adding a second tool (web search, an
  internal API call, a database lookup) does not require touching the
  agent's routing logic  the abstraction was designed for that from the
  start.
- **Fully open-source and local.** LLM and embeddings run through Ollama
  (`llama3.2` + `nomic-embed-text`), with Chroma as the local vector
  store. No API keys, no external inference cost, no network dependency
  at inference time.
- **Testability by design.** Ingestion and model tests run with zero
  external dependencies. Agent tests mock the underlying pipeline so the
  test suite doesn't require a live Ollama server in CI.

## Prerequisites

1. **Python 3.11+**
2. **Ollama** installed and running: https://ollama.com/download
3. Pull the required models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

4. Confirm Ollama is up:

```bash
ollama serve   # if not already running as a service
curl http://localhost:11434/api/tags
```

## Installation

```bash
cd rag_system
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # optional, to customize configuration
```

## Usage

### 1. Run the pipeline in interactive mode (auto-indexes on first run)

```bash
python main.py
```

```
Question > How many exceptional leave days are granted for a marriage?
```

### 2. Force a full re-index (after modifying the markdown files)

```bash
python main.py --rebuild-index
```

### 3. Run the test suite

```bash
pytest tests/ -v
```

## Adding your own documents

Drop your `.md` files into `data/knowledge_base/` (subfolders are
supported), then relaunch with `--rebuild-index`.

## Example walkthrough

**1. Pipeline startup**  the vector store is either loaded from disk or
built from scratch, followed by the interactive question loop:

![Pipeline startup](docs/screenshots/01_lancement.png)

**2. A classic pitfall: hallucination from a stale vector store**

If `data/chroma_db/` already contains an index  inherited from a
previous run, or shipped by mistake inside a delivered archive 
`main.py` will reload it as-is instead of re-indexing
`data/knowledge_base/`. In that case the LLM answers without the correct
context and **hallucinates a generic response**, disconnected from the
actual company policy:

![Hallucinated response without up-to-date context](docs/screenshots/02_hallucination_avant_reindex.png)

Fix: force a clean re-index with `python main.py --rebuild-index` (or
delete `data/chroma_db/` before relaunching). This failure mode is worth
calling out explicitly, since a stale local vector store is one of the
most common and hardest-to-diagnose bugs in RAG systems deployed outside
a fully managed environment.

**3. Expected output once the knowledge base is correctly indexed**

After re-indexing, the pipeline retrieves the correct chunk, cites its
sources, and answers with the exact information from the knowledge base:

![Correct response with cited sources](docs/screenshots/03_reponse_correcte_avec_sources.png)

## Roadmap

### Agent and orchestration

- Replace the explicit routing in `RAGAgent.run()` with native LLM
  tool-calling (`llm.bind_tools(...)`), so adding a third or fourth tool
  (web search, an internal API, a database lookup) is a matter of
  registering a new typed tool rather than extending a hand-written
  dispatch function.
- Introduce a routing confidence threshold: when the agent is not
  confident a tool call is warranted, fall back to a direct LLM answer
  with an explicit "no relevant context found" flag, instead of forcing
  a retrieval call on every query.

### Answer quality

- Move source citation into the generated response itself (structured
  output or constrained prompting), so citations are verifiable against
  the actual generation rather than only against the retriever's top-k
  output.
- Add re-ranking after initial retrieval (cross-encoder or LLM-based) to
  reduce the impact of embedding-similarity false positives on chunk
  selection.
- Automate answer-quality evaluation with RAGAS (faithfulness, context
  precision/recall, answer relevance) and wire it into CI so a
  regression in retrieval or prompt changes is caught before merge,
  not in production.

### Reliability and operations

- Add a query cache (exact-match and semantic) to cut redundant Ollama
  calls on repeated or near-duplicate questions, which matters more on
  local inference than on a hosted API where autoscaling absorbs load.
- Add a startup integrity check that compares the `chroma_db` index
  fingerprint against the current `knowledge_base` content hash, and
  refuses to serve  or forces a rebuild  if they diverge. This turns
  the stale-index hallucination failure mode documented above from a
  silent bug into a hard, visible error.
- Add structured observability: retrieval latency, generation latency,
  token counts, and failure rate broken down by exception type
  (`OllamaConnectionError`, `RetrievalError`, `GenerationError`), so
  degradation can be attributed to a specific layer of the pipeline
  rather than diagnosed from scratch each time.

### Scalability

- Benchmark Chroma against a dedicated vector database (Qdrant,
  Weaviate) once the knowledge base grows beyond a size where local
  file-based storage and single-process indexing remain practical.
- Add incremental indexing (index only new or changed documents) instead
  of a full `--rebuild-index`, to keep re-indexing cost proportional to
  the size of the change rather than the size of the knowledge base.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Author

**Ferol Tatang** — Data & AI Engineer (LLMOps, AI Agents & RAG)
[GitHub](https://github.com/TatangF) · [LinkedIn](https://www.linkedin.com/in/ferol-tatang)
