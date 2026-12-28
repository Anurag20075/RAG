# Where to find things

[Home](../README.md) · [Architecture](ARCHITECTURE.md) · [Testing](TESTING_GUIDE.md)

In VS Code, press **Ctrl+P** and type a filename. Press **Ctrl+Shift+F** to search for a function. Start with a single request and follow the calls below. Files named `__init__.py` mark Python packages.

## Trace a request

| If you are testing… | Read in this order |
| --- | --- |
| Server startup | [main.py](../main.py) → [config.py](../app/core/config.py). The first file registers routes and browser origins. The second loads settings and resolves paths |
| PDF upload | [api/documents.py](../app/api/documents.py) `upload_pdf` → [pdf_service.py](../app/services/pdf_service.py) `process_pdf`, `prepare_pdf` and `_index_document` → [embedding_service.py](../app/services/embedding_service.py) `embed_documents` → [chroma.py](../app/database/chroma.py) `get_collection` |
| List, inspect or delete a document | [api/documents.py](../app/api/documents.py) → [document_service.py](../app/services/document_service.py) `documents`, `selected_chunks` and `delete_document` |
| Ask a question | [api/questions.py](../app/api/questions.py) `ask` → [rag_service.py](../app/services/rag_service.py) `ask_question` and `retrieve_context` → [retrieval/service.py](../app/retrieval/service.py) `search` → [llm_service.py](../app/services/llm_service.py) `generate_answer` |
| Chat history | [api/conversations.py](../app/api/conversations.py) → [conversation_service.py](../app/services/conversation_service.py) for SQLite reads, writes and scope checks. Follow-up wording comes from [conversation_context.py](../app/services/conversation_context.py) `build_context` |
| Invalid input or unexpected JSON | [schemas.py](../app/schemas/schemas.py) defines required fields, optional fields, validation limits and serialized responses |

## Inside retrieval

| File | Responsibility |
| --- | --- |
| [service.py](../app/retrieval/service.py) | Calls Chroma for dense search, rejects distant hits, selects the search mode and combines candidates |
| [tokenizer.py](../app/retrieval/tokenizer.py) | Splits text into searchable terms and handles identifiers |
| [bm25.py](../app/retrieval/bm25.py) | Scores keyword matches and checks term coverage |
| [index.py](../app/retrieval/index.py) | Builds the in-memory keyword index, creates selected subsets and coordinates writes |
| [fusion.py](../app/retrieval/fusion.py) | Combines ranked lists using `rrf` |
| [reranker.py](../app/retrieval/reranker.py) | Loads the cached MiniLM model and reorders eligible passages |

## Code, settings and stored data

Paths below are defaults relative to the project root. A folder or database may appear only after its first use.

| Location | What's there |
| --- | --- |
| [requirements.txt](../requirements.txt), `.venv/` | Dependency list and local Python installation |
| [.env.example](../.env.example), `.env` | Shareable template and private settings. Never paste your keys into the template |
| `uploads/` | Original PDFs. Copying a PDF here alone does not index it |
| `chroma_db/` | Persistent `neurostack_docs` collection with passages, embeddings and metadata |
| `conversations.sqlite3` | Conversations and turns, including questions, answers and source references |
| `.eval_cache/`, `.hybrid_eval/` | Separate evaluation state. Phase 9 has its own cache under `.hybrid_eval/phase9/` |
| [tests/](../tests/) | Regression tests grouped by feature. Run them with unittest discovery |

Keep the upload directory and Chroma database together when backing up a stopped server. Changing storage paths can make the app appear empty. Avoid editing database files by hand.

## Evaluation files for later

[evaluate.py](../evaluate.py) is the command-line entry point. In [evaluation/](../evaluation/), `settings.py` reads limits, `runner.py` coordinates cases, `providers.py` calls live providers when authorized, `quota.py` reserves attempts, `cache.py` saves vectors, `comparison.py` compares retrieval modes and `metrics.py` calculates scores.

[evaluation.json](../evaluation.json) holds synthetic cases. [pdf_questions.psv](../pdf_questions.psv) contains labeled guide questions separated by vertical bars. [guide_offline_results.csv](../guide_offline_results.csv) and the [performance report](../NeuroStack-Performance-Report.pdf) are historical artifacts. They are not fresh measurements of this build.

## Updating an older Python script

The HTTP routes are unchanged. Python imports now use packages. For example, use `from app.core.config import ROOT`, `from app.services.rag_service import ask_question` and `from app.retrieval.service import search`. Keep launching from [main.py](../main.py).
