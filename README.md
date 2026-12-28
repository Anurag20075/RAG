# NeuroStack

Ask questions about text-based PDFs and see which pages supplied the evidence. This repository contains the FastAPI backend. You can try it in your browser before connecting a frontend.

## Start here on Windows

Open the folder containing `main.py` in VS Code. Open **Terminal → New Terminal** and use PowerShell. If the project's `.venv` already exists, run this command.

```powershell
.\.venv\Scripts\python.exe main.py
```

Open [Swagger UI](http://127.0.0.1:8000/docs). Expand **GET /**, click **Try it out**, then **Execute**. Look for `200` and `NeuroStack API is running.` Stop the server with **Ctrl+C**.

**First time here?** [Install and configure the backend](docs/GETTING_STARTED.md). Startup and the health check need no API keys. Uploading a new PDF and asking questions can use live provider quota, even when evaluation is offline.

## Pick your next step

| I want to… | Open |
| --- | --- |
| Start from scratch or fix a startup problem | [Getting started](docs/GETTING_STARTED.md) |
| Understand how a PDF becomes an answer | [Architecture and worked example](docs/ARCHITECTURE.md) |
| Find where a behavior is implemented | [File guide](docs/FILE_GUIDE.md) |
| See the request and response for each endpoint | [API guide](docs/API_GUIDE.md) |
| Run tests and practice without spending quota | [Testing guide](docs/TESTING_GUIDE.md) |
| Connect a browser frontend | [Frontend integration](docs/FRONTEND_INTEGRATION.md) |
| Explore search settings or interpret older benchmarks | [Hybrid search](docs/HYBRID_SEARCH.md) · [Evaluation](docs/EVALUATION.md) |

## Project map

```text
main.py       Starts FastAPI and connects the routes
app/          Backend code
  api/        HTTP endpoints
  schemas/    Rules for incoming and outgoing data
  services/   Uploads, documents, conversations and answers
  retrieval/  Find and rank relevant text
  database/   ChromaDB connection
  core/       Settings and paths
tests/        Offline regression tests
docs/         Guides
evaluate.py   Separate evaluation command
evaluation/   Evaluation tools, cache and quota controls
```

**Local development only.** The API has no user authentication. Anyone who can reach it can read shared conversations and delete documents. Keep it on loopback. Keep `.env`, local databases, uploads and evaluation caches private. The two sample PDFs already tracked in this repository are evaluation fixtures.
