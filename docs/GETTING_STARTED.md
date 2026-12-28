# Getting started on Windows

[Home](../README.md) · [Try the offline checks](TESTING_GUIDE.md)

## 1. Open the correct folder

Choose **File → Open Folder** in VS Code and select the folder with `main.py`, `requirements.txt` and `app`. Open a PowerShell terminal there. Guide commands always start here, even when the guide itself is inside `docs`.

```powershell
Get-Location
Test-Path .\main.py
Test-Path .\.venv\Scripts\python.exe
```

The first check should print `True`. If the second also prints `True`, skip installation and go to step 3. A virtual environment is a private Python installation for this project.

## 2. Install once on a new machine

This project was tested with Python 3.12 on Windows. With the Python launcher installed, run each line in order.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Installation needs internet access and can take time because PyTorch is large. In VS Code, use **Python: Select Interpreter** to choose `.venv\Scripts\python.exe`. The commands here call that interpreter directly, so PowerShell activation is optional.

## 3. Start without any provider requests

```powershell
.\.venv\Scripts\python.exe main.py
```

Leave the terminal running. Wait for **Application startup complete**. Use a second terminal for commands.

| URL | What you should see |
| --- | --- |
| [Home](http://127.0.0.1:8000/) | A short JSON status message |
| [Swagger UI](http://127.0.0.1:8000/docs) | Expandable API operations |
| [OpenAPI](http://127.0.0.1:8000/openapi.json) | The machine-readable contract for your frontend |

The home page checks that FastAPI started. It does not validate keys or test retrieval. Press **Ctrl+C** in the server terminal to stop. Restart after changing settings. Use one server process because the keyword index lives in process memory.

## 4. Configure live features only when ready

Keep an existing `.env`. On a fresh checkout create one only if missing.

```powershell
if (-not (Test-Path .\.env)) { Copy-Item .\.env.example .\.env }
```

Open `.env` privately in VS Code. Fill in `GEMINI_API_KEY` for embeddings and `GROQ_API_KEY` for answers using your existing free-tier credentials. Keep keys out of frontend code, screenshots and commits. The server reads shell variables first, then `.env`. [Settings](../app/core/config.py) supply defaults when values are absent.

| Setting | Default | What it controls |
| --- | --- | --- |
| `RETRIEVAL_MODE` | `dense` | Semantic search. Alternatives are `bm25` and `hybrid` |
| `RETRIEVAL_TOP_K` | `3` | Maximum passages used for an answer |
| `RERANK_ENABLED` | `false` | Optional local model that reorders candidates |
| `RERANK_CANDIDATE_K` | `10` | Candidate pool before reranking |
| `HISTORY_TURNS` / `HISTORY_MAX_CHARS` | `5` / `4000` | Maximum previous exchanges and text characters used for a follow-up |
| `EVAL_MODE` / `EVAL_ALLOW_LIVE_API` | `offline` / `false` | Evaluation command only. These do **not** disable live FastAPI requests |

To try hybrid search for one PowerShell session, set `$env:RETRIEVAL_MODE = 'hybrid'` before starting. Close that terminal to discard the override. See [model setup](HYBRID_SEARCH.md) before enabling reranking on another machine. No model download is required for the default mode.

## 5. If startup fails

| Symptom | Check |
| --- | --- |
| Python executable missing | Check the working folder and repeat step 2 if the environment is absent |
| `ModuleNotFoundError` | Use the project interpreter and install the pinned requirements. Avoid running individual files inside `app` |
| Port 8000 already in use | Stop your earlier server with **Ctrl+C**, or run `.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8001` and use 8001 in all URLs |
| Settings validation error | Check spelling and positive numeric limits in `.env` and any shell overrides |
| Empty document list | Check `CHROMA_DB_PATH` and [storage locations](FILE_GUIDE.md) before uploading anything again |

Continue with the [offline practice session](TESTING_GUIDE.md).
