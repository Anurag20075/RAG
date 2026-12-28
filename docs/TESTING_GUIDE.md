# Test NeuroStack yourself

[Home](../README.md) · [Setup](GETTING_STARTED.md) · [API examples](API_GUIDE.md)

Start with sections 1 and 2. Neither requires a live provider request. Section 3 is a checklist for later.

## 1. Run the offline regression suite

Open PowerShell in the project root. You do not need to start the server.

```powershell
$env:EVAL_MODE = 'offline'
$env:EVAL_ALLOW_LIVE_API = 'false'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Each test name describes a behavior. Look at the final summary first. `OK` means the assertions passed. `FAIL` means an expected result differed. `ERROR` means an exception interrupted the test. The suite had 99 tests at the time of this reorganization. The malformed-PDF test may print `EOF marker not found`. A FastAPI test-client deprecation warning may also appear. Check the final status.

Tests use fake provider responses, fixed vectors or isolated data. Passing tests do not measure real answer accuracy.

**Run one area** by changing the filename in this command.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_conversations.py" -v
```

| Check | Test filenames under `tests/` |
| --- | --- |
| Settings and safe imports | `test_config.py` |
| Upload limits, duplicates and rollback | `test_security.py`, `test_ingestion.py` |
| Document selection and deletion | `test_documents.py` |
| Conversation history and follow-ups | `test_conversations.py` |
| Search, fusion and reranking | `test_retrieval.py`, `test_tokenizer.py`, `test_bm25.py`, `test_fusion.py`, `test_hybrid_retrieval.py`, `test_reranker.py` |
| Provider behavior and evaluation controls | `test_providers.py`, `test_evaluation*.py`, `test_hybrid_evaluation.py` |

## 2. Practice requests without changing your normal data

Use a **new PowerShell terminal**. These variables redirect storage for this terminal only. Use port 8001 to distinguish this practice server from a regular one.

```powershell
$practice = Join-Path $env:TEMP ("neurostack-" + [guid]::NewGuid())
$env:CONVERSATION_DB_PATH = Join-Path $practice 'practice.sqlite3'
$env:CHROMA_DB_PATH = Join-Path $practice 'chroma'
$env:UPLOAD_DIR = Join-Path $practice 'uploads'
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8001
```

Open [practice Swagger UI](http://127.0.0.1:8001/docs). Expand each operation, choose **Try it out**, fill in the body or path field and select **Execute**. Read **Server response** below the button.

| Step | Action | Expected result |
| --- | --- | --- |
| 1 | `GET /` | 200 and the running message |
| 2 | `POST /conversations` with `{"title":"Practice"}` | 201. Copy the returned `conversation_id` without quotes |
| 3 | `PATCH /conversations/{conversation_id}` with that ID and `{"title":"Renamed"}` | 200 and the new title |
| 4 | `GET /conversations/{conversation_id}` using the same ID | 200 and `turns: []` |
| 5 | `POST /ask` with exactly `{"question":" "}` | 422. The blank question is rejected before retrieval |
| 6 | Delete **only the practice conversation** with `DELETE /conversations/{conversation_id}` | 204 and no body |
| 7 | Repeat step 4 | 404 because that conversation was removed |

Stop with **Ctrl+C** and close the practice terminal. The temporary folder may remain under Windows Temp. Use a new terminal for the regular server. Isolated storage does not block network calls. Avoid valid questions and file uploads during this exercise.

## 3. Later, when you choose to spend live quota

**Evaluation settings do not limit ordinary API calls.** A new upload normally makes one Gemini request per missing chunk. Dense and hybrid questions against a populated collection normally use one Gemini request each. BM25 skips that query request. Any mode can use one Groq request when evidence is accepted. Retries count as additional attempts. Local reranking uses neither provider.

For a small controlled check, use the isolated server above, a one-page text PDF under 500 extracted characters and two questions. With dense search, estimate three Gemini calls and up to two Groq calls before retries. Token usage depends on the actual text, prompts, history and generated answers. Check remaining free quota first. Stop if rate limited and respect the provider's wait time.

1. Put a verifiable sentence in the PDF, such as “The library closes at 6 PM on Fridays.” Leave Saturday unspecified.
2. Upload once. Record `document_id` and `chunks_created`. Confirm the document appears in `GET /documents`.
3. Create a chat pinned to that ID. Ask “When does the library close on Friday?” Check the time and cited page against the PDF.
4. Ask “What about Saturday?” using the same conversation ID. Check whether the answer avoids inventing information.
5. Open the conversation history. Check that both turns and their sources were saved. Restart with the same storage settings and confirm the history is still there.

Record the question, expected fact, actual answer, cited page, retrieval mode and pass/fail. Use a new conversation for each independent scenario. Keep private documents and keys out of shared notes.

## 4. Interpret results

- **Hit rate** asks whether at least one correct passage appeared.
- **Recall** measures how many of the labeled relevant passages were found.
- **Precision@3** counts relevant passages in three result slots and divides by three.
- **MRR@3** rewards placing the first correct passage earlier. Ranks 1, 2 and 3 score 1, 1/2 and 1/3. A miss scores zero.
- **Unsupported rejection** checks whether retrieval returned nothing for questions with no supporting passage.

A correct passage and a correct final answer are separate checks. [Evaluation notes](EVALUATION.md) describe the benchmark fixtures. The [hybrid guide](HYBRID_SEARCH.md) explains why offline scores cannot establish live Gemini accuracy.
