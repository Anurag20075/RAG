# How NeuroStack answers a question

[Home](../README.md) · [Find the code](FILE_GUIDE.md) · [Search details](HYBRID_SEARCH.md)

**RAG** means retrieval-augmented generation. The backend first finds text in your PDFs. It then asks a language model to write an answer using that text. Uploading a PDF adds searchable records without training a model.

Imagine page 2 of a handbook says “The library closes at 6 PM on Fridays.” Here is how the question “When does the library close on Friday?” travels through the system. This is an illustration, not a measured result.

## 1. Upload the PDF once

```text
POST /upload → validate PDF → extract text by page → split into chunks
                                                        ↓
             ChromaDB ← text + location + vector ← Gemini embeddings
```

1. The upload route chooses a safe local filename. The PDF service checks the file and calculates a fingerprint from its bytes. Uploading identical bytes under a different name gives the same document ID.
2. **pypdf** reads selectable text. An image-only scan needs text recognition elsewhere. Page numbers start at 1, so the handbook sentence keeps page number 2.
3. A **chunk** is a small piece of text. Each page is split separately into up to 500 characters per chunk. For a 900-character page, the first range is 1–500 and the second is 451–900. The 50 repeated characters reduce the chance of losing context at a boundary.
4. The service checks which chunk IDs already exist. For each missing one, Gemini returns an **embedding**, a list of 768 numbers representing the text. The database keeps that vector, the text and metadata such as filename, page and document ID.
5. ChromaDB stores these records on disk. A failed write triggers an attempt to remove records from that ingestion attempt. The in-memory keyword index is refreshed on demand after writes.

## 2. Find evidence for a question

```text
POST /ask
  ↓
Resolve conversation and selected documents
  ↓
Choose dense, BM25 or both
  ↓
Apply each search method's evidence checks
  ↓
Hybrid only → combine lists with RRF
  ↓
Optional local reranker → keep up to three passages by default
  ↓
No evidence → fallback                 Evidence → Groq → answer and sources
  ↓                                       ↓
Save the exchange only when a conversation ID was supplied
```

**Dense search** embeds the question with Gemini and looks for nearby vectors. It can match related expressions such as “closing time” and “closes.” Lower squared L2 distance means closer vectors. The default cutoff is 0.45. This is a distance, not a confidence percentage.

**BM25** scores words locally. A rare identifier such as a course code can be more useful than a common word. The tokenizer also handles technical names. A lexical evidence check rejects weak matches. Filtering by selected documents happens before ranking.

**Hybrid** uses both lists. Reciprocal Rank Fusion (RRF) adds `1 / (60 + rank)` for each list containing a passage, with ranks starting at 1. A passage ranked second in both lists scores about 0.0323. A passage ranked first in only one scores about 0.0164. This combines rankings whose original scores use different scales.

**Reranking** is optional. A local cross-encoder reads the question and each candidate together, then reorders them. By default, enabling it requests ten candidates and keeps three. If the model cannot load, the original ranking is used. It runs on CPU and can increase latency.

## 3. Write the answer

The system prompt asks Groq's GPT-OSS 20B to use the supplied excerpts and treat their contents as untrusted data. If retrieval returns nothing, the backend skips generation and returns `I cannot find the answer in the provided documents.` with an empty source list.

When an answer is returned, sources identify retrieved passages. They are useful for checking page 2 yourself. They do not prove every sentence is correct. A wrong passage can produce a plausible wrong answer.

## 4. Ask a follow-up

Send “What about Saturday?” with the same conversation ID. Local English rules recognize the follow-up and add earlier question wording for search. A request like “Explain that in simpler terms” can reuse the earlier topic. A new standalone question normally starts a new topic.

Only a bounded part of recent history goes to the answer prompt. Previous answers help interpret references. The prompt still requires fresh evidence. If Saturday is absent, a correct response should decline to invent a time. This is a good case for [later manual testing](TESTING_GUIDE.md).

SQLite stores the full exchange and citations. A conversation keeps its document scope. An unrestricted conversation searches the current collection. A conversation pinned to a deleted document returns 404. Deleting a PDF does not erase earlier conversation text or citations.

## 5. Locate a problem

- **No matching page** — inspect extraction, selected IDs, retrieval mode and cutoff.
- **Right page, wrong answer** — compare the actual paragraph with the response and inspect the prompt in [rag_service.py](../app/services/rag_service.py).
- **Follow-up loses the topic** — confirm the frontend reused the ID, then inspect [conversation_context.py](../app/services/conversation_context.py). Rule-based matching can miss ambiguous wording.
- **Slow first question** — BM25 may be building its index or the optional CPU model may be loading. Provider requests also add latency.
