# NeuroStack — Project Instructions

## Project Overview

NeuroStack is a document question-answering RAG application.

## Technology Stack

- Python and FastAPI
- Gemini Embedding-2
- ChromaDB
- Groq GPT-OSS 20B
- pypdf

## Development Goals

- Fix existing bugs and security vulnerabilities.
- Improve ingestion and retrieval reliability.
- Eventually implement hybrid search using BM25 and semantic search.
- Add automated testing and RAG evaluation.

## Engineering Rules

- Preserve existing working functionality.
- Do not change the technology stack without approval.
- Do not introduce unnecessary dependencies.
- Never expose API keys or secrets.
- Explain proposed changes before implementation.
- Make small, focused changes.
- Add tests for bug fixes.
- Do not commit or push without explicit approval.
- Do not modify unrelated files.
- Report test results honestly.
- Explain technical decisions and tradeoffs.

## Git and Development Workflow

- The active development branch is feature/rag-v2.
- Verify the current branch before modifying files.
- Work only on the existing local development branch.
- Never switch or create branches without approval.
- Never modify the main branch.
- Never stage, commit, push, merge, or rebase changes.
- Never discard or overwrite existing user changes.
- The developer manages all Git write operations through VS Code.
- Explain the implementation plan before editing files.
- Wait for approval before implementation.
- Run relevant tests after implementation.
- Report all modified files and technical decisions.
- Report failed tests and remaining issues honestly.
- Leave the changes uncommitted for developer review.

## API Usage and Free-Tier Constraints

The project exclusively uses free-tier Gemini and Groq APIs.

- Never upgrade to a paid plan or enable billing.
- Use mocked API responses for automated regression tests.
- Prefer cached embeddings for retrieval evaluation.
- Never regenerate unchanged document embeddings unnecessarily.
- Cache evaluation query embeddings persistently.
- Live API testing must be explicitly approved by the developer.
- Estimate API requests and token consumption before live tests.
- Respect configurable per-minute and daily request budgets.
- Count retries against the local request budget.
- Never run unrestricted live benchmarks or load tests.
- Respect provider rate-limit headers and Retry-After values.
- Stop live evaluation on HTTP 429 and save partial results.
- Support resuming incomplete evaluations.
- Never attempt to bypass provider rate limits.
- Report actual API consumption after every live evaluation.
- Clearly distinguish mocked, cached and live evaluation results.
- Never expose API keys in logs or reports.
