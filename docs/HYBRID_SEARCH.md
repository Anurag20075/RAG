# NeuroStack retrieval modes

The application reads RETRIEVAL_MODE at startup. Leave it unset for dense retrieval.
To try another mode, set the variable in a PowerShell session before starting the
server. Restart the server when changing modes.

```powershell
$env:RETRIEVAL_MODE = 'hybrid'  # dense, bm25 or hybrid
```

The normal /ask route can still call Groq in any mode. Dense and hybrid also
use Gemini for query embeddings. Use the comparison commands below for local
retrieval tests without provider calls.

## Search behavior

The question-answering service checks the selected passages after ranking.
When a full query term occurs in an unfinished sentence at a chunk boundary,
the service can include one adjacent passage within the same result limit.
It verifies the overlap, document, page and available chunk numbers. Ambiguous
legacy matches are skipped. An added continuation carries its own citation and
a null score. The stored text and embeddings are unchanged.

For recognized release references such as “Tool 4.2”, the selected passages
must explicitly mention the requested release. Otherwise the service returns
the fallback without calling the answer model. This check cannot determine
whether every claim about a release is supported.

- Dense returns up to three passages by default. The provisional squared L2
  cutoff is 0.65. An explicit MAX_L2_DISTANCE setting overrides it.
- BM25 uses an in-memory inverted index with k1 = 1.5 and b = 0.75. It reads
  Chroma IDs, documents and metadata in batches of 500 without vectors.
  Unicode normalization, case folding, full identifiers and component terms
  support technical names, codes, camel case, dotted names and C++.
  For queries of five or more terms, matching at least a third of the terms
  can suffice if two full terms each occur in at most 20% of indexed chunks.
  Comparisons can retrieve separate passages for each named camel-case type.
  Exact numeric codes are still required when present.
- Hybrid takes up to ten candidates per method. Only dense hits passing the
  distance cutoff and keyword hits passing their evidence check can vote.
  A chunk contributes 1 / (60 + rank) per list, starting with rank one.
  Duplicate IDs get one vote per list. Ties use ascending Chroma ID.
  The top three retain the original source metadata. A missing dense match
  does not disqualify a good lexical hit.

The application settings in .env.example control the depths and RRF constant.
BM25 normally requires two informative matching terms (one for single-term
queries) and 60% query-term coverage. Full identifiers and expansion requests
for acronyms have exceptions. A query containing a structured numeric code
requires an exact code on the lexical side. The lexical gate is a heuristic.
A topic match alone does not prove that the passage answers the question.

The process builds the index on the first lexical request. In-app writes
invalidate it after success or rollback. Duplicate uploads skip the write.
Readers already holding a snapshot may finish against that snapshot. The
cache assumes one application process. Restart after external writes, or
before another process serves the changed collection. Memory scales with text
and posting count. Legacy records retain their existing IDs and metadata.

## Optional local cross-encoder

After installing requirements, run this once per machine with internet access
from the project root to populate the Hugging Face cache.

```powershell
.\.venv\Scripts\python.exe -c "from app.retrieval.reranker import MODEL_ID, REVISION; from huggingface_hub import snapshot_download; snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt'])"
```

Set RERANK_ENABLED=true and restart the server to enable CPU reranking for
/ask. The default is false. Set RETRIEVAL_MODE=hybrid separately to use RRF.
Dense, BM25 and hybrid each supply up to RERANK_CANDIDATE_K hits (default 10,
at least the requested result count) after existing evidence checks.
The cross-encoder scores query and passage pairs truncated to 512 tokens
combined. Equal scores keep retrieval order. The final RETRIEVAL_TOP_K
hits (default 3) retain their source metadata and original retrieval scores.

The first request with multiple hits loads the pinned MiniLM model from local
files only. Each worker holds one model and serializes inference to limit CPU
and memory pressure. This adds latency. Missing weights or inference errors
produce a warning and preserve candidate order. The comparison commands below
measure first-stage retrieval only. Reranking accuracy remains unevaluated.

## Local comparison

Run from the project root. The following settings apply to this PowerShell
session only. Both splits share the question cap. Use 60 to cover all guide
questions. The evaluation always measures top three for comparability.

```powershell
$env:EVAL_MODE = 'offline'
$env:EVAL_ALLOW_LIVE_API = 'false'
$env:EVAL_MAX_QUESTIONS = '60'
.\.venv\Scripts\python.exe -B evaluate.py --guides --compare --split both
.\.venv\Scripts\python.exe -B evaluate.py --guides --retrieval bm25 --split both
.\.venv\Scripts\python.exe -B evaluate.py --cached --compare --split both
.\.venv\Scripts\python.exe -B evaluate.py --guides --cached --compare --split both
$env:EVAL_MAX_QUESTIONS = '5'
```

Use --retrieval dense, bm25 or hybrid for a single strategy. Add --details
for each question's accepted and diagnostic rankings. The comparison runner
emits JSON to stdout. If saving reports, use new filenames under .hybrid_eval/.
Existing Phase 7 commands without --compare or --retrieval retain their
original dense-only behavior.

Offline dense vectors simulate word overlap. Cached comparisons read Gemini
vectors from the idle evaluation SQLite file in immutable read-only mode.
Close any evaluation writer first. Missing vectors never trigger network
access. An incomplete corpus prevents paired scoring, and absent query
vectors exclude those questions across all methods. Exit code 2 indicates
partial coverage. Old top-three checkpoints cannot supply deeper fusion
candidates, so each run recomputes local rankings in memory.

## Interpreting the results

Calibration and holdout scores are separate. MRR@3 averages the reciprocal
of the first relevant rank, including zero for misses. Recall measures
the fraction of labeled chunks found. Hit rate measures whether any was
found. Precision divides relevant hits by three per answerable question.
Unsupported rejection measures empty results for unsupported questions.
The no_dense_cutoff diagnostic removes only the dense gate. Missing
categories return null. Warm timings exclude embedding and generation.
Index memory is peak Python allocation during construction, excluding the
already loaded source rows, native Chroma memory and process overhead.

On the initial calibration sets, testing coverage cutoffs from zero to one
favored 0.60 for recall plus unsupported rejection on the guides. It tied
for best on the synthetic calibration set. The initial holdout results
were inspected before this refinement, so validate on new questions before
selecting a production default.

The five cached synthetic holdout questions showed identical top-one hits
on the three answerable questions. Dense rejected one of two unsupported
questions. Hybrid admitted both. On the guide holdout the simulated dense
cutoff discarded all hits, leaving hybrid dependent on BM25. Without that
gate, simulated dense hit 23/24 and hybrid hit 24/24. There were no cached
guide vectors for a true Gemini comparison. Keep dense as the default until
a larger cached comparison supports changing it.
