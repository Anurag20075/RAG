# NeuroStack evaluation

## Free-tier controls

Run from the project root in PowerShell. No API keys are needed for these checks.

```powershell
.\.venv\Scripts\python.exe -B evaluate.py
.\.venv\Scripts\python.exe -B evaluate.py --dry-run
.\.venv\Scripts\python.exe -B evaluate.py --cached
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

The four EVAL_MODE choices are listed below. See .env.example for the full set
of local limits. The runner reads the environment and existing project .env.

| Mode | Behavior |
| --- | --- |
| offline | Default. Deterministic word overlap vectors. Answers use the first accepted passage when enabled. |
| cached | Retrieval only. Uses saved rankings or Gemini vectors. No provider access. Missing data gives a partial report. |
| limited_live | Up to five questions, subject to all limits. |
| full_live | Uses EVAL_MAX_QUESTIONS up to the size of the selected split. All budgets remain in force. |

Both live modes require EVAL_ALLOW_LIVE_API=true and the explicit --live flag.
--cached forces cache-only mode. --dry-run estimates the corresponding live
workload without authorizing calls or writing results. Estimates include missing
document chunks. Answer estimates assume up to three long passages before
retrieval is available. Retry-inclusive figures describe demand before caps.

EVAL_STAGE=retrieval never calls Groq. EVAL_STAGE=answers uses saved rankings
where possible, completes missing retrieval, then scores answers. Empty context
uses the fallback locally. Use --details to include per-question data. Treat
reports and the local SQLite file as private.

The default selects five holdout questions, alternating answerable and unsupported
cases. Use --split calibration or --split both to include calibration. The cap is
shared across splits. Only calibration rows determine a candidate cutoff.
Incomplete categories return null. Summaries count only completed stages.
Cached row timings include local work and are unsuitable for measuring live latency.
To reproduce the historical *offline* dataset sizes, set EVAL_MAX_QUESTIONS
to 16 or 60 and use --split both. Reset to 5 before live evaluation.

## Manual five-question benchmark

Only proceed with live calls after developer approval. Use a fresh PowerShell
session. This example uses the synthetic dataset. No changes to .env are needed.

```powershell
$env:EVAL_MODE = 'limited_live'
$env:EVAL_ALLOW_LIVE_API = 'false'
$env:EVAL_STAGE = 'retrieval'
$env:EVAL_MAX_QUESTIONS = '5'
.\.venv\Scripts\python.exe -B evaluate.py --dry-run
```

Review both remaining provider quotas and the estimate. From a cold cache,
eight synthetic document embeddings plus five queries require 13 Gemini
requests before retries. With ten permitted in a rolling day, expect a partial
run after two questions at best. Keep the cache and resume after quota recovers.
For a retrieval-only benchmark, stop after the first stage.

```powershell
$env:EVAL_ALLOW_LIVE_API = 'true'
try {
    .\.venv\Scripts\python.exe -B evaluate.py --live --details
} finally {
    $env:EVAL_ALLOW_LIVE_API = 'false'
}
```

Exit code 2 with a partial JSON report means some work remains. Inspect the
reason. Observe cooldowns and wait for rolling capacity before repeating the
dry run and authorized command. To score answers after retrieval, change
EVAL_STAGE to answers, preview again and repeat the authorization block.
Return EVAL_MODE to offline and EVAL_STAGE to retrieval when done.

## Accounting and storage

The defaults impose 15 seconds between attempt starts, four requests per
rolling minute per provider, and 10 Gemini / 5 Groq attempts per rolling
24 hours. These are local limits. Other apps and normal NeuroStack traffic
can also consume account quota. Check the provider dashboards separately.
Run one evaluation process at a time. Only document embedding uses concurrent
workers. With concurrency above one, already dispatched requests may complete
after another worker reports a limit.

Every attempt, including the single allowed transient retry, is reserved before
dispatch. A 429 ends the run even when retries remain. Retry-After and exhausted
rate-limit headers persist cooldowns. The runner rejects disabling this rule.
Requests consume a local token reservation based on UTF-8 byte length plus
overhead and the Groq completion cap. This is an estimate. Reported tokens
are totaled separately when available. Missing usage is counted explicitly.

The ignored .eval_cache/evaluation.sqlite3 stores attempt history, cooldowns,
vectors, retrieval checkpoints and generated answers. Avoid deleting it to
reset quotas. Cache identity includes model, dimensions, input role and exact
text. The runner can reuse matching current-format Chroma insert records from
the local SQLite queue in read-only mode. Pruned records and legacy IDs are
misses. No production collection is opened for writing. Cache and resume are
separate switches. Leave both enabled to avoid repeating work. Completed
rankings and answers are keyed by split and corpus. An interrupted request
with no saved response consumes its reservation and may need to be repeated.

## Existing PDF benchmark

Run the local benchmark with the following command.

```powershell
.\.venv\Scripts\python.exe -B evaluate.py --guides --details
```

The guide option selects only java_concepts_guide.pdf (J) and RAG System
Evaluation Guide.pdf (R) in the configured upload directory. Combining it with
--live sends the extracted text and queries to Gemini and selected excerpts
and questions to Groq. Use only with approval for both documents.

The separate pdf_questions.psv fixture contains 30 calibration questions
(20 answerable) and 30 held-out questions (24 answerable). Each evidence ID
combines the guide, one-based page and zero-based document chunk index.
For example, J2:7 is Java page 2, chunk 7. Multiple labels identify alternative
supporting chunks. A hit requires any label. Recall averages the fraction of
labeled chunks recovered per answerable question. Precision uses three slots.
The answer check requires the expected phrase and at least one corresponding
source. It cannot establish correctness for negations, calculations or paraphrases.

The guide itself contains sample questions and answers. Some labels include
these passages, so this measures retrieval on the full documents, not independent
generalization. Different PDF versions or chunking can invalidate the labels.

### Offline guide results

The two PDFs yielded 30 chunks over six pages. See guide_offline_results.csv
for the three nearest chunks per question. Before filtering, 23/24 answerable
holdout questions hit a labeled chunk. The CAS expansion missed. Macro recall
was 91.67% and precision was 34.72%. The word-overlap test double rejected
every question at 0.45. Its calibration-only candidate of 1.53324 retained
14/24 answerable hits and rejected 4/6 unsupported queries. Neither value
measures Gemini performance. Do not transfer this candidate to production.

## Synthetic live baseline

| Held-out measure | Result |
| --- | ---: |
| Recall@3 after filtering | 4/4 |
| Precision@3 with three fixed slots per answerable question | 4/12 |
| Returned sources include the expected page | 4/4 |
| Expected phrase and supporting page both present | 3/4 |
| Unsupported questions rejected before generation | 3/4 |
| Unsupported questions receiving the fallback | 4/4 |
| Answerable questions receiving the fallback | 0/4 |
| Mean service time per held-out question | 1516.93 ms |
| Eight-page ingestion time | 1764.23 ms |

Precision@3 cannot exceed one third with this fixture. The fact check is
case-insensitive and requires a word-bounded phrase. It can miss paraphrases
and cannot detect all contradictions or unsupported extra claims. Timing
includes provider calls and excludes HTTP upload transport and PDF creation.

The sweep maximizes the sum of recall and unsupported rejection on the
calibration split, breaking ties by proximity to the current cutoff and then
the smaller cutoff. It replays raw top-three distances without regenerating
answers. At 0.3667355179786682, held-out recall stayed at 4/4 and unsupported
rejection rose from 3/4 to 4/4 compared with 0.45. This single small synthetic
run does not justify changing the application default. Validate on a larger
representative dataset before adopting a cutoff.
