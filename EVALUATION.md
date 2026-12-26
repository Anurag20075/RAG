# NeuroStack evaluation

Run from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B evaluate.py
.\.venv\Scripts\python.exe -B evaluate.py --live --details
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

The default run uses deterministic word overlap vectors and returns the first
accepted passage. It checks pipeline wiring. Use live mode to measure Gemini
and Groq performance. Live mode consumes API quota and sends synthetic fixture
text and questions to the configured providers. Both modes use a temporary
PDF and an ephemeral Chroma collection. Run in a separate process because
the runner temporarily substitutes service functions.

The JSON summary reports held-out results. Add `--details` to review distances,
page numbers, answers and timing per question. Compare answers to the facts in
`evaluation.json`. Each split has four answerable and four unsupported questions.
Keep calibration and holdout questions distinct. Each answerable question
requires one relevant page containing one chunk.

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
