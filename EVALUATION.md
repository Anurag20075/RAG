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

## Live baseline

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
