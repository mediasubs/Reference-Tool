# Project Handoff for ChatGPT / Codex

## Goal
Maintain and improve **Reference Finder**, a zero-hallucination academic research assistant (Consensus.ai + Elicit + SciSpace style) running locally at `http://127.0.0.1:8000`.

## Project Files
- `app.py` — FastAPI backend (`/`, `/api/search`, `/api/ask`, `/api/extract`, `/api/indexes`, `/api/config`, `/api/feedback`).
- `sources.py` — Live paper retrieval (OpenAlex, Crossref, Semantic Scholar, optional SerpApi Google Scholar), Unicode deduplication, DOI verification & caching (`data/.cache/dois.json`).
- `indexing.py` — Live journal ranking & caching (`data/.cache/journals.json`, `data/.cache/sinta.json`): Tier 1 Scopus (Q1–Q4 + SJR via Elsevier API) & WoS, Tier 2 DOAJ, Tier 3 SINTA 1–6 (via OpenSINTA GitHub JSON).
- `fulltext.py` — Concurrent open-access PDF (`pypdf`) and universal publisher HTML (`BeautifulSoup`) extraction with section heading preservation and boilerplate/TOC stripping.
- `training_corpus.py` — 600 curated multilingual gold sentences across 10 academic disciplines (`STANCE_DATA`, `EXPLAIN_DATA`, `FINDING_DATA`, `DEEP_DATA`, `FIELD_DATA`).
- `harvest_keywords.py` — Harvested 10,000 real peer-reviewed academic keywords (`data/discipline_keywords.json`: 1,000 per discipline × 10 disciplines from OpenAlex, Crossref, DOAJ, OpenSINTA).
- `train_ai.py` — Trains and 5-fold cross-validates all **7 local models** equally on 10,000 keywords + 120 gold prompts each → saves `data/ref_ai_model.json` (auto-reloaded by `local_ai.py` via mtime check).
- `local_ai.py` — Built-in zero-hallucination local AI engine (4 search modes: `stance`, `references`, `explain`, `deep`, plus dual-model conversational `ask_paper` using `qa` + `qa_passage`, plus `extract_column_batch`).
- `llm.py` — Optional ChatGPT (`OPENAI_API_KEY`) / Gemini routing with strict `[P#]` and `quote_ok()` anti-hallucination verification; falls back to `local_ai.py`.
- `static/index.html` — Single-file light Consensus.ai-style split-pane UI (minimal landing screen, persistent Conversations sidebar, multi-select checkbox dropdowns, Scopus+OA prioritization, hover previews, pagination, instant custom columns, Paper Chat drawer).

## Version 9 evaluation

See [the current report](benchmarks/V9.md) for training, feedback, metrics and regressions. The active model uses scale_corpus.py. Keep evaluation inputs separate. The comparison panel uses /api/compare and evidence_review.py. One thumbs-down was reviewed for QA intent.

## Version 8 evaluation (historical)

The v8 bundle uses the multilingual training bank and shared features in research_language.py. Training still runs via `.venv/bin/python train_ai.py`. Run `.venv/bin/python -m unittest discover`, `.venv/bin/python paper_benchmark.py`, `.venv/bin/python holdout_check.py` and `.venv/bin/python section_check.py`. See [the v8 report](benchmarks/README.md#version-8-evaluation) for before and after scores. Original five-fold CV was 100% on all seven models. The frozen challenge improved from 63/92 to 82/92. The separate published-section check found a regression in finding. Preserve all evaluation cases outside training. No feedback log was present.

## Version 7 evaluation (historical)

Seven classifiers scored 100% accuracy and Macro-F1 on the original 120 gold items per model using five-fold CV. These are development data. The trainer adds 2,220 examples across the seven models, with equal language and discipline increments. The main-clause preprocessing strips recognized introductory distractors before feature extraction. Training and preprocessing changed together.

| Model | Development cases v6 → v7 | Fresh transfer cases v6 → v7 |
|---|---:|---:|
| stance | 3 → 8 / 8 | 3 → 3 / 4 |
| explain | 3 → 8 / 8 | 4 → 4 / 4 |
| finding | 3 → 8 / 8 | 2 → 2 / 4 |
| deep | 1 → 8 / 8 | 4 → 3 / 4 |
| field | 9 → 10 / 10 | 10 → 10 / 10 |
| qa | 13 → 24 / 24 | 10 → 10 / 12 |
| qa_passage | 8 → 16 / 16 | 4 → 6 / 8 |

Run `.venv/bin/python challenge.py` and `.venv/bin/python transfer_check.py`. Classifier entries contain correct count, total and Macro-F1 percentage. Development cases informed rule changes. Transfer cases were authored after training and evaluated on both versions. They contain one item per class, so estimates are noisy. The Indonesian primary-data interview case regressed in deep. Neither suite measures performance across the full scientific literature.

Paper chat improved from 4/6 to 6/6 on supported development prompts and abstained on 6/6 unsupported prompts in both versions. These cases share one synthetic paper. Keep checking new papers independently.

Screening decisions and notes live in the saved search in browser storage. Filters affect the new evidence CSV across all pages. The original reference exports still cover the full search. Run `node --test test_screening.js` for the screening logic checks.

## Version 6 evaluation (historical)

| Model | Previous accuracy / Macro-F1 | Current accuracy / Macro-F1 |
|---|---|---|
| stance | 96.7% / 96.7% | 100% / 100% |
| explain | 100% / 100% | 100% / 100% |
| finding | 99.2% / 99.2% | 100% / 100% |
| deep | 99.2% / 99.2% | 99.2% / 99.2% |
| field | 100% / 100% | 100% / 100% |
| qa | 96.7% / 96.8% | 100% / 100% |
| qa_passage | 98.3% / 98.4% | 100% / 100% |

The trainer pools predictions from the original five folds of 120 gold examples per model.
Version 6 freezes the previous hyperparameters. Development used errors from these folds,
so a separate unseen benchmark is needed to estimate generalization.

Final training counts include eight copies of each gold example. Prompt languages
(English, Indonesian, Spanish, French, German and Chinese) have equal effective counts
of 1,830 per model or 2,168 for qa_passage. Harvested keywords retain their original
language. Domain-specific rows are balanced across ten fields. Generic QA prompts and
six domain-independent passages are counted separately. Keep the positional annotations
in GOLD_LANGUAGES and PASSAGE_EXTRA_FIELDS aligned when editing the gold data.
Fold training omits the validation examples, so exact quotas apply to the final fit.

The local regression tests check abstention, verbatim quotes, section markers and
paper identifiers. A finite test suite cannot certify a universal fabrication rate.
There was no data/user_feedback.jsonl during this rebuild.

## How to Run & Verify
```bash
# Retrain all 7 models and print 5-fold CV metrics
.venv/bin/python train_ai.py

# Check local grounding and effective training counts
.venv/bin/python -m unittest -v test_grounding

# Run server (auto-reloads on code and model changes)
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

## Strict Rules to Preserve
1. **Never fabricate references, quotes, or facts.** Every `[P#]` must exist in the retrieved papers; every `[Q#]` must exist verbatim in the paper text.
2. **Keep all 10 academic disciplines equally represented** in every model.
3. **Never commit or share `.env`** (contains user's private API keys).
4. **Priority tasks:** Push `stance`, `qa`, and `qa_passage` to ≥99% on harder unseen test sets, make `ask_paper` even more conversational and section-aware, and incorporate logged user feedback from `data/user_feedback.jsonl`.

## Real-paper evaluation

See [benchmark notes](benchmarks/README.md) and run `.venv/bin/python paper_benchmark.py`. The 211 unique tasks include real titles, excerpts, paraphrases and chat prompts. V6 and v7 had identical accuracy in every slice. Passage roles on the ten-discipline excerpt set were particularly weak (2/9). The blind review sheet remains unadjudicated. Keep this data out of training.
