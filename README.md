# Reference Finder

A research assistant that combines the main ideas of **Consensus**, **Elicit** and **SciSpace**,
with source-linked answers and local evidence checks.

Open **Compare evidence** after a search to inspect study designs, ask across filtered papers, flag phrases for review and export the cited passages as CSV. Review the passages before deciding eligibility. See the [v9 training and evaluation report](benchmarks/V9.md) for measured accuracy and limitations.

| Feature | Inspired by | How it stays grounded |
|---|---|---|
| Consensus meter (Yes / Possibly / No) | Consensus | Each paper's stance needs a verbatim quote that is found in its abstract |
| Data-extraction table with custom columns, CSV/BibTeX/RIS export | Elicit | Each cell needs a verbatim quote; cells whose quote isn't found are removed |
| "Ask this paper" chat | SciSpace | Reads the open-access PDF or publisher HTML; answers cite quotes that are checked against that text |
| Summary | all | Cites only `[P#]` IDs from the retrieved list; unknown IDs are removed |

## Journal ranking (live, per journal)
Nothing is downloaded in bulk. Each journal is looked up online the first time it appears.
The result is cached for `JOURNAL_CACHE_DAYS` (default 30), then checked again, so ranking
changes are picked up automatically. The **Refresh rankings now** button re-checks everything.

1. **Tier 1:** Scopus Q1–Q4 (Elsevier API: indexed yes/no without a key, quartile with `ELSEVIER_API_KEY`) and Web of Science (`WOS_API_KEY`)
2. **Tier 2:** DOAJ (public API)
3. **Tier 3:** SINTA 1–6 (13,520 journals loaded automatically from [OpenSINTA](https://github.com/firdausmntp/opensinta) on GitHub and cached on the backend, with direct SINTA Profile and Garuda links)
4. **Tier 4:** Not found in any live index

EBSCOhost and ProQuest have no public per-journal lookup API, so they aren't checked.

## Links to original sources
Every paper links to its DOI, publisher page, open-access PDF (when available) and Google Scholar.
Journals also link to their Scopus source page, SCImago, the WoS Master Journal List, DOAJ and SINTA.

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY (optional: ELSEVIER_API_KEY, S2_API_KEY)
uvicorn app:app --reload
```
Open http://127.0.0.1:8000
