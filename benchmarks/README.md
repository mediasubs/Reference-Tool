[Current v9 results and reproduction instructions](V9.md)

# Real-paper benchmark, first release

Run `.venv/bin/python paper_benchmark.py` from the repository root. It uses only local files, writes predictions and answers to [latest.json](latest.json), and creates [blind_review.csv](blind_review.csv) only if absent. The trainer does not import this dataset. For a blind review, give the reviewer only the CSV and the task definitions below. Keep any completed review in a separate file.

## What was measured

* [titles.json](titles.json) contains 104 distinct DOI records with 100% title matches recorded in the local Crossref cache. HTML entities were decoded. I assigned a primary field based on the title. The set is intentionally reported separately because 59 titles concern business and economics and none represents physics and chemistry. A DOI match does not validate a field label.
* [abstracts.json](abstracts.json) contains short verbatim excerpts linked to ten sources, one per field. The field inputs are topic descriptions. The stance, explain and deep inputs are paraphrases. The two intent prompts per paper were written in English and Indonesian. Finding and passage roles use excerpts directly. A null role means the model has no appropriate class, so the input is skipped. Sources include preprints and working papers.
* [structured.json](structured.json) uses external evidence for labels. The evaluator maps reported abstract headings to sentence roles and publication type or explicit design text to study type. This is a small proxy test. A review's count of included studies, for example, can describe a sample even when the authors put it under Results. The final design example is a verbatim clause. PubMed identifiers link each case to its record through the evaluator.
* All remaining annotations were authored by the assistant before scoring. No independent human agreement has been measured. The source and abstract slices both use the same two tasks for PMID 22075119. This gives 191 unique classification tasks plus 20 chat tasks across 121 source identifiers. Do not pool slice scores or treat cases from one paper as independent papers.
* Validation rejects exact normalized matches against the current keywords, gold examples and generated training inputs across all seven models. Related subject matter, shared phrasing and paper-level overlap with the original keyword harvest cannot be ruled out.
* Macro-F1 averages classes represented in the expected labels of each slice. Accuracy counts exact labels. Missing classes and tiny slices make these estimates unsuitable for claims about general accuracy.
* The chat engine sees only one excerpt, marked Abstract. A supported question must return that exact excerpt, its Q1 marker and the section. An unsupported question must explicitly abstain without quotes. Missing means absent from this excerpt, even if the full paper contains the answer. This tests retrieval and refusal, not full-paper reasoning or all possible hallucinations.

## Task definitions for reviewers

Use the supplied label vocabulary. For field, select the main subject. For deep, choose the study contribution. For stance, classify the statement as supportive, null/contradictory, qualified or descriptive. For explain, distinguish meaning, process, use and other content. For finding and qa_passage, choose the main role of the excerpt. For qa, identify the requested information. For chat, use only the excerpt before the separator. Leave an ambiguous label blank and explain the ambiguity in notes.

## Frozen comparison

The saved v6 code and model and the current v7 code and model produced the same accuracy in every group. Four wrong predictions changed to different wrong labels. A few Macro-F1 values changed. See [v6_scores.json](v6_scores.json) and [v7_scores.json](v7_scores.json) for model hashes and results. The earlier bundle was evaluated from a temporary snapshot and is not included here. Future training informed by these results should treat this release as development data.

## Version 8 evaluation

Version 8 adds 8,880 synthetic training rows. They combine 276 new multilingual statements (36 non-field roles and 10 subject descriptions in six languages) with topics. The same keywords occur with competing roles. Versions 7 and 8 were evaluated with their corresponding preprocessing code and bundles. Reported gains include changes to features, scoring and retrieval. They cannot be attributed to training alone.

### Frozen challenge

Run `.venv/bin/python holdout_check.py`. The challenge has two authored cases per class, in English, Indonesian and a few other languages. The questions were written before training. These are small tests by the same assistant, without independent human validation. [v7 results](v7_holdout.json) and [v8 results](v8_holdout.json) contain matching dataset and evaluator digests. Classification entries are correct, total and Macro-F1 (%).

| Classifier | v7 correct | v8 correct | v7 Macro-F1 | v8 Macro-F1 |
|---|---:|---:|---:|---:|
| stance | 5/8 | 7/8 | 64.17 | 86.67 |
| explain | 7/8 | 8/8 | 86.67 | 100 |
| finding | 4/8 | 7/8 | 45 | 86.67 |
| deep | 8/8 | 8/8 | 100 | 100 |
| field | 15/20 | 17/20 | 71 | 80.67 |
| qa | 15/24 | 22/24 | 55.87 | 91.11 |
| qa_passage | 9/16 | 13/16 | 60.42 | 80.83 |

Overall accuracy rose from 63/92 (68.5%) to 82/92 (89.1%). On one synthetic document the number of supported questions answered with evidence rose from 4/6 to 6/6. Both versions abstained on all eight unsupported questions. These cases do not establish a universal hallucination rate.

### External check

Run `.venv/bin/python section_check.py`. This separate test uses 12 short passages from ten new PubMed records collected after training, mapped with the existing HEADINGS scheme. [v7 predictions](v7_sections.json) and [v8 predictions](v8_sections.json) link to every record. It tests agreement with the authors' section headings. A sentence describing a cohort can appear under Results and a statement of purpose can appear under Background. Exact heading agreement is therefore a proxy for sentence role. The nine Methods and Results passages are used in both tasks.

* Finding fell from 8/12 to 6/12. A workplace intervention design sentence changed from method to finding. A curricular recommendation under Background changed from background to limitation.
* QA passage rose from 3/9 to 4/9. A correlation result was recognized as a finding. Errors remain on short percentages, negative associations and sample descriptions under Results.

### Development results

[Current paper scores](v8_scores.json) summarize the earlier real-paper tests that informed development. Do not use their high accuracy, or the original gold five-fold CV results, as estimates of performance on unseen papers. All challenge inputs and labels are evaluation-only. The run checked normalized exact matches against the training set. Similar phrasing is possible. Use new data for future independent checks.
