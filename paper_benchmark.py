"""Offline paper evaluation. No tuning, network requests or model writes."""
import csv
import json
import re
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import local_ai
from train_ai import MODEL_PATH, KW_PATH, MODEL_SPECS, build_keyword_dataset, predict

BASE = Path(__file__).parent / "benchmarks"
HEADINGS = {
    "BACKGROUND": {"finding":"background"},
    "AIM": {"qa_passage":"objective"},
    "METHODS": {"finding":"method", "qa_passage":"methods"},
    "RESULTS": {"finding":"finding", "qa_passage":"findings"},
}


def load(name):
    return json.loads((BASE / (name + ".json")).read_text())


def cases():
    for row in load("titles"):
        yield "titles", "https://doi.org/" + row["doi"], "field", row["title"], row["field"]
    for row in load("structured"):
        url = "https://pubmed.ncbi.nlm.nih.gov/" + row["pmid"] + "/"
        if "heading" in row:
            labels = HEADINGS[row["heading"]]
        elif row.get("publication_type") == "Randomized Controlled Trial":
            labels = {"deep":"empirical_primary"}
        else:
            descriptor = row.get("title_design") or row["abstract_design"]
            if descriptor not in row["text"]:
                raise ValueError(url)
            labels = {"deep":"review_synthesis"}
        for kind, label in labels.items():
            yield "source", url, kind, row["text"], label
    for row in load("abstracts"):
        url = row["source"]
        yield "topics", url, "field", row["topic"], row["field"]
        for kind in ("finding", "qa_passage"):
            if row[kind]:
                yield "abstract", url, kind, row["excerpt"], row[kind]
        for kind in ("deep", "stance", "explain"):
            yield "paraphrase", url, kind, *row[kind]
        for lang, offset in (("en",0), ("id",2)):
            yield "intent_" + lang, url, "qa", *row["qa"][offset:offset+2]


def normalize(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def validate(rows):
    keywords = json.loads(KW_PATH.read_text())
    known = set()
    for kind, spec in MODEL_SPECS.items():
        known.update(normalize(text) for text, _ in spec["gold"] + build_keyword_dataset(kind, keywords))
    known.update(normalize(k) for group in keywords.values() for k in group)
    for split, url, kind, text, label in rows:
        if normalize(text) in known:
            raise ValueError(f"Exact training match in {url}")
        if label not in local_ai._get_model(kind)["classes"]:
            raise ValueError(f"Invalid class in {url}")
    if len({r["doi"].lower() for r in load("titles")}) != len(load("titles")):
        raise ValueError("Repeated DOI")
    if Counter(r["field"] for r in load("abstracts")) != Counter(local_ai._get_model("field")["classes"]):
        raise ValueError("Expected one abstract per discipline")


def chat_checks():
    for paper in load("abstracts"):
        quote = paper["excerpt"]
        for key in ("ask", "missing"):
            result = local_ai.ask_paper({}, quote, "abstract", paper[key], [])
            answer = result["answer"]
            if key == "ask":
                passed = (result["quotes"] == [quote] and quote in answer and
                          "[Q1]" in answer and "📍 Section: Abstract" in answer)
            else:
                passed = not result["quotes"] and "couldn't find" in answer and "[Q" not in answer
            yield dict(split=key, source=paper["source"], question=paper[key], passed=passed,
                       answer=answer, quotes=result["quotes"])


def evaluate():
    rows = list(cases())
    validate(rows)
    results = []
    groups = defaultdict(list)
    for split, url, kind, text, gold in rows:
        pred, _ = predict(local_ai._get_model(kind), text, kind)
        groups[split, kind].append((gold,pred))
        results.append(dict(split=split, source=url, model=kind, text=text, expected=gold, predicted=pred))
    scores = {}
    for (split, kind), pairs in groups.items():
        expected, predicted = map(Counter, zip(*pairs))
        tp = Counter(a for a,b in pairs if a == b)
        f1 = sum(2*tp[c]/(expected[c]+predicted[c]) for c in expected)/len(expected)
        scores[split + "/" + kind] = dict(correct=sum(tp.values()), n=len(pairs),
            accuracy=round(sum(tp.values())/len(pairs),4), macro_f1=round(f1,4),
            represented_classes=len(expected))
    chat = list(chat_checks())
    for key in ("ask", "missing"):
        subset = [x for x in chat if x["split"] == key]
        scores["chat/"+key] = dict(correct=sum(x["passed"] for x in subset), n=len(subset))
    return dict(version=local_ai._get_bundle()["version"],
                model_sha256=hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
                scores=scores, predictions=results, chat=chat)


def blind_sheet(report, path):
    """Never overwrite a reviewer's work. Present each task/input only once."""
    seen = set()
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "task", "input", "allowed_labels", "reviewer_label", "notes"])
        for row in report["predictions"]:
            key = row["source"], row["model"], row["text"]
            if key not in seen:
                writer.writerow([*key, " | ".join(local_ai._get_model(row["model"])["classes"]), "", ""])
                seen.add(key)
        for row in report["chat"]:
            writer.writerow([row["source"], "chat", next(a["excerpt"] for a in load("abstracts") if a["source"] == row["source"]) + " — " + row["question"], "answerable | absent", "", ""])


if __name__ == "__main__":
    report = evaluate()
    for group, score in report["scores"].items():
        print(f"{group:25} {score['correct']}/{score['n']}",score.get("macro_f1",""))
    if not (BASE/"blind_review.csv").exists():
        blind_sheet(report, BASE/"blind_review.csv")
    (BASE/"latest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
