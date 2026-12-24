"""Post-training heading agreement on new PubMed records."""
from collections import Counter
import json
from paper_benchmark import BASE, HEADINGS, load, validate
from train_ai import predict
import local_ai

def evaluate():
    rows = [("published", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", k, text, y)
            for pmid, heading, text in load("published_sections")
            for k, y in HEADINGS[heading].items()]
    validate(rows)
    predictions = []
    counts = Counter()
    totals = Counter()
    for _, source, k, text, y in rows:
        label = predict(local_ai._get_model(k), text, k)[0]
        predictions.append(dict(source=source, model=k, expected=y, predicted=label))
        counts[k] += int(y == label)
        totals[k] += 1
    return {"version":local_ai._get_bundle()["version"],
            "scores":{k:[counts[k], n] for k,n in totals.items()}, "predictions":predictions}

if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
