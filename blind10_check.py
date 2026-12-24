"""Frozen synthetic transfer set. Keep out of training and model selection.

Each class has two independently written English and two Indonesian cases.
Scores follow the challenge.py convention [correct, n, macro F1 percent].
Use --validate-only to audit label coverage and training overlap without scoring.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

from train_ai import MODEL_PATH, MODEL_SPECS, build_keyword_dataset, predict


FILE = Path(__file__).parent / "benchmarks" / "blind10.json"
DIGEST = "ee18f3410a954c3c4893d47127799d976238d4221966fc0856660fe3c7ec205c"
LANGUAGES = ("en", "id")


def key(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in normalized if char.isalnum())


def load_cases():
    raw = FILE.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Frozen benchmark changed")
    data = json.loads(raw)
    if set(data) != set(MODEL_SPECS):
        raise ValueError("Unexpected model coverage")
    cases = []
    for name, groups in data.items():
        if set(groups) != {label for _, label in MODEL_SPECS[name]["gold"]}:
            raise ValueError(f"Label mismatch in {name}")
        for label, translations in groups.items():
            if set(translations) != set(LANGUAGES):
                raise ValueError(f"Missing language in {name} {label}")
            for language, texts in translations.items():
                if len(texts) != 2:
                    raise ValueError(f"Unbalanced {name} {label} {language}")
                for text in texts:
                    cases.append(dict(model=name, expected=label, language=language, text=text))
    if len({key(row["text"]) for row in cases}) != len(cases):
        raise ValueError("Duplicate evaluation text")
    return cases


def check_overlap(cases):
    """Reject identical normalized inputs, including across different tasks."""
    keywords = json.loads((MODEL_PATH.parent / "discipline_keywords.json").read_text())
    inputs = {key(row["text"]) for row in cases}
    for name, spec in MODEL_SPECS.items():
        for text, _ in spec["gold"] + build_keyword_dataset(name, keywords):
            if key(text) in inputs:
                raise ValueError(f"Evaluation input found in {name} training rows")


def score(rows):
    expected = Counter(r["expected"] for r in rows)
    predicted = Counter(r["predicted"] for r in rows)
    hits = Counter(r["expected"] for r in rows if r["correct"])
    f1 = sum(2 * hits[c] / (expected[c] + predicted[c]) for c in expected)
    return [sum(hits.values()), len(rows), round(100 * f1 / len(expected), 2)]


def run(validate_only=False):
    cases = load_cases()
    check_overlap(cases)
    report = dict(test_sha256=DIGEST, n=len(cases), training_overlap=0)
    if validate_only:
        return report
    # Read one immutable snapshot for all scores, even if a rebuild runs concurrently.
    raw = MODEL_PATH.read_bytes()
    bundle = json.loads(raw)
    for row in cases:
        name = row["model"]
        label, _ = predict(bundle["models"][name], row["text"], name)
        row.update(predicted=label, correct=label == row["expected"])
    scores = {}
    by_language = {lang: {} for lang in LANGUAGES}
    for name in MODEL_SPECS:
        subset = [row for row in cases if row["model"] == name]
        scores[name] = score(subset)
        for lang in LANGUAGES:
            by_language[lang][name] = score([r for r in subset if r["language"] == lang])
    report.update(version=bundle["version"], bundle_sha256=sha256(raw).hexdigest(),
                  correct=sum(r["correct"] for r in cases), scores=scores,
                  by_language=by_language, results=cases)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    print(json.dumps(run(parser.parse_args().validate_only), indent=2, ensure_ascii=False))
