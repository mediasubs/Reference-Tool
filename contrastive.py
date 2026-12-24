"""Balanced hard examples and a sparse multiclass margin classifier.

The margin classifier targets the closest competing label. It sees each distinct
training frame once per epoch, so frequent topic substitutions cannot dominate.
All gold frames are supplied by the caller, separately inside each fold.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import random
import re

from research_language import BANK, SUBJECTS
from scale_corpus import DATA, LANGUAGES, glossary


@lru_cache(maxsize=1)
def read_frames():
    frames = defaultdict(list)
    for line in (DATA / 'contrast_training.txt').read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#'):
            continue
        if line.startswith('['):
            kind = line.strip('[]')
            continue
        label, *texts = line.split('|')
        for lang, text in zip(LANGUAGES, texts, strict=True):
            if not text.strip():
                raise ValueError(f'Empty training example for {kind} {label}')
            frames[kind].append((text, label, lang))
    for kind, labels in {**BANK, 'field': SUBJECTS}.items():
        counts = Counter((y, lang) for _, y, lang in frames[kind])
        if counts != Counter({(y, lang): 2 for y in labels for lang in LANGUAGES}):
            raise ValueError(f'Unbalanced examples for {kind}')
    return frames


def paired_rows(kind):
    """Within a discipline and language all competing roles see the same topic.

    In field classification use a second, unrelated subject as context instead.
    The surrounding subject cycles through the other disciplines.
    """
    fields = list(glossary())
    for i, field in enumerate(fields):
        seen = Counter()
        for text, label, lang in read_frames()[kind]:
            if kind == 'field' and field != label:
                continue
            j = LANGUAGES.index(lang)
            variant = seen[label, lang]
            seen[label, lang] += 1
            context = fields[(i+1+j+variant) % len(fields)] if kind == 'field' else field
            topic = glossary()[context][(13*i + 2*j + variant) % 50][j == 1]
            yield f'{text} · {topic}', label, lang, field


def vector(features):
    # Group repeated signal tags. Keep the word-order cues and permit transfer
    # across inflections even if the full word is absent from the NB vocabulary.
    x = {}
    for f in features:
        if f.startswith('role:') or f.isupper():
            x[f] = 2.5
        elif '_' in f:
            x[f] = 0.8
        else:
            x[f] = 1.0
            if len(f) >= 6:
                x['~' + f[:5]] = 0.7
    return x


def learn_margin(kind, gold, encode):
    examples = [(s, y) for s, y, _ in read_frames()[kind]]
    for y, group in BANK.get(kind, SUBJECTS).items():
        examples.extend((s, y) for s in group.split('|'))
    examples.extend(gold)
    examples = list(dict.fromkeys(examples))
    classes = sorted({y for _, y in examples})
    weights = {c: defaultdict(float) for c in classes}
    sums = {c: Counter() for c in classes}
    rows = [(vector(encode(s)), y) for s, y in examples]
    rng = random.Random(724)
    epochs = 8
    for _ in range(epochs):
        rng.shuffle(rows)
        for x, y in rows:
            def score(c):
                w = weights[c]
                return sum(w.get(f, 0.) * v for f, v in x.items())
            rival = max((c for c in classes if c != y), key=score)
            loss = 1 + score(rival) - score(y)
            if loss <= 0:
                continue
            step = loss / (2 * sum(v*v for v in x.values()) + 1)
            for f, v in x.items():
                weights[y][f] += step * v
                weights[rival][f] -= step * v
        for c in classes:
            sums[c].update(weights[c])
    return {c: {f:round(w/epochs, 5) for f,w in ws.items() if abs(w/epochs) > .001}
            for c,ws in sums.items()}


def margin_scores(model, feats):
    features = vector(feats)
    return {c: sum(w.get(f, 0.) * v for f,v in features.items())
            for c,w in model['margin'].items()}
