"""Bilingual multi-question chat probes on synthetic, self-contained research texts.

Check actual passages and their sections, explicit refusals for missing pieces,
and the quote IDs in the answer. Keep this set out of classifier training.
"""
from collections import Counter
from hashlib import sha256
import json
import re

import local_ai as ai

POWER = """## Methods
We surveyed 92 households across 8 districts.
## Results
Electricity demand fell by 17 percent (p = 0.021) while water consumption remained stable.
Fuel costs rose by 8 percent in 2024.
The p-value for fuel costs was not provided.
## Limitations
The short duration of monitoring was a limitation.
## References
An earlier report found reductions in water consumption (p = 0.003)."""

SCHOOLS = """## Pendahuluan
Penelitian terdahulu melibatkan 550 guru di Bandung.
## Metode
Kami merekrut 117 guru di 13 sekolah di Surabaya.
## Hasil
Motivasi meningkat sebesar 9 persen (p = 0,015), sedangkan kepuasan tidak berubah.
Kehadiran membaik secara signifikan di seluruh sekolah.
## Keterbatasan
Keterbatasan utama penelitian ini adalah pemantauan yang singkat.
## Daftar pustaka
Kehadiran meningkat sebesar 25 persen pada 2024."""

FISH = """## Methods
A pilot study recruited 15 fishers.
The main survey recruited 224 fishers in two regions.
## Results
Catch increased by 3 percent in 2021.
Catch increased by 7 percent in 2022.
Revenue declined during the follow-up (RR = 0.82, 95% CI 0.74–0.91).
## Discussion
Future studies should include inland communities."""

# Each expected passage is identified by a unique literal and its section.
# None designates an explicitly unsupported part of a question.
CASES = [
    (POWER, "How many households participated?", ("92 households", "Methods")),
    (POWER, "How many districts were included?", ("8 districts", "Methods")),
    (POWER, "What was the p-value for electricity demand?", ("0.021", "Results")),
    (POWER, "How much did electricity demand decrease?", ("17 percent", "Results")),
    (POWER, "What was the p-value for water consumption?", None),
    (POWER, "How much did water consumption decrease?", None),
    (POWER, "What was the p-value for fuel costs?", None),
    (POWER, "How much did fuel costs rise in 2023?", None),
    (POWER, "How many households participated? What was the main limitation?",
     ("92 households","Methods"), ("short duration","Limitations")),
    (POWER, "How many districts were surveyed? What was the p-value for water consumption?",
     ("8 districts", "Methods"), None),
    (SCHOOLS, "Berapa jumlah guru di Surabaya?", ("117 guru","Metode")),
    (SCHOOLS, "Berapa jumlah sekolah?", ("13 sekolah","Metode")),
    (SCHOOLS, "Berapa jumlah guru di Bandung?", None),
    (SCHOOLS, "Berapa nilai p untuk motivasi?", ("0,015","Hasil")),
    (SCHOOLS, "Berapa nilai p untuk kepuasan?", None),
    (SCHOOLS, "Berapa persen kenaikan kepuasan?", None),
    (SCHOOLS, "Berapa persen peningkatan kehadiran?", None),
    (SCHOOLS, "Apa keterbatasan utama penelitian ini? Berapa nilai p untuk motivasi?",
     ("pemantauan","Keterbatasan"), ("0,015","Hasil")),
    (SCHOOLS, "Berapa jumlah sekolah? Berapa nilai p untuk kehadiran?",
     ("13 sekolah","Metode"), None),
    (FISH, "How many fishers participated in the main survey?", ("224 fishers","Methods")),
    (FISH, "How much did catch increase in 2021?", ("3 percent","Results")),
    (FISH, "How much did catch increase in 2022?", ("7 percent","Results")),
    (FISH, "How much did catch increase in 2020?", None),
    (FISH, "What was the risk ratio for revenue?", ("0.82","Results")),
    (FISH, "What was the odds ratio for revenue?", None),
    (FISH, "What was the 90% confidence interval for revenue?", None),
    (FISH, "What was the p-value for revenue? What was the 95% confidence interval for revenue?",
     None, ("0.74–0.91","Results")),
    (FISH, "What are the recommendations for future research? What was the p-value for catch?",
     ("inland communities","Discussion"), None),
]


def grade(doc, question, *parts):
    expected = [x for x in parts if x]
    response = ai.ask_paper({}, doc, "full text", question, [])
    answer, quotes = response["answer"], response["quotes"]
    citations = re.findall(r"\[Q(\d+)\]", answer)
    grounded = (citations == [str(i+1) for i in range(len(quotes))]
                and all(s in doc and f"{s} [Q{i+1}]" in answer for i,s in enumerate(quotes)))
    matches = (len(quotes) == len(expected) and
               all(literal in quote and f"📍 Section: {section}" in answer
                   for (literal, section), quote in zip(expected,quotes)))
    refusal = answer.count("couldn't find") == parts.count(None)
    group = "multi" if len(parts)>1 else "supported" if expected else "abstain"
    return dict(group=group, question=question, expected=parts, quotes=quotes,
                answer=answer, grounded=grounded, correct=grounded and matches and refusal)


def run():
    cases = [grade(*case) for case in CASES]
    totals = Counter(r["group"] for r in cases)
    hits = Counter(r["group"] for r in cases if r["correct"])
    return dict(version=ai._get_bundle()["version"],
                cases_sha256=sha256(json.dumps(CASES).encode()).hexdigest(),
                scores={g:[hits[g],n] for g,n in totals.items()}, cases=cases)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
