"""Adversarial development cases. Run directly for a versioned JSON scorecard."""
import json
import re
import unittest
from collections import Counter

import local_ai as ai

COHORT = """## Background
A previous study enrolled 521 teachers and 22 nurses.
## Methods · PDF p. 3
We planned to recruit 300 teachers from 24 schools.
We enrolled 212 teachers from 18 schools in 2021.
## Results · PDF p. 4
Attendance improved significantly (p = 0.012), whereas retention showed no change.
Engagement did not change, but attendance increased by 11 percent.
## Discussion
Further studies should recruit 400 teachers from additional regions.
## References
The combined study included 30 teachers in Argentina."""

TRIAL = """## Methods
The trial randomly allocated 160 adults between two arms.
## Results
Discontinuation was less frequent during training (OR = 0.58, 95% CI 0.40–0.83, p = 0.003).
Retention was higher during training (RR = 1.24, 90% CI 1.06–1.45).
The hazard ratio for fatigue was not reported.
The confidence interval for anxiety was unavailable.
We recorded a decline in absenteeism (HR = 0.78, 95% CI 0.65–0.96).
## Discussion
Future work should estimate the odds ratio for anxiety."""

SURVEY = """## Metode
Sebanyak 183 siswa mengikuti survei di Jakarta pada tahun 2023.
## Hasil
Kinerja keuangan meningkat sebesar 12 persen pada kelompok pertama (p = 0,031).
Kehadiran meningkat sebesar 6 persen di sekolah perkotaan.
Hasil belajar siswa membaik selama pelaksanaan program.
## Keterbatasan
Keterbatasan studi ini adalah durasi pengamatan yang singkat.
## Daftar pustaka
Sebanyak 702 siswa mengikuti survei di Medan."""

# Every returned quote must match the expected passage, including its section.
# A prior turn is supplied only for questions that depend on conversation.
CASES = [
    (COHORT, "How many teachers participated?", "212 teachers", "Methods · PDF p. 3"),
    (COHORT, "Berapa jumlah guru yang berpartisipasi?", "212 teachers", "Methods · PDF p. 3"),
    (COHORT, "How many schools were included?", "18 schools", "Methods · PDF p. 3"),
    (COHORT, "What was the p-value for attendance?", "0.012", "Results · PDF p. 4"),
    (COHORT, "How much did attendance increase?", "11 percent", "Results · PDF p. 4"),
    (COHORT, "How many nurses participated?", "", ""),
    (COHORT, "How many teachers participated in Argentina?", "", ""),
    (COHORT, "What was the p-value for retention?", "", ""),
    (COHORT, "How much did engagement increase?", "", ""),
    (COHORT, "How many teachers participated in 2020?", "", ""),
    (COHORT, "How many nurses participated?", "", "", "What was the sample size?"),
    (TRIAL, "What was the odds ratio for discontinuation?", "OR = 0.58", "Results"),
    (TRIAL, "What is the 95% confidence interval for discontinuation?", "0.40–0.83", "Results"),
    (TRIAL, "What was the relative risk for retention?", "RR = 1.24", "Results"),
    (TRIAL, "What was the hazard ratio for absenteeism?", "HR = 0.78", "Results"),
    (TRIAL, "What was the p-value for discontinuation?", "0.003", "Results"),
    (TRIAL, "What was the odds ratio for retention?", "", ""),
    (TRIAL, "What was the hazard ratio for fatigue?", "", ""),
    (TRIAL, "What was the confidence interval for anxiety?", "", ""),
    (TRIAL, "What was the 95% confidence interval for retention?", "", ""),
    (TRIAL, "What was the odds ratio for anxiety?", "", ""),
    (TRIAL, "And for retention?", "1.06–1.45", "Results", "What was the confidence interval for discontinuation?"),
    (TRIAL, "And for retention?", "", "", "What was the p-value for discontinuation?"),
    (TRIAL, "What about anxiety?", "", "", "What was the odds ratio for discontinuation?"),
    (TRIAL, "What was its p-value?", "0.003", "Results", "What was the odds ratio for discontinuation?"),
    (SURVEY, "Berapa jumlah siswa yang mengikuti survei?", "183 siswa", "Metode"),
    (SURVEY, "How many students participated?", "183 siswa", "Metode"),
    (SURVEY, "Berapa nilai p untuk kinerja keuangan?", "0,031", "Hasil"),
    (SURVEY, "Berapa persen peningkatan kehadiran?", "6 persen", "Hasil"),
    (SURVEY, "What was the p-value for financial performance?", "0,031", "Hasil"),
    (SURVEY, "Apa keterbatasan studi ini?", "durasi pengamatan", "Keterbatasan"),
    (SURVEY, "Berapa nilai p untuk hasil belajar?", "", ""),
    (SURVEY, "Bagaimana dengan kehadiran?", "", "", "Berapa nilai p untuk kinerja keuangan?"),
    (SURVEY, "Berapa jumlah siswa di Medan?", "", ""),
    (SURVEY, "Berapa persen peningkatan hasil belajar?", "", ""),
]


def grade(doc, question, expected, section, prior=None):
    history = []
    if prior:
        previous = ai.ask_paper({}, doc, "full text", prior, [])
        history = [{"role":"user", "text":prior}, {"role":"assistant", "text":previous["answer"]}]
    response = ai.ask_paper({}, doc, "full text", question, history)
    answer, quotes = response["answer"], response["quotes"]
    citations = re.findall(r"\[Q(\d+)\]",answer)
    grounded = (citations == [str(i+1) for i in range(len(quotes))]
                and all(s in doc and f"{s} [Q{i+1}]" in answer for i,s in enumerate(quotes)))
    if expected:
        ok = bool(quotes) and all(expected in s for s in quotes) and f"📍 Section: {section}" in answer
    else:
        ok = not quotes and "couldn't find" in answer
    return dict(question=question, prior=prior, expected=expected, section=section, quotes=quotes,
                grounded=grounded, correct=grounded and ok)


def score():
    cases = [grade(*case) for case in CASES]
    totals, hits = Counter(), Counter()
    for case in cases:
        group = "supported" if case["expected"] else "abstain"
        hits[group] += int(case["correct"])
        totals[group] += 1
    return dict(version=ai._get_bundle()["version"],
                scores={g:[hits[g],total] for g,total in totals.items()}, cases=cases)


class PaperChatStress(unittest.TestCase):
    def test_adversarial(self):
        for case in CASES:
            with self.subTest(question=case[1], prior=case[4:]):
                result = grade(*case)
                self.assertTrue(result["correct"], result)


if __name__ == "__main__":
    print(json.dumps(score(),ensure_ascii=False,indent=2))
