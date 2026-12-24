"""Development stress cases. Never imported by the trainer."""
import json
from collections import Counter
import local_ai as ai
from train_ai import predict

CASES = {
"stance": {
"neutral": ["We set out to test whether exercise significantly improved sleep.", "Tujuan kami menguji apakah subsidi berpengaruh positif."],
"yes": ["Despite earlier null findings, vaccination cut admissions by half.", "Walau studi awal negatif, terapi terbukti efektif mengurangi nyeri."],
"no": ["Despite a positive pilot, tutoring was no better than placebo.", "Meski diprediksi positif, subsidi tidak terbukti efektif."],
"possibly": ["Scores rose in girls but not in boys.", "Dampak positif hanya terjadi pada kelompok muda."]},
"explain": {
"definition": ["Unlike a clinical application, resilience denotes capacity to recover.", "Dalam praktik bisnis, likuiditas berarti kemampuan membayar utang."],
"mechanism": ["Although widely applied, insulation works by trapping air.", "Dalam praktiknya obat bekerja dengan menghambat absorpsi."],
"application": ["Despite an uncertain mechanism, clinics use imaging to guide surgery.", "Meski mekanismenya rumit, sensor digunakan untuk memantau banjir."],
"other": ["After defining resilience, the team archived all records.", "Setelah menjelaskan mekanisme, data disimpan dalam arsip."]},
"finding": {
"background": ["Despite promising results, access remains a challenge worldwide.", "Meski ada hasil positif, polusi masih menjadi masalah global."],
"finding": ["Although the sample was small, we observed a 17% decline in emissions.", "Meski ada keterbatasan, kami menemukan peningkatan hasil belajar."],
"method": ["To avoid selection bias, we randomly assigned classrooms to conditions.", "Untuk mengatasi keterbatasan, kami menggunakan regresi bertingkat."],
"limitation": ["Despite significant results, selection bias prevents causal inference.", "Walaupun hasil signifikan, sampel kecil membatasi generalisasi."]},
"deep": {
"empirical_primary": ["Unlike a systematic review, we collected original data from nurses.", "Berbeda dari kajian teori, kami melakukan eksperimen lapangan."],
"policy_practice": ["Drawing on a meta-analysis, we issue implementation guidelines for schools.", "Berdasarkan studi empiris, pedoman pelaksanaan bagi rumah sakit."],
"review_synthesis": ["Rather than a field experiment, we pooled estimates across 35 trials.", "Berdasarkan studi primer, kami menyintesis 70 artikel terdahulu."],
"theoretical_framework": ["Beyond policy recommendations, we derive a formal model of voting.", "Berbeda dari survei empiris, kami mengembangkan kerangka konseptual."]},
"field": {
"Medicine & Health":["Using neural networks, clinicians assess tumor recurrence in patients."],
"Computer Science & AI":["Using hospital data, we optimize transformer inference latency."],
"Physics & Chemistry":["Inspired by biology, we measure graphene conductivity."],
"Biology & Life Sciences":["Using computer vision, we quantify gene expression in stem cells."],
"Engineering & Energy":["Using climate forecasts, we optimize wind turbine control."],
"Environment & Earth":["Using machine learning, we track coastal erosion and sea level rise."],
"Education & Pedagogy":["Using virtual reality, we assess classroom learning outcomes."],
"Psychology & Cognitive":["Using school records, we model anxiety and working memory."],
"Social Sciences & Law":["Using financial data, we evaluate constitutional law and voting rights."],
"Business & Economics":["Using satellite imagery, we estimate stock market returns and firm valuation."]},
"qa": {
"cite_use":["Given these findings, how do I reference this article?","Setelah membaca hasil, bagaimana cara mengutipnya?"],
"compare_subgroups":["Beyond the main findings, did outcomes vary by age?","Selain metode, apa perbedaan antar kelompok?"],
"critique_quality":["Given the limitations, can I trust the conclusions?","Dengan sampel kecil, seberapa kredibel penelitian ini?"],
"findings":["Leaving aside methods, what emerged from the analysis?","Selain keterbatasan, apa temuan utamanya?"],
"implications":["Given the results, what should practitioners do next?","Berdasarkan hasil, apa saran bagi guru?"],
"limitations":["Despite strong results, what could undermine validity?","Selain hasil, apa kelemahan studi ini?"],
"mechanism":["Beyond the results, why does this intervention work?","Selain metode, bagaimana mekanismenya?"],
"methods":["Beyond sample size, how was the experiment run?","Selain variabel, prosedur apa yang dipakai?"],
"sample":["Ignoring the findings, who was recruited?","Selain metode, siapa respondennya?"],
"simple_explain":["Rather than a summary, explain this to a beginner.","Selain ringkasan, jelaskan dengan bahasa sederhana."],
"summary":["Before the methods, give me the big picture.","Sebelum membahas hasil, ringkas artikel ini."],
"variables":["Beyond the sample, how was stress measured?","Selain sampel, indikator apa yang digunakan?"]},
"qa_passage": {
"objective":["Despite prior results, our goal was to assess retention.","Berdasarkan hasil awal, penelitian ini bertujuan menguji motivasi."],
"sample":["Before regression, we recruited 820 households.","Sebelum analisis regresi, sampel terdiri atas 400 siswa."],
"methods":["Given the small sample, we applied a bootstrap procedure.","Dengan sampel terbatas, kami menggunakan regresi logistik."],
"variables":["Before regression, stress was measured using a questionnaire.","Sebelum regresi, variabel dependen diukur dengan skala baku."],
"findings":["Despite attrition, we observed a marked rise in retention.","Meski ada keterbatasan, hasil menunjukkan peningkatan motivasi."],
"limitations":["Although results improved, attrition may bias our estimates.","Meski hasil signifikan, ukuran sampel membatasi generalisasi."],
"implications":["Given these results, future studies should recruit rural households.","Berdasarkan hasil penelitian, guru disarankan memperluas latihan."],
"mechanism":["Despite mixed results, the intervention works by reducing cognitive load.","Berdasarkan hasil, obat bekerja melalui penghambatan enzim."]}
}
DOC = """## Methods
We recruited 180 adolescents and used linear regression to analyze attendance.
## Results
Attendance increased by 8 percent after mentoring.
The results show that mentoring significantly improved engagement.
## Limitations
A single district limits generalizability to rural schools.
## References
Mentoring reduced hospital admissions by 50 percent."""
CHAT = [
("Who was recruited?", "180 adolescents"), ("How many adolescents participated?", "180 adolescents"),
("Apa hasil utama?", "Attendance increased"), ("What were the limitations?", "single district"),
("What did mentoring do for engagement?", "improved engagement"),
("How much did attendance increase?", "8 percent"),
("How many schools participated?", None), ("What was the p-value for engagement?", None),
("What did mentoring do for hospital admissions?", None), ("What was the effect size for engagement?", None),
("What is the sample size for rural schools?",None), ("What are the results on Mars?",None)]
def evaluate(cases=CASES, chat=CHAT):
    report = {}
    for kind, groups in cases.items():
        pairs = [(label, predict(ai._get_model(kind), text, kind)[0]) for label, texts in groups.items() for text in texts]
        actual, predicted = map(Counter, zip(*pairs))
        correct = Counter(a for a,b in pairs if a == b)
        report[kind] = [sum(correct.values()), len(pairs), round(100*sum(2*correct[c]/(actual[c]+predicted[c]) for c in groups)/len(groups),2)]
    if not chat:
        return report
    for expected in (True, False):
        hits = 0
        for q, target in chat:
            if bool(target) != expected:
                continue
            r = ai.ask_paper({}, DOC, "full text", q, [])
            hits += (any(target in s for s in r["quotes"]) and all(s in DOC for s in r["quotes"]) and "📍 Section:" in r["answer"]) if target else not r["quotes"] and "couldn't find" in r["answer"]
        report["answer" if expected else "abstain"] = [hits, sum(bool(t)==expected for _,t in chat)]
    return report

if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
