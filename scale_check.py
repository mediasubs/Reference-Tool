"""Compare new source labels, cross-language retrieval, and adversarial refusals."""
import json
from pathlib import Path
from collections import Counter
import local_ai as ai
from paper_benchmark import HEADINGS, load, validate
from train_ai import predict

QUESTIONS = [
    ("Apa hasil tentang kinerja keuangan?", "Financial performance", "Results"),
    ("How many teachers participated?", "156 teachers", "Methods"),
    ("What is the p-value for attendance?", "0.027", "Results"),
    ("How much did attendance increase?", "7 percent", "Results"),
    ("What are the limitations?", "single region", "Limitations"),
    ("What are the recommendations for future study?", "other regions", "Discussion"),
    ("Apa saran penelitian selanjutnya?", "other regions", "Discussion"),
    ("What is the p-value for teacher retention?", "", ""),
    ("How many nurses participated?", "", ""),
    ("What were the findings about financial performance in Egypt?", "", ""),
    ("What was the effect size in Brazil?", "", ""),
    ("How much did financial performance increase?", "", ""),
    ("What did the study find about test anxiety?", "", ""),
    ("How much did attendance increase in 1998?", "", ""),
    ("How many teachers participated in the rural subgroup?", "", "")
]
DOCUMENT = """## Methods
A total of 156 teachers participated in the evaluation.
## Results
Attendance increased by 7 percent in the intervention group (p = 0.027).
Financial performance improved significantly during 2021.
## Limitations
One limitation was recruitment from a single region.
## Discussion
Future studies should examine replication in other regions.
## References
The results show that test anxiety increased significantly in Egypt."""
DIRECTION = [
    ("Does training increase attendance?", "Training increased attendance significantly in the main sample.", "yes"),
    ("Does training decrease attendance?", "Training increased attendance significantly in the main sample.", "no"),
    ("Does training reduce errors?", "Training significantly reduced errors among participants.", "yes"),
    ("Does training increase errors?", "Training significantly reduced errors among participants.", "no"),
    ("Does training increase attendance?", "Training did not increase attendance in the intervention arm.", "no"),
    ("Does training increase attendance?", "Training increased attendance only for new employees.", "possibly"),
    ("Does training increase attendance?", "Our hypothesis is that training will significantly increase attendance.", "na"),
    ("Does training increase attendance?", "Solar panels significantly increased generation efficiency.", "na"),
    ("Does training increase attendance?", "Training significantly increased job satisfaction.", "na"),
]

def evaluate():
    rows = [("new", "https://pubmed.ncbi.nlm.nih.gov/"+pmid+"/", kind, text, gold)
            for pmid, heading, text in load("new_sections")
            for kind,gold in HEADINGS[heading].items()]
    validate(rows)
    results=[]
    for _,source,k,text,gold in rows:
        actual = predict(ai._get_model(k),text,k)[0]
        results.append(dict(task=k,source=source,expected=gold,predicted=actual,correct=actual==gold))
    for q,s,expected in DIRECTION:
        decision,quote=ai._classify_stance(q,[s])
        results.append(dict(task="direction",question=q,text=s,expected=expected,predicted=decision,
                            correct=decision==expected and quote==("" if expected=="na" else s)))
    for q,term,section in QUESTIONS:
        r=ai.ask_paper({},DOCUMENT,"full text",q,[])
        if term:
            ok=(any(term in s for s in r["quotes"]) and f"📍 Section: {section}" in r["answer"] and
                all(s in DOCUMENT and f"{s} [Q{i}]" in r["answer"] for i,s in enumerate(r["quotes"],1)))
        else:
            ok=not r["quotes"] and "couldn't find" in r["answer"]
        results.append(dict(task="supported" if term else "abstain",question=q,answer=r["answer"],correct=ok))
    hits=Counter(r["task"] for r in results if r["correct"])
    n=Counter(r["task"] for r in results)
    return {"version":ai._get_bundle()["version"],"scores":{k:[hits[k],v] for k,v in n.items()},"results":results}

if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2,ensure_ascii=False))
