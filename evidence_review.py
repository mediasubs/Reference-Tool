"""Local comparison of a search selection, independent of configured LLMs."""
from collections import Counter
import re

import local_ai as ai


def criteria_hits(sections, must, avoid):
    """Phrase hits are screening aids only. Absence is not evidence of exclusion."""
    hits = []
    for category, phrases in (("required",must),("flag",avoid)):
        for phrase in dict.fromkeys(p.strip().casefold() for p in phrases if p.strip()):
            pattern = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, phrase.split())) + r"(?!\w)", re.I)
            match = next(((sec,s) for sec,s in sections if pattern.search(s)),None)
            hits.append(dict(category=category, term=phrase, section=match[0] if match else "",
                             quote=match[1] if match else ""))
    if any(x["category"]=="flag" and x["quote"] for x in hits):
        status = "flagged"
    elif any(x["category"]=="required" and not x["quote"] for x in hits):
        status = "uncertain"
    else:
        status = "matched" if hits else "unchecked"
    return status, hits


def compare(papers, question, must=(), avoid=(), fulltexts=None):
    rows = []
    ids = set()
    counts = Counter()
    for paper in papers:
        pid = paper["id"]
        if pid in ids or not re.fullmatch(r"P[1-9]\d*", pid):
            raise ValueError("Comparison needs distinct paper identifiers")
        ids.add(pid)
        body = (fulltexts or {}).get(pid)
        scope = "full text" if body else "abstract"
        body = body or paper.get("abstract") or ""
        if not body.strip():
            scope = "title only"
        sections = ai._parse_paper_sections(body)
        if scope=="abstract":
            sections = [("Abstract" if sec=="Provided text" else sec,s) for sec,s in sections]
        title = paper.get("title") or ""
        status,hits = criteria_hits([("Title",title),*sections],must,avoid)
        if not sections and status=="matched":
            status="uncertain"
        counts[status]+=1
        quotes = []
        if sections and question.strip():
            answer = ai.ask_paper(paper,body,scope,question,[])
            # Reconstruct citations exclusively from source text. Ignore any
            # generated preamble and never transfer quote numbers across papers.
            sources = {s:sec for sec,s in sections}
            for sentence in answer["quotes"]:
                if sentence in sources and sentence in body:
                    quotes.append(dict(quote=sentence,section=sources[sentence]))
        if quotes:
            counts["answered"]+=1
        counts[scope]+=1
        rows.append(dict(id=pid,scope=scope,criteria=status,hits=hits,evidence=quotes))
    return dict(rows=rows, counts=counts, total=len(rows))
