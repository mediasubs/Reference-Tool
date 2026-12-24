"""Offline integration tests for the scaled model and the evidence workflow."""
import json
import unittest
from collections import Counter
from unittest.mock import patch

from fastapi.testclient import TestClient
import app
import fulltext
import llm
import local_ai as ai
from scale_corpus import DATA, FEEDBACK, LANGUAGES, phrases, expanded_rows
from train_ai import MODEL_SPECS, predict


class Corpus(unittest.TestCase):
    def test_published_training_inputs(self):
        materialized = json.loads((DATA / "research_keyphrases.json").read_text())
        self.assertEqual(materialized, phrases())
        self.assertEqual(len({x.casefold() for terms in materialized.values() for x in terms}), 100000)
        saved = [json.loads(line) for line in (DATA/"research_prompts.jsonl").read_text().splitlines()]
        self.assertEqual(len(saved),7000)
        for kind, spec in MODEL_SPECS.items():
            data = [x for x in saved if x["model"]==kind]
            self.assertEqual(set(x["label"] for x in data),{y for _,y in spec["gold"]})
            self.assertEqual(Counter(x["field"] for x in data), Counter({f:100 for f in materialized}))
            self.assertEqual(len({r["text"] for r in data}),1000)
            counts=Counter()
            for i, (text,label,lang,field) in enumerate(expanded_rows(kind)):
                counts[(field,lang,i%10104<9996)] += 1
            for field in materialized:
                for lang in LANGUAGES:
                    self.assertEqual(counts[field,lang,True],1666)
                    self.assertEqual(counts[field,lang,False],18)
        self.assertEqual([x["label"] for x in saved if x["text"]==FEEDBACK],["implications"])

    def test_future_research_feedback(self):
        self.assertEqual(predict(ai._get_model("qa"),FEEDBACK,"qa")[0],"implications")
        sentence="Future research should follow participants for a longer period."
        for q in (FEEDBACK,"Apa saran untuk penelitian selanjutnya?"):
            result=ai.ask_paper({}, "## Discussion\n"+sentence,"full text",q,[])
            self.assertEqual(result["quotes"],[sentence])
            self.assertIn("📍 Section: Discussion",result["answer"])
            self.assertFalse(ai.ask_paper({},"## Results\nWe found no change in school attendance.","full text",q,[])["quotes"])

    def test_bridge(self):
        self.assertEqual(ai._bridge_query("pembelajaran mesin"),"machine learning")
        self.assertEqual(ai._bridge_query("machine learning"),"pembelajaran mesin")
        phrase="The results show financial performance improved significantly in the intervention group."
        for q,ok in [("Apa hasil tentang kinerja keuangan?",True),
                     ("Apa hasil tentang kinerja keuangan di Kanada?",False)]:
            self.assertEqual(bool(ai.ask_paper({},phrase,"abstract",q,[])["quotes"]),ok)


class Evidence(unittest.TestCase):
    def test_pdf_page(self):
        text=fulltext._page_text(["1 Methods\nWe conducted a randomized\ncontrolled trial with 140 participants.",
            "2 Results\nResults showed a significant gain in patient satisfaction.\nReferences\nAnother study enrolled 46 individuals."])
        self.assertNotIn("46 individuals",text)
        self.assertIn("randomized controlled",text)
        result=ai.ask_paper({},text,"full text","What were the results?",[])
        self.assertIn("Results · PDF p. 2",result["answer"])
        self.assertTrue(all(q in text for q in result["quotes"]))
        html=fulltext._html_text("<article><h2>Results</h2><p>Participants improved by 32 percent.</p></article>")
        self.assertIn("## Results",html)

    def test_exact_quotes(self):
        statement="There were 270 participants in the intervention and control groups combined."
        altered=statement.replace("270","970")
        self.assertFalse(llm.quote_ok(altered,statement))
        with patch.object(llm,"has_llm",return_value=True),patch.object(llm,"_json_call",
                return_value={"quotes":[altered],"answer":"970 participants [Q1]"}):
            reply=llm.ask_paper({},statement,"abstract","How many participants were enrolled?",[])
        self.assertNotIn("970",reply["answer"])
        self.assertEqual(reply["removed"],1)

    def test_statistics(self):
        text = ("## Results\nThe risk estimate was significant (HR = 0.72, 95% CI 0.53–0.91, p = 0.008).\n"
                "## Discussion\nFuture research should validate the results in other populations.\n"
                "## References\nWe surveyed 700 nurses across several hospitals.")
        paper={"id":"P1","title":"An evaluation"}
        for col,value in [("Hazard ratio","HR = 0.72"),("Confidence interval","95% CI 0.53–0.91"),
                          ("P-value","p = 0.008"),("Odds ratio",None),("Sample size",None)]:
            cell=ai.extract_column_batch([paper],col,"",{"P1":text})["P1"]
            if value:
                self.assertEqual(cell["value"],value)
                self.assertEqual(cell["section"],"Results")
                self.assertIn(cell["quote"],text)
            else:
                self.assertEqual(cell["status"],"absent")

    def test_missing_outcome(self):
        paper={"id":"P1","title":"Study protocol","abstract":"We conducted telephone interviews with community members."}
        for col in ("Key findings","Effect size","Costs per community"):
            self.assertEqual(ai.extract_column_batch([paper],col,"")["P1"]["status"],"absent")

    def test_compare(self):
        payload={"question":"What were the key findings?","must":["attendance"],"avoid":["pilot study"],
            "papers":[{"id":"P1","title":"First","doi":"local-1"},
                      {"id":"P2","title":"A pilot study","abstract":"We conducted a survey of small hospitals."},
                      {"id":"P3","title":"Untested"}]}
        source="## Results\nThe results show attendance significantly improved in the second year."
        with TestClient(app.app) as client,patch.dict(fulltext._cache,{"local-1":(source,"Full text (test)")},clear=True):
            r=client.post("/api/compare",json=payload)
            self.assertEqual(r.status_code,200)
            d=r.json()
            self.assertEqual(d["counts"]["answered"],1)
            self.assertEqual([row["criteria"] for row in d["rows"]],["matched","flagged","uncertain"])
            self.assertEqual(d["rows"][0]["evidence"][0]["section"],"Results")
            self.assertIn(d["rows"][0]["evidence"][0]["quote"],source)
            self.assertFalse(d["rows"][1]["evidence"])
            payload["papers"].append(payload["papers"][0])
            self.assertEqual(client.post("/api/compare",json=payload).status_code,422)
