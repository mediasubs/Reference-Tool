import re
import unittest
from local_ai import ask_paper, _get_model
from train_ai import predict

TEXT = """Methods
We assigned 172 students to a workshop or a control condition.
Results
Confidence improved significantly in 2021 among all surveyed students.
Accuracy increased by 12 percent following training (p = 0.013).
Limitations
The main limitation was the lack of replication at other sites.
References
A follow-up found that accuracy increased by 38 percent."""
def ask(q):
    return ask_paper({},TEXT,"full text",q,[])

class ResearchTests(unittest.TestCase):
    def test_number_binding(self):
        for q in ("How many schools were assigned?", "How much did confidence improve?",
                  "What was the p-value for confidence?", "How many rural students were assigned?"):
            self.assertFalse(ask(q)["quotes"],q)
        for q,expected in [("How many students were assigned?", "172 students"),
                           ("How much did accuracy increase?", "12 percent"),
                           ("What was the p-value for accuracy?", "0.013"),
                           ("What was the p-value?", "0.013")]:
            self.assertIn(expected,ask(q)["answer"])
            self.assertNotIn("38 percent",ask(q)["answer"])

    def test_parts(self):
        r=ask("What was the main limitation? How many students were assigned? What was the budget?")
        self.assertIn("couldn't find",r["answer"])
        self.assertEqual(len(r["quotes"]),2)
        self.assertEqual(re.findall(r"\[Q(\d+)\]",r["answer"]),["1","2"])
        for i,s in enumerate(r["quotes"],1):
            self.assertIn(s,TEXT)
            self.assertIn(f"{s} [Q{i}]",r["answer"])

    def test_unknown_terms(self):
        m=_get_model("qa")
        q="What were the findings?"
        self.assertEqual(predict(m,q,"qa"),predict(m,q+" zxqqzzqvexm","qa"))
