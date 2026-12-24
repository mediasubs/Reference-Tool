"""Evaluation only. No imports by the trainer."""
import json
from pathlib import Path
from challenge import evaluate, ai
from train_ai import MODEL_SPECS, predict

def run():
    groups=json.loads((Path(__file__).parent/'benchmarks'/'contrast_eval.json').read_text())
    results=[]
    for k,labels in groups.items():
        assert set(labels)=={y for _,y in MODEL_SPECS[k]["gold"]}
        for y,items in labels.items():
            assert len(items)==3
            for x in items:
                label,_=predict(ai._get_model(k),x,k)
                results.append(dict(model=k,text=x,expected=y,predicted=label))
    return dict(version=ai._get_bundle()["version"],scores=evaluate(groups,chat=()),results=results)

if __name__=="__main__":
    print(json.dumps(run(),ensure_ascii=False,indent=2))
