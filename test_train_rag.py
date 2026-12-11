import json
import requests
import pytest

URL = "http://127.0.0.1:8030/ask"

def load_eval():
    eval_sets = []
    with open("eval_set.jsonl", "r", encoding="utf-8") as e:
        for line in e:
            lines = json.loads(line)
            eval_sets.append(
                (lines["question"], lines["keypoints"])
            )
        return eval_sets

@pytest.mark.parametrize("question, keywords", load_eval())
def test_rag(question, keywords):
    resp = requests.post(URL, json={"question": question})
    answer = json.loads(resp.text)["answer"]
    missing = [w for w in keywords if w not in answer]
    assert not missing, f"问题:{question} 缺:{missing} | 答案:{answer[:200]}"