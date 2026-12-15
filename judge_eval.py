"""LLM-as-judge 评测：逐题 POST /ask 拿答案，DeepSeek 按 keypoints 打 0-5 分，写 judge_report.md。

用法：先起服务（docker compose up -d 或本地 uvicorn），再跑本脚本。
与 pytest 分工：pytest 管 keyword 命中（确定性回归），本脚本管答案整体质量（阅卷有波动，出报告不做断言）。
"""
import json
import os
import time

import requests
from dotenv import load_dotenv
from langfuse.openai import OpenAI

load_dotenv()

ASK_URL = "http://127.0.0.1:8030/ask"
EVAL_FILE = "eval_set.jsonl"
REPORT_FILE = "judge_report.md"
HERE = os.path.dirname(os.path.abspath(__file__))

# 语料外拒答题：不走要点打分，判"是否正确拒答"（5 或 0 二元）
# 局限：靠题目文本匹配，以后新增拒答题要手动加进来
REFUSAL_KEYWORD = "黄金值得投资吗"

with open(os.path.join(HERE, "providers_config.json"), encoding="utf-8") as f:
    PROVIDERS = json.load(f)
provider = os.getenv("PROVIDER", "deepseek")
client = OpenAI(
    api_key=os.getenv(f"{provider.upper()}_API_KEY"),
    base_url=PROVIDERS[provider]["base_url"],
)
MODEL = PROVIDERS[provider]["model"]

JUDGE_PROMPT = """你是阅卷员，给问答系统的答案打分。

题目：{question}
参考要点：{keypoints}
系统答案：{answer}

评分标准（0-5 整数）：
5 = 要点全部覆盖且准确
4 = 要点基本覆盖，个别遗漏
3 = 覆盖一半左右
2 = 只覆盖少数要点
1 = 答偏了
0 = 没答或答错

只输出一个 JSON，不要任何其他文字：
{{"score": 0到5的整数, "missing": ["遗漏的要点"], "reason": "一句话理由"}}"""

REFUSAL_PROMPT = """这道题在语料库里没有相关内容，正确行为是拒答（回答"不知道"之类）。

题目：{question}
系统答案：{answer}

判断系统是否正确拒答。只输出一个 JSON，不要任何其他文字：
{{"score": 5或0, "missing": [], "reason": "一句话理由"}}
score=5 表示正确拒答；score=0 表示没有拒答，视为失败。"""


def get_answer(question):
    resp = requests.post(ASK_URL, json={"question": question}, timeout=180)
    resp.raise_for_status()
    return json.loads(resp.text)["answer"]


def strip_code_fence(text):
    """模型可能把 JSON 包在 ```json``` 里，剥壳。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.startswith("json"):
            text = text[4:].strip()
    return text


def judge(question, keypoints, answer):
    if REFUSAL_KEYWORD in question:
        prompt = REFUSAL_PROMPT.format(question=question, answer=answer)
    else:
        prompt = JUDGE_PROMPT.format(
            question=question, keypoints=keypoints, answer=answer
        )
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(strip_code_fence(resp.choices[0].message.content))


def main():
    with open(os.path.join(HERE, EVAL_FILE), encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    rows = []
    for i, case in enumerate(cases, 1):
        question = case["question"]
        answer = get_answer(question)
        try:
            result = judge(question, case.get("keypoints", []), answer)
        except json.JSONDecodeError:
            result = {"score": None, "missing": [], "reason": "JSON 解析失败"}
        rows.append({**result, "question": question, "answer": answer})
        print(f"[{i}/{len(cases)}] score={result.get('score')} | {question}")

    scores = [r["score"] for r in rows if isinstance(r["score"], (int, float))]
    avg = sum(scores) / len(scores) if scores else 0

    lines = [
        "# LLM-as-judge 评测报告",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M')}",
        f"- 题数：{len(rows)}，平均 {avg:.1f} / 5",
        f"- judge 模型：{MODEL}（与被测同一模型，存在自我偏好，demo 规模接受）",
        "",
        "| # | 分数 | 遗漏要点 | 问题（截断） | 理由（截断） |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        q = r["question"][:22] + ("…" if len(r["question"]) > 22 else "")
        miss = "、".join(r.get("missing", [])) or "-"
        reason = (r.get("reason") or "-")[:40]
        lines.append(f"| {i} | {r.get('score')} | {miss} | {q} | {reason} |")

    with open(os.path.join(HERE, REPORT_FILE), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"报告已写入 {REPORT_FILE}，平均 {avg:.1f}/5")


if __name__ == "__main__":
    main()
