import psycopg
import pgserver
from langchain_huggingface import HuggingFaceEmbeddings
from pathlib import Path
import jieba
from sentence_transformers import CrossEncoder
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Depends
from pydantic import BaseModel, Field
from typing import Literal
import uvicorn
from langfuse.openai import AsyncOpenAI
from fastapi.responses import StreamingResponse, HTMLResponse
import json
from dotenv import load_dotenv
import os

load_dotenv()

with open("providers_config.json", "r", encoding="UTF-8") as f:
    PROVIDERS = json.load(f)
HERE = Path(__file__).resolve().parent
BGE_MODEL_PATH = os.getenv("BGE_MODEL_PATH", str(HERE.parent / "w2-rag" / "models" / "bge-small-zh-v1.5"))
PGDATA = HERE.parent / "w4-pgvector" / "pgdata"
RERANKER_PATH = os.getenv("RERANKER_PATH", str(HERE.parent / "w4-pgvector" / "models" / "bge-reranker-v2-m3"))
K = 60
STOP_WORDS = [
    "的","什么","了","和","哪些","怎么","指"
]
HISTORY_QUESTION_PROMPT = "你是一个专业严谨的问题改写助手,你要做的是根据历史对话重写用户当前的问题使其语义完整准确,当问题语义已完整时你只轻改或不改,不要把历史对话的关键词、主题词、限定词加进问题;只补全问题中缺失的指代信息。你只输出问题,不要任何前缀、引号或解释,不做回答,必须输出一个30字以内的疑问句,若当前问题无法改写为独立的知识检索问题,就原样输出当前问题本身"
SYSTEM_PROMPT = "你是一个专业严谨的文档助手，你的所有回答都要依据查询到的资料，对于跟教育培训无关的或查询不到准确资料的问题一律回答不知道；严禁胡编乱造"

class MessageItem(BaseModel):
    role: Literal["user", "assistant"] = Field(...)    
    content: str = Field(..., max_length=2000)

class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=50, description="用户输入的问题")
    history: list[MessageItem] = Field(default=[], max_length=40)

class AskResponse(BaseModel):
    answer: str = Field(...)

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("服务启动中...")
    provider = os.getenv("PROVIDER", "deepseek")
    api_key = os.getenv(f"{provider.upper()}_API_KEY")
    if not api_key:
        raise ValueError("请先配置一个API的key")
    app.state.llm_client = AsyncOpenAI(api_key=api_key, base_url=PROVIDERS[provider]["base_url"])
    app.state.llm_model = PROVIDERS[provider]["model"]
    app.state.embedding = HuggingFaceEmbeddings(model_name=str(BGE_MODEL_PATH))
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        app.state.url = database_url
    else:
        app.state.url = pgserver.get_server(str(PGDATA)).get_uri()
    app.state.reranker_model = CrossEncoder(str(RERANKER_PATH))
    print("服务已启动！")
    yield
    print("服务已停止！")

app = FastAPI(lifespan=lifespan, title="train_rag", version="1.0")

async def get_question(params: AskRequest, request: Request):
    llm_client, model = request.app.state.llm_client, request.app.state.llm_model
    if params.history:
        result = await llm_client.chat.completions.create(messages=[{"role":"system", "content":HISTORY_QUESTION_PROMPT}, *[con.model_dump() for con in params.history], {"role":"user", "content":params.question}], model=model, temperature=0)
        question = result.choices[0].message.content
        question = question.strip()
        if not question or len(question) > 35 or (question[-1] != "?" and question[-1] != "？"):
            print(f"[rewrite降级] 改写失败，回退原始问题: {question[:30]}")
            question = params.question
    else:
        question = params.question
    return question

def search_by_embedding(request, question, limit=10):
    question_embedding = request.app.state.embedding.embed_query(question)
    with psycopg.connect(request.app.state.url) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT chunk_key, content, embedding <=> %s AS distance
                FROM train
                ORDER BY distance
                LIMIT %s
            """, (str(question_embedding), limit))
            return cur.fetchall()

def search_by_vector(request, question, limit=10):
    q_cuts = jieba.lcut(question)
    cuts = "|".join([w for w in q_cuts if len(w) > 1 and w not in STOP_WORDS])
    with psycopg.connect(request.app.state.url) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT chunk_key, content, ts_rank(tsv, to_tsquery('simple',%s)) AS score
                FROM train
                WHERE tsv @@ to_tsquery('simple',%s)
                ORDER BY score DESC
                LIMIT %s
            """, (cuts, cuts, limit))
            return cur.fetchall()

def handle_rrf(arr, result):
    for i, (chunk_key, _, _) in enumerate(arr, 1):
        rrf_score = result.get(chunk_key, 0)
        result[chunk_key] = rrf_score + 1/(K + i)
    return result

def rrf_data(list1, list2, limit =10):
    rrf_res = handle_rrf(list1, {})
    scores = handle_rrf(list2, rrf_res)
    rows = {}
    for chunk_key, content, _ in list1+list2:
        score = scores.get(chunk_key, 0)
        rows[chunk_key] = (score, chunk_key, content)
    rows = sorted(rows.items(), key=lambda v:v[1][0], reverse=True)
    return [(row[0], row[1], row[2]) for _,row in rows[:limit]]

def reranker(question, rows, reranker_model, limit = 5):
    ranker_arr = [[question, content] for _,_,content in rows]
    scores = reranker_model.predict(ranker_arr)
    temp = [(s, row[1], row[2]) for s, row in zip(scores, rows)]
    ranks = sorted(temp, key=lambda item: item[0], reverse=True)
    return ranks[:limit]

def handle_search(request: Request, question = Depends(get_question)):
    emb_list = search_by_embedding(request, question)
    vec_list = search_by_vector(request, question)
    rows = rrf_data(emb_list, vec_list)
    reranker_list = reranker(question, rows, request.app.state.reranker_model)
    return reranker_list

async def stream_answer(resp):
    async for chunk in resp:
        content = chunk.choices[0].delta.content
        if content:
            yield content

@app.post("/chat/stream")
async def chat_stream(params: AskRequest, request: Request, rewrite_question = Depends(get_question), reranker_list = Depends(handle_search)):
    print(rewrite_question)
    messages = ""
    for i, (_, chunk_key, content) in enumerate(reranker_list, 1):
        messages = messages + f"资料{i}:{content} 来源:{chunk_key}\n"
    print(messages)
    messages = messages + f"问题:{rewrite_question}"
    resp = await request.app.state.llm_client.chat.completions.create(messages=[
        {"role":"system", "content":SYSTEM_PROMPT}, *[c.model_dump() for c in params.history], {"role":"user", "content":messages}
    ], model=request.app.state.llm_model, temperature=0, stream=True)
    return StreamingResponse(stream_answer(resp), media_type="text/plain")

@app.post("/ask", response_model=AskResponse)
async def ask(params: AskRequest, request: Request, rewrite_question = Depends(get_question), reranker_list = Depends(handle_search)):
    messages = ""
    for i, (_, chunk_key, content) in enumerate(reranker_list, 1):
        messages = messages + f"资料{i}:{content} 来源:{chunk_key}\n"
    messages = messages + f"问题:{rewrite_question}"
    print(messages)
    result = await request.app.state.llm_client.chat.completions.create(messages=[{"role":"system", "content":SYSTEM_PROMPT}, *[con.model_dump() for con in params.history], {"role":"user", "content":messages}], 
            model=request.app.state.llm_model, temperature=0)
    return AskResponse(answer=result.choices[0].message.content)

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def chat_page():
    return (HERE / "chat.html").read_text(encoding="utf-8")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8030)
