import psycopg
import pgserver
from langchain_huggingface import HuggingFaceEmbeddings
from pathlib import Path
import jieba
from sentence_transformers import CrossEncoder
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, Request
from pydantic import BaseModel, Field
import uvicorn

HERE = Path(__file__).resolve().parent
BGE_MODEL_PATH = HERE.parent / "w2-rag" / "models" / "bge-small-zh-v1.5"
PGDATA = HERE.parent / "w4-pgvector" / "pgdata"
RERANKER_PATH = HERE.parent / "w4-pgvector" / "models" / "bge-reranker-v2-m3"
K = 60
STOP_WORDS = [
    "的","什么","了","和","哪些","怎么","指"
]

class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=50, description="用户输入的问题")

class AnswerItem(BaseModel):
    chunk_key: str = Field(...)
    content: str = Field(...)
    score: float = Field(...)

class AskResponse(BaseModel):
    answer: list[AnswerItem] = Field(...)

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("服务启动中...")
    app.state.embedding = HuggingFaceEmbeddings(model_name=str(BGE_MODEL_PATH))
    app.state.uri = pgserver.get_server(str(PGDATA)).get_uri()
    app.state.reranker_model = CrossEncoder(str(RERANKER_PATH))
    print("服务已启动！")
    yield
    print("服务已停止！")

app = FastAPI(lifespan=lifespan, title="train_rag", version="1.0")

def search_by_embedding(params: AskRequest, request: Request, limit=7):
    question = params.question
    question_embedding = request.app.state.embedding.embed_query(question)
    with psycopg.connect(request.app.state.uri) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT chunk_key, content, embedding <=> %s AS distance
                FROM train
                ORDER BY distance
                LIMIT %s
            """, (str(question_embedding), limit))
            return cur.fetchall()

def search_by_vector(params: AskRequest, request: Request, limit=7):
    question = params.question
    q_cuts = jieba.lcut(question)
    cuts = "|".join([w for w in q_cuts if len(w) > 1 and w not in STOP_WORDS])
    with psycopg.connect(request.app.state.uri) as conn:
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

def rrf_data(list1, list2, limit =5):
    rrf_res = handle_rrf(list1, {})
    scores = handle_rrf(list2, rrf_res)
    rows = {}
    for chunk_key, content, _ in list1+list2:
        score = scores.get(chunk_key, 0)
        rows[chunk_key] = (score, chunk_key, content)
    rows = sorted(rows.items(), key=lambda v:v[1][0], reverse=True)
    return [(row[0], row[1], row[2]) for _,row in rows[:limit]]

def reranker(question, rows, reranker_model, limit = 3):
    ranker_arr = [[question, content] for _,_,content in rows]
    scores = reranker_model.predict(ranker_arr)
    temp = [(s, row[1], row[2]) for s, row in zip(scores, rows)]
    ranks = sorted(temp, key=lambda item: item[0], reverse=True)
    return ranks[:limit]

@app.post("/ask", response_model=AskResponse)
def ask(params: AskRequest, request: Request, emb_list = Depends(search_by_embedding), vec_list = Depends(search_by_vector)):
    question = params.question
    rrfs = rrf_data(emb_list, vec_list)
    ranks = reranker(question, rrfs, request.app.state.reranker_model)
    result = []
    for s, ch, con in ranks:
        result.append(
            {"chunk_key":ch, "content":con, "score":s}
        )
    return AskResponse(answer=result)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8030)
    #  ask("全国平台的三端指什么？")
    #  ask("培训机构从业人员的禁止行为有哪些？")
