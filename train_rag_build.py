import pgserver
import psycopg
import re
import jieba
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
import os

HERE = Path(__file__).resolve().parent
DOCS = HERE / "docs"
BGE_MODEL_PATH = os.getenv("BGE_MODEL_PATH", str(HERE.parent / "w2-rag" / "models" / "bge-small-zh-v1.5"))
EMBEDDING = HuggingFaceEmbeddings(model_name=str(BGE_MODEL_PATH))
PGDATA = HERE.parent / "w4-pgvector" / "pgdata"
DATABASE_URL = os.getenv("DATABASE_URL")
if DATABASE_URL:
    URL = DATABASE_URL
else:
    URL = pgserver.get_server(str(PGDATA)).get_uri()

def chunk_text_by_item(content, size=450):
    items = re.split(r'(第[一二三四五六七八九十百]+条\s+)', content)
    chapter = items[0]
    item = ""
    texts = []
    for i in items[1:]:
        if re.search(r'第[一二三四五六七八九十百]+条\s+', i):
            item = i
        else:
            texts.append(item+i)
    chunk = []
    text = ""
    for c in texts:
        if len(c)+len(text) > size:
            if text:
                chunk.append(chapter+text)
            text = c
        else:
            text = text+c
    if text:
        chunk.append(chapter+text)
    return chunk

def get_txt_content(path, max_size=500):
    with open(path, "r", encoding="utf-8") as t:
        txt = t.read()
        parts = re.split(r'(第[一二三四五六七八九十百]+章[^\n]*)', txt)
        chapter = ""
        content = []
        for p in parts:
            if re.search(r'第[一二三四五六七八九十百]+章\s', p):
                chapter = p
            else:
                content.append(chapter+p)
        chunk = []
        for c in content:
            if len(c) > max_size:
                chunk = chunk + chunk_text_by_item(c)
            else:
                chunk.append(c)
    return chunk

def handle_db(txt_path):
    chunk = get_txt_content(txt_path)
    source = txt_path.name
    name = txt_path.stem
    embeddings = EMBEDDING.embed_documents(chunk)
    with psycopg.connect(URL) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS train(
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    source TEXT NOT NULL,
                    chunk_key TEXT NOT NULL UNIQUE,
                    content TEXT NOT NULL,
                    embedding VECTOR(512) NOT NULL,
                    tsv TSVECTOR
                )
            """)
            for i, (c, emb) in enumerate(zip(chunk, embeddings), 1):
                chunk_key = f"{name}::{i:04d}"
                tsv_text = " ".join(jieba.lcut(c))
                cur.execute("""
                    INSERT INTO train (source, chunk_key, content, embedding, tsv)
                    VALUES (%s,%s,%s,%s,to_tsvector('simple',%s))
                    ON CONFLICT (chunk_key) DO UPDATE SET
                        source = EXCLUDED.source,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding,
                        tsv = EXCLUDED.tsv
                """,(source, chunk_key, c, str(emb), tsv_text))
    return len(chunk)

if __name__ == "__main__":
    total = 0
    for p in sorted(DOCS.glob("*.txt")):
        n = handle_db(p)
        warn = "" if n > 0 else "  ←←← 0 块！正则未命中，人工检查该文件"
        print(f"{p.name}: {n} 块{warn}")
        total += n
    print(f"合计处理 {total} 块")
    with psycopg.connect(URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*), count(tsv) FROM train")
            rows, tsv_ok = cur.fetchone()
            print(f"库内总行数: {rows} / tsv 非空: {tsv_ok}")
