import pgserver
import psycopg
from pathlib import Path
import re
from langchain_huggingface import HuggingFaceEmbeddings

HERE = Path(__file__).resolve().parent
TXT1 = HERE/"docs"/"2021_校外培训机构从业人员管理办法.txt"
TXT2 = HERE/"docs"/"2025_全国校外教育培训监管与服务综合平台应用管理办法.txt"
BGE_MODEL_PATH = HERE.parent / "w2-rag" / "models" / "bge-small-zh-v1.5"
EMBEDDING = HuggingFaceEmbeddings(model_name=str(BGE_MODEL_PATH))
PGDATA = HERE.parent / "w4-pgvector" / "pgdata"
PG = pgserver.get_server(str(PGDATA))
URI = PG.get_uri()

def chunk_text_by_item(content, size = 450):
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

def get_txt_content(path, max_size = 500):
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

def handle_db(txt):
    chunk = get_txt_content(txt)
    source = txt.name
    name = txt.stem
    embeddings = EMBEDDING.embed_documents(chunk)
    with psycopg.connect(URI) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS train(
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    source TEXT NOT NULL,
                    chunk_key TEXT NOT NULL UNIQUE,
                    content TEXT NOT NULL,
                    embedding VECTOR(512) NOT NULL
                )
            """)
            for i, (c,emb) in enumerate(zip(chunk, embeddings), 1):
                chunk_key = f"{name}::{i:04d}"
                cur.execute("""
                    INSERT INTO train (source, chunk_key,content,embedding)
                    VALUES (%s,%s,%s,%s)
                    ON CONFLICT (chunk_key) DO UPDATE SET
                        source = EXCLUDED.source,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding
                """,(source, chunk_key, c, str(emb)))
            search = cur.execute("""
                SELECT source,chunk_key,content FROM train
                WHERE chunk_key LIKE %s
                ORDER BY chunk_key
            """, (f"%{name}%",))
            return search.fetchall()


if __name__ == "__main__":
    list2021 = handle_db(TXT1)
    print(len(list2021))
    list2025 = handle_db(TXT2)
    print(len(list2025))
    for _,ch,con in list2021+list2025:
        print(f"{ch}\n{con}")