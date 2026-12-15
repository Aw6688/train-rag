# train-rag

校外培训政策法规问答服务。语料 8 份教育监管法规：民办教育促进法及其实施条例、从业人员 / 材料 / 行政处罚三个管理办法、全国平台管理办法、未成年人保护法、学前教育法——切完 184 块存进 PostgreSQL，pgvector 和 tsvector 两列并存。

检索两路并行：向量召回（bge-small 嵌入）加关键词召回（jieba 分词 + ts_rank），RRF 融合，bge-reranker 精排取 5 块拼进 prompt，交给 DeepSeek 生成。多轮对话靠 LLM 改写补全指代，错别字顺手就修了；输出走 SSE 流式；LLM 的每次调用都上报 Langfuse。只答库内的问题，答不了一律"不知道"。

## 架构

```
浏览器 chat.html（SSE 流式渲染）
    │  HTTP POST /ask、/chat/stream {"question": "...", "history": [...]}
    ▼
train_rag_query.py（FastAPI）
    │  get_question（async def → 事件循环：多轮改写，纯等 LLM 返回）
    │  handle_search（def → 线程池：嵌入 + 检索 + 精排，torch 不上事件循环）
    │  两个函数靠 Depends 依赖链接起来；改写算一次、两处复用（请求级缓存）
    ▼
向量路 pgvector <=> top10 ┐
                          ├ RRF 融合 top10
关键词路 ts_rank top10    ┘
    ▼
bge-reranker-v2-m3 精排 top5 → 拼 5 块材料
    ▼
DeepSeek 生成（temperature=0，材料拼 user 消息，拒答规则写在 system）
    └─ 每次调用自动上报 Langfuse trace（延迟 / token / prompt / 输出）
```

## 为什么这么做

- 起因是 eval 跑出来的结果：两种检索各有答不上的题。问"培训材料怎么审核"，关键词检索查不出有用的——"审核"这个词满库都是，区分不开；反过来问"哪个部门什么时间发布的"，向量检索召回的都是语义相近的块，关键词检索反而直接命中了目标。所以两路都跑，用 RRF 合并结果。
- 改写和检索拆成两个函数，是 FastAPI 的调度规则决定的：async def 的函数跑在事件循环上，普通 def 的函数跑在线程池。改写只是等 LLM 返回（IO 等待），检索和精排要跑 torch（CPU 密集）——两类任务混在一个 async 函数里，torch 会把整个事件循环卡住。拆开后用依赖链连接，框架自动把改写结果传给检索，不需要手动调度；改写结果有两处要用，加了请求级缓存，只计算一次。
- tsv 跟 INSERT 一起写，是我扩语料时踩的坑：关键词路查的是入库时写好的 tsvector 列，查询时不会动态生成，INSERT 不写它，新块在关键词检索里就查不到。踩的时候没报错、也没警告，是抽查关键词路才发现的。补上之后 184 块全覆盖。
- 拒答规则写在 system prompt 里：跟教育监管无关的、资料里查不到的，一律回答"不知道"。eval 里有一条语料外的问题（"黄金值得投资吗"）专门测这条规则，在 184 块干扰、5 块材料的条件下没有破例。政策问答里最危险的错误，是 LLM 用自己训练时学的知识直接回答，宁可答不上来。
- history 的 role 用 Literal 类型限定，只认 user / assistant：传入伪造的 system 角色，请求直接返回 422。伪造 system 是提示词注入里最简单的手段，先在这里挡住。

## eval

11 条题，每条测一个具体毛病：4 条真题、1 条语料外测拒答、1 条文号、3 条深题（跨块综合 / 跨文件对照 / 数字细节）、2 条新语料的（近邻干扰 / 语义鸿沟）。pytest 参数化，逐条 POST /ask 判 keypoints 命中，红了 `--lf` 单跑。

当前 10 绿 1 红，红的见下。

## Known Issue

一道对比型问题（"从业人员管理办法和全国平台管理办法分别适用于谁"）：单侧材料全命中、对侧全丢失，生成端按预期对丢失部分拒答。顺着这个问题查了三轮：

1. 管线装四段探针逐环打分：目标块（三分类人员清单所在）在召回和融合阶段都正常，问题出在精排——cross-encoder 给它 0.0354，给对面的纯清单块 0.76；
2. 终选 k 从 3 加到 5，没有改善，甚至更差——候选池扩了，进来的全是同一侧的相似块，目标块名次从第 4 掉到第 6 开外；
3. 根本原因：粗排和精排都是按"单个问题 vs 单个块"独立打分，没有"多样性"的概念，对比型问题会被单侧的块挤掉对侧的关键块。

解决办法是 MMR 多样性排序或查询分解，但 184 块的库不值得上这个工程量，先记档。

## 评测

1. keyword 断言：`test_train_rag.py`，pytest 参数化逐条 POST /ask，判参考要点是否出现在答案里。11 条 10 绿 1 红，红的是预标记的深题 2。
2. LLM-as-judge：`judge_eval.py`，逐题把答案连同参考要点发给 DeepSeek 打 0-5 分，报告写入 `judge_report.md`。最近一轮平均 4.8/5：10 条满分、1 条 3 分。
3. 两套评测在同一条题上失败：深题 2 是跨两份文档的题，keyword 缺的 3 个要点和 judge 扣分点是同一批，定位是检索只召回了一侧文档的块，生成侧没有错（模型如实回答"未提供"，没有编造）。所以它记在检索调优的待办里，不算缺陷。

judge 和被测用的是同一个 DeepSeek，打分存在自我偏好；LLM 打分本身有波动，所以只出报告不做断言。


## 实测（184 块库，首问测两次取稳态）

- 首字 8.6~9.2s，总耗时 13~17s，快慢主要看答案多长
- 第二问带着多轮历史和改写，反而比首问快 3.4s——多轮的请求级开销实测可以忽略
- 生成端单次约 7s、1.4k tokens。这些数据 Langfuse 的 trace 里都有，不用自己另行计时

## 快速开始

```bash
git clone https://github.com/Aw6688/train-rag.git
cd train-rag

python -m venv .venv
.venv\Scripts\activate          # Windows；Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

copy .env.example .env           # Linux/Mac: cp，填 DEEPSEEK_API_KEY（必需）、LANGFUSE_*（可选）

python train_rag_build.py        # docs/*.txt → 切块、嵌入、入 PG（含 tsv）
uvicorn train_rag_query:app --host 127.0.0.1 --port 8030
# 浏览器打开 http://127.0.0.1:8030

# eval 回归（另开一个终端，服务保持运行）
python -m pytest test_train_rag.py -v -s
```

两个本地模型和 PG 数据目录的默认路径写的是我本机的兄弟目录结构（`../w2-rag/models`、`../w4-pgvector`），克隆下来跑请改 `train_rag_query.py` 顶部的 `BGE_MODEL_PATH / RERANKER_PATH / PGDATA` 三个常量。模型在 HuggingFace：`BAAI/bge-small-zh-v1.5`、`BAAI/bge-reranker-v2-m3`。

## Docker 部署

本地裸跑之外，另一条路是 compose 起双容器（pgvector + web）。有 Docker Desktop 就行，Windows 要开 WSL2 后端。模型不进镜像——bind mount 挂的是本机目录，`bge-small-zh-v1.5` 和 `bge-reranker-v2-m3` 得先下好；`.env` 也不进镜像，`.dockerignore` 里排除了它，密钥留在宿主机上。

```bash
# 先改 docker-compose.yml 里两个 volumes 的模型路径，换成你机器上的实际位置
docker compose up -d --build        # 第一次要装依赖，我这边花了十来分钟

# 写数据，8 份法规共 184 块
docker compose run --rm web python train_rag_build.py

# 验证
curl -X POST http://127.0.0.1:8030/ask -H "Content-Type: application/json" \
     -d '{"question":"从业人员有哪些禁止行为"}'
```

容器里 DATABASE_URL 有值就走它（指向 db 服务），没有就回落 pgserver 嵌入式——同一份代码，容器和裸跑两条路都通。

坑我全踩了一遍。requirements 里固定了 `torch==2.14.1`，pip 从清华源拉来带 CUDA 的版本，2.5GB，把 Dockerfile 里装好的 CPU 版覆盖掉，镜像多占了 2.5GB，Docker 的虚拟盘随之膨胀，C 盘只剩 2 个 G——所以 torch 版本只由 Dockerfile 第一段管理，requirements 里别出现它。另一个是 psycopg 得写 `psycopg[binary]`，slim 镜像里没有 libpq，裸包在容器里直接 ImportError，起不来。

停止服务用 `docker compose down`，数据存在 volume 里不会丢；`down -v` 会连数据卷一起删掉，之后要重新跑 `train_rag_build.py` 写入数据。

## Roadmap

- [x] 多轮改写（指代补全、错别字顺手修、元问题不改写）
- [x] SSE 流式输出
- [x] Langfuse 可观测（每次 LLM 调用的延迟 / token / prompt 落盘）
- [ ] 检索多样性（文档级配额或 MMR），修 Known Issue
- [x] Docker 容器化（compose 双容器：pgvector + web，模型 bind mount，密钥走 .env 不进镜像）
- [ ] 语料继续扩充

## 数据说明

8 份法规都从教育部官网、中国政府网、中国人大网的公开页面抓的，逐份 URL 记在 SOURCES.md。数据只作学习演示，不构成任何办事依据；办事请以官方口径为准。
