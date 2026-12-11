# train-rag

一个校外培训政策法规问答服务。语料是 8 份教育监管法规——民办教育促进法及其实施条例、从业人员 / 材料 / 行政处罚三个管理办法、全国平台管理办法、未成年人保护法、学前教育法——切成 184 块存进 PostgreSQL，pgvector 和 tsvector 两列并存。

检索两路并行：向量召回（bge-small 嵌入）加关键词召回（jieba 分词 + ts_rank），RRF 融合，bge-reranker 精排取 5 块拼进 prompt，交给 DeepSeek 生成。带多轮对话（LLM 改写补全指代、顺手修错别字）、SSE 流式，LLM 调用全程上报 Langfuse。只答库内的问题，答不了一律"不知道"。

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
DeepSeek 生成（temperature=0，材料拼 user 消息，拒答纪律写在 system）
    └─ 每次调用自动上报 Langfuse trace（延迟 / token / prompt / 输出）
```

## 为什么这么做

- 起因是我拿 eval 跑出来的：两边各有够不着的题。问"培训材料怎么审核"，关键词路全瞎——"审核"满库都是；反过来问"哪个部门什么时间发布的"，向量路捞回一堆语义近邻，关键词路一击命中。索性两路都跑，RRF 合并，各吃各的题。
- 改写和检索拆成两个函数，是被 FastAPI 的规矩逼的：声明决定去向，async def 上事件循环，def 进线程池。改写是等 LLM 返回（IO 等待），检索精排是 torch 搬砖（CPU 密集）——混在一个函数里，要么 torch 冻住整个事件循环，要么根本没法 await。拆两个挂上依赖链，框架把改写结果递给检索，一行手动调度都不用写；改写挂了两处消费者，请求级缓存保它只算一次。
- tsv 跟 INSERT 一起写，是我扩语料时踩的坑：关键词路查的是存好的 tsvector 列，不是生成列，入库不写它，新块对关键词路就是隐形的。踩的时候没报错、也没警告，纯粹是抽查关键词路才发现的。补上之后 184 块全覆盖。
- 拒答写死在 system prompt：跟教育监管无关的、查不到资料的，一律"不知道"。eval 里有条语料外题（"黄金值得投资吗"）专盯它——184 块干扰、5 块材料的诱惑下没失守。政策问答里 LLM 拿自己的知识硬答是最危险的错误形态，宁可空手回。
- history 的 role 用 Literal 白名单，只认 user / assistant：伪造 system 的历史进门就 422，提示词注入最便宜的口子先堵上。

## eval

11 条题：4 真题、1 条语料外（盯拒答）、1 条文号、3 条深题（跨块综合 / 跨文件对照 / 数字细节）、2 条新语料的（近邻干扰 / 语义鸿沟）。pytest 参数化打全服务——逐条 POST /ask 判 keypoints 命中，红了 `--lf` 单跑。

当前 10 绿 1 红，红的见下。

## Known Issue

一道对比型问题（"从业人员管理办法和全国平台管理办法分别适用于谁"）：单侧材料全中、对侧全缺，生成端对缺的那半诚实拒答。我顺着这个问题查了三轮：

1. 管线装四段探针逐环打分：目标块（三分类人员清单所在）召回和融合都活着，死在精排——cross-encoder 给它 0.0354，给对面的纯清单块 0.76；
2. 终选 k 从 3 加到 5，没用，甚至更差——候选池扩了，进来的全是同侧贴脸块，目标块名次从第 4 掉到第 6 开外；
3. 病根：粗排精排都是"单问题 vs 单块"独立打分，没有"多样性"这个概念，对比型问题天然被单侧块群挤掉对侧关键块。

正解是 MMR 多样性排序或查询分解，184 块的库配不上那工程量，先留红入档，修法排在 Roadmap。

## 实测（184 块库，首问两发取稳态）

- 首字 8.6~9.2s，总耗时 13~17s，快慢主要看答案多长
- 第二问带着多轮历史和改写，反而比首问快 3.4s——多轮的请求级开销实测约等于零
- 生成端单次约 7s、1.4k tokens。这些数现在 Langfuse trace 里逐条躺着，不用掐表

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

两个本地模型和 PG 数据目录的默认路径写的是本机的兄弟目录结构（`../w2-rag/models`、`../w4-pgvector`），克隆下来跑请改 `train_rag_query.py` 顶部的 `BGE_MODEL_PATH / RERANKER_PATH / PGDATA` 三个常量。模型在 HuggingFace：`BAAI/bge-small-zh-v1.5`、`BAAI/bge-reranker-v2-m3`。

## Roadmap

- [x] 多轮改写（指代补全、错别字顺手修、元问题原样放行）
- [x] SSE 流式输出
- [x] Langfuse 可观测（每次 LLM 调用的延迟 / token / prompt 落盘）
- [ ] 检索多样性（文档级配额或 MMR），修 Known Issue
- [ ] Docker 容器化
- [ ] 语料继续扩充

## 数据说明

8 份法规都从教育部官网、中国政府网、中国人大网的公开页面抓的，逐份 URL 记在 SOURCES.md。数据只作学习演示，不构成任何办事依据；办事请以官方口径为准。
