# red-classics-rag（马列毛经典溯源分析）

基于 **PostgreSQL (`pgvector`) + FastAPI + 全厂商兼容 BYOK** 构建的马列毛经典溯源分析引擎，支持通过马克思主义先贤原著溯源并剖析现实社会问题。

支持空库冷启动、按需从锁定 Commit 的开源全集拉取经典文献或上传本地文本、多轮上下文追问与压缩、以及原著引文核验。支持 **Windows / Linux / macOS** 跨平台运行。

---

## 核心特性

1. **关系 + 向量混合检索 (`PostgreSQL` + `pgvector`)**
   - `works` + `chunks` 双表设计，支持按作者、写作年份区间、版本等级（官方定本 / 历史档案 / 本地上传）精确过滤与跨年代对照。
   - 向量列采用 `halfvec(1024)` + HNSW 余弦索引，全文列采用 Python 侧 `jieba` + 经典理论词典 (`data/user_dict.txt`) 分词配合 PG 原生 `tsvector('simple')` + GIN 索引，经 **RRF（倒数排名融合）** 排序。
2. **Query Rewrite 跨越古今词汇鸿沟**
   - 自动结合近期对话上下文做指代消解，并将现代社会议题（如“算法困住外卖骑手”“35 岁职场危机”）转译为经典理论术语（如“计件工资”“绝对剩余价值”“相对过剩人口”），同步驱动语义检索与关键词检索。
3. **纯净对话 + 侧栏原著溯源与防幻觉核验**
   - 中央对话区保持纯对话，右侧面板独立展示本轮理论转译词、引文精确核验状态及可展开预览的原著切片。
   - Python 后置正则与相似度核验所有引号内引文是否真实存在于召回切片中：同步问答与评测接口（`POST /query`）发现未核验引文自动触发纠错重试，Web 流式对话在右侧核验面板实时高亮未精确匹配的引号并标注核验状态。
4. **全厂商兼容 BYOK（对话与向量化解耦）**
   - 内置 **智谱 GLM、DeepSeek、Kimi、Google Gemini、OpenAI GPT、Anthropic Claude、阿里百炼、硅基流动、OpenRouter、本地 Ollama** 及任意 OpenAI 兼容中转站。
   - 弹窗提供 6 大主流厂商快捷预填方案；单 Key 方案自动折叠向量配置，纯对话厂商自动引导搭配 1024 维向量服务。
   - 知识库通过 `works.embedding_model` 记录向量空间指纹，防止混用不同向量模型导致检索失效。
5. **空库按需入库 + 单篇/批量出库**
   - 仓库不包含大体积原文文件，前端内置 **文献书架**：一键导入核心 10 篇、按篇勾选《毛选 1–5 卷》（229 篇）、按卷勾选《马恩列斯毛全集》（134 卷）、以及本地 `.md`/`.txt` 拖拽上传，支持后台进度条、随时取消及随时移出库/清空重选。
6. **多轮上下文管理与访客隔离**
   - 实时环形进度条展示上下文占用与云端前缀缓存命中，支持一键「压缩上下文」（`/compact`）；浏览器自动生成 `X-Client-Id` 隔离不同访客的会话历史。

---

## 一键启动（推荐 · Docker，无需配置 `.env`）

前提：本机已安装并启动 [Docker Desktop](https://www.docker.com/products/docker-desktop/)（Windows / macOS）或 Docker Engine + Compose（Linux）。

- **Windows**：双击项目根目录的 `start.bat`（停止双击 `stop.bat`）
- **Linux / macOS**：
  ```bash
  ./start.sh
  # 停止服务（保留已入库数据）：
  ./stop.sh
  ```
- **或直接运行 Docker Compose**：
  ```bash
  docker compose --profile full up -d --build
  ```

启动完成后浏览器访问 **`http://localhost:8000`**，按页面两步引导：
1. 在顶部弹窗选择你的模型厂商并粘贴 API Key；
2. 打开「文献书架」一键导入核心 10 篇或按需勾选其他著作，即可开始提问。

---

## 主流模型推荐配置对照表

本系统向量库固定为 **1024 维**。支持自带 1024 维向量的厂商**只需 1 个 Key** 即可跑通全部功能；官方未提供向量接口的厂商（DeepSeek / Kimi / Claude）在弹窗中会自动展开第 2 栏，搭配一个支持 1024 维向量的服务商即可。

| 厂商 | 区域 | 协议 | 单 Key 跑通 | 默认推荐向量模型 (1024维) | 无向量时的推荐搭配 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **智谱 GLM** (`open.bigmodel.cn`) | 国内 | OpenAI 兼容 | ✅ 单 Key | `embedding-3`（推荐） | — |
| **Google Gemini** | 海外 | 原生 SDK | ✅ 单 Key | `gemini-embedding-001`（推荐） | — |
| **OpenAI (GPT / o 系列)** | 海外 | OpenAI 兼容 | ✅ 单 Key | `text-embedding-3-small`（推荐） | — |
| **DeepSeek** | 国内 | OpenAI 兼容 | 需搭向量 | — | 硅基流动 `BAAI/bge-m3` / 智谱 `embedding-3` / 阿里百炼 / 本地 Ollama |
| **Kimi (Moonshot)** | 国内 | OpenAI 兼容 | 需搭向量 | — | 硅基流动 `BAAI/bge-m3` / 智谱 `embedding-3` / 阿里百炼 / 本地 Ollama |
| **Anthropic Claude** | 海外 | 原生 SDK | 需搭向量 | — | OpenAI `text-embedding-3-small` / Gemini / 本地 Ollama |
| **硅基流动 / 阿里百炼** | 国内 | OpenAI 兼容 | ✅ 单 Key | `BAAI/bge-m3` / `text-embedding-v3` | — |
| **本地 Ollama** | 本地 | OpenAI 兼容 | ✅ 免 Key | `bge-m3`（推荐） | — |

> 如需更换为不同向量模型，请先在「文献书架 → 已入库管理」清空原有文献再重新入库，以确保全库向量处于同一语义空间。

---

## 本地源码开发运行（Windows / WSL / Linux / macOS）

前提：Python 3.12+、[`uv`](https://docs.astral.sh/uv/)、Docker（仅用于运行 `pgvector/pgvector:pg16` 数据库）。

```bash
# 1. 仅启动 PostgreSQL (pgvector:pg16)
docker compose up -d postgres

# 2. 安装 Python 依赖
uv sync

# 3. 执行数据库表迁移
uv run alembic upgrade head

# 4. 启动 Web 服务（已内置 Windows SelectorEventLoop 与 UTF-8 控制台兼容；Windows 原生请勿直接调裸 uvicorn 命令）
uv run classic-rag serve --reload
```

访问 `http://localhost:8000`（API 文档：`http://localhost:8000/docs`）。

---

## 文献书架来源与目录稳定性

为防止上游开源仓库目录结构变更导致拉取失效，项目在 `data/catalog_sources.yaml` 中**严格锁定了已验证的 Commit SHA**，并随仓库附带离线目录快照 `data/catalog_snapshot.json`（打开书架零 API 消耗、不触发 GitHub 限流）：

- **核心推荐 10 篇**：源自 `data/corpus_manifest.yaml`（马克思、列宁、毛泽东核心代表作）
- **《毛泽东选集》1–5 卷（229 篇按篇拉取）**：`weiyinfu/MaoZeDongAnthology`（锁定 Commit）
- **《马恩列斯毛全集》（134 卷按卷拉取）**：`PrismScopes/marxist-classics-markdown`（锁定 Commit）
- **本地上传**：支持任意 UTF-8 / GB18030 编码的 `.md` / `.txt` 文本及 YAML Frontmatter 元数据

---

## 测试与厂商兼容性验证说明

当前自动化测试（`uv run pytest -v`）涵盖核心检索、多轮对话、书架异步入库、批量出库、向量指纹拦截及跨平台事件循环钩子。关于多厂商兼容性，实测覆盖范围透明说明如下：

- **真实线上 API 端到端实测通过**：Google Gemini 原生协议、OpenAI 兼容协议（模型拉取、流式问答、向量化与 RAG 溯源）。
- **官方 SDK 协议层回放测试通过**（基于真实 `openai.AsyncOpenAI` / `anthropic.AsyncAnthropic` SDK + HTTP/SSE 模拟响应，尚未逐一使用各商业平台付费账号实测）：Anthropic Claude 原生流式与 Extended Thinking、OpenAI 兼容参数自动降级（`response_format` / `stream_options` / `dimensions`）、智谱 GLM `/models` 404 降级内置列表、DeepSeek / Kimi 解耦向量搭配拦截。如在特定厂商或中转站遇到接口差异，欢迎提 Issue 反馈。

---

## 命令行工具与回归评测（可选）

若使用 CLI 或运行内置 25 题回归评测，可先 `cp .env.example .env` 并配置任意支持的厂商密钥（如 `GEMINI_API_KEY` 或 `CHAT_PROVIDER=zhipu` + `CHAT_API_KEY=...`）：

```bash
uv run classic-rag fetch
uv run classic-rag ingest
uv run classic-rag ask "怎么看现在的35岁职场危机？"
uv run python eval/run_eval.py
```

## 共享 PostgreSQL 服务器部署

生产服务器只需运行 1 个 `pgvector/pgvector:pg16` 容器并按业务建库（如 `classic_rag`），上线时仅启动应用并通过 `.env` 的 `DATABASE_URL`（Docker Compose 部署时配置 `DOCKER_DATABASE_URL`）指向该共享实例即可；多人共享部署建议同时在 `.env` 配置 `ADMIN_TOKEN` 以保护知识库写入与清空接口（启用后 Web 端执行入库或清库时会自动弹出管理员令牌输入框）。
