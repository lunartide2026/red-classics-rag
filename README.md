# red-classics-rag（马列毛经典溯源分析）

基于 **PostgreSQL (`pgvector`) + FastAPI + 全厂商兼容 BYOK** 构建的马列毛经典溯源分析引擎，支持通过马克思主义先贤原著溯源并剖析现实社会问题。

支持空库冷启动、按需从锁定 Commit 的开源全集拉取经典文献或上传本地文本、精选推荐标签筛选、多轮上下文追问与压缩，以及原著引文核验。支持 **Windows / Linux / macOS** 跨平台运行。


---

## 一键启动（推荐 · Docker，无需配置 `.env`）

前提：本机已安装并运行 [Docker Desktop](https://www.docker.com/products/docker-desktop/)（Windows / macOS）或 Docker Engine + Compose（Linux）。

- **Windows**：下载解压后，双击根目录的 **`start.bat`**（停止双击 **`stop.bat`**）
- **Linux / macOS**：
  ```bash
  ./start.sh
  # 停止服务（保留已入库文献与对话）：
  ./stop.sh
  ```
- **或直接运行 Docker Compose**：
  ```bash
  docker compose --profile full up -d --build
  ```

启动完成后浏览器打开 **`http://localhost:8000`**，按页面两步引导即可使用：
1. 在顶部弹窗选你的大模型厂商并粘贴 API Key；
2. 打开「文献书架」一键导入核心 10 篇（或点 **`★ 仅看推荐`** 按需勾选经典著作）即可开始提问。

<details>
<summary><b>⭐ 最推荐 · 🤖 让 AI Agent 全自动帮你部署（DeepSeek Harness / Antigravity / Claude Code / Codex / Cursor 等，点这里复制一句话）</b></summary>

直接把下面这段话复制发给你的 AI Agent（无需懂任何命令行）：

```text
请帮我把开源项目 https://github.com/lunartide2026/red-classics-rag.git 部署并启动起来：
1. 检查我电脑上是否已安装并启动 Docker Desktop（或 Docker + Compose），如果没装请引导或帮我装好；
2. 把仓库拉到本地合适目录，用项目自带的 Docker Compose（docker compose --profile full up -d --build）启动服务；
3. 等待 http://localhost:8000/health 返回正常后告诉我结果，我直接在浏览器打开配置 API Key 即可。
```

</details>

<details>
<summary><b>📖 零基础保姆级安装教程（没用过 Git / 没装过 Docker Desktop 点这里展开）</b></summary>

完全不会写代码也能 5 分钟跑起来，只需做 3 步：

#### 第 1 步：下载本项目（不需要装 Git）
1. 在本页面右上角点绿色按钮 **`<> Code`** → 点 **`Download ZIP`** 下载压缩包；
2. 解压到一个**纯英文路径**的文件夹（例如 `D:\red-classics-rag`，尽量避免中文路径和桌面）。

#### 第 2 步：安装并启动 Docker Desktop（只需要装这一次）
1. 打开 [Docker Desktop 官网](https://www.docker.com/products/docker-desktop/)，下载对应你系统的安装包（Windows 选 *Download for Windows - AMD64*，苹果 M 芯片 Mac 选 *Apple Silicon*）；
2. 双击安装包，**保持默认勾选 `Use WSL 2 instead of Hyper-V (recommended)` 一路点 Next / OK** 即可（Windows 安装完成后按提示重启一次电脑，所需组件会自动装好，**不需要你手动安装 Linux**）；
3. 电脑重启后打开 **Docker Desktop**，看到界面左下角图标变成**绿色（Engine running）**即表示就绪。
   > *若打开 Docker Desktop 时弹窗提示缺少或需更新 WSL 组件，按弹窗提示点击确认，或在 Windows 开始菜单搜索 `PowerShell`（右键“以管理员身份运行”）执行 `wsl --update` 后重启电脑即可。*

#### 第 3 步：一键启动与关闭
- **启动**：进刚才解压的文件夹，双击 **`start.bat`**（Mac 双击或在终端运行 `./start.sh`）。首次运行会下载运行环境，耐心等 1–3 分钟，就绪后会自动弹出浏览器访问 `http://localhost:8000`。
- **关闭**：不用时双击 **`stop.bat`**（Mac 运行 `./stop.sh`）。**已入库的文献和聊天记录会自动保留，不会丢失。**
  > *提示：直接点 Docker Desktop 右上角 `×` 只是最小化到托盘；建议先双击 `stop.bat` 再退出 Docker Desktop，避免下次开 Docker 时本服务跟着自动在后台启动。*

#### 常见小问题
- **首次构建很慢或拉镜像超时**：如在国内直连 Docker Hub 较慢，可在 Docker Desktop → `Settings` → `Resources` → `Proxies` 填入本地代理，或在 `Docker Engine` 中配置国内镜像加速源后重试。
- **以后想更新代码**：重新下载最新 ZIP 覆盖（或 `git pull`），再双击 `start.bat` 即可。

</details>

---

## 界面预览

**三栏溯源工作台（空库冷启动两步引导）**

![三栏溯源工作台](docs/screenshots/workbench.png)

**文献书架（锁定 Commit 按需拉取 + `★ 仅看推荐` 与主题标签）**

![文献书架预览](docs/screenshots/bookshelf.png)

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
5. **空库按需入库 + 精选标签筛选 + 单篇/批量出库**
   - 仓库不包含大体积原文文件，前端内置 **文献书架**：一键导入核心 10 篇、按篇勾选《毛选 1–5 卷》（229 篇）、按卷勾选《马恩列斯毛全集》（134 卷）、以及本地 `.md`/`.txt` 拖拽上传。
   - 支持 **`★ 仅看推荐`** 一键筛选精选代表作与 4 类主题标签检索（`社会阶级` / `政治经济` / `哲学方法` / `组织治理`），支持后台进度条、随时取消及单篇/批量移出库。
6. **多轮上下文管理与访客隔离**
   - 实时环形进度条展示上下文占用与云端前缀缓存命中，支持一键「压缩上下文」（`/compact`）；浏览器自动生成 `X-Client-Id` 隔离不同访客的会话历史。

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

为防止上游开源仓库目录结构变更导致拉取失效，项目在 `data/catalog_sources.yaml` 中**严格锁定了已验证的 Commit SHA**，并随仓库附带离线目录快照 `data/catalog_snapshot.json` 与独立推荐标签表 `data/catalog_tags.yaml`（打开书架零 API 消耗、刷新快照不丢标签）：

- **核心推荐 10 篇**：源自 `data/corpus_manifest.yaml`（马克思、列宁、毛泽东核心代表作）
- **《毛泽东选集》1–5 卷（229 篇按篇拉取，精选标星 35 篇）**：`weiyinfu/MaoZeDongAnthology`（锁定 Commit）
- **《马恩列斯毛全集》（134 卷按卷拉取，精选标星 16 卷）**：`PrismScopes/marxist-classics-markdown`（锁定 Commit）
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

---

## 致谢与版权声明

本项目的检索与溯源能力离不开前辈与开源社区多年来的无偿整理、OCR 校对与结构化沉淀。在此向以下公开文献库的维护者与所有参与数字化录入、校勘的志愿者致以诚挚感谢：

- **[中文马克思主义文库 (`marxists.org`)](https://www.marxists.org/chinese/)**：二十余年来坚持以公益方式收集、整理并免费向全球中文读者开放马克思主义经典原著，让珍贵的思想史料触手可及。本项目「核心推荐 10 篇」即直接溯源至文库页面。
- **[weiyinfu/MaoZeDongAnthology](https://github.com/weiyinfu/MaoZeDongAnthology)**：将《毛泽东选集》第一至五卷按单篇细致拆分并整理为规整的 Markdown 文本，极大降低了逐篇检索、精读与学习的门槛。
- **[PrismScopes/marxist-classics-markdown](https://github.com/PrismScopes/marxist-classics-markdown)**：耗时费力将庞大的《马恩全集》《列宁全集》《斯大林全集》《建国以来毛泽东文稿》等典籍系统化地转为纯 Markdown 格式，为系统性研究提供了极为宝贵的文本基础。

**版权与使用说明**：
- 本仓库**仅包含检索引擎代码、篇目目录索引与推荐标签，不存储、不打包也不再分发任何原著全文**（所有文献均由用户在本地按需从上述公开来源自行拉取或自行上传）。
- 所拉取文献的版权（含译文与编校权益）均归原著作权人、译者及原出版方所有；**本项目与相关文本仅供个人学习与学术研究使用，请勿用于任何商业用途**。

## 开源协议

本项目采用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** 协议开源。
