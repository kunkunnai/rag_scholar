# ScholarRAG: 基于多智能体协作与混合检索的学术文献 RAG 系统

## 项目简介
本项目面向科研场景下文献检索繁琐、阅读效率低的痛点，构建了一套端到端的学术文献处理流水线。系统以多智能体（Multi-Agent）架构为核心调度层，结合深度的视觉排版解析与混合检索技术，实现了从按需自动搜论文、全自动下载入库到精准知识问答的全自动化流转，大幅提升了 RAG 系统的信噪比与知识召回率。

## 核心特性
- **复杂学术文献解析与结构化**：引入视觉排版分析模型（MinerU），将双栏排版、跨页表格与数学公式高保真还原为 Markdown 格式，为底层知识库提供高质量的文本切片。
- **混合检索引擎构建**：融合 BM25 稀疏检索与稠密向量语义检索，显著提升专业学术缩写与长文本的联合召回准确度。
- **多智能体图结构编排**：基于 LangGraph 构建状态机，系统可根据自然语言指令动态规划任务流转，实现端到端自动化。
- **路由容错机制与意图提取优化**：设计消息角色隔离与强制终止规则解决递归调用死循环，采用自然语言生成结合正则后处理方案实现复杂指令参数的稳定提取。

## 运行与部署

### 1. 环境依赖 (requirements.txt)
请确保本地已安装 Python 3.10 或以上版本。可以在项目根目录创建 `requirements.txt` 并写入以下核心依赖：

```text
langchain>=0.1.0
langchain-openai>=0.0.8
langchain-core>=0.1.30
langgraph>=0.0.26
streamlit>=1.32.0
pydantic>=2.0.0
python-dotenv>=1.0.0
arxiv>=2.1.0
rank_bm25>=0.2.2
faiss-cpu>=1.8.0
```

执行安装：

```bash
pip install -r requirements.txt
```

### 2. 配置 MinerU 解析环境
本项目依赖 MinerU 进行深度的 PDF 视觉解析。由于该库依赖特定的 CUDA 环境与底层模型权重，请务必单独进行配置。具体安装与模型下载步骤请严格参考 MinerU 官方部署文档。

### 3. 配置环境变量
在项目根目录下创建一个名为 `.env` 的文件，填入大模型 API 配置信息（默认对接兼容 OpenAI 接口规范的模型服务）：

```text
OPENAI_API_KEY=你的API密钥
OPENAI_API_BASE=你的API基础访问地址
```

### 4. 启动系统
在项目根目录下启动前端交互页面：

```bash
streamlit run web_ui.py
```

### 5. 系统使用说明
启动成功后，在浏览器页面的底部输入框中输入自然语言指令。
指令示例：
- 检索：`给我找两篇关于 EEG 跨被试情感分析的文章，并且附带链接。`
- 下载入库：`下载这篇文章【链接】并且入库。`
- 问答：`根据刚才入库的文献，总结其核心模型架构。`

## 项目目录结构

```text
core/
  multi_agent_core.py  (LangGraph 状态机与 Agent 调度核心)
  arxiv_searcher.py    (Arxiv 论文动态检索模块)
  hybrid_retriever.py  (混合检索引擎模块)
  document_parser.py   (MinerU 视觉解析模块)
  agent_graph.py       (基础 Agent 封装模块)
downloaded_papers/     (PDF 自动下载与缓存存放目录)
web_ui.py              (Streamlit 前端交互界面)
```