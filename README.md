# RAG 知识库问答项目

一个可测试的 RAG 项目：导入 TXT 或文本型 PDF，建立持久化索引，使用混合检索和重排生成带来源的回答。

## 工作流程

```text
TXT / 文本型PDF
→ 来源与内容检查 → 文档及页码Metadata
→ Ollama Embedding → Chroma持久化索引

用户问题
→ BM25检索 + Chroma Dense检索
→ RRF融合 → Reranker重排
→ DeepSeek生成回答与引用
```

## 环境

- Python 3.11 或更新版本
- 实际问答需要 Ollama、Embedding 模型及 DeepSeek API Key
- 离线 pytest 不需要启动外部服务，也不需要 API Key

## Windows 本地安装

在项目根目录的 PowerShell 中运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item .env.example .env
```

仅在本机 `.env` 中填写 `DEEPSEEK_API_KEY` 并按需配置其他服务。不要提交 `.env`。

## 运行与测试

运行离线测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

启动 API：

```powershell
.\.venv\Scripts\python.exe -m rag_app.api
```

打开 `http://127.0.0.1:8000/docs` 查看接口。真正调用 `/index` 和 `/ask` 前，需先启动并配置所需外部服务。

## 自动测试

`.github/workflows/tests.yml` 在 Push 或 Pull Request 后安装依赖并运行离线 pytest。测试失败时该次工作流显示失败。工作流不接收 DeepSeek 或 Langfuse 密钥。