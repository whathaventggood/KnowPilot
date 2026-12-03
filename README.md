# KnowPilot

本地单用户企业知识库与待办 Agent。支持 Markdown 和纯文本索引、pgvector 检索、任务 CRUD、LangGraph 工具循环、会话和运行轨迹。默认使用确定性 Mock。真实聊天与 Embedding 分别读取 `.env` 中的配置。

## 本地启动

先启动 Docker Desktop，再在项目目录执行以下命令。

```bash
uv sync --python 3.12
docker compose up -d --wait db
uv run alembic upgrade head
uv run uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

另开终端，运行 `uv run python -m scripts.demo`。脚本上传报销制度，验证 Agent 依次检索和创建任务，再检查数据库返回的任务与追问轨迹。可以通过 Swagger UI 调用接口。[接口文档](http://127.0.0.1:8000/docs)

| 功能 | 入口 |
|---|---|
| 文档上传和检索 | `POST /documents/upload`、`GET /documents/search?q=报销` |
| 文档 CRUD | `/documents`、`/documents/{document_id}` |
| 任务 CRUD | `/tasks`、`/tasks/{task_id}` |
| 会话及消息 | `/conversations`、`/conversations/{conversation_id}/messages` |
| 调用 Agent | `POST /conversations/{conversation_id}/runs`，写工具由本次请求的 `allow_write` 控制 |
| 查看轨迹 | `GET /agent-runs/{run_id}`、`GET /agent-runs/{run_id}/steps` |

真实模式可参考 `.env.example`，分别填写聊天和 Embedding 的供应商、API 地址、Key、模型名。切换 Embedding 供应商或模型后重新索引文档。真实模型接收本次请求所需的文本。本地 MVP 信任调用者，服务默认绑定回环地址。

## 核心模块

- 任务路由与 CRUD 在 `app/routes.py` 和 `app/services/tasks.py`。
- Agent 主循环与工具表在 `app/agent/graph.py` 和 `app/agent/tools.py`。
- 文档分片与向量检索在 `app/services/knowledge.py`。
- 会话和运行轨迹在 `app/services/conversations.py` 和 `app/agent/store.py`。

## 测试

先启动 Compose 数据库，并为独立的测试库执行迁移（下例使用默认本地端口和开发凭证；若修改配置，请相应调整）：

```bash
KNOWPILOT_DATABASE_URL=postgresql+psycopg://knowpilot:knowpilot@127.0.0.1:55432/knowpilot_test uv run alembic upgrade head
uv run pytest -q
uv run ruff check .
```

测试默认使用 Mock 模型。当前版本是本地单用户 MVP，没有面向公网的用户认证或多租户隔离，请勿直接暴露到公网。示例数据库账号密码仅供本地开发，真实模型密钥只应保存在本地环境变量或 `.env`。

[架构与 ER 图](docs/ARCHITECTURE.md)
