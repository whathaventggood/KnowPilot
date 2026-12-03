# 架构与数据库

```mermaid
flowchart TD
    API["FastAPI"] --> Agent["LangGraph"]
    API --> Service["业务 Service"]
    Agent --> Chat["聊天模型"]
    Agent --> Service
    Agent --> DB["PostgreSQL"]
    Service --> Embedding["向量模型"]
    Service --> DB
```

```mermaid
erDiagram
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : contains
    CONVERSATIONS ||--o{ AGENT_RUNS : starts
    AGENT_RUNS ||--o{ MESSAGES : owns
    AGENT_RUNS ||--o{ AGENT_STEPS : records
```

| 表 | 职责 |
|---|---|
| documents | 文档正文、来源与版本 |
| document_chunks | 按文档保存片段和向量 |
| tasks | 独立待办资源。创建工具在轨迹中记录任务编号 |
| conversations | 对话容器 |
| agent_runs | 一次运行的状态、写权限与用量 |
| messages | 用户与助手历史 |
| agent_steps | 模型和工具的参数、结果、耗时、错误 |

文档更新先读版本，再生成向量，最后锁行校验版本并更新文档及片段。创建任务和工具成功回执在一个事务内提交。
