from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from app.agent.graph import Agent
from app.services.knowledge import KnowledgeService


@dataclass(frozen=True)
class Runtime:
    # 应用启动时装配的共享资源。sessions 是工厂，路由和工具需要时分别创建 Session。
    sessions: sessionmaker[Session]
    knowledge: KnowledgeService
    agent: Agent
