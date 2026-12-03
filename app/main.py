from contextlib import ExitStack, asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from app.agent.graph import Agent
from app.agent.store import RunStore
from app.agent.tools import Redactor, ToolExecutor, build_registry
from app.config import Settings
from app.errors import AppError
from app.mock_chat import MockChat
from app.providers import (
    ChatProvider,
    EmbeddingProvider,
    MockEmbedding,
    OpenAIChat,
    OpenAIEmbedding,
)
from app.routes import router
from app.runtime import Runtime
from app.services.knowledge import KnowledgeService


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    chat: ChatProvider | None = None,
    embeddings: EmbeddingProvider | None = None,
) -> FastAPI:
    # 应用工厂。生产启动从配置装配依赖，测试可传入自己的引擎或模型供应商。
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 应用启动时共享连接池、模型客户端和 Service，退出时由 ExitStack 清理应用自行创建的资源。
        with ExitStack() as cleanup:
            db = engine
            if db is None:
                db = create_engine(
                    settings.database_url,
                    pool_pre_ping=True,
                    hide_parameters=True,
                    connect_args={"connect_timeout": 5},
                )
                cleanup.callback(db.dispose)
            # Engine 持有连接池。这里创建的是 Session 工厂，各次请求或工具调用再按需创建 Session。
            sessions = sessionmaker(db)

            chat_provider = chat
            if chat_provider is None:
                if settings.chat_provider == "openai":
                    real_chat = OpenAIChat(settings)
                    cleanup.callback(real_chat.close)
                    chat_provider = real_chat
                else:
                    chat_provider = MockChat()

            embedding_provider = embeddings
            if embedding_provider is None:
                if settings.embedding_provider == "openai":
                    real_embeddings = OpenAIEmbedding(settings)
                    cleanup.callback(real_embeddings.close)
                    embedding_provider = real_embeddings
                else:
                    embedding_provider = MockEmbedding(settings.embedding_dimensions or 256)

            knowledge = KnowledgeService(
                sessions,
                embedding_provider,
                dimensions=settings.embedding_dimensions,
                min_similarity=settings.min_similarity,
            )
            store = RunStore(sessions, settings.history_turns)
            redactor = Redactor(
                [
                    secret.get_secret_value()
                    for secret in (settings.chat_api_key, settings.embedding_api_key)
                    if secret is not None
                ]
            )
            tools = ToolExecutor(build_registry(knowledge), store, redactor)
            app.state.runtime = Runtime(
                sessions, knowledge, Agent(chat_provider, tools, store, settings)
            )
            yield

    app = FastAPI(title="KnowPilot", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        # 将 Service 抛出的业务错误统一转换成 HTTP 状态码和 JSON 错误详情。
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail()})

    app.include_router(router)
    return app
