import re
from collections import Counter
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.errors import AppError
from app.models import AgentRun, AgentStep, Message
from app.schemas import Citation, RunRead, RunStatus, StepRead
from app.services.conversations import get_conversation, recent_messages, require_idle

CITATION_MARKER = re.compile(r"\[D\d+#(?:R\d+#)?C\d+\]")


class RunStore:
    # 负责 Run、消息和步骤的持久化。外部模型请求发生在这些短事务之外。
    def __init__(self, sessions: sessionmaker[Session], history_turns: int):
        self.sessions = sessions
        self.history_turns = history_turns

    def start(
        self, conversation_id: int, message: str, allow_write: bool
    ) -> tuple[int, list[dict[str, str]]]:
        # 锁定会话，检查是否已有运行，并在一次事务中写入新 Run 和用户消息。
        with self.sessions.begin() as session:
            get_conversation(session, conversation_id, lock=True)
            require_idle(session, conversation_id)
            history = recent_messages(session, conversation_id, self.history_turns)
            run = AgentRun(
                conversation_id=conversation_id, status="running", allow_write=allow_write
            )
            session.add(run)
            session.flush()
            session.add(Message(run_id=run.id, role="user", content=message))
            return run.id, history

    def finish(
        self, run_id: int, status: RunStatus, answer: str, error: dict[str, str] | None
    ) -> RunRead:
        # 从成功步骤取出真实引用和任务 ID，聚合模型用量，把助手消息与终态一起提交。
        with self.sessions.begin() as session:
            run = self._get(session, run_id)
            sources, task_ids = self._tool_effects(session, run_id)
            # 来自模型的引用需要和本次成功检索的回执核对，清除找不到来源的标记。
            answer = CITATION_MARKER.sub(
                lambda marker: marker[0] if marker[0] in sources else "", answer
            ).strip()
            if not answer:
                answer = "没有可返回的回答。"
            usage: Counter[str] = Counter()
            for step_usage in session.scalars(
                select(AgentStep.token_usage).where(AgentStep.run_id == run_id)
            ):
                if step_usage:
                    usage.update(step_usage)
            run.status = status
            run.ended_at = datetime.now(UTC)
            run.error = error
            run.token_usage = dict(usage) or None
            session.add(Message(run_id=run_id, role="assistant", content=answer))
            return self._read(run, answer, sources, task_ids)

    def record_step(self, **fields) -> None:
        # 独立提交一条模型或工具轨迹，便于查询运行进展。
        with self.sessions.begin() as session:
            session.add(AgentStep(**fields))

    def get(self, run_id: int) -> RunRead:
        # 按 Run ID 读取最终消息和成功工具回执，再组装接口响应。
        with self.sessions() as session:
            run = self._get(session, run_id)
            answer = session.scalar(
                select(Message.content).where(Message.run_id == run_id, Message.role == "assistant")
            )
            sources, task_ids = self._tool_effects(session, run_id)
            return self._read(run, answer, sources, task_ids)

    def steps(self, run_id: int) -> list[StepRead]:
        # 先确认 Run 存在，再按执行序号回放轨迹。
        with self.sessions() as session:
            self._get(session, run_id)
            statement = (
                select(AgentStep).where(AgentStep.run_id == run_id).order_by(AgentStep.sequence)
            )
            return [StepRead.model_validate(row) for row in session.scalars(statement)]

    @staticmethod
    def _get(session: Session, run_id: int) -> AgentRun:
        # 主键查 Run，缺失时返回明确的业务错误。
        run = session.get(AgentRun, run_id)
        if run is None:
            raise AppError("run_not_found", "Agent run not found", 404)
        return run

    @staticmethod
    def _tool_effects(session: Session, run_id: int) -> tuple[dict[str, Citation], list[int]]:
        # 只信任已持久化的成功工具回执。用它们建立引用查找表并收集创建的任务 ID。
        statement = (
            select(AgentStep.tool_name, AgentStep.result)
            .where(
                AgentStep.run_id == run_id,
                AgentStep.status == "succeeded",
                AgentStep.tool_name.in_(["search_knowledge", "create_task"]),
            )
            .order_by(AgentStep.sequence)
        )
        sources = {}
        task_ids = []
        for name, result in session.execute(statement):
            if name == "search_knowledge":
                sources.update(
                    (hit["citation"], Citation.model_validate(hit)) for hit in result["data"]
                )
            else:
                task_ids.append(result["data"]["id"])
        return sources, task_ids

    @staticmethod
    def _read(
        run: AgentRun, answer: str | None, sources: dict[str, Citation], task_ids: list[int]
    ) -> RunRead:
        # 按答案中的首次出现顺序返回真实引用，并合并工具实际创建的任务 ID。
        markers = dict.fromkeys(CITATION_MARKER.findall(answer or ""))
        result = RunRead.model_validate(run)
        result.answer = answer
        result.citations = [sources[marker] for marker in markers if marker in sources]
        result.created_task_ids = task_ids
        return result
