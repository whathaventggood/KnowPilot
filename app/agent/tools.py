import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated, Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.store import RunStore
from app.errors import AppError
from app.models import AgentRun, AgentStep
from app.providers import ToolCall
from app.schemas import Input, SearchQuery, TaskCreate, TaskRead, TaskStatus
from app.services import tasks
from app.services.knowledge import KnowledgeService

SECRET_FIELDS = {"api_key", "authorization", "password", "token", "access_token", "secret"}
SECRET_PATTERN = re.compile(r"\b(?:sk-[a-zA-Z0-9_-]{8,}|Bearer\s+[^\s,;]+)", re.IGNORECASE)


class SearchArgs(Input):
    # 这是对模型实参的运行时约束。strict=True 让字符串形式的数字无法通过整数校验。
    query: SearchQuery
    top_k: Annotated[int, Field(ge=1, le=10, strict=True)] = 5


class ListTasksArgs(Input):
    status: TaskStatus | None = None
    limit: Annotated[int, Field(ge=1, le=20, strict=True)] = 5
    offset: Annotated[int, Field(ge=0, le=2_147_483_647, strict=True)] = 0


class GetTaskArgs(Input):
    task_id: Annotated[int, Field(ge=1, le=2_147_483_647, strict=True)]


@dataclass(frozen=True)
class ToolSpec:
    # 一项工具包含给模型看的描述、用来验参的 Schema、实际执行函数，以及写权限标记。
    description: str
    arguments: type[BaseModel]
    handler: Callable[[Session, Any], Any]
    writes: bool = False


def build_registry(knowledge: KnowledgeService) -> dict[str, ToolSpec]:
    # 建立可执行工具的白名单。工具和 HTTP 路由共用 Service，工具适配层把结果转成可序列化数据。
    def search(session: Session, args: SearchArgs) -> list[dict]:
        return [
            hit.model_dump(mode="json") for hit in knowledge.search(session, args.query, args.top_k)
        ]

    def create(session: Session, args: TaskCreate) -> dict:
        return tasks.create_task(session, args).model_dump(mode="json")

    def list_tasks(session: Session, args: ListTasksArgs) -> dict:
        return tasks.list_tasks(session, **args.model_dump()).model_dump(mode="json")

    def get(session: Session, args: GetTaskArgs) -> dict:
        return TaskRead.model_validate(tasks.get_task(session, args.task_id)).model_dump(
            mode="json"
        )

    return {
        "search_knowledge": ToolSpec(
            "Find source excerpts in the company knowledge base.", SearchArgs, search
        ),
        "create_task": ToolSpec(
            "Create a task when the user explicitly requests it.", TaskCreate, create, True
        ),
        "list_tasks": ToolSpec(
            "List tasks with optional status filtering and pagination.", ListTasksArgs, list_tasks
        ),
        "get_task": ToolSpec("Read the current state of a task by ID.", GetTaskArgs, get),
    }


def _hash(value: str) -> str:
    # 生成稳定摘要，用于查询调用身份或比较两次实参。
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


def error_result(code: str, message: str) -> dict:
    # 工具失败也按统一结构回填，模型下一轮可以读取错误码和原因。
    return {"ok": False, "error": {"code": code, "message": message}}


class Redactor:
    # 为消息和轨迹遮蔽配置中的密钥及能识别的敏感字段。
    def __init__(self, secrets: list[str]):
        self.secrets = sorted(filter(None, secrets), key=len, reverse=True)

    def text(self, value: str) -> str:
        # 清理数据库无法存储的字符，随后遮蔽已知密钥和常见凭证格式。
        value = value.replace("\x00", "").encode("utf-8", errors="replace").decode("utf-8")
        for secret in self.secrets:
            value = (
                value.replace(secret, "[redacted]")
                if len(secret) >= 6
                else ("[redacted]" if value == secret else value)
            )
        return SECRET_PATTERN.sub("[redacted]", value)

    def payload(self, value: Any, depth: int = 0) -> Any:
        # 递归处理工具参数和回执，对敏感字段遮蔽整项值，并限制处理深度。
        if depth >= 10:
            return "[truncated]"
        if isinstance(value, dict):
            return {
                self.text(key): (
                    "[redacted]"
                    if key.lower().replace("-", "_") in SECRET_FIELDS
                    else self.payload(item, depth + 1)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.payload(item, depth + 1) for item in value]
        return self.text(value) if isinstance(value, str) else value


class ToolExecutor:
    def __init__(self, registry: dict[str, ToolSpec], store: RunStore, redactor: Redactor):
        self.registry = registry
        self.store = store
        self.redactor = redactor

    def schemas(self) -> list[dict]:
        # 从 Pydantic 模型导出 JSON Schema，模型据此生成参数，执行时仍需独立校验。
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.description,
                    "parameters": tool.arguments.model_json_schema(),
                },
            }
            for name, tool in self.registry.items()
        ]

    def execute(
        self, run_id: int, sequence: int, call: ToolCall, allow_write: bool
    ) -> tuple[dict, bool]:
        # 先查重，再校验工具名、写权限和实参。第二个返回值标记本次是否新增步骤记录。
        started = perf_counter()
        arguments, fingerprint = self._parse(call)
        fields = {
            "run_id": run_id,
            "sequence": sequence,
            "kind": "tool",
            "tool_call_id": self.redactor.text(call.id)[:256],
            "call_key": _hash(call.id),
            "fingerprint": fingerprint,
            "tool_name": self.redactor.text(call.name)[:96],
            "arguments": self.redactor.payload(arguments),
        }
        with self.store.sessions() as session:
            if previous := self._previous(session, fields):
                return previous, False

        # 模型只能提议动作。注册表、请求携带的 allow_write 和运行时校验共同决定能否执行。
        tool = self.registry.get(call.name)
        if tool is None:
            result = error_result("unknown_tool", "Unknown tool")
        elif tool.writes and not allow_write:
            result = error_result("write_not_allowed", "This run has no write permission")
        elif arguments is None:
            result = error_result("invalid_arguments", "Tool arguments must be a JSON object")
        else:
            try:
                validated = tool.arguments.model_validate(arguments)
            except ValidationError as exc:
                result = error_result("invalid_arguments", "Tool arguments did not pass validation")
                result["error"]["details"] = [
                    {"path": list(item["loc"]), "type": item["type"]}
                    for item in exc.errors(
                        include_url=False, include_context=False, include_input=False
                    )
                ]
            else:
                return self._invoke(tool, validated, fields, started)

        self.store.record_step(**fields, **self._outcome("rejected", result, started))
        return self.redactor.payload(result), True

    def _invoke(self, tool, validated, fields, started) -> tuple[dict, bool]:
        # 调用通过校验的业务函数。写工具的业务写入与成功回执共用事务，避免只写进其中一边。
        try:
            if tool.writes:
                with self.store.sessions.begin() as session:
                    # 对 Run 行加锁，并在锁内再次查重，防止两个执行者同时通过锁外查重。
                    session.execute(
                        select(AgentRun.id).where(AgentRun.id == fields["run_id"]).with_for_update()
                    ).scalar_one()
                    if previous := self._previous(session, fields):
                        return previous, False
                    result = {"ok": True, "data": tool.handler(session, validated)}
                    session.add(AgentStep(**fields, **self._outcome("succeeded", result, started)))
                return self.redactor.payload(result), True

            with self.store.sessions() as session:
                result = {"ok": True, "data": tool.handler(session, validated)}
        except AppError as exc:
            result = error_result(exc.code, exc.message)
        except Exception:
            result = error_result("tool_failed", "The tool could not complete its operation")

        # 写工具抛异常时，原事务已退出并回滚，再用独立事务保留失败轨迹。
        status = "succeeded" if result["ok"] else "failed"
        self.store.record_step(**fields, **self._outcome(status, result, started))
        return self.redactor.payload(result), True

    def _outcome(self, status: str, result: dict, started: float) -> dict:
        # 组装入库字段。错误细节和结果用脱敏后的数据，耗时由单调时钟计算。
        clean = self.redactor.payload(result)
        return {
            "status": status,
            "result": clean,
            "error": clean.get("error"),
            "duration_ms": round((perf_counter() - started) * 1000),
        }

    @staticmethod
    def _previous(session: Session, fields: dict) -> dict | None:
        # 同一个 Run 内按调用 ID 查询已有回执。摘要一致则复用结果，实参或工具名变化则返回冲突。
        previous = session.scalar(
            select(AgentStep).where(
                AgentStep.run_id == fields["run_id"], AgentStep.call_key == fields["call_key"]
            )
        )
        if previous is None:
            return None
        if previous.fingerprint != fields["fingerprint"]:
            return error_result(
                "tool_call_conflict", "Tool call ID was reused with different arguments"
            )
        return previous.result

    @staticmethod
    def _parse(call: ToolCall) -> tuple[dict | None, str]:
        # 只接受限定长度的 JSON 对象。排序对象键后再计算摘要，忽略空格和字段顺序的差异。
        arguments = None
        canonical = call.arguments
        if len(call.arguments) <= 16_000:
            try:
                parsed = json.loads(call.arguments)
                if isinstance(parsed, dict):
                    canonical = json.dumps(parsed, sort_keys=True, allow_nan=False)
                    arguments = parsed
            except (RecursionError, ValueError):
                pass
        return arguments, _hash(f"{call.name}\x00{canonical}")
