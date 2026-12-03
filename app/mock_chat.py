import json
import re
from typing import Any

from app.providers import ChatReply, ToolCall


class MockChat:
    """Small deterministic script for the demo. It does not interpret arbitrary instructions."""

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatReply:
        # 用固定规则模拟多轮调用。先产生工具请求，收到工具回执后再给结果或发起下一次调用。
        user_index = max(i for i, message in enumerate(messages) if message["role"] == "user")
        question = messages[user_index]["content"]
        results = [m for m in messages[user_index + 1 :] if m["role"] == "tool"]
        wants_task = "创建待办" in question

        if not results:
            if question.startswith("列出待办"):
                return self._call(1, "list_tasks")
            if question.startswith("刚才"):
                for message in reversed(messages[:user_index]):
                    if message["role"] == "assistant":
                        match = re.search(r"#(\d+)", message["content"])
                        if match:
                            return self._call(1, "get_task", {"task_id": int(match[1])})
            if question.startswith("创建待办"):
                return self._call(1, "create_task", {"title": self._title(question)})
            query = re.split(r"[，,。]|并创建", question, maxsplit=1)[0].strip() or question
            if "报销制度" in query:
                query = "报销制度 报销材料 电子发票 付款凭证"
            return self._call(1, "search_knowledge", {"query": query[:1000], "top_k": 3})

        last = results[-1]
        name = next(
            call["function"]["name"]
            for message in reversed(messages)
            for call in message.get("tool_calls", [])
            if call["id"] == last["tool_call_id"]
        )
        reply = json.loads(last["content"])
        if not reply["ok"]:
            return ChatReply(f"工具执行失败。{reply['error']['message']}")
        data = reply["data"]
        if name == "search_knowledge":
            if not data:
                return ChatReply("知识库里没有检索到足以回答的资料。")
            hit = data[0]
            if wants_task:
                return self._call(
                    2,
                    "create_task",
                    {
                        "title": self._title(question),
                        "description": f"{hit['excerpt']} {hit['citation']}",
                    },
                )
            return ChatReply(f"{hit['excerpt']} {hit['citation']}")
        if name == "list_tasks":
            tasks = "、".join(f"#{task['id']} {task['title']}" for task in data["items"])
            return ChatReply(f"当前待办：{tasks}" if tasks else "当前没有待办。")
        if name == "get_task":
            return ChatReply(
                f"待办 #{data['id']}「{data['title']}」的当前状态是 {data['status']}。"
            )

        reference = re.search(r"\[D\d+#R\d+#C\d+\]", data["description"])
        suffix = f" 依据 {reference[0]}。" if reference else ""
        return ChatReply(f"已创建待办 #{data['id']}「{data['title']}」。{suffix}")

    @staticmethod
    def _call(index: int, name: str, arguments: dict | None = None) -> ChatReply:
        # 构造和真实供应商兼容的工具调用形状，让 Mock 走同一条参数校验与执行链。
        return ChatReply(
            tool_calls=[
                ToolCall(f"mock-{index}", name, json.dumps(arguments or {}, ensure_ascii=False))
            ]
        )

    @staticmethod
    def _title(question: str) -> str:
        # 从演示文本中提取待办标题，并限制长度以符合 TaskCreate。
        text = question.split("创建待办", 1)[-1].strip(" ：:。")
        return text[:160] or "准备报销材料"
