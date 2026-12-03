import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers import MockEmbedding, validate_embeddings
from app.services.knowledge import CHUNK_OVERLAP, CHUNK_SIZE, split_text
from scripts.demo import run_demo


@pytest.fixture
def client():
    # 固定使用 Mock 供应商并指向测试数据库，TestClient 启动和关闭完整应用生命周期。
    settings = Settings(
        _env_file=None,
        chat_provider="mock",
        embedding_provider="mock",
        embedding_dimensions=256,
        min_similarity=0.25,
        agent_max_rounds=5,
        agent_max_tool_calls=12,
        history_turns=6,
    )
    settings.database_url = settings.test_database_url
    with TestClient(create_app(settings)) as client:
        yield client


def test_openapi_lists_demo_endpoints():
    paths = create_app().openapi()["paths"]
    assert "/documents/upload" in paths
    assert "/conversations/{conversation_id}/runs" in paths
    assert "/agent-runs/{run_id}/steps" in paths


def test_chunk_overlap():
    prefix = "a" * (CHUNK_SIZE - CHUNK_OVERLAP)
    overlap = "b" * CHUNK_OVERLAP
    first, second = split_text(prefix + overlap + " tail")
    assert len(first) == CHUNK_SIZE
    assert first[-CHUNK_OVERLAP:] == second[:CHUNK_OVERLAP] == overlap


def test_mock_embeddings_are_deterministic_and_normalized():
    mock = MockEmbedding(256)
    vectors = validate_embeddings(mock.embed(["发票 凭证"] * 2), 2, 256)
    assert vectors[0] == vectors[1]
    assert sum(value**2 for value in vectors[0]) == pytest.approx(1)


def test_task_crud(client):
    created = client.post("/tasks", json={"title": "核对发票"})
    assert created.status_code == 201
    path = f"/tasks/{created.json()['id']}"
    try:
        assert client.get(path).json()["status"] == "pending"
        assert client.patch(path, json={"status": "completed"}).json()["status"] == "completed"
    finally:
        assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404


def test_reimbursement_end_to_end(client):
    # 复用演示脚本，从请求到 PostgreSQL 验证检索和任务创建。
    assert run_demo(client)["task"]["status"] == "pending"


def test_write_tool_requires_permission(client):
    # 不传 allow_write 时，检查轨迹中的拒绝原因以及本次 Run 未创建任务。
    conversation = client.post("/conversations", json={})
    assert conversation.status_code == 201
    path = f"/conversations/{conversation.json()['id']}"
    try:
        response = client.post(f"{path}/runs", json={"message": "创建待办：核对发票"})
        assert response.status_code == 201
        run = response.json()
        assert run["created_task_ids"] == []
        trace = client.get(f"/agent-runs/{run['id']}/steps").json()
        assert any(
            step["tool_name"] == "create_task" and step["error"]["code"] == "write_not_allowed"
            for step in trace
            if step["status"] == "rejected"
        )
    finally:
        assert client.delete(path).status_code == 204
