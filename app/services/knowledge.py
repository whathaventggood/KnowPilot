from sqlalchemy import case, delete, func, literal, select
from sqlalchemy.orm import Session, sessionmaker

from app.db import Vector
from app.errors import AppError
from app.models import Document, DocumentChunk
from app.providers import EmbeddingProvider, validate_embeddings
from app.schemas import (
    DocumentCreate,
    DocumentRead,
    DocumentSummary,
    DocumentUpdate,
    KnowledgeHit,
    Page,
)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
EMBEDDING_BATCH_SIZE = 16


def split_text(content: str) -> list[str]:
    # 用固定长度滑窗切正文，相邻窗口重叠 120 个字符，减少句子被切断造成的上下文缺失。
    chunks = []
    for start in range(0, len(content), CHUNK_SIZE - CHUNK_OVERLAP):
        end = start + CHUNK_SIZE
        if chunk := content[start:end].strip():
            chunks.append(chunk)
        if end >= len(content):
            break
    return chunks


def get_document(session: Session, document_id: int, *, lock: bool = False) -> Document:
    # 按主键取文档。更新或删除传 lock=True，在写事务里对同一行加锁。
    document = session.get(Document, document_id, with_for_update=lock)
    if document is None:
        raise AppError("document_not_found", "Document not found", 404)
    return document


def list_documents(
    session: Session, *, keyword: str | None, limit: int, offset: int
) -> Page[DocumentSummary]:
    # 按标题做关键字过滤，再按 ID 倒序分页。autoescape 让用户输入的 % 和 _ 按字面匹配。
    statement = select(Document).order_by(Document.id.desc()).limit(limit).offset(offset)
    if keyword and keyword.strip():
        statement = statement.where(Document.title.icontains(keyword.strip(), autoescape=True))
    return Page(
        items=[DocumentSummary.model_validate(doc) for doc in session.scalars(statement)],
        limit=limit,
        offset=offset,
    )


def delete_document(session: Session, document_id: int) -> None:
    # 锁定后删除文档，数据库外键会级联清理对应片段。
    session.delete(get_document(session, document_id, lock=True))


class KnowledgeService:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        embeddings: EmbeddingProvider,
        *,
        dimensions: int | None,
        min_similarity: float,
    ):
        self.sessions = sessions
        self.embeddings = embeddings
        self.dimensions = dimensions
        self.min_similarity = min_similarity

    def create(self, data: DocumentCreate, source_name: str | None = None) -> DocumentRead:
        # 先切片并调用 Embedding，再在一个事务中写入文档及其向量片段。
        indexed = self._prepare_chunks(data.content)
        with self.sessions.begin() as session:
            document = Document(
                **data.model_dump(),
                source_name=source_name,
                embedding_profile=self.embeddings.profile,
            )
            session.add(document)
            session.flush()
            self._add_chunks(session, document.id, indexed)
            return DocumentRead.model_validate(document)

    def update(self, document_id: int, data: DocumentUpdate) -> DocumentRead:
        # 读取快照，在事务外生成必要的向量，再用行锁和 revision 确保写入仍针对同一版本。
        changes = data.model_dump(exclude_unset=True)
        with self.sessions() as session:
            snapshot = get_document(session, document_id)
            revision = snapshot.revision
            content = changes.get("content", snapshot.content)
            reindex = (
                content != snapshot.content or snapshot.embedding_profile != self.embeddings.profile
            )

        # 关闭快照 Session 后再请求向量服务，网络等待期间不占用这次写事务。
        indexed = self._prepare_chunks(content) if reindex else None
        with self.sessions.begin() as session:
            document = get_document(session, document_id, lock=True)
            # 生成向量期间可能有其他请求先修改文档。版本变了就返回 409，让调用方重新读取。
            if document.revision != revision:
                raise AppError(
                    "document_conflict", "Document changed, retry with the latest version", 409
                )
            for field, value in changes.items():
                setattr(document, field, value)
            document.revision += 1
            # 删除旧片段与插入新片段和文档更新一起提交。一处失败则一起回滚。
            if indexed is not None:
                document.embedding_profile = self.embeddings.profile
                session.execute(
                    delete(DocumentChunk).where(DocumentChunk.document_id == document.id)
                )
                self._add_chunks(session, document.id, indexed)
            session.flush()
            session.refresh(document)
            return DocumentRead.model_validate(document)

    def search(self, session: Session, query: str, top_k: int) -> list[KnowledgeHit]:
        # 调用方传入新的 Session。先取查询向量，首次执行 SQL 时才打开数据库事务。
        # 把问题转成向量，再用 pgvector 按余弦相似度检索同类片段。
        vector = self._embed([query], self.dimensions)[0]
        # 不同维数的向量无法计算距离。CASE 让这类片段的距离成为 NULL，后续阈值条件会过滤掉它。
        distance = case(
            (
                func.vector_dims(DocumentChunk.embedding) == len(vector),
                func.cosine_distance(DocumentChunk.embedding, literal(vector, type_=Vector())),
            ),
            else_=None,
        )
        # 子查询先计算相似度（1 - 余弦距离），外层才能使用该别名筛选、排序和取 Top-K。
        candidates = (
            select(
                Document.id.label("document_id"),
                Document.title,
                Document.source_name,
                Document.revision,
                DocumentChunk.chunk_index,
                DocumentChunk.content.label("excerpt"),
                (1.0 - distance).label("similarity"),
            )
            .join(DocumentChunk, DocumentChunk.document_id == Document.id)
            .where(Document.embedding_profile == self.embeddings.profile)
            .subquery()
        )
        statement = (
            select(candidates)
            .where(candidates.c.similarity >= self.min_similarity)
            .order_by(
                candidates.c.similarity.desc(),
                candidates.c.document_id,
                candidates.c.chunk_index,
            )
            .limit(top_k)
        )
        return [
            KnowledgeHit(
                **row,
                citation=f"[D{row.document_id}#R{row.revision}#C{row.chunk_index}]",
            )
            for row in session.execute(statement).mappings()
        ]

    def _embed(self, texts: list[str], dimensions: int | None) -> list[list[float]]:
        # 调用供应商后检查向量数量、维度和数值，并统一归一化。
        return validate_embeddings(self.embeddings.embed(texts), len(texts), dimensions)

    def _prepare_chunks(self, content: str) -> list[tuple[str, list[float]]]:
        # 按批次生成向量并和原片段配对。首批确定维度后，后续批次沿用相同维度。
        chunks = split_text(content)
        vectors = []
        dimensions = self.dimensions
        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            batch = self._embed(chunks[start : start + EMBEDDING_BATCH_SIZE], dimensions)
            dimensions = len(batch[0])
            vectors.extend(batch)
        return list(zip(chunks, vectors, strict=True))

    @staticmethod
    def _add_chunks(
        session: Session, document_id: int, indexed: list[tuple[str, list[float]]]
    ) -> None:
        # 按顺序给片段编号并写入当前事务，编号也用于生成回答里的引用。
        session.add_all(
            DocumentChunk(
                document_id=document_id, chunk_index=index, content=chunk, embedding=vector
            )
            for index, (chunk, vector) in enumerate(indexed)
        )
        session.flush()
