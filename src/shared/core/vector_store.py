# init_chat_model 기반 LLM 팩토리와 OpenAIEmbeddings, PGVector 팩토리 함수를 정의
# 반환 타입을 추상 인터페이스(BaseChatModel, Embeddings, VectorStore)로 지정해
# 프로바이더/구현체를 바꿔도 이 모듈을 사용하는 쪽 코드는 수정할 필요가 없도록 함

from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from threading import RLock
from typing import Any, Protocol, Self

import psycopg
from psycopg import sql
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy
from shared.core.config import settings


MetadataFilters = dict[str, dict[str, str | int]]
_memory_mutation_lock = RLock()

def get_llm() -> BaseChatModel:
    """설정된 프로바이더에 맞는 채팅 모델 인스턴스를 추상타입으로 반환"""
    # init_chat_model: model_provider 값에 따라 알맞은 채팅 모델 클래스를 생성해주는 범용 팩토리
    # → .env의 LLM_PROVIDER / LLM_MODEL만 바꾸면 다른 LLM으로 교체 가능
    options = {}
    if settings.LLM_PROVIDER == "openai":
        options = {"api_key": settings.API_KEY, "reasoning_effort": settings.REASONING_EFFORT}
    return init_chat_model(model=settings.LLM_MODEL, model_provider=settings.LLM_PROVIDER, **options)

def get_embeddings() -> Embeddings:
    """임베딩 모델 인스턴스를 공통 Embeddings 인터페이스로 반환"""
    # 인덱싱(청크)과 검색(질문)에 반드시 같은 임베딩 모델을 써야 벡터 비교가 의미 있음
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.API_KEY,
    )

def _matches_metadata(document: Document, filters: MetadataFilters) -> bool:
    for key, condition in filters.items():
        actual = document.metadata.get(key)
        if "$eq" in condition and actual != condition["$eq"]:
            return False
        if "$lte" in condition and (not isinstance(actual, int) or actual > condition["$lte"]):
            return False
    return True


class MemoryVectorStore(InMemoryVectorStore):
    """PGVector와 동일한 메타데이터 조건과 코사인 점수로 실습한다."""

    def _similarity_search_with_relevance_scores(
        self, query: str, k: int = 4, *, filter: MetadataFilters | None = None,
    ) -> list[tuple[Document, float]]:
        predicate = (lambda document: _matches_metadata(document, filter)) if filter else None
        hits = self.similarity_search_with_score(query, k=k, filter=predicate)
        return [(document, max(0.0, min(1.0, score))) for document, score in hits]


@cache
def _get_vector_store(backend: str, collection_name: str) -> VectorStore:
    if backend == "memory":
        return MemoryVectorStore(get_embeddings())
    if backend != "pgvector":
        raise ValueError("VECTOR_STORE_BACKEND는 pgvector 또는 memory여야 합니다.")
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,          # 도메인별 데이터 구분용 이름
        connection=settings.DATABASE_URL,         # SQLAlchemy 형식 URL (postgresql+psycopg://...)
        distance_strategy=DistanceStrategy.COSINE,  # 코사인 거리로 유사도 계산
        use_jsonb=True                            # 메타데이터를 JSONB로 저장 → 필터 검색/JSON 연산자 사용 가능
    )


def get_vector_store(collection_name: str) -> VectorStore:
    """지정된 컬렉션을 설정된 벡터 스토어 인터페이스로 반환한다."""
    return _get_vector_store(settings.VECTOR_STORE_BACKEND, collection_name)

class DBConnection(Protocol):
    """DB 커넥션이 갖춰야 할 메서드만 정의한 구조적 타입(Protocol).
    psycopg에 직접 의존하지 않고, 이 메서드들을 가진 객체라면 무엇이든 DBConnection으로 취급(덕 타이핑).
    __enter__/__exit__가 있어 `with get_raw_db_connection() as conn:` 형태로 사용 가능."""
    def cursor(self) -> Any: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...

def get_raw_db_connection() -> DBConnection:
    """증분 해시 조회 및 BM25 코퍼스 로드를 위한 DB 커넥션을 반환"""
    # psycopg.connect()는 "postgresql+psycopg://"(SQLAlchemy 전용 표기)를 이해하지 못하므로
    # 표준 PostgreSQL URL("postgresql://")로 변환해서 전달
    raw_dsn = settings.DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
    return psycopg.connect(raw_dsn)


def get_collection_documents(
    collection_name: str, filters: MetadataFilters | None = None, *, include_text: bool = True,
) -> list[Document]:
    """검색 전의 코퍼스 및 증분 적재 대상의 메타데이터를 조회한다."""
    filters = filters or {}
    store = get_vector_store(collection_name)
    if isinstance(store, MemoryVectorStore):
        documents = store.get_by_ids(list(store.store))
        return [document for document in documents if _matches_metadata(document, filters)]

    content = sql.SQL("e.document") if include_text else sql.Literal("")
    conditions = [sql.SQL("c.name = %s")]
    parameters: list[str | int] = [collection_name]
    for key, condition in filters.items():
        if "$eq" in condition:
            conditions.append(sql.SQL("e.cmetadata ->> %s = %s"))
            parameters.extend((key, condition["$eq"]))
        if "$lte" in condition:
            conditions.append(sql.SQL("(e.cmetadata ->> %s)::bigint <= %s"))
            parameters.extend((key, condition["$lte"]))

    query = sql.SQL("""
        SELECT e.id, {}, e.cmetadata
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE {}
        ORDER BY e.id
    """).format(content, sql.SQL(" AND ").join(conditions))
    with get_raw_db_connection() as conn, conn.cursor() as cursor:
        cursor.execute(query, parameters)
        return [Document(id=id_, page_content=text, metadata=meta or {}) for id_, text, meta in cursor.fetchall()]


@contextmanager
def lock_collection_update(collection_name: str, item_id: str) -> Iterator[None]:
    """같은 정책 문서나 상품 컬렉션의 조회·적재·정리를 직렬화한다."""
    if settings.VECTOR_STORE_BACKEND == "memory":
        with _memory_mutation_lock:
            yield
        return

    with get_raw_db_connection() as conn, conn.cursor() as cursor:
        key = f"{len(collection_name)}:{collection_name}{item_id}"
        cursor.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
        yield
