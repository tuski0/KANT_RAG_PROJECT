# init_chat_model 기반 LLM 팩토리와 OpenAIEmbeddings, PGVector 팩토리 함수를 정의
# 반환 타입을 추상 인터페이스(BaseChatModel, Embeddings, VectorStore)로 지정해
# 프로바이더/구현체를 바꿔도 이 모듈을 사용하는 쪽 코드는 수정할 필요가 없도록 함

from typing import Protocol, Any, Self
import psycopg
from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy
from shared.core.config import settings
from shared.core.logger import get_logger

logger = get_logger(__name__)

def get_llm() -> BaseChatModel:
    """설정된 프로바이더에 맞는 채팅 모델 인스턴스를 추상타입으로 반환"""
    # init_chat_model: model_provider 값에 따라 알맞은 채팅 모델 클래스를 생성해주는 범용 팩토리
    # → .env의 LLM_PROVIDER / LLM_MODEL만 바꾸면 다른 LLM으로 교체 가능
    return init_chat_model(
        model=settings.LLM_MODEL,
        model_provider=settings.LLM_PROVIDER,
        api_key=settings.API_KEY,
        reasoning_effort=settings.REASONING_EFFORT,
    )

def get_embeddings() -> Embeddings:
    """임베딩 모델 인스턴스를 공통 Embeddings 인터페이스로 반환"""
    # 인덱싱(청크)과 검색(질문)에 반드시 같은 임베딩 모델을 써야 벡터 비교가 의미 있음
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.API_KEY,
    )

def get_vector_store(collection_name: str) -> VectorStore:
    """지정된 컬렉션 이름의 벡터 스토어를 공통 VectorStore 인터페이스로 반환"""
    # 최초 생성 시 langchain_pg_collection / langchain_pg_embedding 테이블과 컬렉션이 없으면 자동 생성
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,          # 도메인별 데이터 구분용 이름
        connection=settings.DATABASE_URL,         # SQLAlchemy 형식 URL (postgresql+psycopg://...)
        distance_strategy=DistanceStrategy.COSINE,  # 코사인 거리로 유사도 계산
        use_jsonb=True                            # 메타데이터를 JSONB로 저장 → 필터 검색/JSON 연산자 사용 가능
    )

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
