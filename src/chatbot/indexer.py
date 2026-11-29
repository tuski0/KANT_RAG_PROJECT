# PGVector에 저장된 기존 content_hash 조회하여 신규 또는 수정된 청크만 임베딩 및 적재

from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection, get_vector_store
from chatbot.chunker import split_and_enrich

logger = get_logger(__name__)

def _fetch_existing_hashes(doc_id: str) -> set[str]:
    """해당 문서(doc_id)로 이미 적재된 청크들의 content_hash 집합을 조회."""
    # langchain_postgres가 자동 생성하는 테이블 구조
    #   - langchain_pg_collection: 컬렉션 목록 (name, uuid)
    #   - langchain_pg_embedding : 청크 본문/벡터/메타데이터(cmetadata, JSONB)
    # ->> 연산자: JSONB에서 키 값을 텍스트로 꺼냄
    query = """
        SELECT e.cmetadata->>'content_hash'
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s AND e.cmetadata->>'doc_id' = %s
    """

    existing: set[str] = set()
    try:
        with get_raw_db_connection() as conn:
            with conn.cursor() as cur:
                # %s 플레이스홀더에 값을 바인딩 (문자열 직접 조합 X → SQL 인젝션 방지)
                cur.execute(query, (settings.CHATBOT_COLLECTION, doc_id))
                # set으로 만들어 이후 포함 여부 확인을 O(1)로 처리, NULL 값은 제외
                existing = {row[0] for row in cur.fetchall() if row[0]}
    except Exception as exc:
        # 최초 실행 등으로 테이블이 아직 없으면 조회 실패 → 빈 집합 반환(= 전체 신규 적재)
        logger.debug("기존 해시 조회 스킵: %s", exc)
    return existing

def index_policy_document(
    file_path: str,
    doc_id: str,
    department: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> dict:
    """SHA-256 해시 대조를 통한 PGVector 증분 인덱싱을 수행"""
    # 1) 문서를 청킹하고 각 청크에 메타데이터(content_hash 포함) 부여
    chunks = split_and_enrich(file_path, doc_id, department, chunk_size, chunk_overlap)
    # 2) DB에 이미 저장된 해시 목록 조회
    existing_hashes = _fetch_existing_hashes(doc_id)

    # 3) 해시가 DB에 없는 청크 = 신규 또는 내용이 바뀐 청크 → 이것만 임베딩 (API 비용 절감)
    new_chunks = [c for c in chunks if c.metadata["content_hash"] not in existing_hashes]
    skipped_count = len(chunks) - len(new_chunks)  # 변경 없어 건너뛴 청크 수

    if new_chunks:
        vector_store = get_vector_store(settings.CHATBOT_COLLECTION)
        # 사람이 알아보기 쉬운 커스텀 ID: "{문서ID}_{청크순번}_{해시 앞 8자리}"
        custom_ids = [f"{doc_id}_{c.metadata['chunk_index']}_{c.metadata['content_hash'][:8]}" for c in new_chunks]
        # 내부적으로 임베딩 API 호출 → 벡터 + 본문 + 메타데이터를 함께 저장
        vector_store.add_documents(new_chunks, ids=custom_ids)
        logger.info("[%s] 신규 청크 %d건 적재 완료 (스킵: %d건)", doc_id, len(new_chunks), skipped_count)

    return {
        "doc_id": doc_id,
        "department": department,
        "total_chunks": len(chunks),          # 전체 청크 수
        "inserted_chunks": len(new_chunks),   # 이번에 새로 적재한 청크 수
        "skipped_chunks": skipped_count,      # 이미 존재해서 건너뛴 청크 수
    }
