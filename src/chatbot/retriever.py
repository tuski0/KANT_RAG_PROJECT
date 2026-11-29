# 부서 메타데이터 필터와 유사도 임계치를 적용한 Retriever 모듈


from langchain_core.documents import Document
from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_vector_store

logger = get_logger(__name__)

def retrieve_policy_chunks(
    question: str,
    department: str | None = None,
    top_k: int = 4,
    score_threshold: float = 0.35,
) -> list[Document]:
    """부서 필터링과 유사도 임계치를 적용해 규정 청크 검색"""
    vector_store = get_vector_store(settings.CHATBOT_COLLECTION)

    # k: 최대 반환 개수
    # score_threshold: 이 값 미만의 유사도(0~1, 코사인 기준 1 - 거리)를 가진 청크는 제외
    #   → 질문과 관련 없는 청크가 억지로 문맥에 들어가는 것을 막음
    search_kwargs: dict = {"k": top_k, "score_threshold": score_threshold}
    if department:
        # 메타데이터 필터: JSONB의 department 값이 일치하는 청크만 검색 대상으로 한정
        search_kwargs["filter"] = {"department": {"$eq": department}}

    # 벡터 스토어를 LangChain Retriever 인터페이스로 변환
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",  # 유사도 임계치 기반 검색
        search_kwargs=search_kwargs,
    )
    # 질문을 임베딩한 뒤 유사한 청크를 검색
    docs = retriever.invoke(question)
    logger.info("질의 검색 완료: question='%s', department='%s' -> %d건", question, department or "전체", len(docs))
    return docs
