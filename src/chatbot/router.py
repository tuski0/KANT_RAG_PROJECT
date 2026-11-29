# 프리픽스를 사용하는 사내 규정 챗봇 REST API 라우터
# 라우터는 요청 DTO를 받아 서비스 함수에 넘기고, 결과를 APIResponse로 감싸 반환하는 역할만 담당

from fastapi import APIRouter
from shared.core.schemas import APIResponse
from chatbot.chunker import preview_chunking
from chatbot.generator import ask_policy_chatbot
from chatbot.indexer import index_policy_document
from chatbot.schemas import (
    ChatbotAskRequest,
    ChunkPreviewRequest,
    IndexDocumentRequest,
)

# prefix: 이 라우터의 모든 경로 앞에 /v1/chatbot이 붙음
# tags: Swagger UI(/docs)에서 엔드포인트를 묶어 보여줄 그룹명
router = APIRouter(prefix="/v1/chatbot", tags=["[실습 1] 사내 규정 챗봇"])

# POST /v1/chatbot/chunks/preview
@router.post("/chunks/preview", response_model=APIResponse[dict])
def preview_chunks_endpoint(req: ChunkPreviewRequest):
    """청킹 사이즈 전략별 분할 결과를 비교"""
    data = preview_chunking(req.file_path, req.small_chunk_size, req.large_chunk_size, req.chunk_overlap)
    return APIResponse.ok(data=data, message="청킹 전략 비교 실험이 완료")

# POST /v1/chatbot/documents/index
@router.post("/documents/index", response_model=APIResponse[dict])
def index_document_endpoint(req: IndexDocumentRequest):
    """문서를 청킹하고 SHA-256 해시 기반으로 PGVector에 증분 적재"""
    data = index_policy_document(req.file_path, req.doc_id, req.department, req.chunk_size, req.chunk_overlap)
    return APIResponse.ok(data=data, message="사내 규정 문서 증분 인덱싱이 완료")

# POST /v1/chatbot/ask
@router.post("/ask", response_model=APIResponse[dict])
def ask_chatbot_endpoint(req: ChatbotAskRequest):
    """부서 필터링 검색 및 출처 표기 기반 답변 생성"""
    data = ask_policy_chatbot(req.question, req.department, req.top_k, req.score_threshold)
    return APIResponse.ok(data=data, message="사내 규정 질의응답 생성이 완료")
