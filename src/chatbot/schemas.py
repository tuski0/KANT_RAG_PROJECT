# 규정 메타데이터 스키마, REST API 요청 DTO, LLM의 구조화된 출력 스키마 정의

from pydantic import BaseModel, Field, ValidationInfo, field_validator

class PolicyMetadata(BaseModel):
    """PGVector JSONB 컬럼에 저장할 사내 규정 표준 메타데이터 스키마"""
    doc_id: str = Field(description="원본 문서 고유 식별자 (예: hr_policy_2026)")
    department: str = Field(description="소관 부서 (예: 인사팀, 정보보안팀)")  # 검색 시 부서 필터에 사용
    page: int = Field(default=1, description="원본 문서 페이지 번호")
    chunk_index: int = Field(description="문서 내 청크 순번")
    content_hash: str = Field(description="증분 인덱싱 판별을 위한 SHA-256해시값")


# ---------------------------------------------------------------------------
# REST API 요청 DTO
# default 값이 있어 Swagger UI에서 바로 실행해볼 수 있음
# ge/le: 최솟값/최댓값 검증 (범위를 벗어나면 422 REQUEST_VALIDATION_ERROR)
# ---------------------------------------------------------------------------

class ChunkPreviewRequest(BaseModel):
    """POST /v1/chatbot/chunks/preview 요청 바디 - 청킹 전략 비교"""
    file_path: str = Field(default="data/hr_policy.txt", description="대상 문서 경로")
    small_chunk_size: int = Field(default=100, ge=50, le=1000)   # 작은 청크 전략의 크기(글자 수)
    large_chunk_size: int = Field(default=500, ge=100, le=2000)  # 큰 청크 전략의 크기(글자 수)
    chunk_overlap: int = Field(default=50, ge=0, le=500)         # 인접 청크 간 겹치는 글자 수

    @field_validator("chunk_overlap")
    @classmethod
    def validate_preview_overlap(cls, overlap: int, info: ValidationInfo) -> int:
        if overlap > info.data.get("large_chunk_size", 500):
            raise ValueError("겹치는 글자 수는 큰 청크 크기 이하여야 합니다.")
        return overlap

class IndexDocumentRequest(BaseModel):
    """POST /v1/chatbot/documents/index 요청 바디 - 문서 증분 인덱싱"""
    file_path: str = Field(default="data/hr_policy.txt", description="인덱싱할 문서 경로")
    doc_id: str = Field(default="hr_policy_2026", description="문서 고유 식별자")
    department: str = Field(default="인사팀", description="소관 부서명")
    chunk_size: int = Field(default=500, ge=100, le=2000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)

    @field_validator("chunk_overlap")
    @classmethod
    def validate_index_overlap(cls, overlap: int, info: ValidationInfo) -> int:
        if overlap > info.data.get("chunk_size", 500):
            raise ValueError("겹치는 글자 수는 청크 크기 이하여야 합니다.")
        return overlap

class ChatbotAskRequest(BaseModel):
    """POST /v1/chatbot/ask 요청 바디 - 규정 질의응답"""
    question: str = Field(default="재택근무 코어타임은 몇 시부터 몇 시까지인가요")
    department: str | None = Field(default="인사팀", description="부서 필터(선택)")  # None이면 전체 부서 검색
    top_k: int = Field(default=4, ge=1, le=10)                       # 최대 검색 청크 수
    score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)     # 최소 유사도 (미만은 제외)


# ---------------------------------------------------------------------------
# LLM 출력 스키마
# with_structured_output()에 전달하면 LLM이 이 형식(JSON)에 맞춰 응답함
# Field의 description은 LLM에게 각 필드의 의미를 알려주는 지시문 역할도 함
# ---------------------------------------------------------------------------

class CitedAnswerOutput(BaseModel):
    """LLM 모델 Structured Output 전용 응답 스키마"""
    answer: str = Field(description="제공된 문맥만을 근거로 작성된 답변 (문장 끝에 [1], [2] 인용 표기)")
    cited_numbers: list[int] = Field(default_factory=list, description="실제 인용된 문맥 번호 배열")
